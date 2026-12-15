//! The cooker: converts source assets into the engine's runtime formats.
//!
//! `assets/foo/bar.glb` → `cooked/foo/bar.amdl`. A cooked file records every
//! source file it was built from (with modification times), so re-running
//! the cooker only rebuilds what changed.

use std::path::{Path, PathBuf};
use std::time::Instant;

use atlas_core::vfs::{Vfs, fnv1a64};
use atlas_core::{info, warn};

use crate::model::{Dependency, ModelData, read_dependencies};

pub const MODEL_EXT: &str = "amdl";

/// Pseudo dependency recording the settings a file was cooked with, so
/// changing them recooks everything.
const SETTINGS_DEP: &str = "<import-settings>";

/// How source files are interpreted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportSettings {
    /// Treat glTF `baseColorFactor` as sRGB instead of linear. Some
    /// exporters (e.g. Kenney's) write display colors there.
    pub srgb_color_factors: bool,
    /// Downscale textures (by halving) until neither side exceeds this.
    /// 0 keeps the source size.
    pub max_texture_size: u32,
}

impl ImportSettings {
    /// Hash of every setting that changes the cooked result.
    pub fn fingerprint(&self) -> u64 {
        // Bump the high part when the meaning of settings changes.
        (2 << 48) | (self.max_texture_size as u64) << 8 | self.srgb_color_factors as u64
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

#[derive(Debug, Default)]
pub struct CookStats {
    pub cooked: usize,
    pub up_to_date: usize,
    pub failed: Vec<(PathBuf, String)>,
}

/// Cooks every supported source file under `src` into `dst`.
pub fn cook_dir(src: &Path, dst: &Path, settings: &ImportSettings) -> Result<CookStats, String> {
    let mut files = Vec::new();
    collect(src, &mut files).map_err(|e| format!("{}: {e}", src.display()))?;
    files.sort();

    let mut stats = CookStats::default();
    for file in files {
        let rel = file.strip_prefix(src).unwrap_or(&file);
        let out = dst.join(rel).with_extension(MODEL_EXT);
        if is_up_to_date(&out, settings) {
            stats.up_to_date += 1;
            continue;
        }
        let t = Instant::now();
        match cook_model(&file, &out, settings) {
            Ok(()) => {
                info!("cooked {} ({:.0} ms)", rel.display(), t.elapsed().as_secs_f64() * 1000.0);
                stats.cooked += 1;
            }
            Err(e) => {
                warn!("failed to cook {}: {e}", rel.display());
                stats.failed.push((file.clone(), e));
            }
        }
    }
    Ok(stats)
}

pub fn cook_model(src: &Path, out: &Path, settings: &ImportSettings) -> Result<(), String> {
    let mut model: ModelData = crate::gltf::import(src)?;
    finish(&mut model, settings);
    write_atomic(out, &model.to_bytes())
}

/// Model source extensions the importer understands.
pub fn is_model_source(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    p.ends_with(".glb") || p.ends_with(".gltf")
}

/// Loads a model from the virtual file system.
///
/// Cooked files (`.amdl`, e.g. pre-cooked into a shipped pack) load
/// directly. Sources (`.glb`/`.gltf`, typical for mods) are cooked into
/// `cache` on first use and reused while neither the file, the mount that
/// provides it (another mod overriding it) nor the settings change.
/// Returns the model and whether it had to be cooked.
pub fn load_vfs(vfs: &Vfs, path: &str, cache: &Path, settings: &ImportSettings) -> Result<(ModelData, bool), String> {
    let err = |e: String| format!("{path}: {e}");
    if path.to_ascii_lowercase().ends_with(&format!(".{MODEL_EXT}")) {
        let bytes = vfs.read(path).map_err(|e| err(e.to_string()))?;
        return ModelData::from_bytes(&bytes).map(|m| (m, false)).map_err(err);
    }
    let Some(key) = atlas_core::vfs::normalize(path) else { return Err(err("invalid path".into())) };
    let out = cache.join(format!("{:016x}.{MODEL_EXT}", fnv1a64(key.as_bytes())));

    let stamp = |p: &str| -> u64 {
        let origin = vfs.origin(p).unwrap_or("");
        vfs.stamp(p).unwrap_or(0) ^ fnv1a64(origin.as_bytes())
    };
    let fresh = read_dependencies(&out).is_ok_and(|deps| {
        deps.first().is_some_and(|d| d.path == format!("vfs:{key}"))
            && deps.iter().all(|d| match d.path.strip_prefix("vfs:") {
                Some(p) => stamp(p) == d.modified_ns,
                None => d.path == SETTINGS_DEP && d.modified_ns == settings.fingerprint(),
            })
    });
    if fresh && let Ok(m) = ModelData::load(&out) {
        return Ok((m, false));
    }

    let bytes = vfs.read(path).map_err(|e| err(e.to_string()))?;
    let dir = key.rsplit_once('/').map_or("", |(d, _)| d).to_owned();
    let mut deps = vec![Dependency { path: format!("vfs:{key}"), modified_ns: stamp(&key) }];
    let mut model = crate::gltf::import_with(&bytes, &mut |uri| {
        let p = atlas_core::vfs::join(&dir, uri).ok_or_else(|| format!("`{uri}` leaves the virtual root"))?;
        let data = vfs.read(&p).map_err(|e| e.to_string())?;
        deps.push(Dependency { path: format!("vfs:{p}"), modified_ns: stamp(&p) });
        Ok(data)
    })
    .map_err(err)?;
    model.dependencies = deps;
    finish(&mut model, settings);
    write_atomic(&out, &model.to_bytes()).map_err(err)?;
    Ok((model, true))
}

fn finish(model: &mut ModelData, settings: &ImportSettings) {
    if settings.srgb_color_factors {
        for m in &mut model.materials {
            for c in &mut m.base_color[..3] {
                *c = srgb_to_linear(*c);
            }
        }
    }
    if settings.max_texture_size > 0 {
        for t in &mut model.textures {
            let rgba = std::mem::take(&mut t.rgba);
            (t.rgba, t.width, t.height) = crate::image::fit(rgba, t.width, t.height, settings.max_texture_size, true);
        }
    }
    model.dependencies.push(Dependency { path: SETTINGS_DEP.into(), modified_ns: settings.fingerprint() });
}

fn write_atomic(out: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    // Write-then-rename so a crash never leaves a half-written file behind.
    let tmp = out.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, out).map_err(|e| format!("{}: {e}", out.display()))
}

fn is_up_to_date(cooked: &Path, settings: &ImportSettings) -> bool {
    let Ok(deps) = read_dependencies(cooked) else { return false };
    deps.iter().any(|d| d.path == SETTINGS_DEP)
        && deps.iter().all(|d| {
            if d.path == SETTINGS_DEP {
                return d.modified_ns == settings.fingerprint();
            }
            std::fs::metadata(&d.path)
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .is_some_and(|t| t.as_nanos() as u64 == d.modified_ns)
        })
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, out)?;
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("glb" | "gltf")) {
            out.push(path);
        }
    }
    Ok(())
}
