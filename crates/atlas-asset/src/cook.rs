//! The cooker: converts source assets into the engine's runtime formats.
//!
//! `assets/foo/bar.glb` → `cooked/foo/bar.amdl`. A cooked file records every
//! source file it was built from (with modification times), so re-running
//! the cooker only rebuilds what changed.

use std::path::{Path, PathBuf};
use std::time::Instant;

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
}

impl ImportSettings {
    fn fingerprint(&self) -> u64 {
        // Bump the high part when the meaning of settings changes.
        (1 << 32) | self.srgb_color_factors as u64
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
    if settings.srgb_color_factors {
        for m in &mut model.materials {
            for c in &mut m.base_color[..3] {
                *c = srgb_to_linear(*c);
            }
        }
    }
    model.dependencies.push(Dependency { path: SETTINGS_DEP.into(), modified_ns: settings.fingerprint() });
    let bytes = model.to_bytes();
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
