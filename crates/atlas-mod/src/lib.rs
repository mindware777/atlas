//! Modding support: what lets players extend a game after it shipped.
//!
//! The engine provides the mechanisms; the game decides what is moddable.
//!
//! | layer | module | what mods get |
//! |---|---|---|
//! | files | [`atlas_core::vfs`] | override or add any asset/data file; base game and mods are mounts in one virtual tree |
//! | identity | [`manifest`], [`version`] | `mod.cfg`: id, version, game compatibility, dependencies |
//! | selection | [`resolve`] | discovery, player load order, dependency/conflict checks, ordering |
//! | content | [`registry`] | namespaced, save-safe ids for game content mods add, change or remove |
//! | code | [`wasm`], [`script`] | sandboxed WebAssembly with instruction budgets and a host API |
//!
//! A game typically calls [`Mods::load`] at startup, loads its assets and
//! data through [`Mods::vfs`] (so overrides apply everywhere), fills its
//! registries from data files of every layer, and creates [`script::Scripts`]
//! with a linker that exposes its gameplay API.

pub mod manifest;
pub mod registry;
pub mod resolve;
pub mod script;
pub mod version;
pub mod wasm;

use std::path::PathBuf;
use std::sync::Arc;

use atlas_core::vfs::Vfs;
use atlas_core::{error, info, warn};

pub use manifest::Manifest;
pub use registry::{Handle, Registry};
pub use resolve::{Diagnostic, Level, LoadOrder, ModInfo, Target};
pub use script::{API_VERSION, Budget, ScriptCtx, Scripts};
pub use version::{Version, VersionReq};

/// How a game sets up its content and mods.
pub struct ModsDesc<'a> {
    /// The game's id; mods declare `game = <id>`. It is also the namespace
    /// of the game's own registry entries.
    pub game: &'a str,
    /// Version of the game's moddable content/API (`game_version = ...`).
    pub game_version: Version,
    /// Base content, bottom first: `(mount name, directory or .apak)`.
    /// A shipped game mounts `data/base.apak`; development mounts `assets/`.
    pub base: Vec<(String, PathBuf)>,
    /// Where mods are installed (missing directories are fine), e.g. the
    /// game's `mods/` folder and the per-user data directory.
    pub mod_dirs: Vec<PathBuf>,
    /// The player's load order file; created/updated with new mods.
    pub load_order: Option<PathBuf>,
    /// Whether newly installed mods start enabled.
    pub new_mods_enabled: bool,
}

/// The resolved mod set and the virtual file system built from it.
pub struct Mods {
    pub vfs: Arc<Vfs>,
    /// Loaded mods in load order (later ones override earlier ones).
    pub active: Vec<ModInfo>,
    pub inactive: Vec<(ModInfo, String)>,
    pub diagnostics: Vec<Diagnostic>,
    pub target: Target,
}

impl Mods {
    /// Mounts the base content, discovers and resolves mods, and mounts the
    /// active ones on top. Only failures of the base content are errors; mod
    /// problems end up in [`Mods::diagnostics`] (and the log).
    pub fn load(desc: &ModsDesc<'_>) -> Result<Mods, String> {
        let target = Target { game: desc.game.to_owned(), game_version: desc.game_version, api_version: API_VERSION };
        let mut vfs = Vfs::new();
        for (name, path) in &desc.base {
            let n = vfs.mount(name, path).map_err(|e| format!("base content `{}`: {e}", path.display()))?;
            info!("vfs: mounted {name} ({n} files) from {}", path.display());
        }

        let (found, mut diagnostics) = resolve::discover(&desc.mod_dirs);
        let mut order = match &desc.load_order {
            Some(p) => LoadOrder::load(p).unwrap_or_else(|e| {
                warn!("mods: cannot read {}: {e}", p.display());
                LoadOrder::default()
            }),
            None => LoadOrder::default(),
        };
        if order.sync(&found, desc.new_mods_enabled)
            && let Some(p) = &desc.load_order
            && let Err(e) = order.save(p)
        {
            warn!("mods: cannot write {}: {e}", p.display());
        }
        let res = resolve::resolve(found, &order, &target);
        diagnostics.extend(res.diagnostics);

        let mut active = Vec::new();
        for m in res.active {
            match vfs.mount(m.id(), m.path()) {
                Ok(n) => {
                    info!("mods: {} {} ({n} files)", m.id(), m.manifest.version);
                    active.push(m);
                }
                Err(e) => diagnostics.push(Diagnostic {
                    level: Level::Error,
                    mod_id: Some(m.id().to_owned()),
                    message: format!("cannot mount {}: {e}", m.path().display()),
                }),
            }
        }
        for d in &diagnostics {
            match d.level {
                Level::Error => error!("mods: {d}"),
                Level::Warning => warn!("mods: {d}"),
                Level::Info => info!("mods: {d}"),
            }
        }
        info!("mods: {} active, {} inactive", active.len(), res.inactive.len());
        Ok(Mods { vfs: Arc::new(vfs), active, inactive: res.inactive, diagnostics, target })
    }

    pub fn is_active(&self, id: &str) -> bool {
        self.active.iter().any(|m| m.id() == id)
    }

    /// `id@version` of every active mod, in load order — store it in save
    /// files to warn when a save is loaded with a different mod set.
    pub fn fingerprint(&self) -> Vec<String> {
        self.active.iter().map(|m| format!("{}@{}", m.id(), m.manifest.version)).collect()
    }
}
