use std::path::Path;

use atlas_core::config::Config;
use atlas_core::{info, warn};

/// Startup settings. Read once when the game starts; changing any of them
/// (notably the render resolution) requires a restart. This is deliberate:
/// fixed sizes let every GPU resource be allocated once and never rebuilt.
#[derive(Clone, Debug)]
pub struct Settings {
    pub render_width: u32,
    pub render_height: u32,
    pub vsync: bool,
    /// Vulkan validation layer (slow; for development).
    pub gpu_validation: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { render_width: 1920, render_height: 1080, vsync: true, gpu_validation: cfg!(debug_assertions) }
    }
}

impl Settings {
    /// Loads `path`, falling back to defaults for missing keys. If the file
    /// does not exist, writes one with the defaults so it can be edited.
    pub fn load_or_create(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let Some(cfg) = Config::load(path)? else {
            let s = Self::default();
            match std::fs::write(path, s.to_file_text()) {
                Ok(()) => info!("wrote default settings to {}", path.display()),
                Err(e) => warn!("could not write {}: {e}", path.display()),
            }
            return Ok(s);
        };

        let d = Self::default();
        let s = Self {
            render_width: cfg.get("render_width", "a pixel count")?.unwrap_or(d.render_width),
            render_height: cfg.get("render_height", "a pixel count")?.unwrap_or(d.render_height),
            vsync: cfg.get_bool("vsync")?.unwrap_or(d.vsync),
            gpu_validation: cfg.get_bool("gpu_validation")?.unwrap_or(d.gpu_validation),
        };
        for key in cfg.keys() {
            if !KNOWN_KEYS.contains(&key) {
                warn!("{}: unknown setting `{key}`", path.display());
            }
        }
        if !(320..=16384).contains(&s.render_width) || !(200..=16384).contains(&s.render_height) {
            return Err(format!("render resolution {}x{} is out of range", s.render_width, s.render_height).into());
        }
        Ok(s)
    }

    pub fn to_file_text(&self) -> String {
        let on = |b: bool| if b { "on" } else { "off" };
        format!(
            "# Read at startup only. Restart the game after changing anything here.\n\
             render_width = {}\n\
             render_height = {}\n\
             vsync = {}\n\
             gpu_validation = {}\n",
            self.render_width,
            self.render_height,
            on(self.vsync),
            on(self.gpu_validation),
        )
    }
}

const KNOWN_KEYS: &[&str] = &["render_width", "render_height", "vsync", "gpu_validation"];
