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
    /// Linux: ALSA device (`default`). Windows: ignored. `none`: no sound.
    pub audio_device: String,
    /// 0..1 (values above 1 amplify).
    pub master_volume: f32,
    /// Language id of the text (`en`, `ko`, ...). Languages other than the
    /// game's base need their pack in the user data directory (see
    /// `atlas::i18n`).
    pub language: String,
    /// Sun shadow map size (512..=8192).
    pub shadow_resolution: u32,
    /// Shadow filter radius in texels (0 = hard .. 3 = 7x7).
    pub shadow_filter: u32,
    /// Multiplies draw and LOD distances.
    pub draw_distance: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            render_width: 1920,
            render_height: 1080,
            vsync: true,
            gpu_validation: cfg!(debug_assertions),
            audio_device: "default".into(),
            master_volume: 1.0,
            language: "en".into(),
            shadow_resolution: atlas_render::SHADOW_RESOLUTION,
            shadow_filter: 1,
            draw_distance: 1.0,
        }
    }
}

impl Settings {
    /// Loads `path`, falling back to defaults for missing keys. If the file
    /// does not exist, writes one with the defaults so it can be edited.
    pub fn load_or_create(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let Some(cfg) = Config::load(path)? else {
            let s = Self::default();
            match s.save(path) {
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
            audio_device: cfg.get_str("audio_device").map_or(d.audio_device.clone(), str::to_owned),
            master_volume: cfg.get("master_volume", "a number")?.unwrap_or(d.master_volume),
            language: cfg.get_str("language").map_or(d.language.clone(), str::to_owned),
            shadow_resolution: cfg.get("shadow_resolution", "a pixel count")?.unwrap_or(d.shadow_resolution),
            shadow_filter: cfg.get("shadow_filter", "0, 1, 2 or 3")?.unwrap_or(d.shadow_filter),
            draw_distance: cfg.get("draw_distance", "a number")?.unwrap_or(d.draw_distance),
        };
        for key in cfg.keys() {
            if !KNOWN_KEYS.contains(&key) {
                warn!("{}: unknown setting `{key}`", path.display());
            }
        }
        if !(320..=16384).contains(&s.render_width) || !(200..=16384).contains(&s.render_height) {
            return Err(format!("render resolution {}x{} is out of range", s.render_width, s.render_height).into());
        }
        if !(512..=8192).contains(&s.shadow_resolution) {
            return Err(format!("shadow_resolution {} is out of range (512..8192)", s.shadow_resolution).into());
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
             gpu_validation = {}\n\
             # ALSA device on Linux (`default`); ignored on Windows. `none` = no sound.\n\
             audio_device = {}\n\
             master_volume = {}\n\
             # Text language. Others than the game's own need their pack (Options menu downloads it).\n\
             language = {}\n\
             # Sun shadow map size (512..8192) and filter (0 = hard .. 3 = softest).\n\
             shadow_resolution = {}\n\
             shadow_filter = {}\n\
             # Multiplies draw and level-of-detail distances.\n\
             draw_distance = {}\n",
            self.render_width,
            self.render_height,
            on(self.vsync),
            on(self.gpu_validation),
            self.audio_device,
            self.master_volume,
            self.language,
            self.shadow_resolution,
            self.shadow_filter,
            self.draw_distance,
        )
    }

    /// Writes the settings for the next start (the running game keeps the
    /// ones it started with).
    /// Creates the parent directory if needed.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let mut part = path.as_os_str().to_owned();
        part.push(".part");
        std::fs::write(&part, self.to_file_text())?;
        std::fs::rename(&part, path)
    }
}

const KNOWN_KEYS: &[&str] = &["render_width", "render_height", "vsync", "gpu_validation", "audio_device", "master_volume", "language", "shadow_resolution", "shadow_filter", "draw_distance"];
