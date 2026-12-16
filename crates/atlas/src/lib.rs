//! atlas — open-world game engine.
//!
//! Games implement [`Game`] and call [`run`]. Everything else is reachable
//! through this crate's re-exports.

pub mod dev;
mod input;
pub mod language;
mod settings;

use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

pub use atlas_asset as asset;
pub use atlas_audio as audio;
pub use atlas_core as core;
pub use atlas_core::math;
pub use atlas_core::i18n;
pub use atlas_mod as mods;
pub use atlas_core::{debug, error, info, trace, warn};
pub use atlas_physics as physics;
pub use atlas_platform::{Event, Key, MouseButton};
pub use atlas_net as net;
pub use atlas_render as render;
pub use atlas_sim as sim;
pub use atlas_world as world;
pub use input::Input;
pub use settings::Settings;

use atlas_audio::{Audio, AudioDesc};
use atlas_core::jobs::JobPool;
use atlas_gpu::{Gpu, GpuDesc};
use atlas_platform::{Window, WindowDesc};
use atlas_render::{Model, Renderer, RendererDesc};

pub struct AppDesc<'a> {
    pub title: &'a str,
    /// Short lowercase identifier (X11 WM_CLASS, Win32 class name).
    pub id: &'a str,
    pub settings_path: &'a Path,
    /// The game's own language pack (`atlas::i18n` format), complete. Other
    /// languages are packs in `<user data>/<id>/lang/`; the one named by the
    /// `language` setting is layered on top at startup. `None`: no text
    /// catalog.
    pub base_language: Option<&'a str>,
    /// The developer panel (F12, see [`dev`]). Typically on for
    /// development builds and off in shipped ones. `ATLAS_DEV` forces it
    /// on.
    pub dev_tools: bool,
}

pub trait Game: Sized {
    fn init(engine: &mut Engine) -> Result<Self, Box<dyn Error>>;
    /// Called once per frame between the renderer's begin/end. Issue draws
    /// and UI here. `dt` is in seconds.
    fn update(&mut self, engine: &mut Engine, dt: f32);
    /// Adds the game's rows to the developer panel (only called while it
    /// is open). Runs after `update`, in the same frame.
    fn dev(&mut self, _engine: &mut Engine, _ui: &mut dev::DevUi<'_>) {}
}

/// Engine services available to the game.
pub struct Engine {
    settings: Settings,
    settings_path: std::path::PathBuf,
    app_id: String,
    input: Input,
    renderer: Renderer,
    audio: Audio,
    jobs: JobPool,
    // After `renderer`: the surface must be destroyed before the window.
    window: Window,
    focused: bool,
    quit: bool,
    elapsed: f64,
    frame_time: f32,
    timings: FrameTimings,
    /// Offline mode: every frame advances by this, whatever the wall clock.
    fixed_dt: Option<f32>,
}

/// Smoothed CPU time per frame phase, milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimings {
    /// Waiting for the GPU to release the frame's resources.
    pub wait: f32,
    /// `Game::update` (simulation, streaming, draw submission).
    pub update: f32,
    /// Culling, batching, command recording, submit and present.
    pub render: f32,
}

impl Engine {
    pub fn settings(&self) -> &Settings {
        &self.settings
    }
    pub fn input(&self) -> &Input {
        &self.input
    }
    pub fn renderer(&mut self) -> &mut Renderer {
        &mut self.renderer
    }
    pub fn audio(&mut self) -> &mut Audio {
        &mut self.audio
    }
    /// Background worker threads, shared by every engine system. Clone it
    /// to keep a handle.
    pub fn jobs(&self) -> &JobPool {
        &self.jobs
    }
    pub fn has_focus(&self) -> bool {
        self.focused
    }
    /// Seconds since the main loop started.
    pub fn elapsed(&self) -> f64 {
        self.elapsed
    }
    /// Smoothed frame time in seconds.
    pub fn frame_time(&self) -> f32 {
        self.frame_time
    }
    pub fn timings(&self) -> FrameTimings {
        self.timings
    }
    pub fn frame_count(&self) -> u64 {
        self.renderer.frame_count()
    }
    /// Relative mouse mode (pointer hidden and captured). On by default.
    pub fn set_mouse_captured(&mut self, captured: bool) {
        self.window.set_mouse_captured(captured);
    }
    /// Loads a cooked model (`.amdl`) and uploads it to the GPU.
    pub fn load_model(&mut self, path: &Path) -> Result<Model, Box<dyn Error>> {
        let data = asset::ModelData::load(path)?;
        let name = path.file_stem().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        Ok(self.renderer.load_model(&data, &name)?)
    }
    /// Writes settings for the next start (resolution, language, ... apply
    /// after a restart; `settings()` keeps returning the running ones).
    pub fn save_settings(&self, s: &Settings) -> std::io::Result<()> {
        s.save(&self.settings_path)
    }
    /// Per-user writable directory of this game (saves, packs, caches).
    pub fn data_dir(&self) -> Option<std::path::PathBuf> {
        atlas_core::paths::user_data_dir(&self.app_id)
    }
    /// Where language packs are installed.
    pub fn language_dir(&self) -> Option<std::path::PathBuf> {
        self.data_dir().map(|d| d.join("lang"))
    }
    /// Exit after the current frame.
    /// Offline rendering: every frame advances simulation time by `dt`
    /// regardless of how long it took (`None`: real time, the default).
    /// [`Engine::elapsed`] then counts simulated time too.
    pub fn set_fixed_dt(&mut self, dt: Option<f32>) {
        self.fixed_dt = dt;
    }

    pub fn quit(&mut self) {
        self.quit = true;
    }
}

/// Runs the game until it quits. Errors are logged and turned into a
/// failing exit code.
pub fn run<G: Game>(desc: &AppDesc<'_>) -> ExitCode {
    match run_inner::<G>(desc) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            error!("fatal: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_inner<G: Game>(desc: &AppDesc<'_>) -> Result<(), Box<dyn Error>> {
    info!("{} starting (atlas {})", desc.title, env!("CARGO_PKG_VERSION"));
    let settings = Settings::load_or_create(desc.settings_path)?;
    info!("settings: {settings:?}");
    let language_dir = atlas_core::paths::user_data_dir(desc.id).map(|d| d.join("lang"));
    if let Some(text) = desc.base_language {
        let base = i18n::Pack::parse(text).map_err(|e| format!("base language pack: {e}"))?;
        let (catalog, problem) = i18n::Catalog::with_language(base, &settings.language, language_dir.as_deref());
        if let Some(p) = problem {
            warn!("language `{}` unavailable ({p}); using `{}`", settings.language, catalog.language());
        }
        if let Some(a) = catalog.active() {
            info!("language {} ({}, v{}, {} texts)", a.language, a.name, a.version, a.len());
        }
        i18n::install(catalog);
    }

    // Testing hook: exit by itself after N frames.
    let exit_after: Option<u64> = std::env::var("ATLAS_EXIT_AFTER_FRAMES").ok().and_then(|v| v.parse().ok());

    let window = Window::new(&WindowDesc { title: desc.title, class: desc.id })?;
    let gpu = Gpu::new(&GpuDesc { app_name: desc.title, validation: settings.gpu_validation }, window.surface_handle())?;
    let renderer = Renderer::new(
        gpu,
        &RendererDesc {
            render_width: settings.render_width,
            render_height: settings.render_height,
            vsync: settings.vsync,
            shadow_resolution: settings.shadow_resolution,
        },
        window.size(),
    )?;
    let audio = Audio::new(&AudioDesc { device: settings.audio_device.clone(), master_volume: settings.master_volume });
    let dev_env = std::env::var("ATLAS_DEV").unwrap_or_default();
    let dev_tools = desc.dev_tools || matches!(dev_env.as_str(), "1" | "stats" | "panel");
    let mut dev = dev_tools.then(|| dev::DevPanel::new(&settings, &dev_env));
    let mut engine = Engine {
        settings,
        settings_path: desc.settings_path.to_owned(),
        app_id: desc.id.to_owned(),
        input: Input::new(),
        renderer,
        audio,
        jobs: JobPool::new(0),
        window,
        focused: true,
        quit: false,
        elapsed: 0.0,
        frame_time: 1.0 / 60.0,
        timings: FrameTimings::default(),
        fixed_dt: None,
    };
    let q = *engine.renderer.quality();
    engine.renderer.set_quality(render::Quality { shadow_filter: engine.settings.shadow_filter, draw_distance: engine.settings.draw_distance, ..q });
    // Declared after `engine`, so it is dropped first.
    info!("job pool: {} worker threads", engine.jobs.threads());
    let mut game = G::init(&mut engine)?;

    let mut events = Vec::new();
    let start = Instant::now();
    let mut last = start;
    while !engine.quit {
        engine.input.begin_frame();
        events.clear();
        engine.window.poll_events(&mut events);
        for &ev in &events {
            match ev {
                Event::CloseRequested => engine.quit = true,
                Event::FocusGained => engine.focused = true,
                Event::FocusLost => {
                    engine.focused = false;
                    engine.input.release_all();
                }
                Event::KeyDown(k) => engine.input.key_down(k),
                Event::KeyUp(k) => engine.input.key_up(k),
                Event::MouseDown(b) => engine.input.mouse_button(b, true),
                Event::MouseUp(b) => engine.input.mouse_button(b, false),
                Event::MouseMotion { dx, dy } => engine.input.mouse_motion(dx, dy),
                Event::MouseWheel(s) => engine.input.mouse_wheel(s),
                Event::SurfaceResized { width, height } => engine.renderer.surface_resized(width, height),
            }
        }

        let now = Instant::now();
        let raw_dt = (now - last).as_secs_f32();
        last = now;
        // Clamp so a long stall (debugger, loading hitch) doesn't explode simulation.
        let dt = engine.fixed_dt.unwrap_or(raw_dt.min(0.1));
        engine.frame_time += (raw_dt - engine.frame_time) * 0.05;
        engine.elapsed = match engine.fixed_dt {
            Some(f) => engine.elapsed + f as f64,
            None => (now - start).as_secs_f64(),
        };

        let t0 = Instant::now();
        engine.renderer.begin_frame(dt)?;
        let t1 = Instant::now();
        // While the developer panel has the keyboard, the game sees no input.
        let captured = dev.as_mut().is_some_and(|d| d.input(&engine.input));
        let held = captured.then(|| std::mem::replace(&mut engine.input, Input::new()));
        game.update(&mut engine, dt);
        if let Some(d) = &mut dev {
            d.record(raw_dt * 1000.0, engine.renderer.gpu_time_ms());
            d.frame(&mut engine, dt, |e, ui| game.dev(e, ui));
        }
        if let Some(input) = held {
            engine.input = input;
        }
        engine.audio.update();
        if engine.quit {
            break;
        }
        let t2 = Instant::now();
        engine.renderer.end_frame()?;
        let t3 = Instant::now();
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f32() * 1000.0;
        let t = &mut engine.timings;
        t.wait += (ms(t0, t1) - t.wait) * 0.05;
        t.update += (ms(t1, t2) - t.update) * 0.05;
        t.render += (ms(t2, t3) - t.render) * 0.05;

        if exit_after.is_some_and(|n| engine.renderer.frame_count() >= n) {
            info!("ATLAS_EXIT_AFTER_FRAMES reached");
            engine.quit = true;
        }
    }

    let frames = engine.renderer.frame_count();
    let secs = start.elapsed().as_secs_f64();
    info!("shutting down: {frames} frames in {secs:.1}s ({:.1} fps avg)", frames as f64 / secs.max(1e-9));
    drop(game);
    Ok(())
}
