//! Audio: a software mixer on its own thread feeding the OS output.
//!
//! - Linux: ALSA (`libasound.so.2`, loaded at runtime). The `default`
//!   device goes through PipeWire / PulseAudio when they run.
//! - Windows: WASAPI shared mode on the default endpoint.
//! - No device, or `audio_device = none`: a null output that still mixes in
//!   real time, so the game behaves the same without sound.
//!
//! The game thread never blocks on audio: [`Audio`] methods queue commands
//! that the mixer applies at its next block (about 10 ms). Sounds are
//! decoded up front ([`Sound`]); the mixer resamples, applies volume, pitch,
//! fades, buses and 3D panning, and soft-clips the output.
//!
//! What to play and when — music, dialogue, footsteps — is the game's job.
//! A game names its own buses (e.g. 0 music, 1 effects, 2 voice).

mod mixer;
mod output;
mod sound;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use atlas_core::math::{DVec3, Vec3};
use atlas_core::{info, warn};

use mixer::{Command, Mixer};
pub use sound::Sound;

/// Output sample rate. Every device is opened at this rate; the OS
/// converts if the hardware runs at another one.
pub const SAMPLE_RATE: u32 = 48_000;

/// Number of mixing buses (each with its own volume).
pub const BUSES: usize = 8;

/// Where 3D sounds are heard from (usually the camera).
#[derive(Clone, Copy, Debug)]
pub struct Listener {
    pub position: DVec3,
    pub forward: Vec3,
    pub up: Vec3,
}

impl Default for Listener {
    fn default() -> Self {
        Self { position: DVec3::ZERO, forward: Vec3::new(0.0, 0.0, -1.0), up: Vec3::new(0.0, 1.0, 0.0) }
    }
}

/// A sound placed in the world.
#[derive(Clone, Copy, Debug)]
pub struct Spatial {
    pub position: DVec3,
    /// Full volume up to this distance (meters); halves at twice it.
    pub min_distance: f32,
    /// Silent from this distance on.
    pub max_distance: f32,
}

impl Spatial {
    pub fn at(position: DVec3) -> Self {
        Self { position, min_distance: 1.0, max_distance: 40.0 }
    }
}

/// How to play a sound.
#[derive(Clone, Copy, Debug)]
pub struct PlayParams {
    pub volume: f32,
    /// Playback speed (1 = original; 2 = an octave up and twice as fast).
    pub pitch: f32,
    pub looping: bool,
    /// Mixing bus, `0..BUSES`.
    pub bus: u8,
    /// `None`: plain stereo (music, UI, narration). `Some`: positioned.
    pub spatial: Option<Spatial>,
    /// Seconds to fade in from silence.
    pub fade_in: f32,
    /// Offset into the sound, seconds.
    pub start: f32,
}

impl Default for PlayParams {
    fn default() -> Self {
        Self { volume: 1.0, pitch: 1.0, looping: false, bus: 0, spatial: None, fade_in: 0.0, start: 0.0 }
    }
}

/// A playing sound. Stays valid (but inert) after the sound ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Voice(u64);

/// Startup options.
#[derive(Clone, Debug)]
pub struct AudioDesc {
    /// Linux: ALSA device name (`default`). Windows: ignored (default
    /// endpoint). `none` disables output.
    pub device: String,
    pub master_volume: f32,
}

impl Default for AudioDesc {
    fn default() -> Self {
        Self { device: "default".into(), master_volume: 1.0 }
    }
}

/// The audio system. Owned by the engine; dropping it stops the thread.
pub struct Audio {
    tx: Sender<Command>,
    ended: Arc<Mutex<Vec<u64>>>,
    live: HashSet<u64>,
    next_id: u64,
    quit: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    output: String,
}

impl Audio {
    /// Starts the audio thread and opens the output. Never fails: without a
    /// usable device it runs silently and keeps retrying the device.
    pub fn new(desc: &AudioDesc) -> Self {
        let (tx, rx) = channel();
        let ended = Arc::new(Mutex::new(Vec::new()));
        let quit = Arc::new(AtomicBool::new(false));
        let mixer = Mixer::new(SAMPLE_RATE, desc.master_volume.max(0.0), rx, ended.clone());
        let (ready_tx, ready_rx) = sync_channel(1);
        let device = desc.device.clone();
        let q = quit.clone();
        let thread = std::thread::Builder::new()
            .name("atlas-audio".into())
            .spawn(move || thread_main(mixer, &device, &q, ready_tx))
            .map_err(|e| warn!("audio thread: {e}"))
            .ok();
        let output = match ready_rx.recv_timeout(Duration::from_secs(3)) {
            Ok(Ok(name)) => name,
            Ok(Err(e)) => {
                warn!("audio: {e}; continuing without sound");
                "none".into()
            }
            Err(_) => "none (device did not answer)".into(),
        };
        info!("audio: {output}, {SAMPLE_RATE} Hz stereo");
        Self { tx, ended, live: HashSet::new(), next_id: 1, quit, thread, output }
    }

    /// Description of the output in use (`none` when silent).
    pub fn output(&self) -> &str {
        &self.output
    }

    fn send(&self, c: Command) {
        let _ = self.tx.send(c);
    }

    pub fn play(&mut self, sound: &Sound, params: PlayParams) -> Voice {
        let id = self.next_id;
        self.next_id += 1;
        self.live.insert(id);
        self.send(Command::Play { id, sound: sound.clone(), params });
        Voice(id)
    }

    /// Fades out over `fade` seconds, then frees the voice.
    pub fn stop(&mut self, voice: Voice, fade: f32) {
        self.send(Command::Stop { id: voice.0, fade });
    }

    pub fn set_volume(&mut self, voice: Voice, volume: f32, fade: f32) {
        self.send(Command::Volume { id: voice.0, volume, fade });
    }

    pub fn set_pitch(&mut self, voice: Voice, pitch: f32) {
        self.send(Command::Pitch { id: voice.0, pitch });
    }

    /// Moves a 3D voice (no effect on non-spatial ones).
    pub fn set_position(&mut self, voice: Voice, position: DVec3) {
        self.send(Command::Position { id: voice.0, position });
    }

    pub fn set_paused(&mut self, voice: Voice, paused: bool) {
        self.send(Command::Pause { id: voice.0, paused });
    }

    /// Whether the voice is still playing (or paused). Updated by
    /// [`Audio::update`], so a sound that just ended reads as playing until
    /// the next frame.
    pub fn is_playing(&self, voice: Voice) -> bool {
        self.live.contains(&voice.0)
    }

    pub fn set_listener(&mut self, listener: Listener) {
        self.send(Command::Listener(listener));
    }

    pub fn set_bus_volume(&mut self, bus: u8, volume: f32, fade: f32) {
        self.send(Command::BusVolume { bus, volume, fade });
    }

    pub fn stop_all(&mut self, fade: f32) {
        self.send(Command::StopAll { fade });
    }

    /// Collects voices that ended. The engine calls this once per frame.
    pub fn update(&mut self) {
        let ended = std::mem::take(&mut *self.ended.lock().unwrap());
        for id in ended {
            self.live.remove(&id);
        }
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.quit.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn thread_main(mut mixer: Mixer, device: &str, quit: &AtomicBool, ready: std::sync::mpsc::SyncSender<Result<String, String>>) {
    #[cfg(windows)]
    let com = unsafe { windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_MULTITHREADED) }.is_ok();

    // The first open attempt is reported to `Audio::new`; later ones are logged.
    let mut ready = Some(ready);
    let report = |ready: &mut Option<std::sync::mpsc::SyncSender<Result<String, String>>>, r: Result<String, String>| {
        if let Some(tx) = ready.take() {
            let _ = tx.send(r);
        }
    };
    if device.eq_ignore_ascii_case("none") {
        report(&mut ready, Ok("none (disabled in settings)".into()));
        output::run_null(&mut mixer, quit, None);
    } else {
        let mut failures = 0u32;
        while !quit.load(Ordering::Relaxed) {
            match output::open(device, mixer.rate()) {
                Ok(mut out) => {
                    let name = out.name();
                    if ready.is_none() {
                        info!("audio: reopened {name}");
                    }
                    report(&mut ready, Ok(name));
                    failures = 0;
                    match out.run(&mut mixer, quit) {
                        Ok(()) => break,
                        Err(e) => warn!("audio: output failed ({e}); reopening"),
                    }
                }
                Err(e) => {
                    if failures == 0 && ready.is_none() {
                        warn!("audio: {e}");
                    }
                    report(&mut ready, Err(e));
                    failures += 1;
                }
            }
            // Keep time moving silently, then try the device again
            // (unplugged headphones, a restarted sound server...).
            output::run_null(&mut mixer, quit, Some(Duration::from_secs(2)));
        }
    }

    #[cfg(windows)]
    if com {
        unsafe { windows::Win32::System::Com::CoUninitialize() };
    }
}
