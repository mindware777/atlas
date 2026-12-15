//! OS audio outputs. Each one pulls blocks from the [`Mixer`] on the audio
//! thread until asked to quit or until the device fails.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::mixer::Mixer;

#[cfg(target_os = "linux")]
mod alsa;
#[cfg(windows)]
mod wasapi;

pub(crate) trait Output {
    fn name(&self) -> String;
    /// Plays until `quit` is set (`Ok`) or the device fails (`Err`).
    fn run(&mut self, mixer: &mut Mixer, quit: &AtomicBool) -> Result<(), String>;
}

/// Opens the platform output. `device` is an ALSA device name on Linux
/// (`default` normally) and ignored on Windows (the default endpoint).
pub(crate) fn open(device: &str, rate: u32) -> Result<Box<dyn Output>, String> {
    #[cfg(target_os = "linux")]
    {
        alsa::AlsaOutput::open(device, rate).map(|o| Box::new(o) as Box<dyn Output>)
    }
    #[cfg(windows)]
    {
        let _ = device;
        wasapi::WasapiOutput::open(rate).map(|o| Box::new(o) as Box<dyn Output>)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (device, rate);
        Err("no audio output on this platform".into())
    }
}

/// Without a device, keeps mixing in real time (so voices still end and
/// `is_playing` stays truthful) and discards the result. Returns after
/// `limit`, or when `quit` is set.
pub(crate) fn run_null(mixer: &mut Mixer, quit: &AtomicBool, limit: Option<Duration>) {
    const BLOCK: usize = 480;
    let mut buf = vec![0.0f32; BLOCK * 2];
    let start = Instant::now();
    let block = Duration::from_secs_f64(BLOCK as f64 / mixer.rate() as f64);
    let mut due = start;
    while !quit.load(Ordering::Relaxed) && limit.is_none_or(|l| start.elapsed() < l) {
        mixer.render(&mut buf);
        due += block;
        let now = Instant::now();
        if due > now {
            std::thread::sleep(due - now);
        } else if now - due > Duration::from_millis(200) {
            due = now; // fell far behind (suspended?): don't try to catch up
        }
    }
}
