//! ALSA playback through `libasound.so.2` (blocking writes of small blocks).

use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use atlas_sys::linux::alsa::*;

use super::Output;
use crate::mixer::Mixer;

/// Frames per write (10 ms at 48 kHz).
const BLOCK: usize = 480;
/// Device buffer the latency request asks ALSA for.
const LATENCY_US: u32 = 40_000;

pub(crate) struct AlsaOutput {
    lib: Alsa,
    pcm: *mut SndPcm,
    device: String,
    float: bool,
}

// SAFETY: the PCM handle is only used from the audio thread that owns this.
unsafe impl Send for AlsaOutput {}

fn err(lib: &Alsa, code: i32) -> String {
    let p = unsafe { (lib.snd_strerror)(code) };
    if p.is_null() { format!("error {code}") } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

impl AlsaOutput {
    pub fn open(device: &str, rate: u32) -> Result<Self, String> {
        let lib = Alsa::load()?;
        let name = CString::new(device).map_err(|_| "invalid ALSA device name".to_string())?;
        let mut pcm = std::ptr::null_mut();
        let r = unsafe { (lib.snd_pcm_open)(&mut pcm, name.as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) };
        if r < 0 {
            return Err(format!("ALSA `{device}`: {}", err(&lib, r)));
        }
        // Float if the device (or its plugin chain) takes it, else 16-bit.
        let mut float = true;
        let mut r = unsafe { (lib.snd_pcm_set_params)(pcm, SND_PCM_FORMAT_FLOAT_LE, SND_PCM_ACCESS_RW_INTERLEAVED, 2, rate, 1, LATENCY_US) };
        if r < 0 {
            float = false;
            r = unsafe { (lib.snd_pcm_set_params)(pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED, 2, rate, 1, LATENCY_US) };
        }
        if r < 0 {
            let e = err(&lib, r);
            unsafe { (lib.snd_pcm_close)(pcm) };
            return Err(format!("ALSA `{device}`: {e}"));
        }
        Ok(Self { lib, pcm, device: device.to_owned(), float })
    }

    fn write(&mut self, bytes: *const u8, frame_bytes: usize) -> Result<(), String> {
        let mut done = 0usize;
        while done < BLOCK {
            let p = unsafe { bytes.add(done * frame_bytes) };
            let r = unsafe { (self.lib.snd_pcm_writei)(self.pcm, p.cast(), (BLOCK - done) as _) };
            if r < 0 {
                // Underrun or suspend: recover and keep going.
                let rr = unsafe { (self.lib.snd_pcm_recover)(self.pcm, r as i32, 1) };
                if rr < 0 {
                    return Err(err(&self.lib, rr));
                }
            } else {
                done += r as usize;
            }
        }
        Ok(())
    }
}

impl Output for AlsaOutput {
    fn name(&self) -> String {
        format!("ALSA `{}` ({})", self.device, if self.float { "f32" } else { "s16" })
    }

    fn run(&mut self, mixer: &mut Mixer, quit: &AtomicBool) -> Result<(), String> {
        let mut buf = vec![0.0f32; BLOCK * 2];
        let mut s16 = vec![0i16; BLOCK * 2];
        // Real devices block once their buffer is full. Plugins such as
        // `null` or `file` accept data instantly; keep those at real time so
        // the mixer neither spins nor finishes sounds early.
        let start = Instant::now();
        let mut written = 0u64;
        while !quit.load(Ordering::Relaxed) {
            let ahead = written as f64 / mixer.rate() as f64 - start.elapsed().as_secs_f64();
            if ahead > 0.1 {
                std::thread::sleep(Duration::from_secs_f64(ahead - 0.05));
            }
            written += BLOCK as u64;
            mixer.render(&mut buf);
            if self.float {
                self.write(buf.as_ptr().cast(), 8)?;
            } else {
                for (d, s) in s16.iter_mut().zip(&buf) {
                    *d = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                }
                self.write(s16.as_ptr().cast(), 4)?;
            }
        }
        Ok(())
    }
}

impl Drop for AlsaOutput {
    fn drop(&mut self) {
        unsafe {
            (self.lib.snd_pcm_drop)(self.pcm);
            (self.lib.snd_pcm_close)(self.pcm);
        }
    }
}
