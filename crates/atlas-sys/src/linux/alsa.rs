//! ALSA (`libasound.so.2`) PCM playback, loaded at runtime. On PipeWire and
//! PulseAudio systems the `default` device routes through their ALSA plugin.

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};

pub const SND_PCM_STREAM_PLAYBACK: c_int = 0;
pub const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
pub const SND_PCM_FORMAT_S16_LE: c_int = 2;
pub const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;

/// Opaque `snd_pcm_t`.
pub type SndPcm = c_void;

crate::dyn_api! {
    pub struct Alsa from ["libasound.so.2", "libasound.so"] {
        fn snd_pcm_open(pcm: *mut *mut SndPcm, name: *const c_char, stream: c_int, mode: c_int) -> c_int;
        fn snd_pcm_set_params(pcm: *mut SndPcm, format: c_int, access: c_int, channels: c_uint, rate: c_uint, soft_resample: c_int, latency_us: c_uint) -> c_int;
        fn snd_pcm_get_params(pcm: *mut SndPcm, buffer_size: *mut c_ulong, period_size: *mut c_ulong) -> c_int;
        fn snd_pcm_writei(pcm: *mut SndPcm, buffer: *const c_void, frames: c_ulong) -> c_long;
        fn snd_pcm_recover(pcm: *mut SndPcm, err: c_int, silent: c_int) -> c_int;
        fn snd_pcm_drop(pcm: *mut SndPcm) -> c_int;
        fn snd_pcm_close(pcm: *mut SndPcm) -> c_int;
        fn snd_strerror(err: c_int) -> *const c_char;
    }
}
