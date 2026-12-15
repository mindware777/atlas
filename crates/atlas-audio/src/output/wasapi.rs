//! WASAPI shared-mode, event-driven playback of the default render endpoint.
//! The stream is opened in the mixer's format (f32 stereo) and Windows
//! converts to the device mix format.

use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::{
    AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
    AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, IAudioClient, IAudioRenderClient, IMMDeviceEnumerator, MMDeviceEnumerator,
    WAVEFORMATEX, WAVEFORMATEXTENSIBLE, WAVEFORMATEXTENSIBLE_0, eConsole, eRender,
};
use windows::Win32::Media::KernelStreaming::{SPEAKER_FRONT_LEFT, SPEAKER_FRONT_RIGHT, WAVE_FORMAT_EXTENSIBLE};
use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::PCWSTR;

use super::Output;
use crate::mixer::Mixer;

/// Requested device buffer, in 100 ns units (40 ms).
const BUFFER_HNS: i64 = 400_000;

pub(crate) struct WasapiOutput {
    client: IAudioClient,
    render: IAudioRenderClient,
    event: HANDLE,
    frames: u32,
}

fn e(what: &str, err: windows::core::Error) -> String {
    format!("WASAPI {what}: {err}")
}

impl WasapiOutput {
    /// COM must already be initialized on this thread (see `crate::thread_main`).
    pub fn open(rate: u32) -> Result<Self, String> {
        unsafe {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).map_err(|x| e("device enumerator", x))?;
            let device = enumerator.GetDefaultAudioEndpoint(eRender, eConsole).map_err(|x| e("default endpoint", x))?;
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None).map_err(|x| e("activate", x))?;

            let format = WAVEFORMATEXTENSIBLE {
                Format: WAVEFORMATEX {
                    wFormatTag: WAVE_FORMAT_EXTENSIBLE as u16,
                    nChannels: 2,
                    nSamplesPerSec: rate,
                    nAvgBytesPerSec: rate * 8,
                    nBlockAlign: 8,
                    wBitsPerSample: 32,
                    cbSize: (size_of::<WAVEFORMATEXTENSIBLE>() - size_of::<WAVEFORMATEX>()) as u16,
                },
                Samples: WAVEFORMATEXTENSIBLE_0 { wValidBitsPerSample: 32 },
                dwChannelMask: SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT,
                SubFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            };
            let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, BUFFER_HNS, 0, (&raw const format).cast::<WAVEFORMATEX>(), None)
                .map_err(|x| e("initialize", x))?;
            let event = CreateEventW(None, false, false, PCWSTR::null()).map_err(|x| e("event", x))?;
            let ok = (|| -> Result<(IAudioRenderClient, u32), String> {
                client.SetEventHandle(event).map_err(|x| e("event handle", x))?;
                let render: IAudioRenderClient = client.GetService().map_err(|x| e("render client", x))?;
                let frames = client.GetBufferSize().map_err(|x| e("buffer size", x))?;
                Ok((render, frames))
            })();
            match ok {
                Ok((render, frames)) => Ok(Self { client, render, event, frames }),
                Err(err) => {
                    let _ = CloseHandle(event);
                    Err(err)
                }
            }
        }
    }

    fn fill(&self, mixer: &mut Mixer) -> Result<(), String> {
        unsafe {
            let padding = self.client.GetCurrentPadding().map_err(|x| e("padding", x))?;
            let n = self.frames.saturating_sub(padding);
            if n == 0 {
                return Ok(());
            }
            let p = self.render.GetBuffer(n).map_err(|x| e("get buffer", x))?;
            let out = std::slice::from_raw_parts_mut(p.cast::<f32>(), n as usize * 2);
            mixer.render(out);
            self.render.ReleaseBuffer(n, 0).map_err(|x| e("release buffer", x))
        }
    }
}

impl Output for WasapiOutput {
    fn name(&self) -> String {
        "WASAPI (shared, f32)".into()
    }

    fn run(&mut self, mixer: &mut Mixer, quit: &AtomicBool) -> Result<(), String> {
        // Prime the buffer so playback starts with real data, not silence.
        self.fill(mixer)?;
        unsafe { self.client.Start() }.map_err(|x| e("start", x))?;
        while !quit.load(Ordering::Relaxed) {
            let w = unsafe { WaitForSingleObject(self.event, 200) };
            if w == WAIT_OBJECT_0 {
                self.fill(mixer)?;
            }
        }
        Ok(())
    }
}

impl Drop for WasapiOutput {
    fn drop(&mut self) {
        unsafe {
            let _ = self.client.Stop();
            let _ = CloseHandle(self.event);
        }
    }
}
