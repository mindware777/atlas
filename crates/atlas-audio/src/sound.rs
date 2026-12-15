//! Decoded sounds and the WAV decoder.

use std::sync::Arc;

/// A decoded sound: interleaved `f32` samples, mono or stereo, at its own
/// sample rate (the mixer resamples on playback). Cheap to clone.
#[derive(Clone)]
pub struct Sound {
    pub(crate) samples: Arc<[f32]>,
    pub(crate) channels: u16,
    pub(crate) rate: u32,
}

impl std::fmt::Debug for Sound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sound({} ch, {} Hz, {:.2} s)", self.channels, self.rate, self.duration())
    }
}

impl Sound {
    /// Wraps interleaved samples in [-1, 1]. More than two channels are
    /// downmixed to stereo.
    pub fn from_pcm(samples: Vec<f32>, channels: u16, rate: u32) -> Result<Self, String> {
        if channels == 0 || !(1000..=384_000).contains(&rate) {
            return Err(format!("unsupported format: {channels} channels, {rate} Hz"));
        }
        let samples: Vec<f32> = if channels > 2 {
            let c = channels as usize;
            samples.chunks_exact(c).flat_map(|f| [f[0], f[1]]).collect()
        } else {
            samples
        };
        let channels = channels.min(2);
        if !samples.len().is_multiple_of(channels as usize) {
            return Err("sample count is not a multiple of the channel count".into());
        }
        Ok(Self { samples: samples.into(), channels, rate })
    }

    /// Decodes a RIFF/WAVE file: PCM 8/16/24/32-bit or IEEE float 32/64-bit,
    /// including `WAVE_FORMAT_EXTENSIBLE`.
    pub fn from_wav(data: &[u8]) -> Result<Self, String> {
        decode_wav(data)
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// Frames (samples per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels as usize
    }

    /// Length in seconds at normal pitch.
    pub fn duration(&self) -> f32 {
        self.frames() as f32 / self.rate as f32
    }
}

fn decode_wav(d: &[u8]) -> Result<Sound, String> {
    let u16le = |o: usize| u16::from_le_bytes([d[o], d[o + 1]]);
    let u32le = |o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    if d.len() < 12 || &d[0..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err("wav: not a RIFF/WAVE file".into());
    }
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    let mut at = 12;
    while at + 8 <= d.len() {
        let id = &d[at..at + 4];
        let size = u32le(at + 4) as usize;
        let body = at + 8;
        let end = body.saturating_add(size).min(d.len());
        match id {
            b"fmt " if end - body >= 16 => {
                let mut tag = u16le(body);
                let channels = u16le(body + 2);
                let rate = u32le(body + 4);
                let bits = u16le(body + 14);
                if tag == 0xFFFE && end - body >= 26 {
                    // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the real tag.
                    tag = u16le(body + 24);
                }
                fmt = Some((tag, channels, rate, bits));
            }
            b"data" => data = Some(&d[body..end]),
            _ => {}
        }
        // Chunks are padded to even sizes.
        at = body.saturating_add(size + (size & 1));
    }
    let (tag, channels, rate, bits) = fmt.ok_or("wav: missing fmt chunk")?;
    let data = data.ok_or("wav: missing data chunk")?;
    let samples: Vec<f32> = match (tag, bits) {
        (1, 8) => data.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
        (1, 16) => data.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as f32 / 32768.0).collect(),
        (1, 24) => data.as_chunks::<3>().0.iter().map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0).collect(),
        (1, 32) => data.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as f32 / 2_147_483_648.0).collect(),
        (3, 32) => data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        (3, 64) => data.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect(),
        _ => return Err(format!("wav: unsupported encoding (format {tag}, {bits} bits)")),
    };
    let whole = samples.len() - samples.len() % channels.max(1) as usize;
    let mut samples = samples;
    samples.truncate(whole);
    Sound::from_pcm(samples, channels, rate).map_err(|e| format!("wav: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&tag.to_le_bytes());
        v.extend_from_slice(&channels.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        let align = channels * bits / 8;
        v.extend_from_slice(&(rate * align as u32).to_le_bytes());
        v.extend_from_slice(&align.to_le_bytes());
        v.extend_from_slice(&bits.to_le_bytes());
        // An unknown chunk with odd size (padded) must be skipped.
        v.extend_from_slice(b"LIST");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&[1, 2, 3, 0]);
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(data);
        v
    }

    #[test]
    fn decodes_pcm16_stereo() {
        let data: Vec<u8> = [0i16, 16384, -32768, 32767].iter().flat_map(|s| s.to_le_bytes()).collect();
        let s = Sound::from_wav(&wav(1, 2, 22050, 16, &data)).unwrap();
        assert_eq!((s.channels(), s.sample_rate(), s.frames()), (2, 22050, 2));
        assert_eq!(&s.samples[..3], &[0.0, 0.5, -1.0]);
    }

    #[test]
    fn decodes_pcm24_and_float() {
        let s = Sound::from_wav(&wav(1, 1, 48000, 24, &[0x00, 0x00, 0xC0])).unwrap();
        assert_eq!(&s.samples[..], &[-0.5]);
        let f: Vec<u8> = 0.25f32.to_le_bytes().to_vec();
        let s = Sound::from_wav(&wav(3, 1, 48000, 32, &f)).unwrap();
        assert_eq!(&s.samples[..], &[0.25]);
    }

    #[test]
    fn rejects_garbage() {
        assert!(Sound::from_wav(b"nope").is_err());
        assert!(Sound::from_wav(&wav(2, 1, 8000, 4, &[0])).is_err());
    }
}
