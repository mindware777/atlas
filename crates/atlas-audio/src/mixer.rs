//! The mixer runs on the audio thread. It owns every playing voice, applies
//! commands sent by the game thread at the start of each block and renders
//! interleaved stereo `f32`.
//!
//! Gains change smoothly: each block interpolates every voice's left/right
//! gain linearly from the previous block's value, so volume changes, fades
//! and moving 3D sources never click.

use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

use atlas_core::math::{DVec3, Vec3};

use crate::sound::Sound;
use crate::{BUSES, Listener, PlayParams, Spatial};

pub(crate) enum Command {
    Play { id: u64, sound: Sound, params: PlayParams },
    Stop { id: u64, fade: f32 },
    Volume { id: u64, volume: f32, fade: f32 },
    Pitch { id: u64, pitch: f32 },
    Position { id: u64, position: DVec3 },
    Pause { id: u64, paused: bool },
    Listener(Listener),
    BusVolume { bus: u8, volume: f32, fade: f32 },
    StopAll { fade: f32 },
}

/// Voices beyond this steal the oldest non-looping voice.
pub(crate) const MAX_VOICES: usize = 256;

/// A value that moves linearly toward a target.
#[derive(Clone, Copy, Debug)]
struct Ramp {
    value: f32,
    target: f32,
    /// Change per frame (positive).
    step: f32,
}

impl Ramp {
    fn new(v: f32) -> Self {
        Self { value: v, target: v, step: 0.0 }
    }

    fn set(&mut self, target: f32, fade_s: f32, rate: u32) {
        self.target = target;
        if fade_s <= 0.0 {
            self.value = target;
            self.step = 0.0;
        } else {
            self.step = (target - self.value).abs() / (fade_s * rate as f32);
        }
    }

    /// Advances by `frames` and returns the new value.
    fn advance(&mut self, frames: usize) -> f32 {
        let d = self.target - self.value;
        let m = self.step * frames as f32;
        self.value = if d.abs() <= m || self.step == 0.0 { self.target } else { self.value + m.copysign(d) };
        self.value
    }
}

struct Voice {
    id: u64,
    sound: Sound,
    /// Playback position in source frames.
    pos: f64,
    pitch: f32,
    looping: bool,
    bus: u8,
    spatial: Option<Spatial>,
    paused: bool,
    volume: Ramp,
    stopping: bool,
    /// Left/right gains reached at the end of the previous block.
    gains: [f32; 2],
    fresh: bool,
}

pub(crate) struct Mixer {
    rate: u32,
    voices: Vec<Voice>,
    buses: [Ramp; BUSES],
    master: Ramp,
    listener: Listener,
    commands: Receiver<Command>,
    ended: Arc<Mutex<Vec<u64>>>,
}

impl Mixer {
    pub fn new(rate: u32, master: f32, commands: Receiver<Command>, ended: Arc<Mutex<Vec<u64>>>) -> Self {
        Self {
            rate,
            voices: Vec::new(),
            buses: [Ramp::new(1.0); BUSES],
            master: Ramp::new(master),
            listener: Listener::default(),
            commands,
            ended,
        }
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    fn apply(&mut self, c: Command) {
        let rate = self.rate;
        match c {
            Command::Play { id, sound, params } => {
                if self.voices.len() >= MAX_VOICES {
                    // Steal the oldest one-shot (voices are in start order).
                    let i = self.voices.iter().position(|v| !v.looping).unwrap_or(0);
                    let v = self.voices.remove(i);
                    self.ended.lock().unwrap().push(v.id);
                }
                let mut volume = Ramp::new(if params.fade_in > 0.0 { 0.0 } else { params.volume });
                volume.set(params.volume, params.fade_in, rate);
                let bus = params.bus.min(BUSES as u8 - 1);
                let pos = (params.start.max(0.0) as f64 * sound.rate as f64).min(sound.frames() as f64);
                self.voices.push(Voice {
                    id,
                    sound,
                    pos,
                    pitch: params.pitch.max(0.01),
                    looping: params.looping,
                    bus,
                    spatial: params.spatial,
                    paused: false,
                    volume,
                    stopping: false,
                    gains: [0.0; 2],
                    fresh: true,
                });
            }
            Command::Stop { id, fade } => {
                if let Some(v) = find(&mut self.voices, id) {
                    v.stopping = true;
                    // A short minimum fade avoids a click on hard stops.
                    v.volume.set(0.0, fade.max(0.005), rate);
                }
            }
            Command::Volume { id, volume, fade } => {
                if let Some(v) = find(&mut self.voices, id)
                    && !v.stopping
                {
                    v.volume.set(volume.max(0.0), fade, rate);
                }
            }
            Command::Pitch { id, pitch } => {
                if let Some(v) = find(&mut self.voices, id) {
                    v.pitch = pitch.max(0.01);
                }
            }
            Command::Position { id, position } => {
                if let Some(v) = find(&mut self.voices, id)
                    && let Some(s) = &mut v.spatial
                {
                    s.position = position;
                }
            }
            Command::Pause { id, paused } => {
                if let Some(v) = find(&mut self.voices, id) {
                    v.paused = paused;
                }
            }
            Command::Listener(l) => self.listener = l,
            Command::BusVolume { bus, volume, fade } => {
                if let Some(b) = self.buses.get_mut(bus as usize) {
                    b.set(volume.max(0.0), fade, rate);
                }
            }
            Command::StopAll { fade } => {
                for v in &mut self.voices {
                    v.stopping = true;
                    v.volume.set(0.0, fade.max(0.005), rate);
                }
            }
        }
    }

    /// Renders `out.len() / 2` stereo frames.
    pub fn render(&mut self, out: &mut [f32]) {
        while let Ok(c) = self.commands.try_recv() {
            self.apply(c);
        }

        out.fill(0.0);
        let frames = out.len() / 2;
        if frames == 0 {
            return;
        }
        let master = self.master.advance(frames);
        let buses: [f32; BUSES] = std::array::from_fn(|i| self.buses[i].advance(frames));
        let out_rate = self.rate as f64;
        let listener = self.listener;
        let mut finished = Vec::new();

        for v in &mut self.voices {
            let vol = v.volume.advance(frames);
            let base = vol * buses[v.bus as usize] * master;
            let target = match &v.spatial {
                Some(s) => {
                    let [l, r] = spatial_gains(&listener, s);
                    [base * l, base * r]
                }
                None => [base, base],
            };
            if v.fresh {
                // Start at the target gain so a fade-in is the only ramp.
                v.gains = if v.volume.step > 0.0 { [0.0; 2] } else { target };
                v.fresh = false;
            }
            let start = v.gains;
            v.gains = target;
            // The block that fades a stopping voice to zero is still rendered.
            let faded_out = v.stopping && vol <= 0.0;
            if v.paused {
                if faded_out {
                    finished.push(v.id);
                }
                continue;
            }

            let s = &v.sound;
            let n = s.frames();
            let step = s.rate as f64 / out_rate * v.pitch as f64;
            let mono_mix = v.spatial.is_some();
            let inv = 1.0 / frames as f32;
            let mut done = false;
            for (i, o) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let t = i as f32 * inv;
                let gl = start[0] + (target[0] - start[0]) * t;
                let gr = start[1] + (target[1] - start[1]) * t;
                let (l, r) = sample(s, v.pos, v.looping);
                if mono_mix {
                    let m = if s.channels == 2 { (l + r) * 0.5 } else { l };
                    o[0] += m * gl;
                    o[1] += m * gr;
                } else {
                    o[0] += l * gl;
                    o[1] += r * gr;
                }
                v.pos += step;
                if v.pos >= n as f64 {
                    if v.looping && n > 0 {
                        v.pos %= n as f64;
                    } else {
                        done = true;
                        break;
                    }
                }
            }
            if done || faded_out {
                finished.push(v.id);
            }
        }

        if !finished.is_empty() {
            self.voices.retain(|v| !finished.contains(&v.id));
            self.ended.lock().unwrap().extend(finished);
        }
        for x in out.iter_mut() {
            *x = soft_clip(*x);
        }
    }
}

fn find(voices: &mut [Voice], id: u64) -> Option<&mut Voice> {
    voices.iter_mut().find(|v| v.id == id)
}

/// Linearly interpolated frame at fractional position `pos`.
#[inline]
fn sample(s: &Sound, pos: f64, looping: bool) -> (f32, f32) {
    let n = s.frames();
    let i = pos as usize;
    let f = (pos - i as f64) as f32;
    let j = if i + 1 < n {
        Some(i + 1)
    } else if looping {
        Some(0)
    } else {
        None
    };
    let frame = |k: usize| -> (f32, f32) {
        if s.channels == 2 {
            (s.samples[k * 2], s.samples[k * 2 + 1])
        } else {
            let m = s.samples[k];
            (m, m)
        }
    };
    let a = frame(i.min(n.saturating_sub(1)));
    let b = j.map_or((0.0, 0.0), frame);
    (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f)
}

/// Distance attenuation and panning for a 3D voice.
fn spatial_gains(l: &Listener, s: &Spatial) -> [f32; 2] {
    let d: Vec3 = s.position - l.position;
    let dist = d.length();
    let min = s.min_distance.max(0.01);
    let max = s.max_distance.max(min + 0.01);
    if dist >= max {
        return [0.0; 2];
    }
    // Inverse-distance rolloff, faded to exactly zero at `max_distance`.
    let k = ((dist - min) / (max - min)).clamp(0.0, 1.0);
    let att = (min / dist.max(min)) * (1.0 - k * k);
    if dist < 1e-3 {
        return [att; 2];
    }
    let dir = d * (1.0 / dist);
    let fwd = l.forward.normalize_or_zero();
    let right = fwd.cross(l.up).normalize_or_zero();
    // Never fully into one ear; sources right next to the head pan less.
    let pan = dir.dot(right) * 0.8 * (dist / min).min(1.0);
    let behind = 1.0 - 0.25 * (-dir.dot(fwd)).max(0.0);
    let a = att * behind;
    [a * (1.0 - pan).sqrt(), a * (1.0 + pan).sqrt()]
}

/// Transparent below ±0.8, then saturates smoothly toward ±1.
#[inline]
fn soft_clip(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.8 {
        x
    } else {
        let over = a - 0.8;
        (0.8 + 0.2 * over / (0.2 + over)).copysign(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{Sender, channel};

    const RATE: u32 = 48_000;

    fn mixer() -> (Mixer, Sender<Command>, Arc<Mutex<Vec<u64>>>) {
        let (tx, rx) = channel();
        let ended = Arc::new(Mutex::new(Vec::new()));
        (Mixer::new(RATE, 1.0, rx, ended.clone()), tx, ended)
    }

    fn dc(value: f32, frames: usize, rate: u32) -> Sound {
        Sound::from_pcm(vec![value; frames], 1, rate).unwrap()
    }

    fn render(m: &mut Mixer, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0; frames * 2];
        m.render(&mut out);
        out
    }

    #[test]
    fn plays_at_volume_and_ends() {
        let (mut m, tx, ended) = mixer();
        tx.send(Command::Play { id: 1, sound: dc(0.5, 480, RATE), params: PlayParams { volume: 0.5, ..Default::default() } }).unwrap();
        let out = render(&mut m, 240);
        assert!((out[0] - 0.25).abs() < 1e-6 && (out[1] - 0.25).abs() < 1e-6);
        let out = render(&mut m, 480);
        assert!(out[200] > 0.2 && out[600].abs() < 1e-6, "stops after its last frame");
        assert_eq!(*ended.lock().unwrap(), vec![1]);
    }

    #[test]
    fn resamples_and_pitches() {
        // 24 kHz, 240 frames = 10 ms → 480 output frames; pitch 2 → 240.
        let (mut m, tx, ended) = mixer();
        tx.send(Command::Play { id: 1, sound: dc(1.0, 240, 24_000), params: PlayParams::default() }).unwrap();
        tx.send(Command::Play { id: 2, sound: dc(1.0, 240, 24_000), params: PlayParams { pitch: 2.0, ..Default::default() } }).unwrap();
        let out = render(&mut m, 1000);
        let last = |o: &[f32]| o.as_chunks::<2>().0.iter().rposition(|f| f[0] > 0.0).unwrap();
        assert!((last(&out) as i32 - 479).abs() <= 1, "1x lasts 480 frames, got {}", last(&out));
        let mut e = ended.lock().unwrap().clone();
        e.sort();
        assert_eq!(e, vec![1, 2]);
        // The 2x voice is silent after 240 frames.
        let pitched: Vec<f32> = {
            let (mut m, tx, _) = mixer();
            tx.send(Command::Play { id: 1, sound: dc(1.0, 240, 24_000), params: PlayParams { pitch: 2.0, ..Default::default() } }).unwrap();
            render(&mut m, 1000)
        };
        assert!((last(&pitched) as i32 - 239).abs() <= 1, "2x lasts 240 frames, got {}", last(&pitched));
    }

    #[test]
    fn loops_until_stopped_with_fade() {
        let (mut m, tx, ended) = mixer();
        tx.send(Command::Play { id: 7, sound: dc(0.5, 100, RATE), params: PlayParams { looping: true, ..Default::default() } }).unwrap();
        let out = render(&mut m, 1000);
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-6));
        tx.send(Command::Stop { id: 7, fade: 0.01 }).unwrap();
        let out = render(&mut m, 480);
        assert!(out[0] > 0.4 && out[out.len() - 1] < 0.01, "fades out over the block");
        render(&mut m, 480);
        assert_eq!(*ended.lock().unwrap(), vec![7]);
    }

    #[test]
    fn pans_and_attenuates() {
        let (mut m, tx, _) = mixer();
        // Listener at origin looking down -Z; source 2 m to the right.
        let sp = Spatial { position: DVec3::new(2.0, 0.0, 0.0), min_distance: 1.0, max_distance: 20.0 };
        tx.send(Command::Play { id: 1, sound: dc(0.5, 48_000, RATE), params: PlayParams { spatial: Some(sp), ..Default::default() } }).unwrap();
        let out = render(&mut m, 480);
        let (l, r) = (out[2], out[3]);
        assert!(r > l * 2.0, "right ear louder: {l} {r}");
        assert!(r < 0.5, "attenuated by distance: {r}");
        // Beyond max distance: silent.
        tx.send(Command::Position { id: 1, position: DVec3::new(0.0, 0.0, -30.0) }).unwrap();
        render(&mut m, 480);
        let out = render(&mut m, 480);
        assert!(out.iter().all(|s| s.abs() < 1e-6));
    }

    #[test]
    fn bus_volume_and_clip() {
        let (mut m, tx, _) = mixer();
        tx.send(Command::BusVolume { bus: 2, volume: 0.0, fade: 0.0 }).unwrap();
        tx.send(Command::Play { id: 1, sound: dc(1.0, 4800, RATE), params: PlayParams { bus: 2, ..Default::default() } }).unwrap();
        assert!(render(&mut m, 480).iter().all(|s| *s == 0.0));
        tx.send(Command::BusVolume { bus: 2, volume: 1.0, fade: 0.0 }).unwrap();
        tx.send(Command::Play { id: 2, sound: dc(1.0, 4800, RATE), params: PlayParams { bus: 2, ..Default::default() } }).unwrap();
        let out = render(&mut m, 480);
        assert!(out[400] > 0.8 && out[400] < 1.0, "two voices at 1.0 saturate below 1: {}", out[400]);
    }
}
