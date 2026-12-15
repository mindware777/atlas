//! Plays a short test tone that pans left → right.
//!
//! ```sh
//! cargo run -p atlas-audio --example tone            # default device
//! cargo run -p atlas-audio --example tone -- null    # ALSA null device (silent)
//! ```

use atlas_audio::{Audio, AudioDesc, PlayParams, Sound, Spatial};
use atlas_core::math::DVec3;
use std::time::{Duration, Instant};

fn main() {
    let device = std::env::args().nth(1).unwrap_or_else(|| "default".into());
    let mut audio = Audio::new(&AudioDesc { device, master_volume: 0.5 });
    println!("output: {}", audio.output());

    // 440 Hz with a soft attack/release, one second, mono 44.1 kHz.
    let rate = 44_100;
    let samples: Vec<f32> = (0..rate)
        .map(|i| {
            let t = i as f32 / rate as f32;
            let env = (t / 0.02).min(1.0) * ((1.0 - t) / 0.1).min(1.0);
            (t * 440.0 * std::f32::consts::TAU).sin() * 0.4 * env
        })
        .collect();
    let tone = Sound::from_pcm(samples, 1, rate).unwrap();

    let start = Instant::now();
    let v = audio.play(&tone, PlayParams { looping: true, spatial: Some(Spatial::at(DVec3::new(-3.0, 0.0, -1.0))), ..Default::default() });
    while start.elapsed() < Duration::from_secs(3) {
        let x = -3.0 + 6.0 * start.elapsed().as_secs_f64() / 3.0;
        audio.set_position(v, DVec3::new(x, 0.0, -1.0));
        audio.update();
        std::thread::sleep(Duration::from_millis(16));
    }
    audio.stop(v, 0.2);
    while audio.is_playing(v) {
        audio.update();
        std::thread::sleep(Duration::from_millis(16));
    }
    println!("done in {:.2} s", start.elapsed().as_secs_f32());
}
