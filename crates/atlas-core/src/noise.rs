//! Gradient noise for terrain and scattering.

use crate::rng::hash2;

fn grad(seed: u64, ix: i64, iy: i64, fx: f64, fy: f64) -> f64 {
    let h = hash2(seed, ix, iy);
    // 8 gradient directions.
    const D: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let (gx, gy) = match h & 7 {
        0 => (1.0, 0.0),
        1 => (-1.0, 0.0),
        2 => (0.0, 1.0),
        3 => (0.0, -1.0),
        4 => (D, D),
        5 => (-D, D),
        6 => (D, -D),
        _ => (-D, -D),
    };
    gx * fx + gy * fy
}

#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D Perlin-style gradient noise, roughly in [-1, 1]. Takes f64 so large
/// world coordinates stay exact.
pub fn perlin2(seed: u64, x: f64, y: f64) -> f64 {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (ix, iy) = (x0 as i64, y0 as i64);
    let n00 = grad(seed, ix, iy, fx, fy);
    let n10 = grad(seed, ix + 1, iy, fx - 1.0, fy);
    let n01 = grad(seed, ix, iy + 1, fx, fy - 1.0);
    let n11 = grad(seed, ix + 1, iy + 1, fx - 1.0, fy - 1.0);
    let (u, v) = (fade(fx), fade(fy));
    let a = n00 + (n10 - n00) * u;
    let b = n01 + (n11 - n01) * u;
    (a + (b - a) * v) * 1.414
}

/// Fractal sum of `octaves` layers, normalized to roughly [-1, 1].
pub fn fbm2(seed: u64, x: f64, y: f64, octaves: u32) -> f64 {
    let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
    for o in 0..octaves {
        sum += perlin2(seed.wrapping_add(o as u64 * 1013), x * freq, y * freq) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_bounded_and_continuous() {
        let mut prev = perlin2(7, 0.0, 0.3);
        for i in 1..2000 {
            let x = i as f64 * 0.01;
            let n = perlin2(7, x, 0.3);
            assert!((-1.2..=1.2).contains(&n));
            assert!((n - prev).abs() < 0.1);
            prev = n;
        }
        assert_eq!(perlin2(1, 3.0, 4.0), 0.0); // zero at lattice points
    }
}
