//! CPU image helpers: sRGB-aware downscaling and mip chains for RGBA8.

/// sRGB byte → linear float lookup.
fn srgb_lut() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *v = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        }
        t
    })
}

fn linear_to_srgb8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Halves an RGBA8 image (2x2 box filter; odd edges are clamped).
/// `srgb` averages color in linear light; alpha is always linear.
pub fn half(rgba: &[u8], w: u32, h: u32, srgb: bool) -> (Vec<u8>, u32, u32) {
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let lut = srgb_lut();
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        for x in 0..nw {
            let mut acc = [0f32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let sx = (x * 2 + dx).min(w - 1);
                let sy = (y * 2 + dy).min(h - 1);
                let o = ((sy * w + sx) * 4) as usize;
                for c in 0..4 {
                    let b = rgba[o + c];
                    acc[c] += if srgb && c < 3 { lut[b as usize] } else { b as f32 / 255.0 };
                }
            }
            let o = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                let v = acc[c] * 0.25;
                out[o + c] = if srgb && c < 3 { linear_to_srgb8(v) } else { (v * 255.0 + 0.5) as u8 };
            }
        }
    }
    (out, nw, nh)
}

/// Halves until both sides are at most `max` (0 = no limit).
pub fn fit(rgba: Vec<u8>, w: u32, h: u32, max: u32, srgb: bool) -> (Vec<u8>, u32, u32) {
    let (mut img, mut w, mut h) = (rgba, w, h);
    while max > 0 && (w > max || h > max) {
        (img, w, h) = half(&img, w, h, srgb);
    }
    (img, w, h)
}

/// Full mip chain below level 0: `(rgba, width, height)` per level, down to 1x1.
pub fn mip_chain(rgba: &[u8], w: u32, h: u32, srgb: bool) -> Vec<(Vec<u8>, u32, u32)> {
    let mut out = Vec::new();
    let (mut cur, mut cw, mut ch) = (rgba.to_vec(), w, h);
    while cw > 1 || ch > 1 {
        let next = half(&cur, cw, ch, srgb);
        (cur, cw, ch) = (next.0.clone(), next.1, next.2);
        out.push(next);
    }
    out
}

/// Number of mip levels for a texture of this size.
pub fn mip_count(w: u32, h: u32) -> u32 {
    32 - w.max(h).max(1).leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_sizes() {
        let img = vec![200u8; 8 * 4 * 4];
        let chain = mip_chain(&img, 8, 4, true);
        let sizes: Vec<_> = chain.iter().map(|l| (l.1, l.2)).collect();
        assert_eq!(sizes, vec![(4, 2), (2, 1), (1, 1)]);
        assert_eq!(mip_count(8, 4), 4);
        // Flat color survives the sRGB round trip.
        assert!(chain[2].0.iter().all(|&b| (b as i32 - 200).abs() <= 1));
    }
}
