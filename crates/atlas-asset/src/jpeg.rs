//! Baseline JPEG decoder (sequential DCT, Huffman, 8-bit) → RGBA8.
//!
//! Handles grayscale and YCbCr with any sampling factors (4:4:4, 4:2:2,
//! 4:2:0, ...), restart intervals and Adobe APP14 colour transforms.
//! Progressive and arithmetic-coded files are rejected with a clear error —
//! scanned-texture sources (Poly Haven, ambientCG) ship baseline files.

use crate::png::Image;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47,
    55, 62, 63,
];

const FAST_BITS: u32 = 9;

#[derive(Clone)]
struct Huffman {
    /// (length << 8 | symbol) for codes up to FAST_BITS long, 0 = slow path.
    fast: Vec<u16>,
    /// Canonical decoding tables per length 1..=16.
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    values: Vec<u8>,
}

impl Huffman {
    fn new(counts: &[u8; 16], values: Vec<u8>) -> Result<Self, String> {
        let mut h = Huffman { fast: vec![0; 1 << FAST_BITS], maxcode: [-1; 18], valptr: [0; 17], mincode: [0; 17], values };
        let mut code = 0i32;
        let mut k = 0i32;
        for len in 1..=16usize {
            let n = counts[len - 1] as i32;
            h.valptr[len] = k;
            h.mincode[len] = code;
            for _ in 0..n {
                if len as u32 <= FAST_BITS {
                    let shift = FAST_BITS - len as u32;
                    let base = (code as usize) << shift;
                    let sym = *h.values.get(k as usize).ok_or("bad Huffman table")?;
                    for e in &mut h.fast[base..base + (1 << shift)] {
                        *e = ((len as u16) << 8) | sym as u16;
                    }
                }
                code += 1;
                k += 1;
            }
            h.maxcode[len] = if n > 0 { code - 1 } else { -1 };
            if code > (1 << len) {
                return Err("bad Huffman table".into());
            }
            code <<= 1;
        }
        h.maxcode[17] = i32::MAX;
        Ok(h)
    }
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    count: u32,
    /// A marker was hit; feed zeros from now on.
    marker: bool,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, acc: 0, count: 0, marker: false }
    }

    #[inline]
    fn fill(&mut self) {
        while self.count <= 56 {
            let mut b = 0u8;
            if !self.marker && self.pos < self.data.len() {
                b = self.data[self.pos];
                if b == 0xFF {
                    let next = self.data.get(self.pos + 1).copied().unwrap_or(0);
                    if next == 0x00 {
                        self.pos += 2;
                    } else {
                        self.marker = true;
                        b = 0;
                    }
                } else {
                    self.pos += 1;
                }
            }
            self.acc |= (b as u64) << (56 - self.count);
            self.count += 8;
        }
    }

    #[inline]
    fn peek(&mut self, n: u32) -> u32 {
        if self.count < n {
            self.fill();
        }
        (self.acc >> (64 - n)) as u32
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        self.acc <<= n;
        self.count -= n;
    }

    #[inline]
    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.skip(n);
        v
    }

    fn decode(&mut self, h: &Huffman) -> Result<u8, String> {
        let p = self.peek(FAST_BITS) as usize;
        let f = h.fast[p];
        if f != 0 {
            self.skip((f >> 8) as u32);
            return Ok(f as u8);
        }
        let code16 = self.peek(16) as i32;
        for len in (FAST_BITS as usize + 1)..=16 {
            let code = code16 >> (16 - len);
            if code <= h.maxcode[len] {
                self.skip(len as u32);
                let i = h.valptr[len] + code - h.mincode[len];
                return h.values.get(i as usize).copied().ok_or_else(|| "corrupt Huffman data".into());
            }
        }
        Err("corrupt Huffman data".into())
    }

    /// Value of an `n`-bit magnitude category (JPEG "receive + extend").
    #[inline]
    fn receive_extend(&mut self, n: u32) -> i32 {
        if n == 0 {
            return 0;
        }
        let v = self.bits(n) as i32;
        if v < (1 << (n - 1)) { v - (1 << n) + 1 } else { v }
    }

    /// Restart marker: drop buffered bits, expect RSTn.
    fn restart(&mut self) {
        self.acc = 0;
        self.count = 0;
        self.marker = false;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
                self.pos += 2;
                return;
            }
            self.pos += 1;
        }
    }
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    td: usize,
    ta: usize,
    /// Decoded samples, `bw * 8` × `bh * 8`.
    pixels: Vec<u8>,
    bw: usize,
    bh: usize,
    dc_pred: i32,
}

/// 8x8 inverse DCT (separable, float) of dequantized coefficients in
/// natural order, writing clamped samples.
fn idct(coef: &[f32; 64], out: &mut [u8], stride: usize) {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[[f32; 8]; 8]> = OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [[0f32; 8]; 8];
        for (x, row) in t.iter_mut().enumerate() {
            for (u, v) in row.iter_mut().enumerate() {
                let cu = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                *v = cu * ((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI / 16.0).cos() / 2.0;
            }
        }
        t
    });
    let mut tmp = [0f32; 64];
    // Rows: for each coefficient row v, transform along u.
    for v in 0..8 {
        let row = &coef[v * 8..v * 8 + 8];
        if row[1..].iter().all(|&c| c == 0.0) {
            let dc = row[0] * t[0][0];
            for x in 0..8 {
                tmp[v * 8 + x] = dc;
            }
            continue;
        }
        for x in 0..8 {
            let tx = &t[x];
            tmp[v * 8 + x] = row[0] * tx[0]
                + row[1] * tx[1]
                + row[2] * tx[2]
                + row[3] * tx[3]
                + row[4] * tx[4]
                + row[5] * tx[5]
                + row[6] * tx[6]
                + row[7] * tx[7];
        }
    }
    for x in 0..8 {
        for y in 0..8 {
            let ty = &t[y];
            let mut s = 0.0;
            for v in 0..8 {
                s += tmp[v * 8 + x] * ty[v];
            }
            out[y * stride + x] = (s + 128.5).clamp(0.0, 255.0) as u8;
        }
    }
}

pub fn decode(data: &[u8]) -> Result<Image, String> {
    if !data.starts_with(&[0xFF, 0xD8]) {
        return Err("not a JPEG file".into());
    }
    let mut qt = [[0u16; 64]; 4];
    let mut dc_tables: [Option<Huffman>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<Huffman>; 4] = [None, None, None, None];
    let mut comps: Vec<Component> = Vec::new();
    let (mut width, mut height) = (0usize, 0usize);
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut pos = 2;

    let seg = |pos: usize| -> Result<(u8, &[u8]), String> {
        let m = *data.get(pos + 1).ok_or("truncated JPEG")?;
        let len = u16::from_be_bytes([*data.get(pos + 2).ok_or("truncated JPEG")?, *data.get(pos + 3).ok_or("truncated JPEG")?]) as usize;
        let body = data.get(pos + 4..pos + 2 + len).ok_or("truncated JPEG segment")?;
        Ok((m, body))
    };

    loop {
        // Skip fill bytes.
        while data.get(pos) == Some(&0xFF) && data.get(pos + 1) == Some(&0xFF) {
            pos += 1;
        }
        if data.get(pos) != Some(&0xFF) {
            return Err("corrupt JPEG marker stream".into());
        }
        let marker = *data.get(pos + 1).ok_or("truncated JPEG")?;
        match marker {
            0xD8 | 0x01 | 0xD0..=0xD7 => {
                pos += 2;
                continue;
            }
            0xD9 => return Err("JPEG has no image data".into()),
            _ => {}
        }
        let (m, body) = seg(pos)?;
        let next = pos + 2 + body.len() + 2;
        match m {
            0xDB => {
                let mut b = body;
                while !b.is_empty() {
                    let pq = b[0] >> 4;
                    let tq = (b[0] & 15) as usize;
                    if tq > 3 {
                        return Err("bad quantization table".into());
                    }
                    let n = if pq == 0 { 64 } else { 128 };
                    let t = b.get(1..1 + n).ok_or("truncated quantization table")?;
                    for i in 0..64 {
                        qt[tq][ZIGZAG[i]] = if pq == 0 { t[i] as u16 } else { u16::from_be_bytes([t[2 * i], t[2 * i + 1]]) };
                    }
                    b = &b[1 + n..];
                }
            }
            0xC4 => {
                let mut b = body;
                while b.len() >= 17 {
                    let class = b[0] >> 4;
                    let id = (b[0] & 15) as usize;
                    if id > 3 {
                        return Err("bad Huffman table id".into());
                    }
                    let counts: [u8; 16] = b[1..17].try_into().unwrap();
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    let values = b.get(17..17 + total).ok_or("truncated Huffman table")?.to_vec();
                    let h = Huffman::new(&counts, values)?;
                    if class == 0 {
                        dc_tables[id] = Some(h);
                    } else {
                        ac_tables[id] = Some(h);
                    }
                    b = &b[17 + total..];
                }
            }
            0xDD => restart_interval = u16::from_be_bytes([body[0], body[1]]) as usize,
            0xEE if body.starts_with(b"Adobe") && body.len() >= 12 => adobe_transform = Some(body[11]),
            0xC0 | 0xC1 => {
                if body[0] != 8 {
                    return Err(format!("{}-bit JPEG samples are not supported", body[0]));
                }
                height = u16::from_be_bytes([body[1], body[2]]) as usize;
                width = u16::from_be_bytes([body[3], body[4]]) as usize;
                let n = body[5] as usize;
                if width == 0 || height == 0 || !(n == 1 || n == 3) {
                    return Err("unsupported JPEG layout (need 1 or 3 components)".into());
                }
                for i in 0..n {
                    let c = body.get(6 + i * 3..9 + i * 3).ok_or("truncated frame header")?;
                    let (h, v) = ((c[1] >> 4) as usize, (c[1] & 15) as usize);
                    if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
                        return Err("bad sampling factors".into());
                    }
                    comps.push(Component { id: c[0], h, v, tq: (c[2] & 3) as usize, td: 0, ta: 0, pixels: Vec::new(), bw: 0, bh: 0, dc_pred: 0 });
                }
            }
            0xC2 | 0xC6 | 0xCA | 0xCE => return Err("progressive JPEG is not supported (re-save as baseline)".into()),
            0xC3 | 0xC5 | 0xC7 | 0xC9 | 0xCB | 0xCD | 0xCF => return Err("lossless/arithmetic JPEG is not supported".into()),
            0xDA => {
                if comps.is_empty() {
                    return Err("scan before frame header".into());
                }
                let ns = body[0] as usize;
                if ns != comps.len() {
                    return Err("non-interleaved baseline scans are not supported".into());
                }
                for i in 0..ns {
                    let id = body[1 + i * 2];
                    let t = body[2 + i * 2];
                    let c = comps.iter_mut().find(|c| c.id == id).ok_or("scan names an unknown component")?;
                    c.td = (t >> 4) as usize & 3;
                    c.ta = (t & 15) as usize & 3;
                }
                let start = pos + 2 + body.len() + 2;
                return finish(data, start, &mut comps, &qt, &dc_tables, &ac_tables, width, height, restart_interval, adobe_transform);
            }
            _ => {}
        }
        pos = next;
    }
}

#[allow(clippy::too_many_arguments)]
fn finish(
    data: &[u8],
    start: usize,
    comps: &mut [Component],
    qt: &[[u16; 64]; 4],
    dc_tables: &[Option<Huffman>; 4],
    ac_tables: &[Option<Huffman>; 4],
    width: usize,
    height: usize,
    restart_interval: usize,
    adobe_transform: Option<u8>,
) -> Result<Image, String> {
    let hmax = comps.iter().map(|c| c.h).max().unwrap();
    let vmax = comps.iter().map(|c| c.v).max().unwrap();
    let mcux = width.div_ceil(8 * hmax);
    let mcuy = height.div_ceil(8 * vmax);
    for c in comps.iter_mut() {
        c.bw = mcux * c.h;
        c.bh = mcuy * c.v;
        c.pixels = vec![0u8; c.bw * 8 * c.bh * 8];
        if dc_tables[c.td].is_none() || ac_tables[c.ta].is_none() {
            return Err("scan uses a missing Huffman table".into());
        }
    }

    let mut bits = Bits::new(data, start);
    let mut coef = [0f32; 64];
    let mut raw = [0i32; 64];
    let mut mcus_left = restart_interval;
    for my in 0..mcuy {
        for mx in 0..mcux {
            if restart_interval > 0 {
                if mcus_left == 0 {
                    bits.restart();
                    for c in comps.iter_mut() {
                        c.dc_pred = 0;
                    }
                    mcus_left = restart_interval;
                }
                mcus_left -= 1;
            }
            for c in comps.iter_mut() {
                let dc = dc_tables[c.td].as_ref().unwrap();
                let ac = ac_tables[c.ta].as_ref().unwrap();
                let q = &qt[c.tq];
                for by in 0..c.v {
                    for bx in 0..c.h {
                        raw.fill(0);
                        let t = bits.decode(dc)? as u32;
                        if t > 16 {
                            return Err("corrupt DC coefficient".into());
                        }
                        c.dc_pred += bits.receive_extend(t);
                        raw[0] = c.dc_pred * q[0] as i32;
                        let mut k = 1;
                        while k < 64 {
                            let rs = bits.decode(ac)?;
                            let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
                            if s == 0 {
                                if r != 15 {
                                    break;
                                }
                                k += 16;
                                continue;
                            }
                            k += r;
                            if k > 63 {
                                return Err("corrupt AC coefficients".into());
                            }
                            let z = ZIGZAG[k];
                            raw[z] = bits.receive_extend(s) * q[z] as i32;
                            k += 1;
                        }
                        for (d, s) in coef.iter_mut().zip(raw.iter()) {
                            *d = *s as f32;
                        }
                        let stride = c.bw * 8;
                        let x0 = (mx * c.h + bx) * 8;
                        let y0 = (my * c.v + by) * 8;
                        idct(&coef, &mut c.pixels[y0 * stride + x0..], stride);
                    }
                }
            }
        }
    }

    // Upsample (nearest for exotic factors, bilinear-ish centered for 2x)
    // and convert to RGBA.
    let mut rgba = vec![255u8; width * height * 4];
    let sample = |c: &Component, x: usize, y: usize| -> f32 {
        let sx = hmax / c.h;
        let sy = vmax / c.v;
        let stride = c.bw * 8;
        if sx == 1 && sy == 1 {
            return c.pixels[y * stride + x] as f32;
        }
        // Centered linear interpolation of the subsampled plane.
        let fx = ((x as f32 + 0.5) / sx as f32 - 0.5).max(0.0);
        let fy = ((y as f32 + 0.5) / sy as f32 - 0.5).max(0.0);
        let (x0, y0) = (fx as usize, fy as usize);
        let x1 = (x0 + 1).min(c.bw * 8 - 1);
        let y1 = (y0 + 1).min(c.bh * 8 - 1);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let p = |x: usize, y: usize| c.pixels[y * stride + x] as f32;
        let a = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * tx;
        let b = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * tx;
        a + (b - a) * ty
    };
    let ycc = comps.len() == 3 && adobe_transform != Some(0);
    for y in 0..height {
        for x in 0..width {
            let o = (y * width + x) * 4;
            if comps.len() == 1 {
                let l = comps[0].pixels[y * comps[0].bw * 8 + x];
                rgba[o..o + 3].fill(l);
            } else if ycc {
                let yy = sample(&comps[0], x, y);
                let cb = sample(&comps[1], x, y) - 128.0;
                let cr = sample(&comps[2], x, y) - 128.0;
                rgba[o] = (yy + 1.402 * cr + 0.5).clamp(0.0, 255.0) as u8;
                rgba[o + 1] = (yy - 0.344136 * cb - 0.714136 * cr + 0.5).clamp(0.0, 255.0) as u8;
                rgba[o + 2] = (yy + 1.772 * cb + 0.5).clamp(0.0, 255.0) as u8;
            } else {
                for k in 0..3 {
                    rgba[o + k] = sample(&comps[k], x, y).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    Ok(Image { width: width as u32, height: height as u32, rgba })
}
