//! PNG decoder → RGBA8. Supports all color types and bit depths;
//! interlaced (Adam7) images are rejected.

use crate::inflate::zlib_decompress;

pub struct Image {
    pub width: u32,
    pub height: u32,
    /// Row-major RGBA8, not premultiplied.
    pub rgba: Vec<u8>,
}

pub fn decode(data: &[u8]) -> Result<Image, String> {
    const SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if data.len() < 8 || data[..8] != SIG {
        return Err("not a PNG file".into());
    }

    let mut pos = 8;
    let mut ihdr = None;
    let mut palette: Vec<[u8; 4]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &data[pos + 4..pos + 8];
        let body = data.get(pos + 8..pos + 8 + len).ok_or("truncated PNG chunk")?;
        pos += 12 + len; // length + type + data + crc
        match kind {
            b"IHDR" => {
                if len < 13 {
                    return Err("bad IHDR".into());
                }
                let w = u32::from_be_bytes(body[0..4].try_into().unwrap());
                let h = u32::from_be_bytes(body[4..8].try_into().unwrap());
                ihdr = Some((w, h, body[8], body[9], body[12]));
            }
            b"PLTE" => palette = body.chunks_exact(3).map(|c| [c[0], c[1], c[2], 255]).collect(),
            b"tRNS" => trns = body.to_vec(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
    }

    let (width, height, depth, color, interlace) = ihdr.ok_or("missing IHDR")?;
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(format!("unsupported PNG size {width}x{height}"));
    }
    if interlace != 0 {
        return Err("interlaced PNG not supported".into());
    }
    let channels = match color {
        0 => 1, // gray
        2 => 3, // rgb
        3 => 1, // palette
        4 => 2, // gray + alpha
        6 => 4, // rgba
        _ => return Err(format!("bad PNG color type {color}")),
    };
    let valid_depth = match color {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => matches!(depth, 8 | 16),
    };
    if !valid_depth {
        return Err(format!("bad bit depth {depth} for color type {color}"));
    }
    for (i, &a) in trns.iter().enumerate() {
        if color == 3 && i < palette.len() {
            palette[i][3] = a;
        }
    }

    let bits_pp = channels * depth as usize;
    let stride = (width as usize * bits_pp).div_ceil(8);
    let bpp = bits_pp.div_ceil(8).max(1); // filter byte distance
    let raw = zlib_decompress(&idat, (stride + 1) * height as usize).map_err(|e| format!("PNG: {e}"))?;
    if raw.len() < (stride + 1) * height as usize {
        return Err("PNG: not enough image data".into());
    }

    // Undo per-row filters.
    let mut pixels = vec![0u8; stride * height as usize];
    for y in 0..height as usize {
        let filter = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (prev_rows, cur_rows) = pixels.split_at_mut(y * stride);
        let prev = if y > 0 { Some(&prev_rows[(y - 1) * stride..]) } else { None };
        let cur = &mut cur_rows[..stride];
        for x in 0..stride {
            let a = if x >= bpp { cur[x - bpp] as i16 } else { 0 };
            let b = prev.map_or(0, |p| p[x] as i16);
            let c = if x >= bpp { prev.map_or(0, |p| p[x - bpp] as i16) } else { 0 };
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    let p = a + b - c;
                    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                _ => return Err(format!("bad PNG filter {filter}")),
            };
            cur[x] = src[x].wrapping_add(pred as u8);
        }
    }

    // Expand to RGBA8.
    let sample = |row: &[u8], i: usize| -> u16 {
        match depth {
            16 => u16::from_be_bytes([row[i * 2], row[i * 2 + 1]]),
            8 => row[i] as u16,
            d => {
                let bit = i * d as usize;
                let shift = 8 - d as usize - (bit % 8);
                ((row[bit / 8] >> shift) & ((1 << d) - 1)) as u16
            }
        }
    };
    let to8 = |v: u16| -> u8 {
        match depth {
            16 => (v >> 8) as u8,
            8 => v as u8,
            d => (v * 255 / ((1 << d) - 1)) as u8,
        }
    };
    let trns_key = |i: usize| -> Option<u16> { trns.get(i * 2..i * 2 + 2).map(|b| u16::from_be_bytes([b[0], b[1]])) };

    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height as usize {
        let row = &pixels[y * stride..(y + 1) * stride];
        for x in 0..width as usize {
            let px: [u8; 4] = match color {
                0 => {
                    let v = sample(row, x);
                    let a = if trns_key(0) == Some(v) { 0 } else { 255 };
                    let g = to8(v);
                    [g, g, g, a]
                }
                2 => {
                    let (r, g, b) = (sample(row, x * 3), sample(row, x * 3 + 1), sample(row, x * 3 + 2));
                    let a = if trns_key(0) == Some(r) && trns_key(1) == Some(g) && trns_key(2) == Some(b) { 0 } else { 255 };
                    [to8(r), to8(g), to8(b), a]
                }
                3 => *palette.get(sample(row, x) as usize).ok_or("PNG palette index out of range")?,
                4 => {
                    let g = to8(sample(row, x * 2));
                    [g, g, g, to8(sample(row, x * 2 + 1))]
                }
                _ => [to8(sample(row, x * 4)), to8(sample(row, x * 4 + 1)), to8(sample(row, x * 4 + 2)), to8(sample(row, x * 4 + 3))],
            };
            rgba.extend_from_slice(&px);
        }
    }
    Ok(Image { width, height, rgba })
}
