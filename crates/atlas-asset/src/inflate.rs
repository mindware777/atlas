//! DEFLATE (RFC 1951) and zlib (RFC 1950) decompression.
//!
//! Canonical-Huffman decoding in the style of zlib's `puff.c`: simple and
//! obviously correct rather than fast. It only runs in the cooker.

const MAXBITS: usize = 15;

pub type InflateError = &'static str;

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    cnt: u32,
}

impl Bits<'_> {
    #[inline]
    fn bits(&mut self, n: u32) -> Result<u32, InflateError> {
        while self.cnt < n {
            let b = *self.data.get(self.pos).ok_or("deflate: unexpected end of data")?;
            self.pos += 1;
            self.buf |= (b as u32) << self.cnt;
            self.cnt += 8;
        }
        let v = self.buf & ((1u32 << n) - 1);
        self.buf = if n == 32 { 0 } else { self.buf >> n };
        self.cnt -= n;
        Ok(v)
    }
}

struct Huffman {
    count: [i32; MAXBITS + 1],
    symbol: Vec<u16>,
}

impl Huffman {
    /// Builds a decoding table from code lengths. Returns the table and the
    /// number of unused codes (0 = complete code, > 0 = incomplete).
    fn new(lengths: &[u8]) -> Result<(Self, i32), InflateError> {
        let mut count = [0i32; MAXBITS + 1];
        for &l in lengths {
            count[l as usize] += 1;
        }
        let mut h = Huffman { count, symbol: vec![0; lengths.len()] };
        if h.count[0] as usize == lengths.len() {
            return Ok((h, 0));
        }
        let mut left = 1i32;
        for len in 1..=MAXBITS {
            left <<= 1;
            left -= h.count[len];
            if left < 0 {
                return Err("deflate: over-subscribed Huffman code");
            }
        }
        let mut offs = [0usize; MAXBITS + 1];
        for len in 1..MAXBITS {
            offs[len + 1] = offs[len] + h.count[len] as usize;
        }
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                h.symbol[offs[l as usize]] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        h.count[0] = 0;
        Ok((h, left))
    }

    fn decode(&self, s: &mut Bits<'_>) -> Result<u16, InflateError> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..=MAXBITS {
            code |= s.bits(1)? as i32;
            let count = self.count[len];
            if code - count < first {
                return Ok(self.symbol[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("deflate: invalid Huffman code")
    }
}

const LENS: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DISTS: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289,
    16385, 24577,
];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn codes(s: &mut Bits<'_>, out: &mut Vec<u8>, len: &Huffman, dist: &Huffman) -> Result<(), InflateError> {
    loop {
        let sym = len.decode(s)? as usize;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let sym = sym - 257;
            if sym >= 29 {
                return Err("deflate: invalid length symbol");
            }
            let n = LENS[sym] as usize + s.bits(LEXT[sym] as u32)? as usize;
            let dsym = dist.decode(s)? as usize;
            if dsym >= 30 {
                return Err("deflate: invalid distance symbol");
            }
            let d = DISTS[dsym] as usize + s.bits(DEXT[dsym] as u32)? as usize;
            if d > out.len() {
                return Err("deflate: distance too far back");
            }
            let start = out.len() - d;
            if d >= n {
                out.extend_from_within(start..start + n);
            } else {
                for i in 0..n {
                    out.push(out[start + i]);
                }
            }
        }
    }
}

fn fixed_tables() -> (Huffman, Huffman) {
    let mut l = [0u8; 288];
    l[..144].fill(8);
    l[144..256].fill(9);
    l[256..280].fill(7);
    l[280..].fill(8);
    let d = [5u8; 30];
    (Huffman::new(&l).unwrap().0, Huffman::new(&d).unwrap().0)
}

fn dynamic_tables(s: &mut Bits<'_>) -> Result<(Huffman, Huffman), InflateError> {
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let nlen = s.bits(5)? as usize + 257;
    let ndist = s.bits(5)? as usize + 1;
    let ncode = s.bits(4)? as usize + 4;
    if nlen > 286 || ndist > 30 {
        return Err("deflate: bad dynamic block counts");
    }
    let mut lengths = [0u8; 320];
    for &o in &ORDER[..ncode] {
        lengths[o] = s.bits(3)? as u8;
    }
    let (lencode, left) = Huffman::new(&lengths[..19])?;
    if left != 0 {
        return Err("deflate: incomplete code-length code");
    }
    let mut i = 0;
    while i < nlen + ndist {
        let sym = lencode.decode(s)?;
        if sym < 16 {
            lengths[i] = sym as u8;
            i += 1;
        } else {
            let (val, rep) = match sym {
                16 => {
                    if i == 0 {
                        return Err("deflate: repeat with no previous length");
                    }
                    (lengths[i - 1], 3 + s.bits(2)? as usize)
                }
                17 => (0, 3 + s.bits(3)? as usize),
                _ => (0, 11 + s.bits(7)? as usize),
            };
            if i + rep > nlen + ndist {
                return Err("deflate: too many lengths");
            }
            lengths[i..i + rep].fill(val);
            i += rep;
        }
    }
    if lengths[256] == 0 {
        return Err("deflate: no end-of-block code");
    }
    let (lc, left) = Huffman::new(&lengths[..nlen])?;
    if left > 0 && nlen - lc.count[0] as usize != 1 {
        return Err("deflate: incomplete literal/length code");
    }
    let (dc, left) = Huffman::new(&lengths[nlen..nlen + ndist])?;
    if left > 0 && ndist - dc.count[0] as usize != 1 {
        return Err("deflate: incomplete distance code");
    }
    Ok((lc, dc))
}

/// Raw DEFLATE. Returns the output and the number of input bytes consumed.
pub fn inflate(data: &[u8], size_hint: usize) -> Result<(Vec<u8>, usize), InflateError> {
    let mut s = Bits { data, pos: 0, buf: 0, cnt: 0 };
    let mut out = Vec::with_capacity(size_hint);
    loop {
        let last = s.bits(1)?;
        match s.bits(2)? {
            0 => {
                // Stored: skip to byte boundary.
                s.buf = 0;
                s.cnt = 0;
                let hdr = data.get(s.pos..s.pos + 4).ok_or("deflate: truncated stored block")?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    return Err("deflate: stored block length mismatch");
                }
                s.pos += 4;
                let block = data.get(s.pos..s.pos + len as usize).ok_or("deflate: truncated stored block")?;
                out.extend_from_slice(block);
                s.pos += len as usize;
            }
            1 => {
                let (l, d) = fixed_tables();
                codes(&mut s, &mut out, &l, &d)?;
            }
            2 => {
                let (l, d) = dynamic_tables(&mut s)?;
                codes(&mut s, &mut out, &l, &d)?;
            }
            _ => return Err("deflate: invalid block type"),
        }
        if last == 1 {
            return Ok((out, s.pos));
        }
    }
}

pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// zlib-wrapped DEFLATE with checksum verification.
pub fn zlib_decompress(data: &[u8], size_hint: usize) -> Result<Vec<u8>, InflateError> {
    if data.len() < 6 {
        return Err("zlib: stream too short");
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 0x0F != 8 || (((cmf as u16) << 8) | flg as u16) % 31 != 0 {
        return Err("zlib: bad header");
    }
    if flg & 0x20 != 0 {
        return Err("zlib: preset dictionary not supported");
    }
    let (out, used) = inflate(&data[2..], size_hint)?;
    let tail = data.get(2 + used..2 + used + 4).ok_or("zlib: missing checksum")?;
    if u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]) != adler32(&out) {
        return Err("zlib: checksum mismatch");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_and_fixed_blocks() {
        // zlib.compress(b"hello hello hello hello", 9) from CPython.
        let z = [
            0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x01, 0x68, 0x03, 0x08, 0xb1,
        ];
        assert_eq!(zlib_decompress(&z, 0).unwrap(), b"hello hello hello hello");
        // zlib.compress(b"abc", 0): a stored block.
        let s = [0x78, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff, 0x61, 0x62, 0x63, 0x02, 0x4d, 0x01, 0x27];
        assert_eq!(zlib_decompress(&s, 0).unwrap(), b"abc");
    }
}
