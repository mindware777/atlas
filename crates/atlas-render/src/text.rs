//! Fonts supplied by the app, drawn through an engine-owned glyph atlas.
//!
//! The engine does not parse font files. An app registers any number of
//! [`FontSource`]s (a TTF rasterizer, a bitmap font, an SDF baker...) with
//! [`UiList::add_font`](crate::UiList::add_font) and draws with the returned
//! [`FontId`]. The engine caches rasterized glyphs per pixel size in one
//! atlas texture, uploads new glyphs at the end of the frame and lays text
//! out on a baseline.

use std::collections::HashMap;

/// Side of the square glyph atlas, in texels.
pub const ATLAS_SIZE: u32 = 2048;
const PAD: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FontId(pub u32);

/// Vertical metrics at a pixel size, in pixels (`descent` is positive).
#[derive(Clone, Copy, Debug, Default)]
pub struct LineMetrics {
    pub ascent: f32,
    pub descent: f32,
    pub line_gap: f32,
}

impl LineMetrics {
    pub fn line_height(&self) -> f32 {
        self.ascent + self.descent + self.line_gap
    }
}

/// One rasterized glyph. `coverage` is `width * height` bytes, row-major,
/// top row first.
#[derive(Clone, Debug, Default)]
pub struct Glyph {
    pub width: u32,
    pub height: u32,
    /// Pen position → left edge of the bitmap.
    pub left: f32,
    /// Baseline → top edge of the bitmap (positive = above).
    pub top: f32,
    pub advance: f32,
    pub coverage: Vec<u8>,
}

/// A font implementation provided by the app.
pub trait FontSource {
    fn metrics(&self, px: f32) -> LineMetrics;
    /// Rasterizes `c` at `px` pixels per em. `None` if the font lacks it.
    fn glyph(&mut self, c: char, px: f32) -> Option<Glyph>;
}

#[derive(Clone, Copy)]
struct Entry {
    uv: [f32; 4],
    w: f32,
    h: f32,
    left: f32,
    top: f32,
    advance: f32,
}

/// A laid-out glyph quad (virtual pixels) and its atlas UVs.
pub(crate) struct Quad {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub uv: [f32; 4],
}

pub(crate) struct GlyphCache {
    pub texture: u32,
    fonts: Vec<Box<dyn FontSource>>,
    /// (font, char, px * 2) → entry (None: the font has no such glyph).
    map: HashMap<(u32, char, u32), Option<Entry>>,
    shelf_x: u32,
    shelf_y: u32,
    shelf_h: u32,
    full: bool,
    /// Rectangles to upload: x, y, w, h, RGBA.
    pub pending: Vec<(u32, u32, u32, u32, Vec<u8>)>,
}

fn key_px(px: f32) -> u32 {
    (px * 2.0).round().max(1.0) as u32
}

impl GlyphCache {
    pub fn new() -> Self {
        Self { texture: u32::MAX, fonts: Vec::new(), map: HashMap::new(), shelf_x: 0, shelf_y: 0, shelf_h: 0, full: false, pending: Vec::new() }
    }

    pub fn add(&mut self, src: Box<dyn FontSource>) -> FontId {
        self.fonts.push(src);
        FontId(self.fonts.len() as u32 - 1)
    }

    pub fn metrics(&self, font: FontId, px: f32) -> LineMetrics {
        self.fonts.get(font.0 as usize).map_or_else(LineMetrics::default, |f| f.metrics(key_px(px) as f32 * 0.5))
    }

    fn entry(&mut self, font: FontId, c: char, px: f32) -> Option<Entry> {
        let k = (font.0, c, key_px(px));
        if let Some(e) = self.map.get(&k) {
            return *e;
        }
        let src = self.fonts.get_mut(font.0 as usize)?;
        let e = src.glyph(c, k.2 as f32 * 0.5).and_then(|g| self.place(g));
        self.map.insert(k, e);
        e
    }

    fn place(&mut self, g: Glyph) -> Option<Entry> {
        let s = ATLAS_SIZE as f32;
        if g.width == 0 || g.height == 0 {
            return Some(Entry { uv: [0.0; 4], w: 0.0, h: 0.0, left: g.left, top: g.top, advance: g.advance });
        }
        let (w, h) = (g.width + PAD, g.height + PAD);
        if self.shelf_x + w > ATLAS_SIZE {
            self.shelf_y += self.shelf_h;
            self.shelf_x = 0;
            self.shelf_h = 0;
        }
        if self.shelf_y + h > ATLAS_SIZE || w > ATLAS_SIZE {
            if !self.full {
                atlas_core::warn!("glyph atlas full; further glyphs are skipped");
                self.full = true;
            }
            return None;
        }
        let (x, y) = (self.shelf_x, self.shelf_y);
        self.shelf_x += w;
        self.shelf_h = self.shelf_h.max(h);
        let mut rgba = vec![255u8; (g.width * g.height * 4) as usize];
        for (i, &c) in g.coverage.iter().take((g.width * g.height) as usize).enumerate() {
            rgba[i * 4 + 3] = c;
        }
        self.pending.push((x, y, g.width, g.height, rgba));
        Some(Entry {
            uv: [x as f32 / s, y as f32 / s, (x + g.width) as f32 / s, (y + g.height) as f32 / s],
            w: g.width as f32,
            h: g.height as f32,
            left: g.left,
            top: g.top,
            advance: g.advance,
        })
    }

    /// Lays out `text` with its first line's top at `y`. Returns quads and
    /// the widest line's advance.
    pub fn layout(&mut self, font: FontId, px: f32, x: f32, y: f32, text: &str, out: &mut Vec<Quad>) -> f32 {
        let m = self.metrics(font, px);
        let mut widest = 0.0f32;
        let mut base = y + m.ascent;
        for line in text.split('\n') {
            let mut pen = x;
            for c in line.chars() {
                let Some(e) = self.entry(font, c, px).or_else(|| self.entry(font, '?', px)) else { continue };
                if e.w > 0.0 {
                    out.push(Quad { x: (pen + e.left).round(), y: (base - e.top).round(), w: e.w, h: e.h, uv: e.uv });
                }
                pen += e.advance;
            }
            widest = widest.max(pen - x);
            base += m.line_height();
        }
        widest
    }
}
