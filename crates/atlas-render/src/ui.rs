//! Immediate-mode 2D draw list: rectangles and bitmap text.
//!
//! This is the primitive layer (GPUI's "Scene"): a GPUI-style element tree
//! will emit into it. Coordinates are virtual pixels of the fixed render
//! resolution, origin top-left.

use crate::font;
use crate::gpu_types::UiVertex;

/// sRGB color with straight alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color(pub [u8; 4]);

impl Color {
    pub const WHITE: Color = Color([255, 255, 255, 255]);
    pub const BLACK: Color = Color([0, 0, 0, 255]);

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r, g, b, a])
    }
    pub const fn hex(rgb: u32) -> Self {
        Self([(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, 255])
    }
    pub const fn with_alpha(self, a: u8) -> Self {
        Self([self.0[0], self.0[1], self.0[2], a])
    }
}

const NO_TEXTURE: u32 = u32::MAX;

pub struct UiList {
    pub(crate) vertices: Vec<UiVertex>,
    pub(crate) font_texture: u32,
    pub(crate) width: f32,
    pub(crate) height: f32,
}

impl UiList {
    pub(crate) fn new(width: f32, height: f32, font_texture: u32) -> Self {
        Self { vertices: Vec::new(), font_texture, width, height }
    }

    /// Virtual canvas size (equals the render resolution).
    pub fn size(&self) -> (f32, f32) {
        (self.width, self.height)
    }

    #[allow(clippy::too_many_arguments)]
    fn quad(&mut self, x: f32, y: f32, w: f32, h: f32, uv: [f32; 4], color: Color, tex: u32) {
        let v = |px, py, u, vv| UiVertex { pos: [px, py], uv: [u, vv], color: color.0, tex };
        let (x1, y1) = (x + w, y + h);
        self.vertices.extend_from_slice(&[
            v(x, y, uv[0], uv[1]),
            v(x1, y, uv[2], uv[1]),
            v(x1, y1, uv[2], uv[3]),
            v(x, y, uv[0], uv[1]),
            v(x1, y1, uv[2], uv[3]),
            v(x, y1, uv[0], uv[3]),
        ]);
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Color) {
        self.quad(x, y, w, h, [0.0; 4], color, NO_TEXTURE);
    }

    /// Draws a texture (`uv` = [u0, v0, u1, v1]) multiplied by `tint`.
    #[allow(clippy::too_many_arguments)]
    pub fn image(&mut self, x: f32, y: f32, w: f32, h: f32, texture: crate::TextureId, uv: [f32; 4], tint: Color) {
        self.quad(x, y, w, h, uv, tint, texture.0);
    }

    /// Width in virtual pixels of `text` at `scale` (glyph pixel size).
    pub fn text_width(text: &str, scale: f32) -> f32 {
        let longest = text.lines().map(|l| l.chars().count()).max().unwrap_or(0);
        (longest as f32 * font::CELL_W as f32 - 1.0).max(0.0) * scale
    }

    pub fn line_height(scale: f32) -> f32 {
        (font::CELL_H as f32 + 2.0) * scale
    }

    /// Draws text with its top-left at (x, y). `\n` starts a new line.
    pub fn text(&mut self, x: f32, y: f32, scale: f32, color: Color, text: &str) {
        let (aw, ah) = (font::ATLAS_W as f32, font::ATLAS_H as f32);
        let (gw, gh) = (font::GLYPH_W as f32, font::GLYPH_H as f32);
        let mut cy = y;
        for line in text.lines() {
            let mut cx = x;
            for c in line.chars() {
                if c != ' ' {
                    let (u, v) = font::glyph_cell(c);
                    let uv = [u as f32 / aw, v as f32 / ah, (u as f32 + gw) / aw, (v as f32 + gh) / ah];
                    self.quad(cx, cy, gw * scale, gh * scale, uv, color, self.font_texture);
                }
                cx += font::CELL_W as f32 * scale;
            }
            cy += Self::line_height(scale);
        }
    }

    /// Text with a 1-pixel drop shadow, for readability over the world.
    pub fn text_shadowed(&mut self, x: f32, y: f32, scale: f32, color: Color, text: &str) {
        self.text(x + scale, y + scale, scale, Color::rgba(0, 0, 0, color.0[3] / 2 + color.0[3] / 4), text);
        self.text(x, y, scale, color, text);
    }
}
