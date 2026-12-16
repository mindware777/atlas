//! Render options that can change between frames without rebuilding GPU
//! resources: for an in-game graphics menu and for development tools.
//! Options that size GPU resources (render resolution, shadow map
//! resolution) are fixed at startup in [`RendererDesc`](crate::RendererDesc).

/// What the scene pass outputs. Anything but `Final` skips fog and
/// tonemapping so the raw values can be read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugView {
    #[default]
    Final,
    /// Base color times texture, unlit.
    Albedo,
    /// World-space normal after normal mapping, mapped to 0..1.
    Normals,
    /// Sun shadow factor (white = lit).
    Shadow,
    /// Lighting on a white surface (sun, ambient and local lights).
    Lighting,
}

impl DebugView {
    pub const ALL: [DebugView; 5] = [Self::Final, Self::Albedo, Self::Normals, Self::Shadow, Self::Lighting];

    pub fn name(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::Albedo => "albedo",
            Self::Normals => "normals",
            Self::Shadow => "shadow",
            Self::Lighting => "lighting",
        }
    }

    pub(crate) fn code(self) -> f32 {
        Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    /// Sun shadows (also needs `Environment::shadows`).
    pub shadows: bool,
    /// Shadow filter radius in texels: 0 = one hard tap, 1 = 3x3, 2 = 5x5,
    /// 3 = 7x7.
    pub shadow_filter: u32,
    /// Point and spot lights.
    pub local_lights: bool,
    /// At most this many local lights per frame, nearest first (1..=16).
    pub max_lights: u32,
    pub fog: bool,
    /// Scales every draw's distance range (`DrawParams::max_distance` and
    /// `min_distance`), so LOD switches and culling move together.
    pub draw_distance: f32,
    /// Multiplies the environment's exposure.
    pub exposure: f32,
    pub view: DebugView,
    /// Distance tiers for shading (meters, scaled by `draw_distance`).
    /// Closer than `lod_near` (extreme close-up): one step softer shadow
    /// filter. Beyond `lod_far`: normal maps fade out over the next half of
    /// that distance and shadows take a single tap. 0 turns a tier off.
    pub lod_near: f32,
    pub lod_far: f32,
    /// Far culling by size: draws whose bounding sphere projects smaller
    /// than this many pixels (radius) are skipped, their shadows below
    /// twice that. 0 = off.
    pub min_pixels: f32,
}

impl Quality {
    pub const MAX_SHADOW_FILTER: u32 = 3;
}

impl Default for Quality {
    fn default() -> Self {
        Self {
            shadows: true,
            shadow_filter: 1,
            local_lights: true,
            max_lights: 16,
            fog: true,
            draw_distance: 1.0,
            exposure: 1.0,
            view: DebugView::Final,
            lod_near: 4.0,
            lod_far: 25.0,
            min_pixels: 1.0,
        }
    }
}
