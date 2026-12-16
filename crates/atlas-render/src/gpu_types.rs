//! CPU mirrors of the structs in `shaders/common.glsl` (std430 layout).

use atlas_core::math::{Mat4, Vec4};

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct GpuGlobals {
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
    pub light_view_proj: Mat4,
    pub sun_dir: Vec4,
    pub sun_color: Vec4,
    pub sky_zenith: Vec4,
    pub sky_horizon: Vec4,
    pub ambient_sky: Vec4,
    pub ambient_ground: Vec4,
    pub fog: Vec4,
    pub params: Vec4,
    /// x: world size of a shadow texel, y: depth bias, z: light count.
    pub shadow: Vec4,
    /// x: debug view (see `DebugView`), y: shadow filter radius in texels,
    /// z, w: near and far shading tiers (m, `Quality::lod_near`/`lod_far`).
    pub debug: Vec4,
    pub lights: [GpuLight; MAX_LIGHTS],
}

pub const MAX_LIGHTS: usize = 16;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct GpuLight {
    /// xyz: camera-relative position, w: radius.
    pub pos_radius: Vec4,
    /// rgb: radiance.
    pub color: Vec4,
    /// xyz: spot direction, z: cos(outer); w <= -1 for point lights.
    pub spot_dir: Vec4,
    /// x: cos(inner), y: cos(outer).
    pub spot_cos: Vec4,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct GpuInstance {
    pub rows: [Vec4; 3],
    pub tint: Vec4,
    pub info: [u32; 4],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct GpuMaterial {
    pub color: [f32; 4],
    pub texture: u32,
    pub flags: u32,
    pub normal: u32,
    pub orm: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [u8; 4],
    pub tex: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct PushConstants {
    pub frame: u32,
    pub swap_unorm: u32,
    pub screen: [f32; 2],
}

const _: () = {
    assert!(size_of::<GpuGlobals>() == 352 + MAX_LIGHTS * 64);
    assert!(size_of::<GpuInstance>() == 80);
    assert!(size_of::<GpuMaterial>() == 32);
    assert!(size_of::<UiVertex>() == 24);
    assert!(size_of::<PushConstants>() == 16);
};
