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
    pub pad: [u32; 2],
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
    assert!(size_of::<GpuGlobals>() == 320);
    assert!(size_of::<GpuInstance>() == 80);
    assert!(size_of::<GpuMaterial>() == 32);
    assert!(size_of::<UiVertex>() == 24);
    assert!(size_of::<PushConstants>() == 16);
};
