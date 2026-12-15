//! Linear algebra. Right-handed, Y up, column-major matrices (glTF / Vulkan
//! conventions). World positions that can be far from the origin use
//! [`DVec3`] (f64); everything handed to the GPU is f32 and camera-relative.

mod dvec;
mod mat;
mod quat;
mod vec;

pub use dvec::DVec3;
pub use mat::Mat4;
pub use quat::Quat;
pub use vec::{Vec2, Vec3, Vec4};

pub const PI: f32 = std::f32::consts::PI;
pub const TAU: f32 = std::f32::consts::TAU;

#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Wraps an angle to (-PI, PI].
#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    let mut a = (a + PI).rem_euclid(TAU) - PI;
    if a <= -PI {
        a += TAU;
    }
    a
}

/// Frame-rate independent exponential approach: moves `current` toward
/// `target`, closing `1 - e^(-rate*dt)` of the gap.
#[inline]
pub fn damp(current: f32, target: f32, rate: f32, dt: f32) -> f32 {
    lerp(current, target, 1.0 - (-rate * dt).exp())
}

/// Like [`damp`] for angles, taking the short way around.
#[inline]
pub fn damp_angle(current: f32, target: f32, rate: f32, dt: f32) -> f32 {
    current + wrap_angle(target - current) * (1.0 - (-rate * dt).exp())
}
