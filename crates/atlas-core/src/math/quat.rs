use std::ops::Mul;

use super::{Vec3, Vec4};

/// Unit quaternion (x, y, z, w), same layout as glTF.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    #[inline]
    pub const fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        let a = axis.normalize_or_zero() * s;
        Self::from_xyzw(a.x, a.y, a.z, c)
    }

    #[inline]
    pub fn from_rotation_x(a: f32) -> Self {
        let (s, c) = (a * 0.5).sin_cos();
        Self::from_xyzw(s, 0.0, 0.0, c)
    }
    #[inline]
    pub fn from_rotation_y(a: f32) -> Self {
        let (s, c) = (a * 0.5).sin_cos();
        Self::from_xyzw(0.0, s, 0.0, c)
    }
    #[inline]
    pub fn from_rotation_z(a: f32) -> Self {
        let (s, c) = (a * 0.5).sin_cos();
        Self::from_xyzw(0.0, 0.0, s, c)
    }

    #[inline]
    fn as_vec4(self) -> Vec4 {
        Vec4::new(self.x, self.y, self.z, self.w)
    }
    #[inline]
    fn from_vec4(v: Vec4) -> Self {
        Self::from_xyzw(v.x, v.y, v.z, v.w)
    }

    pub fn normalize(self) -> Self {
        let v = self.as_vec4().normalize_or_zero();
        if v == Vec4::ZERO { Self::IDENTITY } else { Self::from_vec4(v) }
    }

    #[inline]
    pub fn conjugate(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, self.w)
    }

    #[inline]
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let q = Vec3::new(self.x, self.y, self.z);
        let t = q.cross(v) * 2.0;
        v + t * self.w + q.cross(t)
    }

    /// Normalized linear interpolation along the shortest arc. Good enough
    /// for animation keyframes, which are close together.
    pub fn nlerp(self, mut o: Self, t: f32) -> Self {
        if self.as_vec4().dot(o.as_vec4()) < 0.0 {
            o = Self::from_vec4(-o.as_vec4());
        }
        Self::from_vec4(self.as_vec4().lerp(o.as_vec4(), t)).normalize()
    }

    pub fn slerp(self, mut o: Self, t: f32) -> Self {
        let mut d = self.as_vec4().dot(o.as_vec4());
        if d < 0.0 {
            o = Self::from_vec4(-o.as_vec4());
            d = -d;
        }
        if d > 0.9995 {
            return self.nlerp(o, t);
        }
        let theta = d.acos();
        let s = theta.sin();
        let a = ((1.0 - t) * theta).sin() / s;
        let b = (t * theta).sin() / s;
        Self::from_vec4(self.as_vec4() * a + o.as_vec4() * b)
    }
}

impl Mul for Quat {
    type Output = Self;
    #[inline]
    fn mul(self, b: Self) -> Self {
        let a = self;
        Self::from_xyzw(
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        )
    }
}

impl Mul<Vec3> for Quat {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        self.rotate(v)
    }
}
