use std::ops::{Add, AddAssign, Sub, SubAssign};

use super::Vec3;

/// Double-precision world position. Open worlds span many kilometres; f32
/// loses millimetre precision around 8 km from the origin, so absolute
/// positions are stored as f64 and converted to camera-relative f32 only
/// when rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl DVec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn from_vec3(v: Vec3) -> Self {
        Self::new(v.x as f64, v.y as f64, v.z as f64)
    }
    /// Lossy: only use for offsets/relative positions.
    #[inline]
    pub fn as_vec3(self) -> Vec3 {
        Vec3::new(self.x as f32, self.y as f32, self.z as f32)
    }
    #[inline]
    pub fn distance(self, o: Self) -> f64 {
        let (dx, dy, dz) = (self.x - o.x, self.y - o.y, self.z - o.z);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

impl Add<Vec3> for DVec3 {
    type Output = Self;
    #[inline]
    fn add(self, v: Vec3) -> Self {
        Self::new(self.x + v.x as f64, self.y + v.y as f64, self.z + v.z as f64)
    }
}
impl AddAssign<Vec3> for DVec3 {
    #[inline]
    fn add_assign(&mut self, v: Vec3) {
        *self = *self + v;
    }
}
impl Sub<Vec3> for DVec3 {
    type Output = Self;
    #[inline]
    fn sub(self, v: Vec3) -> Self {
        Self::new(self.x - v.x as f64, self.y - v.y as f64, self.z - v.z as f64)
    }
}
impl SubAssign<Vec3> for DVec3 {
    #[inline]
    fn sub_assign(&mut self, v: Vec3) {
        *self = *self - v;
    }
}
/// Difference of two world positions, as a (small) f32 offset.
impl Sub for DVec3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, o: Self) -> Vec3 {
        Vec3::new((self.x - o.x) as f32, (self.y - o.y) as f32, (self.z - o.z) as f32)
    }
}
