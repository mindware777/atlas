use std::ops::{Add, AddAssign, Div, DivAssign, Index, Mul, MulAssign, Neg, Sub, SubAssign};

macro_rules! impl_vec {
    ($V:ident { $($f:ident),+ }, $n:literal) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        #[repr(C)]
        pub struct $V { $(pub $f: f32),+ }

        impl $V {
            pub const ZERO: Self = Self { $($f: 0.0),+ };
            pub const ONE: Self = Self { $($f: 1.0),+ };

            #[inline] pub const fn new($($f: f32),+) -> Self { Self { $($f),+ } }
            #[inline] pub const fn splat(v: f32) -> Self { Self { $($f: v),+ } }
            #[inline] pub fn dot(self, o: Self) -> f32 { 0.0 $(+ self.$f * o.$f)+ }
            #[inline] pub fn length_squared(self) -> f32 { self.dot(self) }
            #[inline] pub fn length(self) -> f32 { self.dot(self).sqrt() }
            #[inline] pub fn distance(self, o: Self) -> f32 { (self - o).length() }
            /// Returns zero for (near-)zero vectors instead of NaN.
            #[inline] pub fn normalize_or_zero(self) -> Self {
                let l = self.length();
                if l > 1e-12 { self / l } else { Self::ZERO }
            }
            #[inline] pub fn lerp(self, o: Self, t: f32) -> Self { self + (o - self) * t }
            #[inline] pub fn min(self, o: Self) -> Self { Self { $($f: self.$f.min(o.$f)),+ } }
            #[inline] pub fn max(self, o: Self) -> Self { Self { $($f: self.$f.max(o.$f)),+ } }
            #[inline] pub fn abs(self) -> Self { Self { $($f: self.$f.abs()),+ } }
            #[inline] pub fn to_array(self) -> [f32; $n] { [$(self.$f),+] }
            #[inline] pub fn from_slice(s: &[f32]) -> Self {
                let mut it = s.iter().copied();
                Self { $($f: it.next().unwrap_or(0.0)),+ }
            }
        }

        impl Add for $V { type Output = Self; #[inline] fn add(self, o: Self) -> Self { Self { $($f: self.$f + o.$f),+ } } }
        impl Sub for $V { type Output = Self; #[inline] fn sub(self, o: Self) -> Self { Self { $($f: self.$f - o.$f),+ } } }
        impl Mul for $V { type Output = Self; #[inline] fn mul(self, o: Self) -> Self { Self { $($f: self.$f * o.$f),+ } } }
        impl Mul<f32> for $V { type Output = Self; #[inline] fn mul(self, s: f32) -> Self { Self { $($f: self.$f * s),+ } } }
        impl Mul<$V> for f32 { type Output = $V; #[inline] fn mul(self, v: $V) -> $V { v * self } }
        impl Div<f32> for $V { type Output = Self; #[inline] fn div(self, s: f32) -> Self { Self { $($f: self.$f / s),+ } } }
        impl Neg for $V { type Output = Self; #[inline] fn neg(self) -> Self { Self { $($f: -self.$f),+ } } }
        impl AddAssign for $V { #[inline] fn add_assign(&mut self, o: Self) { *self = *self + o; } }
        impl SubAssign for $V { #[inline] fn sub_assign(&mut self, o: Self) { *self = *self - o; } }
        impl MulAssign<f32> for $V { #[inline] fn mul_assign(&mut self, s: f32) { *self = *self * s; } }
        impl DivAssign<f32> for $V { #[inline] fn div_assign(&mut self, s: f32) { *self = *self / s; } }
        impl Index<usize> for $V {
            type Output = f32;
            #[inline] fn index(&self, i: usize) -> &f32 {
                let a: &[f32; $n] = unsafe { &*(self as *const Self as *const [f32; $n]) };
                &a[i]
            }
        }
    };
}

impl_vec!(Vec2 { x, y }, 2);
impl_vec!(Vec3 { x, y, z }, 3);
impl_vec!(Vec4 { x, y, z, w }, 4);

impl Vec2 {
    #[inline]
    pub fn perp(self) -> Self {
        Self::new(-self.y, self.x)
    }
    /// Rotates counter-clockwise (in the XY plane) by `angle` radians.
    #[inline]
    pub fn rotate(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c)
    }
}

impl Vec3 {
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline]
    pub fn extend(self, w: f32) -> Vec4 {
        Vec4::new(self.x, self.y, self.z, w)
    }
    /// Drops Y: (x, z) as a 2D vector on the ground plane.
    #[inline]
    pub fn xz(self) -> Vec2 {
        Vec2::new(self.x, self.z)
    }
}

impl Vec4 {
    #[inline]
    pub fn xyz(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }
}
