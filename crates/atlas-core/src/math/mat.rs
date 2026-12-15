use std::ops::Mul;

use super::{Quat, Vec3, Vec4};

/// Column-major 4x4 matrix. `cols[i]` is column i (std140/std430 compatible).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat4 {
    pub cols: [Vec4; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );

    #[inline]
    pub const fn from_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Self {
        Self { cols: [c0, c1, c2, c3] }
    }

    pub fn from_translation(t: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[3] = t.extend(1.0);
        m
    }

    pub fn from_scale(s: Vec3) -> Self {
        Self::from_cols(
            Vec4::new(s.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, s.y, 0.0, 0.0),
            Vec4::new(0.0, 0.0, s.z, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    pub fn from_quat(q: Quat) -> Self {
        Self::from_scale_rotation_translation(Vec3::ONE, q, Vec3::ZERO)
    }

    /// T * R * S, the glTF node transform.
    pub fn from_scale_rotation_translation(s: Vec3, q: Quat, t: Vec3) -> Self {
        let (x2, y2, z2) = (q.x + q.x, q.y + q.y, q.z + q.z);
        let (xx, xy, xz) = (q.x * x2, q.x * y2, q.x * z2);
        let (yy, yz, zz) = (q.y * y2, q.y * z2, q.z * z2);
        let (wx, wy, wz) = (q.w * x2, q.w * y2, q.w * z2);
        Self::from_cols(
            Vec4::new(1.0 - (yy + zz), xy + wz, xz - wy, 0.0) * s.x,
            Vec4::new(xy - wz, 1.0 - (xx + zz), yz + wx, 0.0) * s.y,
            Vec4::new(xz + wy, yz - wx, 1.0 - (xx + yy), 0.0) * s.z,
            t.extend(1.0),
        )
    }

    /// Right-handed view matrix looking along `dir`.
    pub fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Self {
        let f = dir.normalize_or_zero();
        let s = f.cross(up).normalize_or_zero();
        let u = s.cross(f);
        Self::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    /// Vulkan perspective: reverse-Z (near = 1, infinity = 0), infinite far
    /// plane, clip-space Y pointing down. Reverse-Z spreads float depth
    /// precision evenly, which open-world view distances need.
    pub fn perspective_infinite_reverse_z(fov_y: f32, aspect: f32, near: f32) -> Self {
        let f = 1.0 / (fov_y * 0.5).tan();
        Self::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, near, 0.0),
        )
    }

    /// Vulkan orthographic projection (depth 0..1 from near to far, Y down).
    pub fn orthographic_rh(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Self {
        let (rw, rh, rd) = (1.0 / (right - left), 1.0 / (top - bottom), 1.0 / (far - near));
        Self::from_cols(
            Vec4::new(2.0 * rw, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -2.0 * rh, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -rd, 0.0),
            Vec4::new(-(right + left) * rw, (top + bottom) * rh, -near * rd, 1.0),
        )
    }

    #[inline]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z + self.cols[3] * v.w
    }

    #[inline]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        self.mul_vec4(p.extend(1.0)).xyz()
    }

    #[inline]
    pub fn transform_vector3(&self, v: Vec3) -> Vec3 {
        self.mul_vec4(v.extend(0.0)).xyz()
    }

    #[inline]
    pub fn translation(&self) -> Vec3 {
        self.cols[3].xyz()
    }

    pub fn transpose(&self) -> Self {
        let c = &self.cols;
        Self::from_cols(
            Vec4::new(c[0].x, c[1].x, c[2].x, c[3].x),
            Vec4::new(c[0].y, c[1].y, c[2].y, c[3].y),
            Vec4::new(c[0].z, c[1].z, c[2].z, c[3].z),
            Vec4::new(c[0].w, c[1].w, c[2].w, c[3].w),
        )
    }

    /// General inverse. Returns identity for singular matrices.
    pub fn inverse(&self) -> Self {
        let m: [f32; 16] = unsafe { std::mem::transmute(*self) };
        let mut inv = [0.0f32; 16];
        inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
        inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
        inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
        inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
        inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
        inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
        inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
        inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
        inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
        inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
        inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
        inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
        inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
        inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
        inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
        inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
        let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        if det.abs() < 1e-20 {
            return Self::IDENTITY;
        }
        let r = 1.0 / det;
        for v in &mut inv {
            *v *= r;
        }
        unsafe { std::mem::transmute(inv) }
    }

    pub fn to_cols_array(&self) -> [f32; 16] {
        unsafe { std::mem::transmute(*self) }
    }

    pub fn from_cols_array(a: &[f32; 16]) -> Self {
        unsafe { std::mem::transmute(*a) }
    }

    /// Rotation part as a quaternion (columns are normalized first, so
    /// scale is ignored; shear is not supported).
    pub fn to_quat(&self) -> Quat {
        let c = |i: usize| Vec3::new(self.cols[i].x, self.cols[i].y, self.cols[i].z).normalize_or_zero();
        Quat::from_basis(c(0), c(1), c(2))
    }
}

impl Mul for Mat4 {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::from_cols(self.mul_vec4(o.cols[0]), self.mul_vec4(o.cols[1]), self.mul_vec4(o.cols[2]), self.mul_vec4(o.cols[3]))
    }
}

impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    #[inline]
    fn mul(self, v: Vec4) -> Vec4 {
        self.mul_vec4(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{PI, Quat};

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }

    #[test]
    fn srt_and_inverse() {
        let m = Mat4::from_scale_rotation_translation(Vec3::new(2.0, 3.0, 4.0), Quat::from_rotation_y(0.7), Vec3::new(1.0, -2.0, 5.0));
        let p = Vec3::new(0.3, 0.5, -0.9);
        assert!(close(m.inverse().transform_point3(m.transform_point3(p)), p));
        let q = Quat::from_rotation_y(PI / 2.0);
        assert!(close(q.rotate(Vec3::Z), Vec3::X));
        assert!(close(Mat4::from_quat(q).transform_vector3(Vec3::Z), Vec3::X));
    }

    #[test]
    fn reverse_z_depth() {
        let p = Mat4::perspective_infinite_reverse_z(1.0, 1.0, 0.1);
        let near = p.mul_vec4(Vec4::new(0.0, 0.0, -0.1, 1.0));
        let far = p.mul_vec4(Vec4::new(0.0, 0.0, -1000.0, 1.0));
        assert!((near.z / near.w - 1.0).abs() < 1e-6);
        assert!(far.z / far.w < 1e-3 && far.z / far.w > 0.0);
        // +Y in view space ends up at negative clip Y (Vulkan is Y-down).
        let up = p.mul_vec4(Vec4::new(0.0, 1.0, -1.0, 1.0));
        assert!(up.y < 0.0);
    }

    #[test]
    fn look_to() {
        let v = Mat4::look_to_rh(Vec3::new(0.0, 0.0, 5.0), -Vec3::Z, Vec3::Y);
        assert!(close(v.transform_point3(Vec3::ZERO), Vec3::new(0.0, 0.0, -5.0)));
    }
}
