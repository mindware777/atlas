//! CPU-side mesh building for procedural geometry: far-LOD proxies,
//! generated structures, debug shapes. Front faces are counter-clockwise
//! (seen from outside), matching the renderer.

use atlas_asset::Vertex;
use atlas_core::math::{Quat, Vec3};

#[derive(Default, Clone)]
pub struct MeshBuilder {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

fn rgba(c: [f32; 3]) -> [u8; 4] {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [q(c[0]), q(c[1]), q(c[2]), 255]
}

impl MeshBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    pub fn vertex(&mut self, p: Vec3, n: Vec3, color: [f32; 3]) -> u32 {
        self.vertices.push(Vertex { position: p.to_array(), normal: n.to_array(), uv: [0.0; 2], color: rgba(color) });
        self.vertices.len() as u32 - 1
    }

    /// A flat quad centered at `c`, spanned by half-axes `u` and `v`; its
    /// front faces `u × v`.
    pub fn quad(&mut self, c: Vec3, u: Vec3, v: Vec3, color: [f32; 3]) {
        let n = u.cross(v).normalize_or_zero();
        let a = self.vertex(c - u - v, n, color);
        let b = self.vertex(c + u - v, n, color);
        let d = self.vertex(c + u + v, n, color);
        let e = self.vertex(c - u + v, n, color);
        self.indices.extend_from_slice(&[a, b, d, a, d, e]);
    }

    /// An oriented box. `center` is the box center, `half` its half size
    /// before rotating by `yaw` around +Y.
    pub fn cuboid(&mut self, center: Vec3, half: Vec3, yaw: f32, color: [f32; 3]) {
        self.cuboid_faces(center, half, yaw, color, true);
    }

    /// Like [`cuboid`](Self::cuboid) but without the bottom face (things
    /// standing on the ground).
    pub fn cuboid_on_ground(&mut self, center: Vec3, half: Vec3, yaw: f32, color: [f32; 3]) {
        self.cuboid_faces(center, half, yaw, color, false);
    }

    fn cuboid_faces(&mut self, center: Vec3, half: Vec3, yaw: f32, color: [f32; 3], bottom: bool) {
        let r = Quat::from_rotation_y(yaw);
        let (x, y, z) = (r.rotate(Vec3::X) * half.x, Vec3::Y * half.y, r.rotate(Vec3::Z) * half.z);
        self.quad(center + x, -z, y, color); // +X
        self.quad(center - x, z, y, color); // -X
        self.quad(center + z, x, y, color); // +Z
        self.quad(center - z, -x, y, color); // -Z
        self.quad(center + y, z, x, color); // +Y
        if bottom {
            self.quad(center - y, x, z, color); // -Y
        }
    }

    /// An open cone (no base) standing on `base`.
    pub fn cone(&mut self, base: Vec3, radius: f32, height: f32, sides: u32, color: [f32; 3]) {
        let tip = base + Vec3::Y * height;
        let slope = radius / height;
        for i in 0..sides {
            let a0 = i as f32 / sides as f32 * std::f32::consts::TAU;
            let a1 = (i + 1) as f32 / sides as f32 * std::f32::consts::TAU;
            let p = |a: f32| base + Vec3::new(a.sin() * radius, 0.0, a.cos() * radius);
            let n = |a: f32| Vec3::new(a.sin(), slope, a.cos()).normalize_or_zero();
            let am = (a0 + a1) * 0.5;
            let v0 = self.vertex(p(a0), n(a0), color);
            let v1 = self.vertex(p(a1), n(a1), color);
            let v2 = self.vertex(tip, n(am), color);
            self.indices.extend_from_slice(&[v0, v1, v2]);
        }
    }

    pub fn append(&mut self, other: &MeshBuilder) {
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&other.vertices);
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every triangle's winding must agree with its stored normal.
    fn check_winding(m: &MeshBuilder) {
        for t in m.indices.chunks(3) {
            let p = |i: u32| Vec3::from_slice(&m.vertices[i as usize].position);
            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
            let face = (b - a).cross(c - a);
            let n = Vec3::from_slice(&m.vertices[t[0] as usize].normal);
            assert!(face.dot(n) > 0.0, "triangle {t:?} is wound against its normal");
        }
    }

    #[test]
    fn shapes_are_wound_outward() {
        let mut m = MeshBuilder::new();
        m.cuboid(Vec3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 2.0, 0.5), 0.7, [1.0; 3]);
        m.cone(Vec3::ZERO, 1.0, 3.0, 6, [1.0; 3]);
        check_winding(&m);
        assert_eq!(m.indices.len(), 6 * 6 + 6 * 3);
    }
}

// ---------------------------------------------------------------------------
// Static mesh baking

use atlas_asset::ModelData;
use atlas_core::math::Mat4;
use atlas_render::{MaterialId, MeshId, Model, Renderer};

struct BakePart {
    material: MaterialId,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    /// Node world matrix in the bind pose.
    world: Mat4,
}

/// A CPU copy of a loaded model, so worker threads can merge many
/// placed copies of it into one mesh (see [`MeshBaker`]).
pub struct BakeSource {
    parts: Vec<BakePart>,
}

impl BakeSource {
    /// `model` must be the GPU model loaded from `data`.
    pub fn new(data: &ModelData, model: &Model) -> Self {
        let mut world: Vec<Mat4> = Vec::with_capacity(data.nodes.len());
        let mut parts = Vec::new();
        for n in &data.nodes {
            let w = match n.parent {
                Some(p) => world[p as usize] * n.local_matrix(),
                None => n.local_matrix(),
            };
            world.push(w);
            for &mi in &n.meshes {
                let m = &data.meshes[mi as usize];
                parts.push(BakePart { material: model.parts[mi as usize].1, vertices: m.vertices.clone(), indices: m.indices.clone(), world: w });
            }
        }
        Self { parts }
    }

    pub fn vertex_count(&self) -> usize {
        self.parts.iter().map(|p| p.vertices.len()).sum()
    }
}

/// Merges transformed copies of models into one mesh per material: a whole
/// city block becomes a handful of draws. Runs anywhere; only
/// [`upload`](Self::upload) needs the renderer.
#[derive(Default)]
pub struct MeshBaker {
    pub groups: Vec<(MaterialId, MeshBuilder)>,
}

impl MeshBaker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.iter().all(|g| g.1.is_empty())
    }

    pub fn vertex_count(&self) -> usize {
        self.groups.iter().map(|g| g.1.vertices.len()).sum()
    }

    fn group(&mut self, material: MaterialId) -> &mut MeshBuilder {
        let i = match self.groups.iter().position(|g| g.0 == material) {
            Some(i) => i,
            None => {
                self.groups.push((material, MeshBuilder::new()));
                self.groups.len() - 1
            }
        };
        &mut self.groups[i].1
    }

    /// Adds `src` transformed by `matrix` (relative to the bake origin),
    /// with its vertex colors multiplied by `tint`.
    pub fn add(&mut self, src: &BakeSource, matrix: Mat4, tint: [f32; 3]) {
        for part in &src.parts {
            let m = matrix * part.world;
            let out = self.group(part.material);
            let base = out.vertices.len() as u32;
            out.vertices.extend(part.vertices.iter().map(|v| {
                let p = m.transform_point3(Vec3::from_slice(&v.position));
                let n = m.transform_vector3(Vec3::from_slice(&v.normal)).normalize_or_zero();
                let c = |i: usize| (v.color[i] as f32 * tint[i]).clamp(0.0, 255.0) as u8;
                Vertex { position: p.to_array(), normal: n.to_array(), uv: v.uv, color: [c(0), c(1), c(2), v.color[3]] }
            }));
            out.indices.extend(part.indices.iter().map(|i| i + base));
        }
    }

    /// Creates the GPU meshes.
    pub fn upload(&self, renderer: &mut Renderer) -> Result<Vec<(MeshId, MaterialId)>, String> {
        let mut out = Vec::new();
        for (material, b) in &self.groups {
            if !b.is_empty() {
                out.push((renderer.create_mesh(&b.vertices, &b.indices).map_err(|e| e.to_string())?, *material));
            }
        }
        Ok(out)
    }
}
