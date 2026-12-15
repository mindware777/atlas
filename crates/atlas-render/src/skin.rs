//! CPU skinning: skinned meshes are deformed on the CPU each frame and
//! streamed into per-frame vertex ranges (one per frame in flight, so the
//! GPU never reads a range while it is being rewritten).

use atlas_asset::Vertex;
use atlas_core::math::{DVec3, Mat4, Vec3};

use crate::model::{MaterialId, MeshId, Model, Pose};
use crate::{DrawItem, DrawParams, FRAMES_IN_FLIGHT, Renderer, Result};

struct Part {
    /// Index into `Model::parts`.
    part: usize,
    skin: usize,
    material: MaterialId,
    meshes: [MeshId; FRAMES_IN_FLIGHT],
}

/// Per-character GPU state for drawing a skinned [`Model`].
pub struct SkinnedInstance {
    parts: Vec<Part>,
    joints: Vec<Mat4>,
    scratch: Vec<Vertex>,
}

impl Renderer {
    /// Allocates the dynamic vertex ranges for one character.
    pub fn create_skinned(&mut self, model: &Model) -> Result<SkinnedInstance> {
        let mut parts = Vec::new();
        let center = (model.bounds_min + model.bounds_max) * 0.5;
        let radius = (model.bounds_max - model.bounds_min).length() * 0.75;
        for node in &model.nodes {
            let Some(skin) = node.skin else { continue };
            for &mi in &node.meshes {
                let mi = mi as usize;
                let Some(src) = &model.skinned[mi] else { continue };
                let mut meshes = [MeshId(0); FRAMES_IN_FLIGHT];
                for m in &mut meshes {
                    *m = self.create_mesh(&src.vertices, &src.indices)?;
                    // Posed vertices leave the bind-pose bounds: cull by the model's.
                    self.set_mesh_bounds(*m, center, radius);
                }
                parts.push(Part { part: mi, skin: skin as usize, material: model.parts[mi].1, meshes });
            }
        }
        Ok(SkinnedInstance { parts, joints: Vec::new(), scratch: Vec::new() })
    }

    /// Frees the instance's vertex ranges (deferred past frames in flight).
    pub fn destroy_skinned(&mut self, inst: SkinnedInstance) {
        for p in inst.parts {
            for m in p.meshes {
                self.destroy_mesh(m);
            }
        }
    }

    /// Deforms and draws a skinned model in `pose`. Rigid meshes of the
    /// model follow their nodes as in [`Renderer::draw_model`].
    pub fn draw_skinned(&mut self, model: &Model, inst: &mut SkinnedInstance, pose: &Pose, origin: DVec3, matrix: Mat4, params: DrawParams) -> Result<()> {
        for (i, node) in model.nodes.iter().enumerate() {
            for &mi in &node.meshes {
                if model.skinned[mi as usize].is_none() || node.skin.is_none() {
                    let (mesh, material) = model.parts[mi as usize];
                    self.draws.push(DrawItem { mesh, material, origin, matrix: matrix * pose.world[i], params });
                }
            }
        }
        let slot = self.frame_index;
        for p in &inst.parts {
            let skin = &model.skins[p.skin];
            inst.joints.clear();
            inst.joints.extend(skin.joints.iter().zip(&skin.inverse_bind).map(|(&j, ib)| pose.world[j as usize] * *ib));
            let src = model.skinned[p.part].as_ref().expect("skinned part");
            deform(&src.vertices, &src.skin, &inst.joints, &mut inst.scratch);
            self.update_mesh_vertices(p.meshes[slot], &inst.scratch)?;
            self.draws.push(DrawItem { mesh: p.meshes[slot], material: p.material, origin, matrix, params });
        }
        Ok(())
    }
}

fn deform(src: &[Vertex], skin: &[atlas_asset::SkinVertex], joints: &[Mat4], out: &mut Vec<Vertex>) {
    out.clear();
    out.reserve(src.len());
    for (v, s) in src.iter().zip(skin) {
        // Blend matrices (linear blend skinning).
        let mut m = [0f32; 12];
        for k in 0..4 {
            let w = s.weights[k];
            if w == 0.0 {
                continue;
            }
            let j = &joints[s.joints[k] as usize];
            for c in 0..4 {
                m[c * 3] += j.cols[c].x * w;
                m[c * 3 + 1] += j.cols[c].y * w;
                m[c * 3 + 2] += j.cols[c].z * w;
            }
        }
        let [px, py, pz] = v.position;
        let [nx, ny, nz] = v.normal;
        let p = [
            m[0] * px + m[3] * py + m[6] * pz + m[9],
            m[1] * px + m[4] * py + m[7] * pz + m[10],
            m[2] * px + m[5] * py + m[8] * pz + m[11],
        ];
        let n = Vec3::new(m[0] * nx + m[3] * ny + m[6] * nz, m[1] * nx + m[4] * ny + m[7] * nz, m[2] * nx + m[5] * ny + m[8] * nz).normalize_or_zero();
        out.push(Vertex { position: p, normal: n.to_array(), uv: v.uv, color: v.color });
    }
}
