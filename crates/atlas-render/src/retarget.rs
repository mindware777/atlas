//! Animation retargeting between skeletons with different proportions,
//! rest poses and bone names (e.g. a UE mannequin clip onto a Mixamo or
//! 3ds Max Biped character).
//!
//! Per mapped bone the source's world-space rotation away from its rest
//! pose is transferred, after aligning each source rest bone direction
//! with the target's (so A-pose ↔ T-pose differences cancel out). The
//! root bone's translation is scaled by the hip-height ratio.

use atlas_core::math::{Quat, Vec3};

use crate::model::{Model, Pose};

struct Bone {
    src: usize,
    dst: usize,
    /// World rotation offset: target world = source world · `offset`.
    offset: Quat,
}

/// Root motion handling for [`Retarget::apply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootMotion {
    /// Keep the clip's horizontal hip movement.
    Keep,
    /// Pin the hips horizontally above the rest position (vertical motion
    /// such as bobbing or sitting down is kept).
    InPlace,
}

pub struct Retarget {
    bones: Vec<Bone>,
    /// Target node → index into `bones`.
    by_dst: Vec<Option<usize>>,
    /// Facing alignment applied to source world rotations/offsets.
    align: Quat,
    root: Option<(usize, usize)>,
    scale: f32,
    src_root_rest: Vec3,
    dst_root_rest: Vec3,
}

impl Retarget {
    /// `pairs` maps source node names to target node names; the first
    /// pair must be the root bone (hips/pelvis). Unknown names are skipped.
    /// `left_right` names the (source, target) left and right thigh bones,
    /// used to align which way each skeleton faces.
    pub fn new(src: &Model, dst: &Model, pairs: &[(&str, &str)], thighs: [(&str, &str); 2]) -> Self {
        let pos = |m: &Model, i: usize| m.bind_world(i).translation();
        let rot = |m: &Model, i: usize| m.bind_world(i).to_quat();
        let found: Vec<(usize, usize)> = pairs.iter().filter_map(|(s, d)| Some((src.node(s)?, dst.node(d)?))).collect();

        // Facing: rotate the source about Y so its left→right hip vector
        // matches the target's.
        let mut align = Quat::IDENTITY;
        if let (Some(sl), Some(sr), Some(dl), Some(dr)) = (src.node(thighs[0].0), src.node(thighs[1].0), dst.node(thighs[0].1), dst.node(thighs[1].1)) {
            let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z).normalize_or_zero();
            let a = flat(pos(src, sr) - pos(src, sl));
            let b = flat(pos(dst, dr) - pos(dst, dl));
            if a != Vec3::ZERO && b != Vec3::ZERO {
                align = Quat::from_rotation_arc(a, b);
            }
        }

        // First mapped descendant of a node, per skeleton (bone direction).
        let child_of = |m: &Model, i: usize, want: &dyn Fn(usize) -> bool| -> Option<usize> {
            (i + 1..m.nodes.len()).find(|&c| {
                let mut p = m.nodes[c].parent;
                while let Some(pp) = p {
                    if pp as usize == i {
                        return want(c);
                    }
                    p = m.nodes[pp as usize].parent;
                }
                false
            })
        };
        let mut bones = Vec::new();
        for (k, &(s, d)) in found.iter().enumerate() {
            // Use the first pair listed after this one whose bones descend
            // from both, so the directions compare like with like.
            let next = found[k + 1..].iter().find(|&&(cs, cd)| {
                child_of(src, s, &|c| c == cs).is_some() && child_of(dst, d, &|c| c == cd).is_some()
            });
            let mut fix = Quat::IDENTITY;
            if let Some(&(cs, cd)) = next {
                let ds = align.rotate((pos(src, cs) - pos(src, s)).normalize_or_zero());
                let dd = (pos(dst, cd) - pos(dst, d)).normalize_or_zero();
                if ds != Vec3::ZERO && dd != Vec3::ZERO {
                    fix = Quat::from_rotation_arc(dd, ds);
                }
            }
            // target world = (align · src_world) · src_rest⁻¹ · align⁻¹ · fix · dst_rest
            let src_rest = align * rot(src, s);
            let offset = src_rest.conjugate() * fix * rot(dst, d);
            bones.push(Bone { src: s, dst: d, offset });
        }
        let mut by_dst = vec![None; dst.nodes.len()];
        for (i, b) in bones.iter().enumerate() {
            by_dst[b.dst] = Some(i);
        }
        let root = found.first().copied();
        let (mut scale, mut src_root_rest, mut dst_root_rest) = (1.0, Vec3::ZERO, Vec3::ZERO);
        if let Some((s, d)) = root {
            src_root_rest = pos(src, s);
            dst_root_rest = pos(dst, d);
            // Hip height above the lowest bind-pose node approximates leg length.
            let floor = |m: &Model| (0..m.nodes.len()).map(|i| pos(m, i).y).fold(f32::MAX, f32::min);
            let hs = src_root_rest.y - floor(src);
            let hd = dst_root_rest.y - floor(dst);
            if hs > 1e-4 && hd > 1e-4 {
                scale = hd / hs;
            }
        }
        Self { bones, by_dst, align, root, scale, src_root_rest, dst_root_rest }
    }

    /// Number of bones that matched by name.
    pub fn mapped(&self) -> usize {
        self.bones.len()
    }

    /// Writes the target pose (local transforms and world matrices) from a
    /// source pose whose world matrices are up to date.
    pub fn apply(&self, src: &Pose, dst_model: &Model, dst: &mut Pose, root_motion: RootMotion) {
        let n = dst_model.nodes.len();
        let mut world_rot: Vec<Quat> = Vec::with_capacity(n);
        for i in 0..n {
            let parent = dst_model.nodes[i].parent.map(|p| p as usize);
            let parent_rot = parent.map_or(Quat::IDENTITY, |p| world_rot[p]);
            let w = match self.by_dst[i] {
                Some(b) => {
                    let bone = &self.bones[b];
                    let w = self.align * src.world[bone.src].to_quat() * bone.offset;
                    dst.local[i].rotation = (parent_rot.conjugate() * w).normalize();
                    w
                }
                None => (parent_rot * dst.local[i].rotation).normalize(),
            };
            world_rot.push(w);
        }
        if let Some((s, d)) = self.root {
            let delta = self.align.rotate(src.world[s].translation() - self.src_root_rest) * self.scale;
            let mut target = self.dst_root_rest + delta;
            if root_motion == RootMotion::InPlace {
                target.x = self.dst_root_rest.x;
                target.z = self.dst_root_rest.z;
            }
            // Into the parent's space (ancestors of the root keep their pose).
            if let Some(p) = dst_model.nodes[d].parent {
                dst.update_world(dst_model);
                let inv = dst.world[p as usize].inverse();
                dst.local[d].translation = inv.transform_point3(target);
            } else {
                dst.local[d].translation = target;
            }
        }
        dst.update_world(dst_model);
    }
}
