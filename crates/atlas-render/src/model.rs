//! Loaded models (GPU mesh handles + node hierarchy) and animation poses.

use atlas_asset::{AnimationData, ChannelPath, Interpolation, NodeData, SkinData, SkinVertex, Vertex};
use atlas_core::math::{Mat4, Quat, Vec3};

/// Index into the renderer's mesh table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshId(pub u32);

/// Index into the renderer's material table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialId(pub u32);

/// A model resident on the GPU. Cheap to keep around; drawing it many
/// times becomes instanced draws.
pub struct Model {
    pub name: String,
    /// One entry per cooked mesh (glTF primitive).
    pub parts: Vec<(MeshId, MaterialId)>,
    pub nodes: Vec<NodeData>,
    pub animations: Vec<AnimationData>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub skins: Vec<SkinData>,
    /// Node world matrices in the bind pose.
    pub(crate) bind_world: Vec<Mat4>,
    /// CPU copies of skinned meshes, indexed like `parts` (None = rigid).
    pub(crate) skinned: Vec<Option<SkinnedSource>>,
}

pub(crate) struct SkinnedSource {
    pub vertices: Vec<Vertex>,
    pub skin: Vec<SkinVertex>,
    pub indices: Vec<u32>,
}

impl Model {
    pub fn animation(&self, name: &str) -> Option<usize> {
        self.animations.iter().position(|a| a.name == name)
    }

    pub fn node(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.name == name)
    }

    /// True if any mesh is deformed by a skin (draw it with
    /// [`Renderer::draw_skinned`](crate::Renderer::draw_skinned)).
    pub fn is_skinned(&self) -> bool {
        self.skinned.iter().any(Option::is_some)
    }

    /// Bind-pose world matrix of a node (model space).
    pub fn bind_world(&self, node: usize) -> Mat4 {
        self.bind_world[node]
    }

    pub fn size(&self) -> Vec3 {
        self.bounds_max - self.bounds_min
    }

    pub(crate) fn compute_bind_world(nodes: &[NodeData]) -> Vec<Mat4> {
        let mut world: Vec<Mat4> = Vec::with_capacity(nodes.len());
        for n in nodes {
            let local = n.local_matrix();
            world.push(match n.parent {
                Some(p) => world[p as usize] * local,
                None => local,
            });
        }
        world
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trs {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Trs {
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    pub fn lerp(&self, o: &Trs, t: f32) -> Trs {
        Trs {
            translation: self.translation.lerp(o.translation, t),
            rotation: self.rotation.nlerp(o.rotation, t),
            scale: self.scale.lerp(o.scale, t),
        }
    }
}

/// Local and world transforms of every node of one model instance.
#[derive(Clone, Debug)]
pub struct Pose {
    pub local: Vec<Trs>,
    pub world: Vec<Mat4>,
}

impl Pose {
    pub fn new(model: &Model) -> Self {
        let mut p = Self { local: Vec::new(), world: model.bind_world.clone() };
        p.reset(model);
        p
    }

    /// Back to the bind pose (local transforms only).
    pub fn reset(&mut self, model: &Model) {
        self.local.clear();
        self.local.extend(model.nodes.iter().map(|n| Trs { translation: n.translation, rotation: n.rotation, scale: n.scale }));
    }

    /// Overwrites the animated channels with `anim` at `time` seconds.
    pub fn sample(&mut self, model: &Model, anim: usize, time: f32, looping: bool) {
        let a = &model.animations[anim];
        let t = if a.duration <= 0.0 {
            0.0
        } else if looping {
            time.rem_euclid(a.duration)
        } else {
            time.clamp(0.0, a.duration)
        };
        for ch in &a.channels {
            let v = sample_channel(&ch.times, &ch.values, ch.interpolation, ch.path, t);
            let trs = &mut self.local[ch.node as usize];
            match ch.path {
                ChannelPath::Translation => trs.translation = Vec3::new(v[0], v[1], v[2]),
                ChannelPath::Rotation => trs.rotation = Quat::from_xyzw(v[0], v[1], v[2], v[3]),
                ChannelPath::Scale => trs.scale = Vec3::new(v[0], v[1], v[2]),
            }
        }
    }

    /// `self = lerp(from, self, t)`: crossfade from another pose.
    pub fn blend_from(&mut self, from: &Pose, t: f32) {
        for (dst, src) in self.local.iter_mut().zip(&from.local) {
            *dst = src.lerp(dst, t);
        }
    }

    /// Recomputes world matrices from local transforms.
    pub fn update_world(&mut self, model: &Model) {
        self.world.resize(model.nodes.len(), Mat4::IDENTITY);
        for (i, n) in model.nodes.iter().enumerate() {
            let local = self.local[i].matrix();
            self.world[i] = match n.parent {
                Some(p) => self.world[p as usize] * local,
                None => local,
            };
        }
    }
}

fn sample_channel(times: &[f32], values: &[[f32; 4]], interp: Interpolation, path: ChannelPath, t: f32) -> [f32; 4] {
    let n = times.len();
    if n == 1 || t <= times[0] {
        return values[0];
    }
    if t >= times[n - 1] {
        return values[n - 1];
    }
    let i = times.partition_point(|&k| k <= t) - 1;
    if interp == Interpolation::Step {
        return values[i];
    }
    let span = times[i + 1] - times[i];
    let f = if span > 0.0 { (t - times[i]) / span } else { 0.0 };
    let (a, b) = (values[i], values[i + 1]);
    if path == ChannelPath::Rotation {
        let q = Quat::from_xyzw(a[0], a[1], a[2], a[3]).nlerp(Quat::from_xyzw(b[0], b[1], b[2], b[3]), f);
        [q.x, q.y, q.z, q.w]
    } else {
        [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, 0.0]
    }
}
