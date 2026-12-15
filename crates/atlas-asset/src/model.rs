//! Cooked model format: what the engine loads at runtime.

use std::path::Path;

use atlas_core::math::{Mat4, Quat, Vec3};

use crate::bin::{ReadResult, Reader, Writer};

const MAGIC: &[u8; 4] = b"ATLM";
/// Bump whenever the format or the importer's output changes; old cooked
/// files are then re-cooked automatically.
pub const MODEL_VERSION: u32 = 2;

/// GPU vertex layout (36 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Linear RGBA, unorm8.
    pub color: [u8; 4],
}

#[derive(Clone, Debug)]
pub struct TextureData {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// sRGB-encoded RGBA8.
    pub rgba: Vec<u8>,
}

pub const MATERIAL_UNLIT: u32 = 1;

#[derive(Clone, Debug)]
pub struct MaterialData {
    /// Linear RGBA multiplier.
    pub base_color: [f32; 4],
    pub texture: Option<u32>,
    pub flags: u32,
}

/// Per-vertex skinning influences (up to four joints of the mesh's skin).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinVertex {
    /// Indices into [`SkinData::joints`].
    pub joints: [u16; 4],
    /// Normalized weights (sum to 1).
    pub weights: [f32; 4],
}

/// One glTF primitive: a single draw.
#[derive(Clone, Debug)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: u32,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Same length as `vertices` when the mesh is skinned, else empty.
    pub skin: Vec<SkinVertex>,
}

/// A skeleton binding: joint nodes and their inverse bind matrices.
#[derive(Clone, Debug, Default)]
pub struct SkinData {
    pub name: String,
    /// Node indices.
    pub joints: Vec<u32>,
    /// Model space → joint space at bind time, one per joint.
    pub inverse_bind: Vec<Mat4>,
}

#[derive(Clone, Debug)]
pub struct NodeData {
    pub name: String,
    /// Parents always come before children.
    pub parent: Option<u32>,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub meshes: Vec<u32>,
    /// Skin used by this node's meshes (they are then posed by joints and
    /// the node's own transform is ignored, as in glTF).
    pub skin: Option<u32>,
}

impl NodeData {
    pub fn local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelPath {
    Translation = 0,
    Rotation = 1,
    Scale = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Step = 0,
    Linear = 1,
}

#[derive(Clone, Debug)]
pub struct ChannelData {
    pub node: u32,
    pub path: ChannelPath,
    pub interpolation: Interpolation,
    pub times: Vec<f32>,
    /// xyz for translation/scale, xyzw for rotation.
    pub values: Vec<[f32; 4]>,
}

#[derive(Clone, Debug)]
pub struct AnimationData {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<ChannelData>,
}

/// A source file the cooked model was built from, for staleness checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dependency {
    pub path: String,
    pub modified_ns: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ModelData {
    pub dependencies: Vec<Dependency>,
    pub textures: Vec<TextureData>,
    pub materials: Vec<MaterialData>,
    pub meshes: Vec<MeshData>,
    pub nodes: Vec<NodeData>,
    pub animations: Vec<AnimationData>,
    pub skins: Vec<SkinData>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl ModelData {
    pub fn animation(&self, name: &str) -> Option<usize> {
        self.animations.iter().position(|a| a.name == name)
    }

    pub fn node(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.name == name)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.buf.extend_from_slice(MAGIC);
        w.u32(MODEL_VERSION);
        write_deps(&mut w, &self.dependencies);

        w.len(self.textures.len());
        for t in &self.textures {
            w.str(&t.name);
            w.u32(t.width);
            w.u32(t.height);
            w.bytes(&t.rgba);
        }
        w.len(self.materials.len());
        for m in &self.materials {
            w.f32s(&m.base_color);
            w.i32(m.texture.map_or(-1, |t| t as i32));
            w.u32(m.flags);
        }
        w.len(self.meshes.len());
        for m in &self.meshes {
            w.u32(m.material);
            w.f32s(&m.bounds_min.to_array());
            w.f32s(&m.bounds_max.to_array());
            w.len(m.vertices.len());
            for v in &m.vertices {
                w.f32s(&v.position);
                w.f32s(&v.normal);
                w.f32s(&v.uv);
                w.buf.extend_from_slice(&v.color);
            }
            w.len(m.indices.len());
            for &i in &m.indices {
                w.u32(i);
            }
            w.len(m.skin.len());
            for sv in &m.skin {
                for &j in &sv.joints {
                    w.u16(j);
                }
                w.f32s(&sv.weights);
            }
        }
        w.len(self.nodes.len());
        for n in &self.nodes {
            w.str(&n.name);
            w.i32(n.parent.map_or(-1, |p| p as i32));
            w.f32s(&n.translation.to_array());
            w.f32s(&[n.rotation.x, n.rotation.y, n.rotation.z, n.rotation.w]);
            w.f32s(&n.scale.to_array());
            w.len(n.meshes.len());
            for &m in &n.meshes {
                w.u32(m);
            }
            w.i32(n.skin.map_or(-1, |s| s as i32));
        }
        w.len(self.animations.len());
        for a in &self.animations {
            w.str(&a.name);
            w.f32(a.duration);
            w.len(a.channels.len());
            for c in &a.channels {
                w.u32(c.node);
                w.u8(c.path as u8);
                w.u8(c.interpolation as u8);
                w.len(c.times.len());
                w.f32s(&c.times);
                for v in &c.values {
                    w.f32s(v);
                }
            }
        }
        w.len(self.skins.len());
        for s in &self.skins {
            w.str(&s.name);
            w.len(s.joints.len());
            for (&j, ib) in s.joints.iter().zip(&s.inverse_bind) {
                w.u32(j);
                w.f32s(&ib.to_cols_array());
            }
        }
        w.f32s(&self.bounds_min.to_array());
        w.f32s(&self.bounds_max.to_array());
        w.buf
    }

    pub fn from_bytes(data: &[u8]) -> ReadResult<Self> {
        let mut r = Reader::new(data);
        let dependencies = read_header(&mut r)?;

        let mut m = ModelData { dependencies, ..Default::default() };
        for _ in 0..r.len(12)? {
            let name = r.str()?;
            let (width, height) = (r.u32()?, r.u32()?);
            let rgba = r.bytes()?.to_vec();
            if rgba.len() != width as usize * height as usize * 4 {
                return Err(format!("texture {name}: size mismatch"));
            }
            m.textures.push(TextureData { name, width, height, rgba });
        }
        for _ in 0..r.len(24)? {
            let base_color = r.f32_array()?;
            let tex = r.i32()?;
            let texture = if tex >= 0 { Some(tex as u32) } else { None };
            if texture.is_some_and(|t| t as usize >= m.textures.len()) {
                return Err("material texture index out of range".into());
            }
            m.materials.push(MaterialData { base_color, texture, flags: r.u32()? });
        }
        for _ in 0..r.len(36)? {
            let material = r.u32()?;
            if material as usize >= m.materials.len() {
                return Err("mesh material index out of range".into());
            }
            let bounds_min = Vec3::from_slice(&r.f32_array::<3>()?);
            let bounds_max = Vec3::from_slice(&r.f32_array::<3>()?);
            let nv = r.len(36)?;
            let mut vertices = Vec::with_capacity(nv);
            for _ in 0..nv {
                let position = r.f32_array()?;
                let normal = r.f32_array()?;
                let uv = r.f32_array()?;
                let color = [r.u8()?, r.u8()?, r.u8()?, r.u8()?];
                vertices.push(Vertex { position, normal, uv, color });
            }
            let ni = r.len(4)?;
            let mut indices = Vec::with_capacity(ni);
            for _ in 0..ni {
                let i = r.u32()?;
                if i as usize >= nv {
                    return Err("vertex index out of range".into());
                }
                indices.push(i);
            }
            let ns = r.len(24)?;
            if ns != 0 && ns != nv {
                return Err("skin vertex count mismatch".into());
            }
            let mut skin = Vec::with_capacity(ns);
            for _ in 0..ns {
                let joints = [r.u16()?, r.u16()?, r.u16()?, r.u16()?];
                skin.push(SkinVertex { joints, weights: r.f32_array()? });
            }
            m.meshes.push(MeshData { vertices, indices, material, bounds_min, bounds_max, skin });
        }
        for i in 0..r.len(48)? {
            let name = r.str()?;
            let p = r.i32()?;
            let parent = if p >= 0 { Some(p as u32) } else { None };
            if parent.is_some_and(|p| p as usize >= i) {
                return Err("node parent must precede child".into());
            }
            let translation = Vec3::from_slice(&r.f32_array::<3>()?);
            let [x, y, z, w] = r.f32_array()?;
            let scale = Vec3::from_slice(&r.f32_array::<3>()?);
            let mut meshes = Vec::new();
            for _ in 0..r.len(4)? {
                let mi = r.u32()?;
                if mi as usize >= m.meshes.len() {
                    return Err("node mesh index out of range".into());
                }
                meshes.push(mi);
            }
            let sk = r.i32()?;
            let skin = if sk >= 0 { Some(sk as u32) } else { None };
            m.nodes.push(NodeData { name, parent, translation, rotation: Quat::from_xyzw(x, y, z, w), scale, meshes, skin });
        }
        for _ in 0..r.len(12)? {
            let name = r.str()?;
            let duration = r.f32()?;
            let mut channels = Vec::new();
            for _ in 0..r.len(10)? {
                let node = r.u32()?;
                if node as usize >= m.nodes.len() {
                    return Err("channel node out of range".into());
                }
                let path = match r.u8()? {
                    0 => ChannelPath::Translation,
                    1 => ChannelPath::Rotation,
                    2 => ChannelPath::Scale,
                    p => return Err(format!("bad channel path {p}")),
                };
                let interpolation = if r.u8()? == 0 { Interpolation::Step } else { Interpolation::Linear };
                let n = r.len(20)?;
                let mut times = Vec::with_capacity(n);
                for _ in 0..n {
                    times.push(r.f32()?);
                }
                let mut values = Vec::with_capacity(n);
                for _ in 0..n {
                    values.push(r.f32_array()?);
                }
                channels.push(ChannelData { node, path, interpolation, times, values });
            }
            m.animations.push(AnimationData { name, duration, channels });
        }
        for _ in 0..r.len(8)? {
            let name = r.str()?;
            let mut s = SkinData { name, ..Default::default() };
            for _ in 0..r.len(68)? {
                let j = r.u32()?;
                if j as usize >= m.nodes.len() {
                    return Err("skin joint out of range".into());
                }
                s.joints.push(j);
                s.inverse_bind.push(Mat4::from_cols_array(&r.f32_array::<16>()?));
            }
            m.skins.push(s);
        }
        for n in &m.nodes {
            if n.skin.is_some_and(|s| s as usize >= m.skins.len()) {
                return Err("node skin out of range".into());
            }
        }
        for mesh in &m.meshes {
            if let Some(s) = mesh.skin.iter().flat_map(|v| v.joints).max()
                && m.skins.iter().all(|sk| (s as usize) >= sk.joints.len())
            {
                return Err("skin joint index out of range".into());
            }
        }
        m.bounds_min = Vec3::from_slice(&r.f32_array::<3>()?);
        m.bounds_max = Vec3::from_slice(&r.f32_array::<3>()?);
        Ok(m)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&data).map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn write_deps(w: &mut Writer, deps: &[Dependency]) {
    w.len(deps.len());
    for d in deps {
        w.str(&d.path);
        w.u64(d.modified_ns);
    }
}

fn read_header(r: &mut Reader<'_>) -> ReadResult<Vec<Dependency>> {
    let magic = [r.u8()?, r.u8()?, r.u8()?, r.u8()?];
    if &magic != MAGIC {
        return Err("not a cooked atlas model".into());
    }
    let v = r.u32()?;
    if v != MODEL_VERSION {
        return Err(format!("model version {v}, expected {MODEL_VERSION}"));
    }
    let mut deps = Vec::new();
    for _ in 0..r.len(12)? {
        deps.push(Dependency { path: r.str()?, modified_ns: r.u64()? });
    }
    Ok(deps)
}

/// Reads only the dependency list (cheap staleness check). `Err` if the
/// file is missing, corrupt or from another format version.
pub fn read_dependencies(path: &Path) -> Result<Vec<Dependency>, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    // Dependency lists are tiny; 64 KiB is plenty.
    let mut head = Vec::new();
    f.by_ref().take(64 * 1024).read_to_end(&mut head).map_err(|e| e.to_string())?;
    read_header(&mut Reader::new(&head))
}
