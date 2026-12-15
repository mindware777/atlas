//! glTF 2.0 importer (`.glb` and `.gltf`) → [`ModelData`].
//!
//! Supported: triangle primitives, POSITION/NORMAL/TEXCOORD_0/COLOR_0,
//! JOINTS_0/WEIGHTS_0 skins, base color factor + texture (PNG or baseline
//! JPEG), KHR_materials_unlit, node TRS or matrix transforms, TRS
//! animations (STEP/LINEAR; CUBICSPLINE is reduced to linear).
//! Not supported yet: morph targets, sparse accessors.

use std::collections::HashMap;
use std::path::Path;

use atlas_core::math::{Mat4, Quat, Vec3, Vec4};
use atlas_core::warn;

use crate::json::Json;
use crate::model::*;
use crate::{jpeg, png};

/// Imports a file from disk. External buffers and images are read relative
/// to it and recorded (with modification times) as dependencies.
pub fn import(path: &Path) -> Result<ModelData, String> {
    let file = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base_dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut deps = vec![dependency(path)?];
    let mut model = import_with(&file, &mut |uri| {
        let p = base_dir.join(uri);
        deps.push(dependency(&p)?);
        std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
    })?;
    model.dependencies = deps;
    Ok(model)
}

/// Imports glTF/GLB bytes. `load` resolves a relative URI (already
/// percent-decoded, `/`-separated, relative to the file) to its bytes —
/// from disk, a virtual file system, a pack... Dependencies are left empty.
pub fn import_with(file: &[u8], load: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>) -> Result<ModelData, String> {
    let (json_text, glb_bin) = if file.starts_with(b"glTF") {
        parse_glb(file)?
    } else {
        (std::str::from_utf8(file).map_err(|_| "glTF JSON is not UTF-8")?, None)
    };
    let json = Json::parse(json_text).map_err(|e| e.to_string())?;
    let version = json.get("asset").get("version").as_str().unwrap_or("");
    if !version.starts_with("2.") {
        return Err(format!("unsupported glTF version {version:?}"));
    }

    let mut buffers = Vec::new();
    for (i, b) in json.get("buffers").as_array().iter().enumerate() {
        let data = match b.get("uri").as_str() {
            None => glb_bin.ok_or(format!("buffer {i} has no uri and there is no GLB chunk"))?.to_vec(),
            Some(uri) if uri.starts_with("data:") => {
                let (_, b64) = uri.split_once(";base64,").ok_or("unsupported data URI")?;
                base64_decode(b64)?
            }
            Some(uri) => load(&decode_uri(uri))?,
        };
        buffers.push(data);
    }

    let mut imp = Importer { json: &json, buffers, load, model: ModelData::default(), image_map: HashMap::new() };
    imp.import()?;
    Ok(imp.model)
}

fn parse_glb(file: &[u8]) -> Result<(&str, Option<&[u8]>), String> {
    let u32_at = |o: usize| -> Result<u32, String> {
        file.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or("truncated GLB".into())
    };
    if u32_at(4)? != 2 {
        return Err("unsupported GLB version".into());
    }
    let total = (u32_at(8)? as usize).min(file.len());
    let mut pos = 12;
    let (mut json, mut bin) = (None, None);
    while pos + 8 <= total {
        let len = u32_at(pos)? as usize;
        let kind = u32_at(pos + 4)?;
        let body = file.get(pos + 8..pos + 8 + len).ok_or("truncated GLB chunk")?;
        match kind {
            0x4E4F_534A => json = Some(std::str::from_utf8(body).map_err(|_| "GLB JSON is not UTF-8")?),
            0x004E_4942 => bin = Some(body),
            _ => {}
        }
        pos += 8 + len.next_multiple_of(4);
    }
    Ok((json.ok_or("GLB has no JSON chunk")?, bin))
}

fn dependency(path: &Path) -> Result<Dependency, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64);
    Ok(Dependency { path: path.to_string_lossy().into_owned(), modified_ns })
}

/// Decodes `%XX` escapes in relative URIs.
fn decode_uri(uri: &str) -> String {
    let b = uri.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some(v) = b.get(i + 1..i + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok())
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut n) = (0u32, 0);
    for &c in s.as_bytes() {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | val(c).ok_or("invalid base64")?;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((acc >> n) as u8);
        }
    }
    Ok(out)
}

struct Importer<'a> {
    json: &'a Json,
    buffers: Vec<Vec<u8>>,
    load: &'a mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    model: ModelData,
    /// glTF image index → our texture index.
    image_map: HashMap<usize, u32>,
}

impl Importer<'_> {
    fn import(&mut self) -> Result<(), String> {
        let json = self.json;

        // Materials (plus a default for primitives without one).
        for (i, m) in json.get("materials").as_array().iter().enumerate() {
            let pbr = m.get("pbrMetallicRoughness");
            let base_color = pbr.get("baseColorFactor").as_f32_array::<4>().unwrap_or([1.0; 4]);
            let texture = match pbr.get("baseColorTexture").get("index").as_usize() {
                Some(t) => {
                    let image = json.get("textures").at(t).get("source").as_usize();
                    match image {
                        Some(img) => Some(self.image(img).map_err(|e| format!("material {i}: {e}"))?),
                        None => None,
                    }
                }
                None => None,
            };
            let unlit = !m.get("extensions").get("KHR_materials_unlit").is_null();
            self.model.materials.push(MaterialData { base_color, texture, flags: if unlit { MATERIAL_UNLIT } else { 0 } });
        }
        let default_material = self.model.materials.len() as u32;
        self.model.materials.push(MaterialData { base_color: [0.8, 0.8, 0.8, 1.0], texture: None, flags: 0 });

        // Meshes: one MeshData per triangle primitive.
        let mut mesh_map: Vec<Vec<u32>> = Vec::new();
        for (mi, mesh) in json.get("meshes").as_array().iter().enumerate() {
            let mut ours = Vec::new();
            for (pi, prim) in mesh.get("primitives").as_array().iter().enumerate() {
                let mode = prim.get("mode").as_usize().unwrap_or(4);
                if mode != 4 {
                    warn!("mesh {mi} primitive {pi}: mode {mode} is not triangles, skipped");
                    continue;
                }
                let data = self.primitive(prim, default_material).map_err(|e| format!("mesh {mi} primitive {pi}: {e}"))?;
                ours.push(self.model.meshes.len() as u32);
                self.model.meshes.push(data);
            }
            mesh_map.push(ours);
        }

        // Nodes: flatten the default scene depth-first so parents precede children.
        let nodes = json.get("nodes").as_array();
        let roots: Vec<usize> = match json.get("scenes").at(json.get("scene").as_usize().unwrap_or(0)).get("nodes") {
            Json::Array(a) => a.iter().filter_map(Json::as_usize).collect(),
            _ => {
                let mut is_child = vec![false; nodes.len()];
                for n in nodes {
                    for c in n.get("children").as_array() {
                        if let Some(c) = c.as_usize().filter(|&c| c < nodes.len()) {
                            is_child[c] = true;
                        }
                    }
                }
                (0..nodes.len()).filter(|&i| !is_child[i]).collect()
            }
        };
        let mut node_map: HashMap<usize, u32> = HashMap::new();
        let mut stack: Vec<(usize, Option<u32>)> = roots.into_iter().rev().map(|r| (r, None)).collect();
        while let Some((gi, parent)) = stack.pop() {
            let n = nodes.get(gi).ok_or(format!("node index {gi} out of range"))?;
            if node_map.contains_key(&gi) {
                return Err(format!("node {gi} appears twice in the scene graph"));
            }
            let (translation, rotation, scale) = node_trs(n);
            let meshes = match n.get("mesh").as_usize() {
                Some(m) => mesh_map.get(m).cloned().ok_or(format!("node {gi}: mesh {m} out of range"))?,
                None => Vec::new(),
            };
            let idx = self.model.nodes.len() as u32;
            node_map.insert(gi, idx);
            self.model.nodes.push(NodeData {
                name: n.get("name").as_str().unwrap_or("").to_owned(),
                parent,
                translation,
                rotation,
                scale,
                meshes,
                // glTF skin index for now; remapped below.
                skin: n.get("skin").as_usize().map(|s| s as u32),
            });
            for c in n.get("children").as_array().iter().rev() {
                if let Some(c) = c.as_usize() {
                    stack.push((c, Some(idx)));
                }
            }
        }

        // Skins: joints become our node indices.
        let mut skin_map: HashMap<u32, u32> = HashMap::new();
        for (si, skin) in json.get("skins").as_array().iter().enumerate() {
            let mut joints = Vec::new();
            for j in skin.get("joints").as_array() {
                let gi = j.as_usize().ok_or(format!("skin {si}: bad joint"))?;
                joints.push(*node_map.get(&gi).ok_or(format!("skin {si}: joint node {gi} is not in the scene"))?);
            }
            let inverse_bind = match skin.get("inverseBindMatrices").as_usize() {
                Some(a) => {
                    let (m, c) = self.accessor_f32(a)?;
                    if c != 16 || m.len() / 16 != joints.len() {
                        return Err(format!("skin {si}: inverseBindMatrices mismatch"));
                    }
                    m.as_chunks::<16>().0.iter().map(Mat4::from_cols_array).collect()
                }
                None => vec![Mat4::IDENTITY; joints.len()],
            };
            skin_map.insert(si as u32, self.model.skins.len() as u32);
            let name = skin.get("name").as_str().unwrap_or("").to_owned();
            self.model.skins.push(SkinData { name, joints, inverse_bind });
        }
        for n in &mut self.model.nodes {
            n.skin = n.skin.and_then(|s| skin_map.get(&s).copied());
        }
        // Meshes skinned through a node that has no skin lose their weights.
        let mut used_skin: Vec<Option<u32>> = vec![None; self.model.meshes.len()];
        for n in &self.model.nodes {
            for &m in &n.meshes {
                used_skin[m as usize] = n.skin;
            }
        }
        for (m, s) in self.model.meshes.iter_mut().zip(&used_skin) {
            match s {
                None => m.skin.clear(),
                Some(s) => {
                    let count = self.model.skins[*s as usize].joints.len() as u16;
                    if m.skin.iter().any(|v| v.joints.iter().any(|&j| j >= count)) {
                        return Err("skin joint index out of range".into());
                    }
                }
            }
        }

        // Animations.
        for (ai, anim) in json.get("animations").as_array().iter().enumerate() {
            let name = anim.get("name").as_str().map_or_else(|| format!("animation{ai}"), str::to_owned);
            let samplers = anim.get("samplers");
            let mut channels = Vec::new();
            let mut duration = 0.0f32;
            for ch in anim.get("channels").as_array() {
                let target = ch.get("target");
                let Some(&node) = target.get("node").as_usize().and_then(|n| node_map.get(&n)) else { continue };
                let path = match target.get("path").as_str() {
                    Some("translation") => ChannelPath::Translation,
                    Some("rotation") => ChannelPath::Rotation,
                    Some("scale") => ChannelPath::Scale,
                    _ => continue, // morph weights
                };
                let s = samplers.at(ch.get("sampler").as_usize().ok_or("channel without sampler")?);
                let (times, _) = self.accessor_f32(s.get("input").as_usize().ok_or("sampler without input")?)?;
                let (out, comps) = self.accessor_f32(s.get("output").as_usize().ok_or("sampler without output")?)?;
                let interp = s.get("interpolation").as_str().unwrap_or("LINEAR");
                let mut values: Vec<[f32; 4]> = out
                    .chunks_exact(comps)
                    .map(|c| {
                        let mut v = [0.0; 4];
                        v[..comps.min(4)].copy_from_slice(&c[..comps.min(4)]);
                        v
                    })
                    .collect();
                if interp == "CUBICSPLINE" {
                    // (in-tangent, value, out-tangent) triples: keep the value.
                    values = values.as_chunks::<3>().0.iter().map(|t| t[1]).collect();
                }
                if values.len() != times.len() || times.is_empty() {
                    return Err(format!("animation {name}: keyframe count mismatch"));
                }
                duration = duration.max(*times.last().unwrap());
                let interpolation = if interp == "STEP" { Interpolation::Step } else { Interpolation::Linear };
                channels.push(ChannelData { node, path, interpolation, times, values });
            }
            self.model.animations.push(AnimationData { name, duration, channels });
        }

        // Bind-pose bounds.
        let mut world: Vec<Mat4> = Vec::with_capacity(self.model.nodes.len());
        let (mut bmin, mut bmax) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for n in &self.model.nodes {
            let w = match n.parent {
                Some(p) => world[p as usize] * n.local_matrix(),
                None => n.local_matrix(),
            };
            for &mi in &n.meshes {
                let m = &self.model.meshes[mi as usize];
                if !m.skin.is_empty() {
                    continue;
                }
                for corner in 0..8 {
                    let c = Vec3::new(
                        if corner & 1 == 0 { m.bounds_min.x } else { m.bounds_max.x },
                        if corner & 2 == 0 { m.bounds_min.y } else { m.bounds_max.y },
                        if corner & 4 == 0 { m.bounds_min.z } else { m.bounds_max.z },
                    );
                    let p = w.transform_point3(c);
                    bmin = bmin.min(p);
                    bmax = bmax.max(p);
                }
            }
            world.push(w);
        }
        for n in &self.model.nodes {
            let Some(si) = n.skin else { continue };
            let skin = &self.model.skins[si as usize];
            let mats: Vec<Mat4> = skin.joints.iter().zip(&skin.inverse_bind).map(|(&j, ib)| world[j as usize] * *ib).collect();
            for &mi in &n.meshes {
                let m = &self.model.meshes[mi as usize];
                for (v, sv) in m.vertices.iter().zip(&m.skin) {
                    let p = Vec3::from_slice(&v.position);
                    let mut q = Vec3::ZERO;
                    for k in 0..4 {
                        if sv.weights[k] > 0.0 {
                            q += mats[sv.joints[k] as usize].transform_point3(p) * sv.weights[k];
                        }
                    }
                    bmin = bmin.min(q);
                    bmax = bmax.max(q);
                }
            }
        }
        if bmin.x > bmax.x {
            (bmin, bmax) = (Vec3::ZERO, Vec3::ZERO);
        }
        self.model.bounds_min = bmin;
        self.model.bounds_max = bmax;
        Ok(())
    }

    fn image(&mut self, img: usize) -> Result<u32, String> {
        if let Some(&t) = self.image_map.get(&img) {
            return Ok(t);
        }
        let j = self.json.get("images").at(img);
        let (bytes, name) = if let Some(uri) = j.get("uri").as_str() {
            if uri.starts_with("data:") {
                let (_, b64) = uri.split_once(";base64,").ok_or("unsupported image data URI")?;
                (base64_decode(b64)?, format!("image{img}"))
            } else {
                ((self.load)(&decode_uri(uri))?, uri.to_owned())
            }
        } else {
            let view = j.get("bufferView").as_usize().ok_or(format!("image {img} has neither uri nor bufferView"))?;
            (self.buffer_view(view)?.0.to_vec(), j.get("name").as_str().map_or_else(|| format!("image{img}"), str::to_owned))
        };
        let decoded = if bytes.starts_with(&[0xFF, 0xD8]) { jpeg::decode(&bytes) } else { png::decode(&bytes) }
            .map_err(|e| format!("image {name}: {e} (PNG and baseline JPEG are supported)"))?;
        let idx = self.model.textures.len() as u32;
        self.model.textures.push(TextureData { name, width: decoded.width, height: decoded.height, rgba: decoded.rgba });
        self.image_map.insert(img, idx);
        Ok(idx)
    }

    /// Returns the view's bytes and its byte stride (0 = tightly packed).
    fn buffer_view(&self, i: usize) -> Result<(&[u8], usize), String> {
        let v = self.json.get("bufferViews").at(i);
        let buf = self.buffers.get(v.get("buffer").as_usize().ok_or("bufferView without buffer")?).ok_or("buffer out of range")?;
        let off = v.get("byteOffset").as_usize().unwrap_or(0);
        let len = v.get("byteLength").as_usize().ok_or("bufferView without byteLength")?;
        let data = buf.get(off..off + len).ok_or(format!("bufferView {i} out of bounds"))?;
        Ok((data, v.get("byteStride").as_usize().unwrap_or(0)))
    }

    /// Reads any accessor as f32 (normalized integers are mapped to 0..1 /
    /// -1..1). Returns the flat values and the component count.
    fn accessor_f32(&self, i: usize) -> Result<(Vec<f32>, usize), String> {
        let a = self.json.get("accessors").at(i);
        if !a.get("sparse").is_null() {
            return Err(format!("accessor {i}: sparse accessors not supported"));
        }
        let count = a.get("count").as_usize().ok_or("accessor without count")?;
        let comps = match a.get("type").as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            Some("MAT4") => 16,
            t => return Err(format!("accessor {i}: unsupported type {t:?}")),
        };
        let ctype = a.get("componentType").as_usize().unwrap_or(0);
        let csize = match ctype {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => return Err(format!("accessor {i}: bad componentType {ctype}")),
        };
        let normalized = a.get("normalized").as_bool().unwrap_or(false);
        let Some(view) = a.get("bufferView").as_usize() else {
            return Ok((vec![0.0; count * comps], comps));
        };
        let (data, stride) = self.buffer_view(view)?;
        let elem = comps * csize;
        let stride = if stride == 0 { elem } else { stride };
        let off = a.get("byteOffset").as_usize().unwrap_or(0);
        if count > 0 && off + (count - 1) * stride + elem > data.len() {
            return Err(format!("accessor {i} out of bounds"));
        }
        let mut out = Vec::with_capacity(count * comps);
        for e in 0..count {
            for c in 0..comps {
                let p = off + e * stride + c * csize;
                let b = &data[p..p + csize];
                let v = match ctype {
                    5126 => f32::from_le_bytes(b.try_into().unwrap()),
                    5121 => if normalized { b[0] as f32 / 255.0 } else { b[0] as f32 },
                    5120 => if normalized { (b[0] as i8 as f32 / 127.0).max(-1.0) } else { b[0] as i8 as f32 },
                    5123 => {
                        let v = u16::from_le_bytes([b[0], b[1]]);
                        if normalized { v as f32 / 65535.0 } else { v as f32 }
                    }
                    5122 => {
                        let v = i16::from_le_bytes([b[0], b[1]]);
                        if normalized { (v as f32 / 32767.0).max(-1.0) } else { v as f32 }
                    }
                    _ => u32::from_le_bytes(b.try_into().unwrap()) as f32,
                };
                out.push(v);
            }
        }
        Ok((out, comps))
    }

    fn indices(&self, i: usize) -> Result<Vec<u32>, String> {
        let a = self.json.get("accessors").at(i);
        let count = a.get("count").as_usize().ok_or("accessor without count")?;
        let ctype = a.get("componentType").as_usize().unwrap_or(0);
        let csize = match ctype {
            5121 => 1,
            5123 => 2,
            5125 => 4,
            _ => return Err(format!("index accessor {i}: bad componentType {ctype}")),
        };
        let view = a.get("bufferView").as_usize().ok_or("index accessor without bufferView")?;
        let (data, stride) = self.buffer_view(view)?;
        let stride = if stride == 0 { csize } else { stride };
        let off = a.get("byteOffset").as_usize().unwrap_or(0);
        if count > 0 && off + (count - 1) * stride + csize > data.len() {
            return Err(format!("index accessor {i} out of bounds"));
        }
        Ok((0..count)
            .map(|e| {
                let b = &data[off + e * stride..];
                match csize {
                    1 => b[0] as u32,
                    2 => u16::from_le_bytes([b[0], b[1]]) as u32,
                    _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                }
            })
            .collect())
    }

    fn primitive(&self, prim: &Json, default_material: u32) -> Result<MeshData, String> {
        let attrs = prim.get("attributes");
        let pos_acc = attrs.get("POSITION").as_usize().ok_or("primitive without POSITION")?;
        let (pos, pc) = self.accessor_f32(pos_acc)?;
        if pc != 3 {
            return Err("POSITION must be VEC3".into());
        }
        let n = pos.len() / 3;
        let read = |name: &str, want: usize| -> Result<Option<(Vec<f32>, usize)>, String> {
            match attrs.get(name).as_usize() {
                Some(a) => {
                    let (v, c) = self.accessor_f32(a)?;
                    if v.len() / c != n || c < want {
                        return Err(format!("{name}: wrong count or type"));
                    }
                    Ok(Some((v, c)))
                }
                None => Ok(None),
            }
        };
        let normals = read("NORMAL", 3)?;
        let uvs = read("TEXCOORD_0", 2)?;
        let colors = read("COLOR_0", 3)?;
        let joints = read("JOINTS_0", 4)?;
        let weights = read("WEIGHTS_0", 4)?;
        let skin: Vec<SkinVertex> = match (&joints, &weights) {
            (Some((j, _)), Some((w, _))) => (0..n)
                .map(|i| {
                    let mut sv = SkinVertex::default();
                    let mut sum = 0.0;
                    for k in 0..4 {
                        let wk = w[i * 4 + k].max(0.0);
                        sv.joints[k] = if wk > 0.0 { j[i * 4 + k] as u16 } else { 0 };
                        sv.weights[k] = wk;
                        sum += wk;
                    }
                    if sum > 0.0 {
                        for wk in &mut sv.weights {
                            *wk /= sum;
                        }
                    } else {
                        sv.weights[0] = 1.0;
                    }
                    sv
                })
                .collect(),
            _ => Vec::new(),
        };

        let mut vertices: Vec<Vertex> = (0..n)
            .map(|i| {
                let color = match &colors {
                    Some((c, k)) => {
                        let a = if *k == 4 { c[i * 4 + 3] } else { 1.0 };
                        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        [q(c[i * k]), q(c[i * k + 1]), q(c[i * k + 2]), q(a)]
                    }
                    None => [255; 4],
                };
                Vertex {
                    position: [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]],
                    normal: normals.as_ref().map_or([0.0; 3], |(v, _)| [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]]),
                    uv: uvs.as_ref().map_or([0.0; 2], |(v, _)| [v[i * 2], v[i * 2 + 1]]),
                    color,
                }
            })
            .collect();

        let indices = match prim.get("indices").as_usize() {
            Some(a) => self.indices(a)?,
            None => (0..n as u32).collect(),
        };
        if indices.len() % 3 != 0 {
            return Err("index count is not a multiple of 3".into());
        }
        if indices.iter().any(|&i| i as usize >= n) {
            return Err("index out of range".into());
        }

        if normals.is_none() {
            // Area-weighted face normals accumulated per vertex.
            let mut acc = vec![Vec3::ZERO; n];
            for t in indices.chunks_exact(3) {
                let p = |i: u32| Vec3::from_slice(&vertices[i as usize].position);
                let nrm = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
                for &i in t {
                    acc[i as usize] += nrm;
                }
            }
            for (v, a) in vertices.iter_mut().zip(acc) {
                v.normal = a.normalize_or_zero().to_array();
            }
        }

        let (mut bmin, mut bmax) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in &vertices {
            let p = Vec3::from_slice(&v.position);
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
        if n == 0 {
            (bmin, bmax) = (Vec3::ZERO, Vec3::ZERO);
        }

        let material = match prim.get("material").as_usize() {
            Some(m) if m < default_material as usize => m as u32,
            Some(m) => return Err(format!("material {m} out of range")),
            None => default_material,
        };
        Ok(MeshData { vertices, indices, material, bounds_min: bmin, bounds_max: bmax, skin })
    }
}

fn node_trs(n: &Json) -> (Vec3, Quat, Vec3) {
    if let Some(m) = n.get("matrix").as_f32_array::<16>() {
        let c = |i: usize| Vec3::new(m[i * 4], m[i * 4 + 1], m[i * 4 + 2]);
        let t = c(3);
        let s = Vec3::new(c(0).length(), c(1).length(), c(2).length());
        let safe = |v: f32| if v.abs() < 1e-12 { 1.0 } else { v };
        let (r0, r1, r2) = (c(0) / safe(s.x), c(1) / safe(s.y), c(2) / safe(s.z));
        return (t, quat_from_basis(r0, r1, r2), s);
    }
    let t = n.get("translation").as_f32_array::<3>().map_or(Vec3::ZERO, |a| Vec3::from_slice(&a));
    let r = n.get("rotation").as_f32_array::<4>().map_or(Quat::IDENTITY, |a| Quat::from_xyzw(a[0], a[1], a[2], a[3]).normalize());
    let s = n.get("scale").as_f32_array::<3>().map_or(Vec3::ONE, |a| Vec3::from_slice(&a));
    (t, r, s)
}

/// Rotation matrix columns → quaternion.
fn quat_from_basis(x: Vec3, y: Vec3, z: Vec3) -> Quat {
    // m[row][col]: column 0 = x, etc.
    let (m00, m01, m02) = (x.x, y.x, z.x);
    let (m10, m11, m12) = (x.y, y.y, z.y);
    let (m20, m21, m22) = (x.z, y.z, z.z);
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Vec4::new((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Vec4::new(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Vec4::new((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Vec4::new((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    Quat::from_xyzw(q.x, q.y, q.z, q.w).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_roundtrip() {
        let q = Quat::from_axis_angle(Vec3::new(0.3, 1.0, -0.4), 1.1);
        let m = Mat4::from_quat(q);
        let r = quat_from_basis(m.cols[0].xyz(), m.cols[1].xyz(), m.cols[2].xyz());
        let v = Vec3::new(0.2, -0.7, 0.4);
        assert!((q.rotate(v) - r.rotate(v)).length() < 1e-5);
    }

    #[test]
    fn base64() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
    }
}
