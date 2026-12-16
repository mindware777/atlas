//! Level-of-detail meshes by vertex clustering: vertices are snapped into a
//! grid of `cell`-sized boxes (also split by which way they face, so hard
//! edges keep their shading), each box becomes one vertex, and triangles
//! that collapse are dropped. Fast and robust on anything, including
//! skinned meshes (a box keeps the skin weights of one of its vertices);
//! meant for distant LODs where a few centimeters of error don't show.

use std::collections::HashMap;

use crate::{ModelData, SkinVertex, Vertex};

/// Which of six directions a normal mostly faces.
fn facing(n: [f32; 3]) -> u8 {
    let a = [n[0].abs(), n[1].abs(), n[2].abs()];
    let axis = if a[0] >= a[1] && a[0] >= a[2] { 0 } else if a[1] >= a[2] { 1 } else { 2 };
    axis * 2 + (n[axis as usize] < 0.0) as u8
}

/// Simplifies one mesh. `skin` is empty or one entry per vertex.
pub fn cluster(vertices: &[Vertex], indices: &[u32], skin: &[SkinVertex], cell: f32) -> (Vec<Vertex>, Vec<u32>, Vec<SkinVertex>) {
    let inv = 1.0 / cell.max(1e-6);
    let mut map: HashMap<(i32, i32, i32, u8), u32> = HashMap::new();
    let mut remap = Vec::with_capacity(vertices.len());
    // Accumulated position and normal per cluster; attributes of the first vertex.
    let mut sums: Vec<([f32; 3], [f32; 3], u32)> = Vec::new();
    let mut out: Vec<Vertex> = Vec::new();
    let mut out_skin: Vec<SkinVertex> = Vec::new();
    for (i, v) in vertices.iter().enumerate() {
        let p = v.position;
        let key = ((p[0] * inv).floor() as i32, (p[1] * inv).floor() as i32, (p[2] * inv).floor() as i32, facing(v.normal));
        let id = *map.entry(key).or_insert_with(|| {
            out.push(*v);
            if !skin.is_empty() {
                out_skin.push(skin[i]);
            }
            sums.push(([0.0; 3], [0.0; 3], 0));
            (out.len() - 1) as u32
        });
        let s = &mut sums[id as usize];
        for c in 0..3 {
            s.0[c] += p[c];
            s.1[c] += v.normal[c];
        }
        s.2 += 1;
        remap.push(id);
    }
    for (v, (p, n, k)) in out.iter_mut().zip(&sums) {
        let k = *k as f32;
        v.position = [p[0] / k, p[1] / k, p[2] / k];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-6 {
            v.normal = [n[0] / len, n[1] / len, n[2] / len];
        }
    }
    let mut tris = Vec::with_capacity(indices.len() / 2);
    let mut seen = std::collections::HashSet::new();
    for t in indices.as_chunks::<3>().0 {
        let (a, b, c) = (remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]);
        if a == b || b == c || a == c {
            continue;
        }
        // One copy of each triangle (with its winding).
        let m = a.min(b).min(c);
        let rot = if m == a { (a, b, c) } else if m == b { (b, c, a) } else { (c, a, b) };
        if seen.insert(rot) {
            tris.extend_from_slice(&[a, b, c]);
        }
    }
    (out, tris, out_skin)
}

/// A copy of `model` with every mesh clustered at `cell` (same nodes,
/// skins and animations, so poses made for the original fit it).
pub fn model_lod(model: &ModelData, cell: f32) -> ModelData {
    let mut lod = model.clone();
    for m in &mut lod.meshes {
        let (vertices, indices, skin) = cluster(&m.vertices, &m.indices, &m.skin, cell);
        // A part smaller than a cell collapses entirely; keep it as it is
        // (it is tiny, and an empty mesh can't be uploaded).
        if !indices.is_empty() {
            (m.vertices, m.indices, m.skin) = (vertices, indices, skin);
        }
    }
    lod
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An n×n grid of quads on the XZ plane, 1 unit wide, facing +Y.
    fn grid(n: u32) -> (Vec<Vertex>, Vec<u32>) {
        let mut v = Vec::new();
        for z in 0..=n {
            for x in 0..=n {
                let (fx, fz) = (x as f32 / n as f32, z as f32 / n as f32);
                v.push(Vertex { position: [fx, 0.0, fz], normal: [0.0, 1.0, 0.0], uv: [fx, fz], color: [255; 4] });
            }
        }
        let mut i = Vec::new();
        for z in 0..n {
            for x in 0..n {
                let a = z * (n + 1) + x;
                i.extend_from_slice(&[a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]);
            }
        }
        (v, i)
    }

    #[test]
    fn coarser_cells_drop_triangles() {
        let (v, i) = grid(32);
        let (_, fine, _) = cluster(&v, &i, &[], 0.05);
        let (_, coarse, _) = cluster(&v, &i, &[], 0.2);
        assert!(!coarse.is_empty());
        assert!(fine.len() < i.len() && coarse.len() < fine.len());
        // Every index points at an output vertex and no triangle is degenerate.
        let (out, tris, _) = cluster(&v, &i, &[], 0.2);
        for t in tris.chunks(3) {
            assert!(t.iter().all(|&k| (k as usize) < out.len()));
            assert!(t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
        }
    }

    #[test]
    fn a_part_smaller_than_a_cell_is_kept() {
        let (v, i) = grid(2);
        let tiny: Vec<Vertex> = v.iter().map(|v| Vertex { position: [v.position[0] * 0.01, 0.0, v.position[2] * 0.01], ..*v }).collect();
        let (_, gone, _) = cluster(&tiny, &i, &[], 1.0);
        assert!(gone.is_empty());
        let model = ModelData {
            meshes: vec![crate::MeshData { vertices: tiny, indices: i.clone(), material: 0, bounds_min: Default::default(), bounds_max: Default::default(), skin: Vec::new() }],
            ..Default::default()
        };
        assert_eq!(model_lod(&model, 1.0).meshes[0].indices, i);
    }
}
