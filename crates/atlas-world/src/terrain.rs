//! Quadtree LOD terrain.
//!
//! The game describes the ground with a [`TerrainSource`] (height and color
//! at any point). The world is covered by square root tiles; each tile is a
//! fixed `tile_cells`² grid, and splits into four children when the camera
//! gets close, down to level 0 whose grid spacing is `cell` meters. A node
//! only splits once all four children are built, so there are never holes
//! or overlaps; skirts hide the cracks between neighbouring levels.
//!
//! Tile meshes are built on the job pool and uploaded on the main thread
//! under a per-frame budget. [`TerrainGrid`] gives physics the exact height
//! of the level-0 mesh.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use atlas_asset::Vertex;
use atlas_core::jobs::{JobPool, Priority};
use atlas_core::math::{DVec3, Mat4, Vec3};
use atlas_physics::Terrain;
use atlas_render::{DrawParams, MaterialDesc, MaterialId, MeshId, Renderer};

/// Describes the ground. Must be deterministic and thread-safe: it is
/// sampled from worker threads.
pub trait TerrainSource: Send + Sync + 'static {
    /// Ground height in meters at (x, z).
    fn height(&self, x: f64, z: f64) -> f32;
    /// Linear RGB color of the ground at a point.
    fn color(&self, x: f64, z: f64, height: f32, normal: Vec3) -> [f32; 3];
}

#[derive(Clone, Copy, Debug)]
pub struct TerrainConfig {
    /// Grid spacing of the finest level, meters.
    pub cell: f64,
    /// Grid cells per tile side (every level).
    pub tile_cells: u32,
    /// Number of levels; the root tile size is `cell * tile_cells * 2^(levels-1)`.
    pub levels: u32,
    /// Root tiles cover `[-roots * root_size / 2, roots * root_size / 2)` in x and z.
    pub roots: u32,
    /// A tile splits when the camera is closer than `size * split_factor`.
    pub split_factor: f64,
    /// Tiles at this level or finer cast shadows.
    pub shadow_levels: u32,
    /// Tile meshes uploaded per frame at most.
    pub upload_budget: usize,
    /// Tile builds in flight at most.
    pub max_in_flight: usize,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self { cell: 2.0, tile_cells: 32, levels: 7, roots: 6, split_factor: 1.6, shadow_levels: 1, upload_budget: 8, max_in_flight: 12 }
    }
}

impl TerrainConfig {
    pub fn tile_size(&self, level: u32) -> f64 {
        self.cell * self.tile_cells as f64 * (1u64 << level) as f64
    }
    pub fn root_size(&self) -> f64 {
        self.tile_size(self.levels - 1)
    }
    /// Half the side of the area covered by terrain.
    pub fn half_extent(&self) -> f64 {
        self.root_size() * self.roots as f64 * 0.5
    }
}

// ---------------------------------------------------------------------------
// Physics height

/// Height of the finest terrain mesh at (x, z): the source sampled on the
/// level-0 grid and interpolated over the same triangles the mesh uses.
pub fn grid_height(source: &dyn TerrainSource, cell: f64, x: f64, z: f64) -> f32 {
    let (gx, gz) = (x / cell, z / cell);
    let (ix, iz) = (gx.floor(), gz.floor());
    let (fx, fz) = ((gx - ix) as f32, (gz - iz) as f32);
    let s = |dx: f64, dz: f64| source.height((ix + dx) * cell, (iz + dz) * cell);
    let h00 = s(0.0, 0.0);
    let h11 = s(1.0, 1.0);
    // Quads are split along the (0,0)-(1,1) diagonal.
    if fx >= fz {
        let h10 = s(1.0, 0.0);
        h00 + (h10 - h00) * fx + (h11 - h10) * fz
    } else {
        let h01 = s(0.0, 1.0);
        h00 + (h11 - h01) * fx + (h01 - h00) * fz
    }
}

/// [`Terrain`] for physics, matching the rendered level-0 mesh exactly.
#[derive(Clone)]
pub struct TerrainGrid {
    pub source: Arc<dyn TerrainSource>,
    pub cell: f64,
}

impl Terrain for TerrainGrid {
    fn height_at(&self, x: f64, z: f64) -> f32 {
        grid_height(&*self.source, self.cell, x, z)
    }
}

// ---------------------------------------------------------------------------
// Tile meshes

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TileKey {
    level: u32,
    /// Tile index at this level: origin = (x, z) * tile_size.
    x: i32,
    z: i32,
}

impl TileKey {
    fn children(self) -> [TileKey; 4] {
        let (l, x, z) = (self.level - 1, self.x * 2, self.z * 2);
        [TileKey { level: l, x, z }, TileKey { level: l, x: x + 1, z }, TileKey { level: l, x, z: z + 1 }, TileKey { level: l, x: x + 1, z: z + 1 }]
    }
}

struct TileData {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    min_h: f32,
    max_h: f32,
}

fn to_unorm(c: [f32; 3]) -> [u8; 4] {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [q(c[0]), q(c[1]), q(c[2]), 255]
}

/// Builds one tile: an (n+1)² vertex grid relative to its minimum corner,
/// plus skirts hanging down from the four edges.
fn build_tile(source: &dyn TerrainSource, ox: f64, oz: f64, size: f64, n: usize) -> TileData {
    let step = size / n as f64;
    let w = n + 3; // with a one-sample border for normals
    let mut h = vec![0.0f32; w * w];
    for j in 0..w {
        for i in 0..w {
            h[j * w + i] = source.height(ox + (i as f64 - 1.0) * step, oz + (j as f64 - 1.0) * step);
        }
    }
    let at = |i: usize, j: usize| h[(j + 1) * w + (i + 1)];
    let (mut min_h, mut max_h) = (f32::MAX, f32::MIN);

    let n1 = n + 1;
    let mut vertices = Vec::with_capacity(n1 * n1 + 4 * n1);
    for j in 0..n1 {
        for i in 0..n1 {
            let y = at(i, j);
            min_h = min_h.min(y);
            max_h = max_h.max(y);
            let (hl, hr) = (h[(j + 1) * w + i], h[(j + 1) * w + i + 2]);
            let (hd, hu) = (h[j * w + i + 1], h[(j + 2) * w + i + 1]);
            let normal = Vec3::new(hl - hr, 2.0 * step as f32, hd - hu).normalize_or_zero();
            let (x, z) = (ox + i as f64 * step, oz + j as f64 * step);
            vertices.push(Vertex {
                position: [(i as f64 * step) as f32, y, (j as f64 * step) as f32],
                normal: normal.to_array(),
                uv: [0.0; 2],
                color: to_unorm(source.color(x, z, y, normal)),
            });
        }
    }

    let mut indices = Vec::with_capacity(n * n * 6 + 4 * n * 12);
    for j in 0..n {
        for i in 0..n {
            let v00 = (j * n1 + i) as u32;
            let (v10, v01) = (v00 + 1, v00 + n1 as u32);
            let v11 = v01 + 1;
            // Counter-clockwise seen from above, split along 00-11.
            indices.extend_from_slice(&[v00, v11, v10, v00, v01, v11]);
        }
    }

    // Skirts: deep enough to cover the error of the next coarser level.
    let depth = (step as f32 * 1.5).max(2.0) + (max_h - min_h) * 0.05;
    let edges: [Vec<usize>; 4] = [
        (0..n1).collect(),                          // z = 0
        (0..n1).map(|i| n * n1 + i).collect(),      // z = max
        (0..n1).map(|j| j * n1).collect(),          // x = 0
        (0..n1).map(|j| j * n1 + n).collect(),      // x = max
    ];
    for edge in edges {
        let base = vertices.len() as u32;
        for &v in &edge {
            let mut s = vertices[v];
            s.position[1] -= depth;
            vertices.push(s);
        }
        for k in 0..edge.len() - 1 {
            let (a, b) = (edge[k] as u32, edge[k + 1] as u32);
            let (sa, sb) = (base + k as u32, base + k as u32 + 1);
            // Both windings: skirts are seen from either side.
            indices.extend_from_slice(&[a, b, sb, a, sb, sa, a, sb, b, a, sa, sb]);
        }
    }
    TileData { vertices, indices, min_h, max_h: max_h.max(min_h) }
}

// ---------------------------------------------------------------------------
// LOD manager

struct Tile {
    mesh: MeshId,
    min_h: f32,
    max_h: f32,
    last_used: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TerrainStats {
    pub resident: usize,
    pub drawn: usize,
    pub building: usize,
    pub finest_level_drawn: u32,
}

pub struct TerrainLod {
    pub config: TerrainConfig,
    source: Arc<dyn TerrainSource>,
    jobs: JobPool,
    material: MaterialId,
    tiles: HashMap<TileKey, Tile>,
    building: HashSet<TileKey>,
    /// Tiles that failed to upload, with the frame to retry at.
    failed: HashMap<TileKey, u64>,
    tx: Sender<(TileKey, TileData)>,
    rx: Receiver<(TileKey, TileData)>,
    frame: u64,
    draw_list: Vec<TileKey>,
    wanted: Vec<(u32, f64, TileKey)>,
}

impl TerrainLod {
    pub fn new(renderer: &mut Renderer, jobs: JobPool, source: Arc<dyn TerrainSource>, config: TerrainConfig) -> Result<Self, String> {
        let material = renderer.create_material(&MaterialDesc { color: [1.0; 4], texture: None, unlit: false }).map_err(|e| e.to_string())?;
        let (tx, rx) = channel();
        Ok(Self {
            config,
            source,
            jobs,
            material,
            tiles: HashMap::new(),
            building: HashSet::new(),
            failed: HashMap::new(),
            tx,
            rx,
            frame: 0,
            draw_list: Vec::new(),
            wanted: Vec::new(),
        })
    }

    /// Physics view of this terrain.
    pub fn grid(&self) -> TerrainGrid {
        TerrainGrid { source: self.source.clone(), cell: self.config.cell }
    }

    pub fn stats(&self) -> TerrainStats {
        TerrainStats {
            resident: self.tiles.len(),
            drawn: self.draw_list.len(),
            building: self.building.len(),
            finest_level_drawn: self.draw_list.iter().map(|k| k.level).min().unwrap_or(0),
        }
    }

    fn roots(&self) -> impl Iterator<Item = TileKey> + use<> {
        let (r, level) = (self.config.roots as i32, self.config.levels - 1);
        (0..r * r).map(move |i| TileKey { level, x: i % r - r / 2, z: i / r - r / 2 })
    }

    /// Distance from the camera to a tile's bounding box.
    fn distance(&self, key: TileKey, cam: DVec3, h: (f32, f32)) -> f64 {
        let size = self.config.tile_size(key.level);
        let (x0, z0) = (key.x as f64 * size, key.z as f64 * size);
        let dx = (x0 - cam.x).max(cam.x - (x0 + size)).max(0.0);
        let dz = (z0 - cam.z).max(cam.z - (z0 + size)).max(0.0);
        let dy = (h.0 as f64 - cam.y).max(cam.y - h.1 as f64).max(0.0);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    fn visit(&mut self, key: TileKey, cam: DVec3) {
        let (h, resident) = match self.tiles.get_mut(&key) {
            Some(t) => {
                t.last_used = self.frame;
                ((t.min_h, t.max_h), true)
            }
            None => ((cam.y as f32, cam.y as f32), false),
        };
        let d = self.distance(key, cam, h);
        if resident && key.level > 0 && d < self.config.tile_size(key.level) * self.config.split_factor {
            let children = key.children();
            if children.iter().all(|c| self.tiles.contains_key(c)) {
                for c in children {
                    self.visit(c, cam);
                }
                return;
            }
            for c in children {
                if !self.tiles.contains_key(&c) {
                    self.wanted.push((key.level - 1, self.distance(c, cam, h), c));
                }
            }
        }
        if resident {
            self.draw_list.push(key);
        } else {
            self.wanted.push((key.level, d, key));
        }
    }

    fn request(&mut self, key: TileKey) {
        self.building.insert(key);
        let size = self.config.tile_size(key.level);
        let (source, tx, n) = (self.source.clone(), self.tx.clone(), self.config.tile_cells as usize);
        // Coarse tiles first: they are what fills holes.
        let prio = if key.level + 2 >= self.config.levels { Priority::High } else { Priority::Normal };
        self.jobs.spawn(prio, move || {
            let data = build_tile(&*source, key.x as f64 * size, key.z as f64 * size, size, n);
            let _ = tx.send((key, data));
        });
    }

    /// Uploads finished tiles, picks the tiles to draw and requests missing ones.
    pub fn update(&mut self, renderer: &mut Renderer, camera: DVec3) {
        self.frame += 1;
        for _ in 0..self.config.upload_budget {
            let Ok((key, data)) = self.rx.try_recv() else { break };
            self.building.remove(&key);
            match renderer.create_mesh(&data.vertices, &data.indices) {
                Ok(mesh) => {
                    self.tiles.insert(key, Tile { mesh, min_h: data.min_h, max_h: data.max_h, last_used: self.frame });
                }
                Err(e) => {
                    if self.failed.insert(key, self.frame + 300).is_none() {
                        atlas_core::error!("terrain tile {key:?}: {e} (retrying later)");
                    }
                }
            }
        }

        self.draw_list.clear();
        self.wanted.clear();
        for root in self.roots().collect::<Vec<_>>() {
            self.visit(root, camera);
        }

        // Coarser and nearer first.
        let mut wanted = std::mem::take(&mut self.wanted);
        wanted.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)));
        for &(_, _, key) in &wanted {
            if self.building.len() >= self.config.max_in_flight {
                break;
            }
            let backoff = self.failed.get(&key).is_some_and(|&f| f > self.frame);
            if !backoff && !self.building.contains(&key) && !self.tiles.contains_key(&key) {
                self.request(key);
            }
        }
        self.wanted = wanted;

        // Evict tiles unused for a while (roots stay).
        let (frame, root_level) = (self.frame, self.config.levels - 1);
        let old: Vec<TileKey> = self.tiles.iter().filter(|(k, t)| k.level < root_level && frame - t.last_used > 240).map(|(k, _)| *k).collect();
        for k in old {
            if let Some(t) = self.tiles.remove(&k) {
                renderer.destroy_mesh(t.mesh);
            }
        }
    }

    /// True when nothing more is needed for the current view.
    pub fn is_settled(&self) -> bool {
        self.building.is_empty() && self.wanted.iter().all(|w| self.failed.get(&w.2).is_some_and(|&f| f > self.frame))
    }

    /// Updates until the view around `camera` is fully refined (startup, teleport).
    pub fn settle(&mut self, renderer: &mut Renderer, camera: DVec3) {
        let budget = self.config.upload_budget;
        self.config.upload_budget = usize::MAX;
        for _ in 0..10_000 {
            self.update(renderer, camera);
            if self.is_settled() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        self.config.upload_budget = budget;
    }

    pub fn draw(&self, renderer: &mut Renderer) {
        for key in &self.draw_list {
            let tile = &self.tiles[key];
            let size = self.config.tile_size(key.level);
            let origin = DVec3::new(key.x as f64 * size, 0.0, key.z as f64 * size);
            let params = DrawParams { cast_shadow: key.level < self.config.shadow_levels, ..Default::default() };
            renderer.draw_mesh(tile.mesh, self.material, origin, Mat4::IDENTITY, params);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Hills;
    impl TerrainSource for Hills {
        fn height(&self, x: f64, z: f64) -> f32 {
            ((x * 0.05).sin() * 3.0 + (z * 0.031).cos() * 5.0) as f32
        }
        fn color(&self, _: f64, _: f64, _: f32, _: Vec3) -> [f32; 3] {
            [0.2, 0.5, 0.1]
        }
    }

    #[test]
    fn grid_height_matches_tile_vertices() {
        let cfg = TerrainConfig::default();
        let n = cfg.tile_cells as usize;
        let size = cfg.tile_size(0);
        let (ox, oz) = (-64.0, 128.0);
        let tile = build_tile(&Hills, ox, oz, size, n);
        for v in tile.vertices.iter().take((n + 1) * (n + 1)).step_by(7) {
            let (x, z) = (ox + v.position[0] as f64, oz + v.position[2] as f64);
            assert!((grid_height(&Hills, cfg.cell, x, z) - v.position[1]).abs() < 1e-3);
        }
        // Between samples the height lies on the mesh triangles.
        let h = grid_height(&Hills, 2.0, 1.0, 0.5);
        let (a, b, c) = (Hills.height(0.0, 0.0), Hills.height(2.0, 0.0), Hills.height(2.0, 2.0));
        assert!((h - (a + (b - a) * 0.5 + (c - b) * 0.25)).abs() < 1e-4);
    }

    #[test]
    fn tile_triangles_face_up() {
        let tile = build_tile(&Hills, 0.0, 0.0, 64.0, 8);
        let surface = 8 * 8 * 6;
        for t in tile.indices[..surface].chunks(3) {
            let p = |i: u32| Vec3::from_slice(&tile.vertices[i as usize].position);
            let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            assert!(n.y > 0.0);
        }
    }

    #[test]
    fn config_sizes() {
        let c = TerrainConfig::default();
        assert_eq!(c.tile_size(0), 64.0);
        assert_eq!(c.root_size(), 4096.0);
        assert_eq!(c.half_extent(), 12288.0);
    }
}
