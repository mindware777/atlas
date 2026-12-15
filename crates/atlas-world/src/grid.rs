//! Square chunk grid with load/unload hysteresis (synchronous).

use std::collections::HashSet;

use atlas_core::math::DVec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl ChunkCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }
}

#[derive(Debug, Default)]
pub struct StreamUpdate {
    /// Nearest first.
    pub load: Vec<ChunkCoord>,
    pub unload: Vec<ChunkCoord>,
}

/// Square chunk grid with load/unload hysteresis (so walking back and forth
/// across a border doesn't thrash).
pub struct ChunkStreamer {
    pub chunk_size: f64,
    pub load_radius: i32,
    pub unload_radius: i32,
    loaded: HashSet<ChunkCoord>,
}

impl ChunkStreamer {
    pub fn new(chunk_size: f64, load_radius: i32) -> Self {
        Self { chunk_size, load_radius, unload_radius: load_radius + 1, loaded: HashSet::new() }
    }

    pub fn chunk_at(&self, pos: DVec3) -> ChunkCoord {
        ChunkCoord::new((pos.x / self.chunk_size).floor() as i32, (pos.z / self.chunk_size).floor() as i32)
    }

    /// World position of a chunk's minimum corner.
    pub fn chunk_origin(&self, c: ChunkCoord) -> DVec3 {
        DVec3::new(c.x as f64 * self.chunk_size, 0.0, c.z as f64 * self.chunk_size)
    }

    pub fn is_loaded(&self, c: ChunkCoord) -> bool {
        self.loaded.contains(&c)
    }

    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    /// Computes what to load (at most `max_loads`, nearest first) and what to
    /// unload, and marks them as such.
    pub fn update(&mut self, center: DVec3, max_loads: usize) -> StreamUpdate {
        let c = self.chunk_at(center);
        let mut out = StreamUpdate::default();

        let r = self.unload_radius;
        out.unload = self.loaded.iter().copied().filter(|l| (l.x - c.x).abs() > r || (l.z - c.z).abs() > r).collect();
        for u in &out.unload {
            self.loaded.remove(u);
        }

        let r = self.load_radius;
        let mut wanted: Vec<(i64, ChunkCoord)> = Vec::new();
        for dz in -r..=r {
            for dx in -r..=r {
                let cc = ChunkCoord::new(c.x + dx, c.z + dz);
                if !self.loaded.contains(&cc) {
                    wanted.push(((dx * dx + dz * dz) as i64, cc));
                }
            }
        }
        wanted.sort();
        out.load = wanted.into_iter().take(max_loads).map(|(_, cc)| cc).collect();
        for l in &out.load {
            self.loaded.insert(*l);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_with_hysteresis() {
        let mut s = ChunkStreamer::new(64.0, 1);
        let u = s.update(DVec3::new(10.0, 0.0, 10.0), 100);
        assert_eq!(u.load.len(), 9);
        assert_eq!(u.load[0], ChunkCoord::new(0, 0));
        // One chunk east: three new chunks, nothing unloaded yet.
        let u = s.update(DVec3::new(70.0, 0.0, 10.0), 100);
        assert_eq!((u.load.len(), u.unload.len()), (3, 0));
        // Far away: everything old unloads.
        let u = s.update(DVec3::new(1000.0, 0.0, 10.0), 100);
        assert_eq!(u.unload.len(), 12);
        assert_eq!(s.loaded_count(), 9);
    }
}
