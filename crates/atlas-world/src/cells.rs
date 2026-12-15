//! Asynchronous cell streaming.
//!
//! A [`CellStreamer`] keeps the cells within a radius of a point resident.
//! Missing cells are generated on the job pool by a game-supplied function;
//! finished cells are handed back from [`CellStreamer::update`] on the main
//! thread, where the game activates them (GPU uploads, colliders, ...).
//! Cells leaving the (larger) unload radius are reported so the game can
//! tear them down. Results that arrive for cells no longer wanted are
//! dropped, so moving fast never activates stale content.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use atlas_core::jobs::{JobPool, Priority};
use atlas_core::math::DVec3;

use crate::grid::ChunkCoord;

pub struct CellEvents<T> {
    /// Newly generated cells, nearest first within one update.
    pub loaded: Vec<(ChunkCoord, T)>,
    pub unloaded: Vec<ChunkCoord>,
}

impl<T> Default for CellEvents<T> {
    fn default() -> Self {
        Self { loaded: Vec::new(), unloaded: Vec::new() }
    }
}

type Generator<T> = Arc<dyn Fn(ChunkCoord) -> T + Send + Sync>;

pub struct CellStreamer<T: Send + 'static> {
    pub cell_size: f64,
    /// Cells whose center is within this many cells are loaded.
    pub radius: f32,
    /// ... and unloaded beyond this many.
    pub unload_radius: f32,
    /// Generation jobs in flight at most (keeps the pool shared fairly).
    pub max_in_flight: usize,
    pub priority: Priority,
    generate: Generator<T>,
    jobs: JobPool,
    tx: Sender<(ChunkCoord, u64, T)>,
    rx: Receiver<(ChunkCoord, u64, T)>,
    /// In flight, with the ticket of the request that is still wanted.
    requested: HashMap<ChunkCoord, u64>,
    resident: HashSet<ChunkCoord>,
    next_ticket: u64,
}

impl<T: Send + 'static> CellStreamer<T> {
    pub fn new(jobs: JobPool, cell_size: f64, radius: f32, generate: impl Fn(ChunkCoord) -> T + Send + Sync + 'static) -> Self {
        let (tx, rx) = channel();
        Self {
            cell_size,
            radius,
            unload_radius: radius + 1.5,
            max_in_flight: jobs.threads() * 2,
            priority: Priority::Normal,
            generate: Arc::new(generate),
            jobs,
            tx,
            rx,
            requested: HashMap::new(),
            resident: HashSet::new(),
            next_ticket: 0,
        }
    }

    pub fn cell_at(&self, pos: DVec3) -> ChunkCoord {
        ChunkCoord::new((pos.x / self.cell_size).floor() as i32, (pos.z / self.cell_size).floor() as i32)
    }

    /// World position of a cell's minimum corner.
    pub fn cell_origin(&self, c: ChunkCoord) -> DVec3 {
        DVec3::new(c.x as f64 * self.cell_size, 0.0, c.z as f64 * self.cell_size)
    }

    pub fn is_resident(&self, c: ChunkCoord) -> bool {
        self.resident.contains(&c)
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub fn in_flight(&self) -> usize {
        self.requested.len()
    }

    /// Distance from `pos` to the center of cell `c`, in cells.
    fn cell_distance(&self, pos: DVec3, c: ChunkCoord) -> f32 {
        let s = self.cell_size;
        let (dx, dz) = (pos.x / s - (c.x as f64 + 0.5), pos.z / s - (c.z as f64 + 0.5));
        dx.hypot(dz) as f32
    }

    /// Collects finished cells, unloads far ones and requests missing ones.
    pub fn update(&mut self, center: DVec3) -> CellEvents<T> {
        let mut ev = CellEvents::default();

        while let Ok((c, ticket, data)) = self.rx.try_recv() {
            if self.requested.get(&c) == Some(&ticket) {
                self.requested.remove(&c);
                self.resident.insert(c);
                ev.loaded.push((c, data));
            }
        }
        ev.loaded.sort_by(|a, b| self.cell_distance(center, a.0).total_cmp(&self.cell_distance(center, b.0)));

        let far: Vec<ChunkCoord> = self.resident.iter().copied().filter(|&c| self.cell_distance(center, c) > self.unload_radius).collect();
        for c in far {
            self.resident.remove(&c);
            ev.unloaded.push(c);
        }
        let unload_radius = self.unload_radius;
        let stale: Vec<ChunkCoord> = self.requested.keys().copied().filter(|&c| self.cell_distance(center, c) > unload_radius).collect();
        for c in stale {
            self.requested.remove(&c);
        }

        if self.requested.len() < self.max_in_flight {
            let me = self.cell_at(center);
            let r = self.radius.ceil() as i32;
            let mut wanted = Vec::new();
            for dz in -r..=r {
                for dx in -r..=r {
                    let c = ChunkCoord::new(me.x + dx, me.z + dz);
                    let d = self.cell_distance(center, c);
                    if d <= self.radius && !self.resident.contains(&c) && !self.requested.contains_key(&c) {
                        wanted.push((d, c));
                    }
                }
            }
            wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, c) in wanted.into_iter().take(self.max_in_flight - self.requested.len()) {
                let ticket = self.next_ticket;
                self.next_ticket += 1;
                self.requested.insert(c, ticket);
                let (generate, tx) = (self.generate.clone(), self.tx.clone());
                self.jobs.spawn(self.priority, move || {
                    let _ = tx.send((c, ticket, generate(c)));
                });
            }
        }
        ev
    }

    /// True when every cell within the radius of `center` is resident.
    pub fn is_complete(&self, center: DVec3) -> bool {
        let me = self.cell_at(center);
        let r = self.radius.ceil() as i32;
        (-r..=r).all(|dz| {
            (-r..=r).all(|dx| {
                let c = ChunkCoord::new(me.x + dx, me.z + dz);
                self.cell_distance(center, c) > self.radius || self.resident.contains(&c)
            })
        })
    }

    /// Blocks until everything around `center` is loaded (startup, teleport).
    pub fn flush(&mut self, center: DVec3) -> CellEvents<T> {
        let mut all = self.update(center);
        while !self.is_complete(center) {
            std::thread::sleep(std::time::Duration::from_millis(1));
            let ev = self.update(center);
            all.loaded.extend(ev.loaded);
            all.unloaded.extend(ev.unloaded);
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_async_and_unloads() {
        let jobs = JobPool::new(2);
        let mut s = CellStreamer::new(jobs, 100.0, 1.0, |c: ChunkCoord| c.x * 1000 + c.z);
        let ev = s.flush(DVec3::new(50.0, 0.0, 50.0));
        // Radius 1 cell around the center of cell (0,0): itself + 4 neighbours.
        assert_eq!(ev.loaded.len(), 5);
        assert_eq!(ev.loaded[0], (ChunkCoord::new(0, 0), 0));
        assert!(ev.loaded.iter().all(|(c, v)| *v == c.x * 1000 + c.z));
        let ev = s.flush(DVec3::new(5050.0, 0.0, 50.0));
        assert_eq!(ev.unloaded.len(), 5);
        assert_eq!(s.resident_count(), 5);
    }
}
