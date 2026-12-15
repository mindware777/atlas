//! Physics for an open world, kept deliberately simple:
//!
//! * static colliders (circles and oriented boxes, extruded vertically)
//!   in a spatial hash, added/removed as world chunks stream,
//! * a heightfield terrain supplied by the game,
//! * a kinematic character controller and an arcade vehicle model.
//!
//! Positions are f64 (`DVec3`); collision math runs in f64 on the ground
//! plane, so precision does not degrade far from the origin.

mod character;
mod vehicle;

use std::collections::HashMap;

pub use character::CharacterBody;
pub use vehicle::{VehicleBody, VehicleInput, VehicleParams};

/// Ground height lookup supplied by the game.
pub trait Terrain {
    fn height_at(&self, x: f64, z: f64) -> f32;
}

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Circle { radius: f32 },
    /// Box rotated by `yaw` around +Y.
    Box { half_x: f32, half_z: f32, yaw: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct Collider {
    pub x: f64,
    pub z: f64,
    /// Vertical extent (absolute world heights).
    pub y_min: f32,
    pub y_max: f32,
    pub shape: Shape,
}

impl Collider {
    fn bounding_radius(&self) -> f64 {
        match self.shape {
            Shape::Circle { radius } => radius as f64,
            Shape::Box { half_x, half_z, .. } => (half_x as f64).hypot(half_z as f64),
        }
    }

    /// Push-out vector (x, z) for a vertical circle at (px, pz), if it overlaps.
    pub fn penetration(&self, px: f64, pz: f64, r: f64) -> Option<(f64, f64)> {
        match self.shape {
            Shape::Circle { radius } => {
                let (dx, dz) = (px - self.x, pz - self.z);
                let d = dx.hypot(dz);
                let min = r + radius as f64;
                if d >= min {
                    return None;
                }
                if d < 1e-9 {
                    return Some((min, 0.0));
                }
                Some((dx / d * (min - d), dz / d * (min - d)))
            }
            Shape::Box { half_x, half_z, yaw } => {
                let (s, c) = (yaw as f64).sin_cos();
                let (dx, dz) = (px - self.x, pz - self.z);
                // World → box local (rotate by -yaw around Y).
                let lx = c * dx - s * dz;
                let lz = s * dx + c * dz;
                let (hx, hz) = (half_x as f64, half_z as f64);
                let (cx, cz) = (lx.clamp(-hx, hx), lz.clamp(-hz, hz));
                let (ox, oz) = (lx - cx, lz - cz);
                let d = ox.hypot(oz);
                let (pushx, pushz) = if d > 1e-9 {
                    if d >= r {
                        return None;
                    }
                    (ox / d * (r - d), oz / d * (r - d))
                } else {
                    // Center inside the box: leave through the nearest face.
                    let ex = hx - lx.abs() + r;
                    let ez = hz - lz.abs() + r;
                    if ex < ez { (ex * lx.signum(), 0.0) } else { (0.0, ez * lz.signum()) }
                };
                // Local → world.
                Some((c * pushx + s * pushz, -s * pushx + c * pushz))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColliderId(u32);

/// Static collision world with a uniform spatial hash.
pub struct PhysicsWorld {
    colliders: Vec<Option<Collider>>,
    free: Vec<u32>,
    grid: HashMap<(i32, i32), Vec<u32>>,
    cell: f64,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new(16.0)
    }
}

impl PhysicsWorld {
    pub fn new(cell_size: f64) -> Self {
        Self { colliders: Vec::new(), free: Vec::new(), grid: HashMap::new(), cell: cell_size }
    }

    pub fn len(&self) -> usize {
        self.colliders.len() - self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn cells(&self, x: f64, z: f64, r: f64) -> impl Iterator<Item = (i32, i32)> + use<> {
        let c = self.cell;
        let (x0, x1) = (((x - r) / c).floor() as i32, ((x + r) / c).floor() as i32);
        let (z0, z1) = (((z - r) / c).floor() as i32, ((z + r) / c).floor() as i32);
        (x0..=x1).flat_map(move |cx| (z0..=z1).map(move |cz| (cx, cz)))
    }

    pub fn add(&mut self, collider: Collider) -> ColliderId {
        let id = match self.free.pop() {
            Some(i) => {
                self.colliders[i as usize] = Some(collider);
                i
            }
            None => {
                self.colliders.push(Some(collider));
                self.colliders.len() as u32 - 1
            }
        };
        for cell in self.cells(collider.x, collider.z, collider.bounding_radius()) {
            self.grid.entry(cell).or_default().push(id);
        }
        ColliderId(id)
    }

    pub fn remove(&mut self, id: ColliderId) {
        let Some(c) = self.colliders.get_mut(id.0 as usize).and_then(Option::take) else { return };
        for cell in self.cells(c.x, c.z, c.bounding_radius()) {
            if let Some(list) = self.grid.get_mut(&cell) {
                list.retain(|&i| i != id.0);
                if list.is_empty() {
                    self.grid.remove(&cell);
                }
            }
        }
        self.free.push(id.0);
    }

    /// Calls `f` for every collider whose bounds may touch the circle.
    pub fn query(&self, x: f64, z: f64, r: f64, mut f: impl FnMut(ColliderId, &Collider)) {
        let mut seen: Vec<u32> = Vec::new();
        for cell in self.cells(x, z, r) {
            for &i in self.grid.get(&cell).map_or(&[][..], Vec::as_slice) {
                if !seen.contains(&i) {
                    seen.push(i);
                    if let Some(c) = &self.colliders[i as usize] {
                        f(ColliderId(i), c);
                    }
                }
            }
        }
    }

    /// Pushes a vertical circle (feet at `y`, given `height`) out of all
    /// static colliders. Returns the total correction applied.
    pub fn resolve_circle(&self, x: &mut f64, z: &mut f64, y: f32, height: f32, radius: f32) -> (f64, f64) {
        let (x0, z0) = (*x, *z);
        for _ in 0..4 {
            let mut moved = false;
            let (px, pz) = (*x, *z);
            let mut push = (0.0, 0.0);
            self.query(px, pz, radius as f64 + 0.5, |_, c| {
                if y + height <= c.y_min || y >= c.y_max {
                    return;
                }
                if let Some((dx, dz)) = c.penetration(px + push.0, pz + push.1, radius as f64) {
                    push.0 += dx;
                    push.1 += dz;
                    moved = true;
                }
            });
            *x += push.0;
            *z += push.1;
            if !moved {
                break;
            }
        }
        (*x - x0, *z - z0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_and_box_push() {
        let mut w = PhysicsWorld::default();
        let a = w.add(Collider { x: 0.0, z: 0.0, y_min: 0.0, y_max: 3.0, shape: Shape::Circle { radius: 1.0 } });
        w.add(Collider { x: 10.0, z: 0.0, y_min: 0.0, y_max: 3.0, shape: Shape::Box { half_x: 1.0, half_z: 2.0, yaw: 0.5 } });
        let (mut x, mut z) = (1.2, 0.0);
        w.resolve_circle(&mut x, &mut z, 0.0, 1.8, 0.5);
        assert!((x - 1.5).abs() < 1e-6 && z.abs() < 1e-9);
        // Above the collider: no push.
        let (mut x2, mut z2) = (1.2, 0.0);
        w.resolve_circle(&mut x2, &mut z2, 3.5, 1.8, 0.5);
        assert_eq!(x2, 1.2);
        // Inside the rotated box: ends up outside.
        let (mut bx, mut bz) = (10.1, 0.1);
        w.resolve_circle(&mut bx, &mut bz, 0.0, 1.8, 0.5);
        let b = w.colliders[1].unwrap();
        assert!(b.penetration(bx, bz, 0.5).is_none_or(|(dx, dz)| dx.hypot(dz) < 1e-6));
        w.remove(a);
        let (mut x3, mut z3) = (0.2, 0.0);
        w.resolve_circle(&mut x3, &mut z3, 0.0, 1.8, 0.5);
        assert_eq!(x3, 0.2);
        assert_eq!(w.len(), 1);
    }
}
