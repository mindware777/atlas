use atlas_core::math::{DVec3, Vec2, Vec3};

use crate::{PhysicsWorld, Terrain};

const GRAVITY: f32 = 22.0;
/// Steepest walkable slope (rise / run).
const MAX_SLOPE: f32 = 1.4;
const STEP_SNAP: f32 = 0.45;

/// Kinematic capsule-ish character: a vertical cylinder that walks on the
/// terrain and slides along static colliders.
#[derive(Clone, Debug)]
pub struct CharacterBody {
    /// Feet position.
    pub position: DVec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub height: f32,
    pub grounded: bool,
}

impl CharacterBody {
    pub fn new(position: DVec3, radius: f32, height: f32) -> Self {
        Self { position, velocity: Vec3::ZERO, radius, height, grounded: false }
    }

    /// `wish` is the desired horizontal velocity (x, z) in m/s.
    pub fn step(&mut self, world: &PhysicsWorld, terrain: &impl Terrain, wish: Vec2, jump_speed: Option<f32>, dt: f32) {
        // Full control on the ground, limited in the air.
        let control = if self.grounded { 1.0 } else { 0.08 };
        self.velocity.x += (wish.x - self.velocity.x) * control;
        self.velocity.z += (wish.y - self.velocity.z) * control;
        if self.grounded {
            self.velocity.y = 0.0;
            if let Some(j) = jump_speed {
                self.velocity.y = j;
                self.grounded = false;
            }
        }
        if !self.grounded {
            self.velocity.y -= GRAVITY * dt;
        }

        let old = self.position;
        let mut x = old.x + (self.velocity.x * dt) as f64;
        let mut z = old.z + (self.velocity.z * dt) as f64;

        // Refuse steep climbs (slide along them instead of walking up).
        let (h_old, h_new) = (terrain.height_at(old.x, old.z), terrain.height_at(x, z));
        let run = ((x - old.x).hypot(z - old.z)) as f32;
        if self.grounded && run > 1e-4 && (h_new - h_old) / run > MAX_SLOPE {
            x = old.x;
            z = old.z;
            self.velocity.x = 0.0;
            self.velocity.z = 0.0;
        }

        let y = old.y as f32 + self.velocity.y * dt;
        let (px, pz) = world.resolve_circle(&mut x, &mut z, y, self.height, self.radius);
        if px != 0.0 || pz != 0.0 {
            // Remove the velocity component going into the obstacle.
            let n = Vec2::new(px as f32, pz as f32).normalize_or_zero();
            let v = Vec2::new(self.velocity.x, self.velocity.z);
            let into = v.dot(n);
            if into < 0.0 {
                self.velocity.x -= n.x * into;
                self.velocity.z -= n.y * into;
            }
        }

        let ground = terrain.height_at(x, z);
        let mut y = y;
        if y <= ground || (self.grounded && self.velocity.y <= 0.0 && y - ground < STEP_SNAP) {
            y = ground;
            self.grounded = true;
            self.velocity.y = 0.0;
        } else {
            self.grounded = false;
        }
        self.position = DVec3::new(x, y as f64, z);
    }
}
