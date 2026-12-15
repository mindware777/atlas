use atlas_core::math::{DVec3, Quat, Vec3};

use crate::{PhysicsWorld, Terrain};

#[derive(Clone, Copy, Debug)]
pub struct VehicleParams {
    pub wheelbase: f32,
    pub half_width: f32,
    pub half_length: f32,
    /// Collision height above the ground.
    pub height: f32,
    pub max_speed: f32,
    pub max_reverse: f32,
    pub acceleration: f32,
    pub braking: f32,
    /// Quadratic air drag coefficient.
    pub drag: f32,
    pub rolling_resistance: f32,
    pub max_steer: f32,
    pub steer_speed: f32,
    pub wheel_radius: f32,
}

impl Default for VehicleParams {
    fn default() -> Self {
        Self {
            wheelbase: 2.4,
            half_width: 1.0,
            half_length: 2.2,
            height: 1.8,
            max_speed: 38.0,
            max_reverse: 8.0,
            acceleration: 9.0,
            braking: 22.0,
            drag: 0.004,
            rolling_resistance: 0.6,
            max_steer: 0.6,
            steer_speed: 2.5,
            wheel_radius: 0.55,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VehicleInput {
    /// -1 (brake / reverse) ..= 1 (accelerate).
    pub throttle: f32,
    /// -1 (left) ..= 1 (right).
    pub steer: f32,
    pub handbrake: bool,
}

/// Arcade car: bicycle-model steering, glued to the terrain, pitched and
/// rolled to follow it. Collides with static colliders as three circles.
#[derive(Clone, Debug)]
pub struct VehicleBody {
    pub position: DVec3,
    /// Heading: 0 = facing +Z.
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    /// Forward speed in m/s (negative when reversing).
    pub speed: f32,
    pub steer: f32,
    /// Accumulated wheel rotation in radians, for rendering.
    pub wheel_angle: f32,
    pub params: VehicleParams,
}

impl VehicleBody {
    pub fn new(position: DVec3, yaw: f32, params: VehicleParams) -> Self {
        Self { position, yaw, pitch: 0.0, roll: 0.0, speed: 0.0, steer: 0.0, wheel_angle: 0.0, params }
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos())
    }

    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.pitch) * Quat::from_rotation_z(self.roll)
    }

    /// Advances the simulation. Returns the speed lost in a collision, if any.
    pub fn step(&mut self, input: VehicleInput, world: &PhysicsWorld, terrain: &impl Terrain, dt: f32) -> Option<f32> {
        let p = self.params;

        // Steering: slower response and less lock at speed.
        let lock = p.max_steer / (1.0 + self.speed.abs() * 0.04);
        let target = input.steer.clamp(-1.0, 1.0) * lock;
        let delta = (target - self.steer).clamp(-p.steer_speed * dt, p.steer_speed * dt);
        self.steer += delta;

        // Longitudinal forces.
        let t = input.throttle.clamp(-1.0, 1.0);
        let mut accel = 0.0;
        if t > 0.0 {
            accel = if self.speed < -0.3 { p.braking * t } else { p.acceleration * t * (1.0 - self.speed / p.max_speed).max(0.0) };
        } else if t < 0.0 {
            accel = if self.speed > 0.3 { p.braking * t } else { p.acceleration * 0.6 * t * (1.0 + self.speed / p.max_reverse).max(0.0) };
        }
        // Gravity along the slope.
        accel -= 9.81 * self.pitch.sin();
        let resist = p.drag * self.speed * self.speed.abs() + p.rolling_resistance * self.speed.signum();
        let mut new_speed = self.speed + (accel - resist) * dt;
        if input.handbrake {
            new_speed -= new_speed.signum() * (p.braking * 1.2 * dt).min(new_speed.abs());
        }
        // Don't let drag/brakes flip the direction of travel.
        if t == 0.0 && new_speed.signum() != self.speed.signum() {
            new_speed = 0.0;
        }
        self.speed = new_speed;

        // Bicycle model yaw rate (positive steer = right = clockwise from above).
        self.yaw -= self.speed / p.wheelbase * self.steer.tan() * dt;
        let fwd = self.forward();
        let mut x = self.position.x + (fwd.x * self.speed * dt) as f64;
        let mut z = self.position.z + (fwd.z * self.speed * dt) as f64;

        // Collide as three circles along the body.
        let mut impact = None;
        let y = self.position.y as f32 + 0.3;
        let offsets = [-(p.half_length - p.half_width), 0.0, p.half_length - p.half_width];
        for &o in &offsets {
            let (mut cx, mut cz) = (x + (fwd.x * o) as f64, z + (fwd.z * o) as f64);
            let (dx, dz) = world.resolve_circle(&mut cx, &mut cz, y, p.height, p.half_width);
            if dx != 0.0 || dz != 0.0 {
                x += dx;
                z += dz;
                // Lose speed in proportion to how head-on the hit was.
                let n = Vec3::new(dx as f32, 0.0, dz as f32).normalize_or_zero();
                let head_on = (-n.dot(fwd * self.speed.signum())).max(0.0);
                if head_on > 0.2 {
                    let lost = self.speed.abs() * head_on;
                    impact = Some(impact.map_or(lost, |l: f32| l.max(lost)));
                    self.speed *= 1.0 - head_on * 0.85;
                }
            }
        }

        // Follow the terrain using the four wheel contact points.
        // forward × up: +X is the car's left when it faces +Z.
        let right = Vec3::new(-fwd.z, 0.0, fwd.x);
        let hl = p.wheelbase * 0.5;
        let hw = p.half_width * 0.8;
        let sample = |f: f32, r: f32| terrain.height_at(x + (fwd.x * f + right.x * r) as f64, z + (fwd.z * f + right.z * r) as f64);
        let (fl, fr, bl, br) = (sample(hl, -hw), sample(hl, hw), sample(-hl, -hw), sample(-hl, hw));
        self.pitch = (((fl + fr) - (bl + br)) * 0.5 / (2.0 * hl)).atan();
        self.roll = (((fl + bl) - (fr + br)) * 0.5 / (2.0 * hw)).atan();
        let ground = (fl + fr + bl + br) * 0.25;
        self.position = DVec3::new(x, ground as f64, z);
        self.wheel_angle += self.speed * dt / p.wheel_radius;
        impact
    }
}
