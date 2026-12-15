//! Camera and lighting environment (sun, sky, fog), plus a day/night cycle.

use atlas_core::math::{DVec3, Vec3, smoothstep};

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: DVec3,
    /// Unit view direction.
    pub forward: Vec3,
    pub fov_y: f32,
    pub near: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { position: DVec3::new(0.0, 2.0, 5.0), forward: -Vec3::Z, fov_y: 60f32.to_radians(), near: 0.1 }
    }
}

/// A point or spot light, gathered per frame with
/// [`Renderer::add_light`](crate::Renderer::add_light). No shadows.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    pub position: DVec3,
    /// Linear RGB radiance scale (color × intensity).
    pub color: Vec3,
    /// Influence ends smoothly at this distance (meters).
    pub radius: f32,
    /// Spot light: unit direction plus inner/outer cone half-angles in
    /// radians. `None` = omnidirectional.
    pub spot: Option<(Vec3, f32, f32)>,
}

/// All colors are linear RGB.
#[derive(Clone, Copy, Debug)]
pub struct Environment {
    /// Unit vector pointing toward the sun (or moon at night).
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub sky_zenith: Vec3,
    pub sky_horizon: Vec3,
    pub ambient_sky: Vec3,
    pub ambient_ground: Vec3,
    pub fog_color: Vec3,
    pub fog_density: f32,
    pub exposure: f32,
    pub shadows: bool,
    /// Half-size in meters of the square region the sun shadow map covers.
    /// Small values give crisp shadows (interiors), large ones reach far.
    pub shadow_extent: f32,
    /// World point the shadow region is centered on; `None` follows the
    /// camera (a bit ahead of it).
    pub shadow_center: Option<DVec3>,
    /// Sun visibility beyond the shadow region: 1 = lit (open worlds),
    /// 0 = shadowed (interiors, where most space is under a roof).
    pub shadow_fallback: f32,
}

impl Default for Environment {
    fn default() -> Self {
        Self::day_cycle(10.0)
    }
}

fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a.lerp(b, t.clamp(0.0, 1.0))
}

impl Environment {
    /// Lighting for a time of day in hours (0..24). The sun rises at 6 and
    /// sets at 18; at night a dim bluish moon takes over.
    pub fn day_cycle(hours: f32) -> Self {
        let h = hours.rem_euclid(24.0);
        // Sun angle: 0 at 6:00 (east horizon), PI at 18:00 (west).
        let angle = (h - 6.0) / 12.0 * std::f32::consts::PI;
        let tilt = 0.45f32; // sun path tilted toward the south
        let sun = Vec3::new(angle.cos(), angle.sin(), -tilt).normalize_or_zero();
        let elevation = sun.y;

        let day = smoothstep(-0.05, 0.25, elevation);
        let dusk = (1.0 - smoothstep(0.0, 0.35, elevation.abs())) * smoothstep(-0.25, 0.0, elevation);

        let noon_sun = Vec3::new(1.0, 0.95, 0.85) * 2.6;
        let dusk_sun = Vec3::new(1.0, 0.45, 0.18) * 2.2;
        let moon = Vec3::new(0.35, 0.45, 0.75) * 0.25;
        let sun_color = mix(mix(moon, dusk_sun, smoothstep(-0.12, 0.02, elevation)), noon_sun, smoothstep(0.08, 0.45, elevation));

        // At night, light comes from the moon, opposite the sun.
        let light_dir = if elevation > -0.08 { Vec3::new(sun.x, sun.y.max(0.05), sun.z).normalize_or_zero() } else { (-sun + Vec3::new(0.0, 0.3, 0.0)).normalize_or_zero() };

        let zenith = mix(Vec3::new(0.01, 0.015, 0.04), Vec3::new(0.12, 0.3, 0.75), day);
        let mut horizon = mix(Vec3::new(0.02, 0.03, 0.07), Vec3::new(0.55, 0.7, 0.9), day);
        horizon = mix(horizon, Vec3::new(0.95, 0.45, 0.2), dusk * 0.8);

        let ambient_sky = mix(Vec3::new(0.03, 0.04, 0.09), Vec3::new(0.28, 0.36, 0.5), day);
        let ambient_ground = mix(Vec3::new(0.02, 0.02, 0.03), Vec3::new(0.16, 0.14, 0.1), day);

        Self {
            sun_dir: light_dir,
            sun_color,
            sky_zenith: zenith,
            sky_horizon: horizon,
            ambient_sky,
            ambient_ground,
            fog_color: horizon,
            fog_density: 0.0025,
            exposure: mix(Vec3::splat(2.2), Vec3::splat(0.85), day).x,
            shadows: true,
            shadow_extent: 60.0,
            shadow_center: None,
            shadow_fallback: 1.0,
        }
    }
}
