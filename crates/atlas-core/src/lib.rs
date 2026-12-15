//! Foundation layer shared by every other atlas crate.
//!
//! Must stay dependency-free (std only) and must not know about the platform,
//! the GPU or the game.

pub mod config;
pub mod i18n;
pub mod jobs;
pub mod log;
pub mod math;
pub mod noise;
pub mod paths;
pub mod rng;
pub mod vfs;
