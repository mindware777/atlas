//! Open-world infrastructure: everything needed to make a huge world
//! resident around the player without the game managing it by hand.
//!
//! - [`grid`]: chunk coordinates and a simple synchronous streamer.
//! - [`cells`]: asynchronous cell streaming. The game supplies a pure
//!   `generate(cell) -> T` function; it runs on worker threads and the
//!   results arrive on the main thread ready to be activated.
//! - [`terrain`]: quadtree LOD terrain rendered from a [`TerrainSource`]
//!   (heights + colors), visible out to the horizon, plus the exact
//!   height function physics must use so feet and wheels match the mesh.
//! - [`mesh`]: CPU mesh building for procedural geometry (proxies, LODs).
//!
//! What a cell *contains* (props, buildings, people) is game data and
//! lives in the game.

pub mod cells;
pub mod grid;
pub mod mesh;
pub mod terrain;

pub use cells::{CellEvents, CellStreamer};
pub use grid::{ChunkCoord, ChunkStreamer, StreamUpdate};
pub use mesh::{BakeSource, MeshBaker, MeshBuilder};
pub use terrain::{TerrainConfig, TerrainGrid, TerrainLod, TerrainSource, TerrainStats};
