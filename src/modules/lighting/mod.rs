//! Native chunk lighting engine: emitter scanning, sky-light heightmap fill,
//! and intra-section 3D 4-bit nibble BFS propagation.
//!
//! Organized into:
//! - [`scan`]: palette-first light emitter scanner & `ChunkSkyLightSources#fillFrom`
//! - [`propagate`]: zero-GC 4-bit nibble 3D BFS propagation & `BlockLightEngine#propagateLightSources`

pub mod propagate;
pub mod scan;
pub mod simd_light;

pub use propagate::*;
pub use scan::*;
pub use simd_light::*;
