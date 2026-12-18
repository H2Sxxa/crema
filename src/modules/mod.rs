//! Modular native Rust performance acceleration subsystems for Minecraft.
//!
//! Each module can be independently enabled or disabled via [`crate::config::CremaConfig`].

pub mod aquifer;
pub mod beardifier;
pub mod biome;
pub mod biome_point;
pub mod biome_quart;
pub mod bitstorage;
pub mod carver;
pub mod compression;
pub mod density_vm;
pub mod lighting;
pub mod meshing;
pub mod noise;
pub mod occlusion;
pub mod scheduler;
pub mod surface;
pub(crate) mod surface_compile;
mod surface_ore;
