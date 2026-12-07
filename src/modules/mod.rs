//! Modular native Rust performance acceleration subsystems for Minecraft.
//!
//! Each module can be independently enabled or disabled via [`crate::config::CremaConfig`].

pub mod bitstorage;
pub mod chunk_fill;
pub mod collision;
pub mod compression;
pub mod density_vm;
pub mod lighting;
pub mod meshing;
pub mod noise;
pub mod pathfinder;
pub mod redstone;
pub mod render;
