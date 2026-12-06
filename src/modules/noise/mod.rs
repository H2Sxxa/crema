//! Native 3D Perlin, fused multi-octave `NoiseStack`, and trilinear interpolation engine.
//!
//! Organized into:
//! - [`perlin`]: 3D Perlin permutation/gradient tables and `DirectByteBuffer` octave fill
//! - [`stack`]: fused multi-octave AVX2+FMA+Rayon `NoiseStack` / `PerlinNoise` / `SmearedPerlinNoise`
//! - [`interp`]: collapsed-XZ AVX2+FMA+Rayon trilinear volume interpolation

pub mod interp;
pub mod perlin;
pub mod stack;

pub use interp::*;
pub use perlin::*;
pub use stack::*;
