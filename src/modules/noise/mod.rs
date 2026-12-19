//! Native 3D Perlin, fused multi-octave `NoiseStack`, and trilinear interpolation engine.
//!
//! Organized into:
//! - [`perlin`]: 3D Perlin permutation/gradient tables and `DirectByteBuffer` octave fill
//! - [`simplex`]: 2D simplex noise and the End-island height field
//! - [`stack`]: fused multi-octave AVX2+FMA+Rayon `NoiseStack` / `PerlinNoise` / `SmearedPerlinNoise`
//! - [`interp`]: collapsed-XZ AVX2+FMA+Rayon trilinear volume interpolation

pub mod interp;
pub mod perlin;
pub mod simplex;
pub mod stack;
pub mod upscale;

pub use interp::*;
pub use perlin::*;
pub use simplex::*;
pub use stack::*;
pub use upscale::*;

/// Generic 3D vector for grid coordinates, sizes, offsets, and scales.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Vec3<T> {
    pub x: T,
    pub y: T,
    pub z: T,
}

impl<T> Vec3<T> {
    #[inline(always)]
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self { x, y, z }
    }
}

/// 3D sampling grid descriptor matching Minecraft's `DensityVolume`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VolumeGrid {
    pub size: Vec3<usize>,
    pub min: Vec3<i32>,
    pub step: Vec3<i32>,
}

impl VolumeGrid {
    #[inline(always)]
    pub const fn new(size: Vec3<usize>, min: Vec3<i32>, step: Vec3<i32>) -> Self {
        Self { size, min, step }
    }

    #[inline(always)]
    pub const fn total(&self) -> usize {
        self.size.x * self.size.y * self.size.z
    }
}

/// Frequency scale and amplitude multiplier for noise stack evaluation.
#[derive(Copy, Clone, Debug)]
pub struct NoiseScale {
    pub xz: f64,
    pub y: f64,
    pub amplitude: f32,
}

impl NoiseScale {
    #[inline(always)]
    pub const fn new(xz: f64, y: f64, amplitude: f32) -> Self {
        Self { xz, y, amplitude }
    }
}
