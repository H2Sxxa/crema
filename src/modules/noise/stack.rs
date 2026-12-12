//! Fused multi-octave MC 26.3 `NoiseStack` / `PerlinNoise` / `SmearedPerlinNoise`
//! AVX2+FMA+Rayon evaluator and `GlobalRef` stack cache.

use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::config::CremaModule;
use crate::package::{pkg, root};
use crate::stats;

use super::perlin::GRAD_YF;
use super::{NoiseScale, Vec3, VolumeGrid};

mod cache;
mod column;
mod packet;
mod point;
mod prepare;

pub(crate) use cache::extract_any_noise_layers;
pub use packet::PreparedNoiseStack;
pub(crate) use point::{eval_noise_layers_point, eval_noise_layers_point_shifted};
pub(crate) use prepare::{ColumnLayer, FaceCarry};

use cache::extract_or_lookup_stack_layers;
use column::eval_prepared_column;
use prepare::PreparedLayer;

const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");

/// (or standalone `PerlinNoise` / `SmearedPerlinNoise`).
#[derive(Clone)]
pub struct NoiseLayerSpec {
    pub id: u64,
    pub perm: [u8; 512],
    /// `p16[i] = perm[i] | (perm[i + 1] << 8)`: one load yields both corner hashes.
    p16: [u16; 512],
    /// `[grad_y(perm[i]), grad_y(perm[i + 1])]`, folded once per layer so the
    /// two Y-corner gradients arrive in a single 8-byte load.
    gy_pair: [[f32; 2]; 512],
    pub offset_x: f64,
    pub offset_y: f64,
    pub offset_z: f64,
    pub frequency: f64,
    pub amplitude: f32,
    /// `Some(fudge_y_scale)` for `SmearedPerlinNoise`, `None` for `PerlinNoise`.
    pub fudge_y_scale: Option<f64>,
}

impl NoiseLayerSpec {
    fn next_id() -> u64 {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    }

    pub fn from_perms_256(
        perms_256: &[u8; 256],
        offset_x: f64,
        offset_y: f64,
        offset_z: f64,
        frequency: f64,
        amplitude: f32,
        fudge_y_scale: Option<f64>,
    ) -> Self {
        let mut perm = [0u8; 512];
        perm[..256].copy_from_slice(perms_256);
        perm[256..].copy_from_slice(perms_256);

        let mut p16 = [0u16; 512];
        for i in 0..511 {
            p16[i] = perm[i] as u16 | ((perm[i + 1] as u16) << 8);
        }
        p16[511] = perm[511] as u16;

        let mut gy_pair = [[0.0f32; 2]; 512];
        for i in 0..511 {
            gy_pair[i] = [
                GRAD_YF[(perm[i] & 15) as usize],
                GRAD_YF[(perm[i + 1] & 15) as usize],
            ];
        }
        gy_pair[511] = [GRAD_YF[(perm[511] & 15) as usize]; 2];

        Self {
            id: Self::next_id(),
            perm,
            p16,
            gy_pair,
            offset_x,
            offset_y,
            offset_z,
            frequency,
            amplitude,
            fudge_y_scale,
        }
    }
}

/// Fused multi-octave evaluator for `NoiseStack#addToVolume` (and single-layer
/// `PerlinNoise` / `SmearedPerlinNoise`).
///
/// Accumulates ALL layers into each L1-hot Y-column in a single pass with
/// AVX2+FMA and Rayon column parallelism.
pub fn add_noise_stack_to_volume_f32(
    layers: &[NoiseLayerSpec],
    values: &mut [f32],
    grid: VolumeGrid,
    scale: NoiseScale,
) {
    let (size_x, size_y, size_z) = (grid.size.x, grid.size.y, grid.size.z);
    let total = grid.total();
    if total == 0 || layers.is_empty() || values.len() < total {
        return;
    }

    let prepared: Vec<PreparedLayer<'_>> = layers
        .iter()
        .map(|l| PreparedLayer::prepare(l, grid, scale))
        .collect();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let use_avx2 = false;

    let (_guard, par_pool) = crate::pool::enter_adaptive(
        total.saturating_mul(layers.len()) >= 2048 && size_x * size_z >= 4,
    );

    if let Some(pool) = par_pool {
        pool.install(|| {
            values[..total]
                .par_chunks_mut(size_y)
                .enumerate()
                .for_each(|(col_idx, col)| {
                    eval_prepared_column(&prepared, use_avx2, size_x, col_idx, col);
                });
        });
    } else {
        for (col_idx, col) in values[..total].chunks_mut(size_y).enumerate() {
            eval_prepared_column(&prepared, use_avx2, size_x, col_idx, col);
        }
    }
}

/// Evaluates `PerlinNoise#addToVolume` over a `(sizeZ, sizeX, sizeY)` volume
/// (`index = (z * sizeX + x) * sizeY + y`), accumulating `sample * amplitude`
/// into `values`.
pub fn add_perlin_to_volume_f32(
    perms_256: &[u8; 256],
    offset: Vec3<f64>,
    values: &mut [f32],
    grid: VolumeGrid,
    scale: NoiseScale,
) {
    let spec =
        NoiseLayerSpec::from_perms_256(perms_256, offset.x, offset.y, offset.z, 1.0, 1.0, None);
    add_noise_stack_to_volume_f32(&[spec], values, grid, scale);
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) `PerlinNoise#addToVolume`.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = ENGINE_NOISE)]
pub fn add_perlin_to_volume_raw(
    perms: &[i8],
    offset_x: f64,
    offset_y: f64,
    offset_z: f64,
    values: &mut [f32],
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
    xz_scale: f64,
    y_scale: f64,
    amplitude: f32,
) -> bool {
    if !CremaModule::Noise.is_enabled()
        || perms.len() < 256
        || size_x <= 0
        || size_y <= 0
        || size_z <= 0
    {
        return false;
    }
    let mut perms_u8 = [0u8; 256];
    for i in 0..256 {
        perms_u8[i] = perms[i] as u8;
    }
    let grid = VolumeGrid::new(
        Vec3::new(size_x as usize, size_y as usize, size_z as usize),
        Vec3::new(min_x, min_y, min_z),
        Vec3::new(step_x, step_y, step_z),
    );
    add_perlin_to_volume_f32(
        &perms_u8,
        Vec3::new(offset_x, offset_y, offset_z),
        values,
        grid,
        NoiseScale::new(xz_scale, y_scale, amplitude),
    );
    stats::record_noise();
    true
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) `SmearedPerlinNoise#addToVolume`.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = ENGINE_NOISE)]
pub fn add_smeared_perlin_to_volume_raw(
    perms: &[i8],
    offset_x: f64,
    offset_y: f64,
    offset_z: f64,
    fudge_y_scale: f64,
    values: &mut [f32],
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
    xz_scale: f64,
    y_scale: f64,
    amplitude: f32,
) -> bool {
    if !CremaModule::Noise.is_enabled()
        || perms.len() < 256
        || size_x <= 0
        || size_y <= 0
        || size_z <= 0
    {
        return false;
    }
    let mut perms_u8 = [0u8; 256];
    for i in 0..256 {
        perms_u8[i] = perms[i] as u8;
    }
    let spec = NoiseLayerSpec::from_perms_256(
        &perms_u8,
        offset_x,
        offset_y,
        offset_z,
        1.0,
        1.0,
        Some(fudge_y_scale),
    );
    let grid = VolumeGrid::new(
        Vec3::new(size_x as usize, size_y as usize, size_z as usize),
        Vec3::new(min_x, min_y, min_z),
        Vec3::new(step_x, step_y, step_z),
    );
    add_noise_stack_to_volume_f32(
        &[spec],
        values,
        grid,
        NoiseScale::new(xz_scale, y_scale, amplitude),
    );
    stats::record_noise();
    true
}

/// Real MC 26.3 Mixin entrypoint for `NoiseStack#addToVolume(DensityBuffer, DensityVolume, double, double, float)`.
///
/// Fuses ALL 8–16 octave layers (`PerlinNoise` and `SmearedPerlinNoise`) into
/// **one** JNI call, **one** `GlobalRef` cache lookup, **one**
/// `GetPrimitiveArrayCritical` pin, and **one** L1-cache-hot AVX2+FMA+Rayon pass.
#[mocha_native(class = ENGINE_NOISE)]
pub fn add_noise_stack_to_volume_object(
    ctx: &mut NativeContext,
    stack_obj: JvmObject,
    buffer_obj: JvmObject,
    volume_obj: JvmObject,
    xz_scale: f64,
    y_scale: f64,
    amplitude: f32,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    stack_obj.with_jobject(|stack| {
        buffer_obj.with_jobject(|buf| {
            volume_obj.with_jobject(|vol| {
                if stack.is_null() || buf.is_null() || vol.is_null() {
                    return Ok::<_, NativeError>(false);
                }
                let Some(layers) = extract_or_lookup_stack_layers(&mut env, stack)? else {
                    return Ok(false);
                };

                let size_x = McDensityVolume::size_x(&mut env, vol)? as usize;
                let size_y = McDensityVolume::size_y(&mut env, vol)? as usize;
                let size_z = McDensityVolume::size_z(&mut env, vol)? as usize;
                let min_x = McDensityVolume::min_x(&mut env, vol)?;
                let min_y = McDensityVolume::min_y(&mut env, vol)?;
                let min_z = McDensityVolume::min_z(&mut env, vol)?;
                let step_x = McDensityVolume::step_x(&mut env, vol)?;
                let step_y = McDensityVolume::step_y(&mut env, vol)?;
                let step_z = McDensityVolume::step_z(&mut env, vol)?;

                let values_obj = McDensityBuffer::values(&mut env, buf)?;
                if values_obj.is_null() {
                    return Ok(false);
                }

                let grid = VolumeGrid::new(
                    Vec3::new(size_x, size_y, size_z),
                    Vec3::new(min_x, min_y, min_z),
                    Vec3::new(step_x, step_y, step_z),
                );
                let scale = NoiseScale::new(xz_scale, y_scale, amplitude);
                with_array_critical_mut::<f32, _>(&mut env, &values_obj, |slice| {
                    add_noise_stack_to_volume_f32(&layers, slice, grid, scale);
                })?;

                stats::record_noise();
                Ok(true)
            })
        })
    })
}
