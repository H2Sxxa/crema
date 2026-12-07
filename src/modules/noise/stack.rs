//! Fused multi-octave MC 26.3 `NoiseStack` / `PerlinNoise` / `SmearedPerlinNoise`
//! AVX2+FMA+Rayon evaluator and `GlobalRef` stack cache.

use std::sync::{Arc, OnceLock, RwLock};

use mocha_jvm::jni::objects::{GlobalRef, JByteArray, JObject, JObjectArray};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};
use rayon::prelude::*;

use crate::bindings::jdk::JavaSystem;
use crate::bindings::mc::{
    McDensityBuffer, McDensityVolume, McNoiseStack, McNoiseStackLayer, McPerlinNoise,
    McSmearedPerlinNoise,
};
use crate::config::CremaModule;
use crate::stats;

use super::perlin::{
    GRAD_XF, GRAD_YF, GRAD_ZF, compute_fudge_y, grad_dot_xz_f32, grad_y_f32, lerp_f32,
    smoothstep_f32, wrap_coord,
};
use super::{NoiseScale, Vec3, VolumeGrid};

/// (or standalone `PerlinNoise` / `SmearedPerlinNoise`).
#[derive(Clone)]
pub struct NoiseLayerSpec {
    pub perm: [u8; 512],
    pub offset_x: f64,
    pub offset_y: f64,
    pub offset_z: f64,
    pub frequency: f64,
    pub amplitude: f32,
    /// `Some(fudge_y_scale)` for `SmearedPerlinNoise`, `None` for `PerlinNoise`.
    pub fudge_y_scale: Option<f64>,
}

impl NoiseLayerSpec {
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
        Self {
            perm,
            offset_x,
            offset_y,
            offset_z,
            frequency,
            amplitude,
            fudge_y_scale,
        }
    }
}

#[inline(always)]
fn fade_f32(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn grad_dot_f32(hash: u8, x: f32, y: f32, z: f32) -> f32 {
    let h = (hash & 15) as usize;
    GRAD_XF[h] * x + GRAD_YF[h] * y + GRAD_ZF[h] * z
}

/// Evaluates a slice of [`NoiseLayerSpec`] at a single 3D point `(bx, by, bz)`.
#[inline(always)]
pub(crate) fn eval_noise_layers_point(
    layers: &[NoiseLayerSpec],
    bx: f64,
    by: f64,
    bz: f64,
    xz_scale: f64,
    y_scale: f64,
) -> f32 {
    let mut sum = 0.0f32;
    for layer in layers {
        let f_xz = xz_scale * layer.frequency;
        let f_y = y_scale * layer.frequency;
        let x = bx * f_xz + layer.offset_x;
        let y = by * f_y + layer.offset_y;
        let z = bz * f_xz + layer.offset_z;

        let xi = x.floor();
        let yi = y.floor();
        let zi = z.floor();
        let xf = (x - xi) as f32;
        let zf = (z - zi) as f32;
        let yf_raw = (y - yi) as f32;
        let yf = match layer.fudge_y_scale {
            Some(fudge) if fudge != 0.0 => {
                let raw_y = y - layer.offset_y;
                let clamped = (raw_y / fudge).floor() * fudge;
                (y - clamped) as f32
            }
            _ => yf_raw,
        };

        let xi_u = (xi as i64 as i32 & 255) as usize;
        let yi_u = (yi as i64 as i32 & 255) as usize;
        let zi_u = (zi as i64 as i32 & 255) as usize;
        let u = fade_f32(xf);
        let v = fade_f32(yf_raw);
        let w = fade_f32(zf);

        let p = &layer.perm;
        let a = p[xi_u] as usize + yi_u;
        let aa = p[a] as usize + zi_u;
        let ab = p[a + 1] as usize + zi_u;
        let b = p[xi_u + 1] as usize + yi_u;
        let ba = p[b] as usize + zi_u;
        let bb = p[b + 1] as usize + zi_u;

        let g000 = grad_dot_f32(p[aa], xf, yf, zf);
        let g100 = grad_dot_f32(p[ba], xf - 1.0, yf, zf);
        let g010 = grad_dot_f32(p[ab], xf, yf - 1.0, zf);
        let g110 = grad_dot_f32(p[bb], xf - 1.0, yf - 1.0, zf);
        let g001 = grad_dot_f32(p[aa + 1], xf, yf, zf - 1.0);
        let g101 = grad_dot_f32(p[ba + 1], xf - 1.0, yf, zf - 1.0);
        let g011 = grad_dot_f32(p[ab + 1], xf, yf - 1.0, zf - 1.0);
        let g111 = grad_dot_f32(p[bb + 1], xf - 1.0, yf - 1.0, zf - 1.0);

        let x00 = g000 + u * (g100 - g000);
        let x10 = g010 + u * (g110 - g010);
        let x01 = g001 + u * (g101 - g001);
        let x11 = g011 + u * (g111 - g011);
        let y0 = x00 + v * (x10 - x00);
        let y1 = x01 + v * (x11 - x01);
        sum += (y0 + w * (y1 - y0)) * layer.amplitude;
    }
    sum
}

/// Extracts [`NoiseLayerSpec`]s from any MC 26.3 `Noise` object
/// (`NoiseStack`, `SmearedPerlinNoise`, or `PerlinNoise`).
pub(crate) fn extract_any_noise_layers(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    noise_obj: &JObject<'_>,
) -> Result<Option<Arc<Vec<NoiseLayerSpec>>>, NativeError> {
    if noise_obj.is_null() {
        return Ok(None);
    }
    if McNoiseStack::is_instance(env, noise_obj)? {
        return extract_or_lookup_stack_layers(env, noise_obj);
    }
    if McPerlinNoise::is_instance(env, noise_obj)? {
        let perms_obj = McPerlinNoise::perms(env, noise_obj)?;
        if perms_obj.is_null() {
            return Ok(None);
        }
        let perms_arr = JByteArray::from(perms_obj);
        let mut perms_i8 = [0i8; 256];
        env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
        let perms_u8 = perms_i8.map(|b| b as u8);
        let ox = McPerlinNoise::offset_x(env, noise_obj)?;
        let oy = McPerlinNoise::offset_y(env, noise_obj)?;
        let oz = McPerlinNoise::offset_z(env, noise_obj)?;
        let fudge = if McSmearedPerlinNoise::is_instance(env, noise_obj)? {
            Some(McSmearedPerlinNoise::fudge_y_scale(env, noise_obj)?)
        } else {
            None
        };
        return Ok(Some(Arc::new(vec![NoiseLayerSpec::from_perms_256(
            &perms_u8, ox, oy, oz, 1.0, 1.0, fudge,
        )])));
    }
    Ok(None)
}

struct PreparedLayer<'a> {
    perm: &'a [u8; 512],
    amplitude: f32,
    xi: Vec<usize>,
    xf: Vec<f32>,
    u: Vec<f32>,
    zi: Vec<usize>,
    zf: Vec<f32>,
    w: Vec<f32>,
    /// Precomputed contiguous `(yi, start, end)` runs for branchless AVX2 inner loops.
    y_runs: Vec<(usize, usize, usize)>,
    yf_grad: Vec<f32>,
    v: Vec<f32>,
}

impl<'a> PreparedLayer<'a> {
    fn prepare(layer: &'a NoiseLayerSpec, grid: VolumeGrid, scale: NoiseScale) -> Self {
        let (size_x, size_y, size_z) = (grid.size.x, grid.size.y, grid.size.z);
        let (min_x, min_y, min_z) = (grid.min.x, grid.min.y, grid.min.z);
        let (step_x, step_y, step_z) = (grid.step.x, grid.step.y, grid.step.z);
        let eff_xz = scale.xz * layer.frequency;
        let eff_y = scale.y * layer.frequency;
        let eff_amp = scale.amplitude * layer.amplitude;

        let mut xi = Vec::with_capacity(size_x);
        let mut xf = Vec::with_capacity(size_x);
        let mut u = Vec::with_capacity(size_x);
        for ix in 0..size_x {
            let wx = wrap_coord((min_x + (ix as i32) * step_x) as f64 * eff_xz) + layer.offset_x;
            let x_floor = wx.floor();
            let f = (wx - x_floor) as f32;
            xi.push((x_floor as i32 & 255) as usize);
            xf.push(f);
            u.push(smoothstep_f32(f));
        }

        let mut zi = Vec::with_capacity(size_z);
        let mut zf = Vec::with_capacity(size_z);
        let mut w = Vec::with_capacity(size_z);
        for iz in 0..size_z {
            let wz = wrap_coord((min_z + (iz as i32) * step_z) as f64 * eff_xz) + layer.offset_z;
            let z_floor = wz.floor();
            let f = (wz - z_floor) as f32;
            zi.push((z_floor as i32 & 255) as usize);
            zf.push(f);
            w.push(smoothstep_f32(f));
        }

        let mut yi = Vec::with_capacity(size_y);
        let mut yf_grad = Vec::with_capacity(size_y);
        let mut v = Vec::with_capacity(size_y);
        match layer.fudge_y_scale {
            Some(fudge_scale) => {
                for iy in 0..size_y {
                    let y_raw = (min_y + (iy as i32) * step_y) as f64 * eff_y;
                    let wy = wrap_coord(y_raw) + layer.offset_y;
                    let y_floor = wy.floor();
                    let y_frac = wy - y_floor;
                    let yf = y_frac as f32;
                    let y_fudged = (y_frac - compute_fudge_y(y_raw, y_frac, fudge_scale)) as f32;
                    yi.push((y_floor as i32 & 255) as usize);
                    yf_grad.push(y_fudged);
                    v.push(smoothstep_f32(yf));
                }
            }
            None => {
                for iy in 0..size_y {
                    let wy =
                        wrap_coord((min_y + (iy as i32) * step_y) as f64 * eff_y) + layer.offset_y;
                    let y_floor = wy.floor();
                    let yf = (wy - y_floor) as f32;
                    yi.push((y_floor as i32 & 255) as usize);
                    yf_grad.push(yf);
                    v.push(smoothstep_f32(yf));
                }
            }
        }

        let mut y_runs: Vec<(usize, usize, usize)> = Vec::with_capacity(size_y.min(64));
        let mut run_start = 0usize;
        while run_start < size_y {
            let cur_yi = yi[run_start];
            let mut run_end = run_start + 1;
            while run_end < size_y && yi[run_end] == cur_yi {
                run_end += 1;
            }
            y_runs.push((cur_yi, run_start, run_end));
            run_start = run_end;
        }

        Self {
            perm: &layer.perm,
            amplitude: eff_amp,
            xi,
            xf,
            u,
            zi,
            zf,
            w,
            y_runs,
            yf_grad,
            v,
        }
    }
}

/// Evaluates one `(iz, ix)` Y-column of a single prepared layer using
/// collapsed-XZ trilinear interpolation and per-Y-cell gradient caching.
///
/// Inside each Y-cell (`yi == prev_yi`), the entire 3D Perlin evaluation
/// reduces to 4 FMA operations per voxel while remaining mathematically
/// equivalent to `Mth.lerp3`.
#[inline(always)]
fn eval_prepared_layer_column_scalar(
    layer: &PreparedLayer<'_>,
    iz: usize,
    ix: usize,
    col: &mut [f32],
) {
    let p = layer.perm;
    let xi = layer.xi[ix];
    let xf = layer.xf[ix];
    let xf1 = xf - 1.0;
    let u = layer.u[ix];

    let zi = layer.zi[iz];
    let zf = layer.zf[iz];
    let zf1 = zf - 1.0;
    let w = layer.w[iz];

    let px0 = p[xi] as usize;
    let px1 = p[xi + 1] as usize;
    let amp = layer.amplitude;

    let yf_s = &layer.yf_grad;
    let v_s = &layer.v;

    for &(yi, start, end) in &layer.y_runs {
        let a = px0 + yi;
        let b = px1 + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;

        let h000 = p[aa];
        let h100 = p[ba];
        let h010 = p[ab];
        let h110 = p[bb];
        let h001 = p[aa + 1];
        let h101 = p[ba + 1];
        let h011 = p[ab + 1];
        let h111 = p[bb + 1];

        let b0_xz = lerp_f32(u, grad_dot_xz_f32(h000, xf, zf), grad_dot_xz_f32(h100, xf1, zf));
        let b1_xz = lerp_f32(u, grad_dot_xz_f32(h001, xf, zf1), grad_dot_xz_f32(h101, xf1, zf1));
        let bot_xz = lerp_f32(w, b0_xz, b1_xz);

        let b0_y = lerp_f32(u, grad_y_f32(h000), grad_y_f32(h100));
        let b1_y = lerp_f32(u, grad_y_f32(h001), grad_y_f32(h101));
        let bot_y = lerp_f32(w, b0_y, b1_y);

        let t0_xz = lerp_f32(u, grad_dot_xz_f32(h010, xf, zf), grad_dot_xz_f32(h110, xf1, zf));
        let t1_xz = lerp_f32(u, grad_dot_xz_f32(h011, xf, zf1), grad_dot_xz_f32(h111, xf1, zf1));
        let top_xz = lerp_f32(w, t0_xz, t1_xz);

        let t0_y = lerp_f32(u, grad_y_f32(h010), grad_y_f32(h110));
        let t1_y = lerp_f32(u, grad_y_f32(h011), grad_y_f32(h111));
        let top_y = lerp_f32(w, t0_y, t1_y);

        // Branchless contiguous run -> auto-vectorizes to 8-wide AVX2 FMA.
        let dst_run = &mut col[start..end];
        let yf_run = &yf_s[start..end];
        let v_run = &v_s[start..end];
        for i in 0..dst_run.len() {
            let yf = yf_run[i];
            let v = v_run[i];
            let y_bot = bot_y.mul_add(yf, bot_xz);
            let y_top = top_y.mul_add(yf - 1.0, top_xz);
            let sample = v.mul_add(y_top - y_bot, y_bot);
            dst_run[i] = sample.mul_add(amp, dst_run[i]);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_prepared_layers_column_avx2(
    layers: &[PreparedLayer<'_>],
    iz: usize,
    ix: usize,
    col: &mut [f32],
) {
    for layer in layers {
        eval_prepared_layer_column_scalar(layer, iz, ix, col);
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

    let eval_col = |col_idx: usize, col: &mut [f32]| {
        let iz = col_idx / size_x;
        let ix = col_idx % size_x;
        if use_avx2 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
            unsafe {
                eval_prepared_layers_column_avx2(&prepared, iz, ix, col);
            }
        } else {
            for layer in &prepared {
                eval_prepared_layer_column_scalar(layer, iz, ix, col);
            }
        }
    };

    // Parallelize across `(z, x)` columns whenever total work justifies Rayon dispatch.
    if total.saturating_mul(layers.len()) >= 2048 && size_x * size_z >= 4 {
        values[..total]
            .par_chunks_mut(size_y)
            .enumerate()
            .for_each(|(col_idx, col)| eval_col(col_idx, col));
    } else {
        for (col_idx, col) in values[..total].chunks_mut(size_y).enumerate() {
            eval_col(col_idx, col);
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
    let spec = NoiseLayerSpec::from_perms_256(
        perms_256, offset.x, offset.y, offset.z, 1.0, 1.0, None,
    );
    add_noise_stack_to_volume_f32(&[spec], values, grid, scale);
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) `PerlinNoise#addToVolume`.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_NOISE)]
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
#[mocha_native(class = crate::package::ENGINE_NOISE)]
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
    add_noise_stack_to_volume_f32(&[spec], values, grid, NoiseScale::new(xz_scale, y_scale, amplitude));
    stats::record_noise();
    true
}

/// Real MC 26.3 Mixin entrypoint for `PerlinNoise#addToVolume(DensityBuffer, DensityVolume, double, double, float)`.
///
/// Uses declarative `#[mocha_bind]` cached JNI bindings, `GetPrimitiveArrayCritical`
/// on `DensityBuffer.values` (`float[]`), precomputed Y tables, and Rayon column
/// parallelism for large volumes.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn add_perlin_to_volume_object(
    ctx: &mut NativeContext,
    noise_obj: JvmObject,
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
    noise_obj.with_jobject(|noise| {
        buffer_obj.with_jobject(|buf| {
            volume_obj.with_jobject(|vol| {
                if noise.is_null() || buf.is_null() || vol.is_null() {
                    return Ok::<_, NativeError>(false);
                }

                let perms_obj = McPerlinNoise::perms(&mut env, noise)?;
                if perms_obj.is_null() {
                    return Ok(false);
                }
                let perms_arr = JByteArray::from(perms_obj);
                let mut perms_i8 = [0i8; 256];
                env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
                let perms_u8: [u8; 256] = perms_i8.map(|b| b as u8);

                let offset_x = McPerlinNoise::offset_x(&mut env, noise)?;
                let offset_y = McPerlinNoise::offset_y(&mut env, noise)?;
                let offset_z = McPerlinNoise::offset_z(&mut env, noise)?;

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
                let offset = Vec3::new(offset_x, offset_y, offset_z);
                let scale = NoiseScale::new(xz_scale, y_scale, amplitude);
                with_array_critical_mut::<f32, _>(&mut env, &values_obj, |slice| {
                    add_perlin_to_volume_f32(&perms_u8, offset, slice, grid, scale);
                })?;

                stats::record_noise();
                Ok(true)
            })
        })
    })
}

struct CachedNoiseStack {
    id_hash: i32,
    stack_ref: GlobalRef,
    /// `None` means this stack contains an unsupported custom `Noise` layer.
    layers: Option<Arc<Vec<NoiseLayerSpec>>>,
}

static NOISE_STACK_CACHE: OnceLock<RwLock<Vec<CachedNoiseStack>>> = OnceLock::new();

fn stack_cache() -> &'static RwLock<Vec<CachedNoiseStack>> {
    NOISE_STACK_CACHE.get_or_init(|| RwLock::new(Vec::with_capacity(64)))
}

fn extract_or_lookup_stack_layers(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    stack: &JObject<'_>,
) -> Result<Option<Arc<Vec<NoiseLayerSpec>>>, NativeError> {
    let id_hash = JavaSystem::identity_hash_code(env, stack)?;

    // Fast path: read-lock cache hit (0 field reads for all 8-16 layers!).
    {
        let cache = stack_cache()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for entry in cache.iter() {
            if entry.id_hash == id_hash
                && env.is_same_object(entry.stack_ref.as_obj(), stack).unwrap_or(false)
            {
                return Ok(entry.layers.clone());
            }
        }
    }

    // Slow path (once per NoiseStack instance per world): extract all layers.
    let layers_obj = McNoiseStack::layers(env, stack)?;
    if layers_obj.is_null() {
        return Ok(None);
    }
    let layers_arr = JObjectArray::from(layers_obj);
    let len = env.get_array_length(&layers_arr)? as usize;
    let mut specs = Vec::with_capacity(len);
    let mut all_supported = len > 0;

    for i in 0..len {
        let layer_obj = env.get_object_array_element(&layers_arr, i as i32)?;
        if layer_obj.is_null() {
            all_supported = false;
            break;
        }
        let noise_obj = McNoiseStackLayer::noise(env, &layer_obj)?;
        if noise_obj.is_null() || !McPerlinNoise::is_instance(env, &noise_obj)? {
            all_supported = false;
            break;
        }
        let fudge_y_scale = if McSmearedPerlinNoise::is_instance(env, &noise_obj)? {
            Some(McSmearedPerlinNoise::fudge_y_scale(env, &noise_obj)?)
        } else {
            None
        };

        let frequency = McNoiseStackLayer::frequency(env, &layer_obj)?;
        let amplitude = McNoiseStackLayer::amplitude(env, &layer_obj)?;

        let perms_obj = McPerlinNoise::perms(env, &noise_obj)?;
        if perms_obj.is_null() {
            all_supported = false;
            break;
        }
        let perms_arr = JByteArray::from(perms_obj);
        let mut perms_i8 = [0i8; 256];
        env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
        let perms_u8: [u8; 256] = perms_i8.map(|b| b as u8);

        let offset_x = McPerlinNoise::offset_x(env, &noise_obj)?;
        let offset_y = McPerlinNoise::offset_y(env, &noise_obj)?;
        let offset_z = McPerlinNoise::offset_z(env, &noise_obj)?;

        specs.push(NoiseLayerSpec::from_perms_256(
            &perms_u8,
            offset_x,
            offset_y,
            offset_z,
            frequency,
            amplitude,
            fudge_y_scale,
        ));
    }

    let cached_layers = if all_supported {
        Some(Arc::new(specs))
    } else {
        None
    };

    if let Ok(stack_ref) = env.new_global_ref(stack) {
        let mut cache = stack_cache()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 128 {
            cache.remove(0);
        }
        cache.push(CachedNoiseStack {
            id_hash,
            stack_ref,
            layers: cached_layers.clone(),
        });
    }

    Ok(cached_layers)
}

/// Real MC 26.3 Mixin entrypoint for `NoiseStack#addToVolume(DensityBuffer, DensityVolume, double, double, float)`.
///
/// Fuses ALL 8–16 octave layers (`PerlinNoise` and `SmearedPerlinNoise`) into
/// **one** JNI call, **one** `GlobalRef` cache lookup, **one**
/// `GetPrimitiveArrayCritical` pin, and **one** L1-cache-hot AVX2+FMA+Rayon pass.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_NOISE)]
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

/// Real MC 26.3 Mixin entrypoint for standalone `SmearedPerlinNoise#addToVolume`.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn add_smeared_perlin_to_volume_object(
    ctx: &mut NativeContext,
    noise_obj: JvmObject,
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
    noise_obj.with_jobject(|noise| {
        buffer_obj.with_jobject(|buf| {
            volume_obj.with_jobject(|vol| {
                if noise.is_null() || buf.is_null() || vol.is_null() {
                    return Ok::<_, NativeError>(false);
                }

                let perms_obj = McPerlinNoise::perms(&mut env, noise)?;
                if perms_obj.is_null() {
                    return Ok(false);
                }
                let perms_arr = JByteArray::from(perms_obj);
                let mut perms_i8 = [0i8; 256];
                env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
                let perms_u8: [u8; 256] = perms_i8.map(|b| b as u8);

                let offset_x = McPerlinNoise::offset_x(&mut env, noise)?;
                let offset_y = McPerlinNoise::offset_y(&mut env, noise)?;
                let offset_z = McPerlinNoise::offset_z(&mut env, noise)?;
                let fudge_y_scale = McSmearedPerlinNoise::fudge_y_scale(&mut env, noise)?;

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
                    Vec3::new(size_x, size_y, size_z),
                    Vec3::new(min_x, min_y, min_z),
                    Vec3::new(step_x, step_y, step_z),
                );
                let scale = NoiseScale::new(xz_scale, y_scale, amplitude);
                with_array_critical_mut::<f32, _>(&mut env, &values_obj, |slice| {
                    add_noise_stack_to_volume_f32(&[spec], slice, grid, scale);
                })?;

                stats::record_noise();
                Ok(true)
            })
        })
    })
}

