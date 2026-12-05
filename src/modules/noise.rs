//! Native 3D Perlin / multi-octave terrain noise engine.
//!
//! Evaluates full Minecraft chunk noise volumes (e.g. 16×16×384 or 4×4×48
//! density cells) in parallel across CPU cores using cache-friendly SoA loops
//! and LLVM auto-vectorization, writing directly into a zero-copy
//! `DirectByteBuffer`.

use std::sync::{Arc, OnceLock, RwLock};

use mocha_jvm::jni::objects::{
    GlobalRef, JByteArray, JClass, JFieldID, JFloatArray, JMethodID, JObject, JObjectArray,
    JStaticMethodID, JValue, ReleaseMode,
};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::{jfieldID, jmethodID};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};
use rayon::prelude::*;

use crate::buffer::with_direct_bytes_mut;
use crate::config::CremaModule;
use crate::stats;

const GRAD_XF: [f32; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
const GRAD_YF: [f32; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
const GRAD_ZF: [f32; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

const WRAP_ROUND_OFF: f64 = 33_554_432.0; // 2^25, matches GradientNoise.ROUND_OFF
const WRAP_HALF: f64 = 16_777_216.0;

#[inline(always)]
fn wrap_coord(v: f64) -> f64 {
    if (-WRAP_HALF..WRAP_HALF).contains(&v) {
        v
    } else {
        v - (v / WRAP_ROUND_OFF + 0.5).floor() * WRAP_ROUND_OFF
    }
}

#[inline(always)]
fn smoothstep_f32(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn grad_dot_xz_f32(hash: u8, x: f32, z: f32) -> f32 {
    let idx = (hash & 15) as usize;
    GRAD_XF[idx] * x + GRAD_ZF[idx] * z
}

#[inline(always)]
fn grad_y_f32(hash: u8) -> f32 {
    GRAD_YF[(hash & 15) as usize]
}

#[inline(always)]
fn lerp_f32(t: f32, a: f32, b: f32) -> f32 {
    t.mul_add(b - a, a)
}

#[inline(always)]
fn compute_fudge_y(y: f64, y_frac: f64, fudge_y_scale: f64) -> f64 {
    let clamped = if y >= 0.0 && y < y_frac { y } else { y_frac };
    ((clamped / fudge_y_scale + (1.0e-7_f32 as f64)).floor() as i32 as f64) * fudge_y_scale
}

/// Standard Minecraft 16-vector 3D Perlin gradient table.
const GRAD_X: [f64; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
const GRAD_Y: [f64; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
const GRAD_Z: [f64; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

/// Precomputed 512-entry doubled permutation table (avoids `& 255` in inner loops).
#[derive(Clone)]
pub struct PerlinPerm {
    perm: [u8; 512],
}

impl PerlinPerm {
    /// Deterministic Fisher-Yates permutation seeded via SplitMix64 (matches MC
    /// `ImprovedNoise` permutation structure).
    pub fn from_seed(seed: i64) -> Self {
        let mut p = [0u8; 256];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut state = seed as u64;
        for i in (1..256).rev() {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let j = (z as usize) % (i + 1);
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        perm[..256].copy_from_slice(&p);
        perm[256..].copy_from_slice(&p);
        Self { perm }
    }

    #[inline(always)]
    fn grad(hash: u8, x: f64, y: f64, z: f64) -> f64 {
        let idx = (hash & 15) as usize;
        GRAD_X[idx] * x + GRAD_Y[idx] * y + GRAD_Z[idx] * z
    }

    #[inline(always)]
    fn fade(t: f64) -> f64 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    #[inline(always)]
    fn lerp(t: f64, a: f64, b: f64) -> f64 {
        a + t * (b - a)
    }

    /// Evaluates a single 3D Perlin noise sample.
    #[inline(always)]
    pub fn sample(&self, x: f64, y: f64, z: f64) -> f64 {
        let xf_floor = x.floor();
        let yf_floor = y.floor();
        let zf_floor = z.floor();

        let xi = (xf_floor as i32 & 255) as usize;
        let yi = (yf_floor as i32 & 255) as usize;
        let zi = (zf_floor as i32 & 255) as usize;

        let xf = x - xf_floor;
        let yf = y - yf_floor;
        let zf = z - zf_floor;

        let u = Self::fade(xf);
        let v = Self::fade(yf);
        let w = Self::fade(zf);

        let p = &self.perm;
        let a = p[xi] as usize + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let b = p[xi + 1] as usize + yi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;

        let x1 = Self::lerp(
            u,
            Self::grad(p[aa], xf, yf, zf),
            Self::grad(p[ba], xf - 1.0, yf, zf),
        );
        let x2 = Self::lerp(
            u,
            Self::grad(p[ab], xf, yf - 1.0, zf),
            Self::grad(p[bb], xf - 1.0, yf - 1.0, zf),
        );
        let y1 = Self::lerp(v, x1, x2);

        let x3 = Self::lerp(
            u,
            Self::grad(p[aa + 1], xf, yf, zf - 1.0),
            Self::grad(p[ba + 1], xf - 1.0, yf, zf - 1.0),
        );
        let x4 = Self::lerp(
            u,
            Self::grad(p[ab + 1], xf, yf - 1.0, zf - 1.0),
            Self::grad(p[bb + 1], xf - 1.0, yf - 1.0, zf - 1.0),
        );
        let y2 = Self::lerp(v, x3, x4);

        Self::lerp(w, y1, y2)
    }
}

/// Fills `out` (length `size_x * size_y * size_z`, laid out `[y][z][x]`) with
/// multi-octave 3D Perlin noise in parallel across Y slices.
#[allow(clippy::too_many_arguments)]
pub fn fill_octave_noise_3d(
    out: &mut [f64],
    seed: i64,
    octaves: usize,
    origin_x: f64,
    origin_y: f64,
    origin_z: f64,
    scale_x: f64,
    scale_y: f64,
    scale_z: f64,
    size_x: usize,
    size_y: usize,
    size_z: usize,
) {
    let slice_len = size_x * size_z;
    assert!(out.len() >= slice_len * size_y);

    let perms: Vec<PerlinPerm> = (0..octaves)
        .map(|o| PerlinPerm::from_seed(seed.wrapping_add((o as i64).wrapping_mul(0x517C_C1B7))))
        .collect();

    // Parallelize across Y slices so each worker thread writes a disjoint
    // contiguous memory slice with zero contention.
    out[..slice_len * size_y]
        .par_chunks_mut(slice_len)
        .enumerate()
        .for_each(|(iy, plane)| {
            let wy = origin_y + (iy as f64) * scale_y;
            for iz in 0..size_z {
                let wz = origin_z + (iz as f64) * scale_z;
                let row = &mut plane[iz * size_x..(iz + 1) * size_x];
                for (ix, cell) in row.iter_mut().enumerate() {
                    let wx = origin_x + (ix as f64) * scale_x;
                    let mut sum = 0.0;
                    let mut amp = 1.0;
                    let mut freq = 1.0;
                    for perm in &perms {
                        sum += perm.sample(wx * freq, wy * freq, wz * freq) * amp;
                        amp *= 0.5;
                        freq *= 2.0;
                    }
                    *cell = sum;
                }
            }
        });
}

/// Zero-copy JNI entrypoint: fills a native-endian `DirectByteBuffer` of `f64`
/// values (`size_x * size_y * size_z * 8` bytes) with multi-octave 3D noise.
///
/// Returns the number of samples written, or `-1` if the noise module is disabled.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn fill_chunk_noise(
    ctx: &mut NativeContext,
    out_buf: JvmObject,
    seed: i64,
    octaves: i32,
    origin_x: f64,
    origin_y: f64,
    origin_z: f64,
    scale_x: f64,
    scale_y: f64,
    scale_z: f64,
    size_x: i32,
    size_y: i32,
    size_z: i32,
) -> Result<i32, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(-1);
    }
    if octaves <= 0 || size_x <= 0 || size_y <= 0 || size_z <= 0 {
        return Err(NativeError::java(
            "java/lang/IllegalArgumentException",
            "octaves and grid dimensions must be positive",
        ));
    }

    let total = (size_x as usize)
        .checked_mul(size_y as usize)
        .and_then(|v| v.checked_mul(size_z as usize))
        .ok_or_else(|| {
            NativeError::java("java/lang/IllegalArgumentException", "grid size overflow")
        })?;
    let required_bytes = total * std::mem::size_of::<f64>();

    let env = ctx.env()?;
    with_direct_bytes_mut(&env, &out_buf, |bytes| {
        if bytes.len() < required_bytes {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                format!(
                    "output DirectByteBuffer too small: got {} bytes, need {}",
                    bytes.len(),
                    required_bytes
                ),
            ));
        }
        // Check 8-byte alignment for zero-copy f64 slice cast; DirectByteBuffer
        // allocations from ByteBuffer.allocateDirect are always page/8-byte aligned.
        let (prefix, floats, _suffix) = unsafe { bytes[..required_bytes].align_to_mut::<f64>() };
        if prefix.is_empty() && floats.len() == total {
            fill_octave_noise_3d(
                floats,
                seed,
                octaves as usize,
                origin_x,
                origin_y,
                origin_z,
                scale_x,
                scale_y,
                scale_z,
                size_x as usize,
                size_y as usize,
                size_z as usize,
            );
        } else {
            let mut tmp = vec![0.0f64; total];
            fill_octave_noise_3d(
                &mut tmp,
                seed,
                octaves as usize,
                origin_x,
                origin_y,
                origin_z,
                scale_x,
                scale_y,
                scale_z,
                size_x as usize,
                size_y as usize,
                size_z as usize,
            );
            for (i, val) in tmp.iter().enumerate() {
                bytes[i * 8..(i + 1) * 8].copy_from_slice(&val.to_ne_bytes());
            }
        }
        stats::record_noise();
        Ok(total as i32)
    })
}

/// Immutable specification of a single octave layer inside a MC 26.3 `NoiseStack`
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
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        layer: &'a NoiseLayerSpec,
        size_x: usize,
        size_y: usize,
        size_z: usize,
        min_x: i32,
        min_y: i32,
        min_z: i32,
        step_x: i32,
        step_y: i32,
        step_z: i32,
        xz_scale: f64,
        y_scale: f64,
        amplitude: f32,
    ) -> Self {
        let eff_xz = xz_scale * layer.frequency;
        let eff_y = y_scale * layer.frequency;
        let eff_amp = amplitude * layer.amplitude;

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
#[allow(clippy::too_many_arguments)]
pub fn add_noise_stack_to_volume_f32(
    layers: &[NoiseLayerSpec],
    values: &mut [f32],
    size_x: usize,
    size_y: usize,
    size_z: usize,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
    xz_scale: f64,
    y_scale: f64,
    amplitude: f32,
) {
    let total = size_x * size_y * size_z;
    if total == 0 || layers.is_empty() || values.len() < total {
        return;
    }

    let prepared: Vec<PreparedLayer<'_>> = layers
        .iter()
        .map(|l| {
            PreparedLayer::prepare(
                l, size_x, size_y, size_z, min_x, min_y, min_z, step_x, step_y, step_z, xz_scale,
                y_scale, amplitude,
            )
        })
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
#[allow(clippy::too_many_arguments)]
pub fn add_perlin_to_volume_f32(
    perms_256: &[u8; 256],
    offset_x: f64,
    offset_y: f64,
    offset_z: f64,
    values: &mut [f32],
    size_x: usize,
    size_y: usize,
    size_z: usize,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
    xz_scale: f64,
    y_scale: f64,
    amplitude: f32,
) {
    let spec = NoiseLayerSpec::from_perms_256(
        perms_256, offset_x, offset_y, offset_z, 1.0, 1.0, None,
    );
    add_noise_stack_to_volume_f32(
        &[spec],
        values,
        size_x,
        size_y,
        size_z,
        min_x,
        min_y,
        min_z,
        step_x,
        step_y,
        step_z,
        xz_scale,
        y_scale,
        amplitude,
    );
}

/// Process-lifetime cached `jfieldID`s for `PerlinNoise`, `DensityVolume`, and
/// `DensityBuffer` — eliminates all 13 per-call JNI string field lookups.
struct NoiseFieldIds {
    perms: jfieldID,
    offset_x: jfieldID,
    offset_y: jfieldID,
    offset_z: jfieldID,
    size_x: jfieldID,
    size_y: jfieldID,
    size_z: jfieldID,
    min_x: jfieldID,
    min_y: jfieldID,
    min_z: jfieldID,
    step_x: jfieldID,
    step_y: jfieldID,
    step_z: jfieldID,
    values: jfieldID,
}

// SAFETY: JVM `jfieldID` handles remain valid while their declaring classes are loaded.
unsafe impl Send for NoiseFieldIds {}
unsafe impl Sync for NoiseFieldIds {}

static NOISE_FIELD_IDS: OnceLock<Option<NoiseFieldIds>> = OnceLock::new();

fn resolve_noise_field_ids(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    noise: &JObject<'_>,
    buf: &JObject<'_>,
    vol: &JObject<'_>,
) -> Option<&'static NoiseFieldIds> {
    NOISE_FIELD_IDS
        .get_or_init(|| {
            let noise_cls = env.get_object_class(noise).ok()?;
            let buf_cls = env.get_object_class(buf).ok()?;
            let vol_cls = env.get_object_class(vol).ok()?;
            Some(NoiseFieldIds {
                perms: env.get_field_id(&noise_cls, "perms", "[B").ok()?.into_raw(),
                offset_x: env.get_field_id(&noise_cls, "offsetX", "D").ok()?.into_raw(),
                offset_y: env.get_field_id(&noise_cls, "offsetY", "D").ok()?.into_raw(),
                offset_z: env.get_field_id(&noise_cls, "offsetZ", "D").ok()?.into_raw(),
                size_x: env.get_field_id(&vol_cls, "sizeX", "I").ok()?.into_raw(),
                size_y: env.get_field_id(&vol_cls, "sizeY", "I").ok()?.into_raw(),
                size_z: env.get_field_id(&vol_cls, "sizeZ", "I").ok()?.into_raw(),
                min_x: env.get_field_id(&vol_cls, "minBlockX", "I").ok()?.into_raw(),
                min_y: env.get_field_id(&vol_cls, "minBlockY", "I").ok()?.into_raw(),
                min_z: env.get_field_id(&vol_cls, "minBlockZ", "I").ok()?.into_raw(),
                step_x: env.get_field_id(&vol_cls, "stepBlockX", "I").ok()?.into_raw(),
                step_y: env.get_field_id(&vol_cls, "stepBlockY", "I").ok()?.into_raw(),
                step_z: env.get_field_id(&vol_cls, "stepBlockZ", "I").ok()?.into_raw(),
                values: env.get_field_id(&buf_cls, "values", "[F").ok()?.into_raw(),
            })
        })
        .as_ref()
}

/// Real MC 26.3 Mixin entrypoint for `PerlinNoise#addToVolume(DensityBuffer, DensityVolume, double, double, float)`.
///
/// Uses cached `jfieldID`s (zero JNI string lookups), `GetPrimitiveArrayCritical`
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
                let Some(ids) = resolve_noise_field_ids(&mut env, noise, buf, vol) else {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    return Ok(false);
                };

                // SAFETY: All `jfieldID`s were resolved from the exact declaring classes above.
                let perms_obj = unsafe {
                    env.get_field_unchecked(noise, JFieldID::from_raw(ids.perms), ReturnType::Array)?
                        .l()?
                };
                if perms_obj.is_null() {
                    return Ok(false);
                }
                let perms_arr = JByteArray::from(perms_obj);
                let mut perms_i8 = [0i8; 256];
                env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
                let perms_u8: [u8; 256] = unsafe { std::mem::transmute(perms_i8) };

                let offset_x = unsafe {
                    env.get_field_unchecked(
                        noise,
                        JFieldID::from_raw(ids.offset_x),
                        ReturnType::Primitive(Primitive::Double),
                    )?
                    .d()?
                };
                let offset_y = unsafe {
                    env.get_field_unchecked(
                        noise,
                        JFieldID::from_raw(ids.offset_y),
                        ReturnType::Primitive(Primitive::Double),
                    )?
                    .d()?
                };
                let offset_z = unsafe {
                    env.get_field_unchecked(
                        noise,
                        JFieldID::from_raw(ids.offset_z),
                        ReturnType::Primitive(Primitive::Double),
                    )?
                    .d()?
                };

                let int_ty = ReturnType::Primitive(Primitive::Int);
                let size_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_x), int_ty.clone())?.i()? } as usize;
                let size_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_y), int_ty.clone())?.i()? } as usize;
                let size_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_z), int_ty.clone())?.i()? } as usize;
                let min_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_x), int_ty.clone())?.i()? };
                let min_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_y), int_ty.clone())?.i()? };
                let min_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_z), int_ty.clone())?.i()? };
                let step_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_x), int_ty.clone())?.i()? };
                let step_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_y), int_ty.clone())?.i()? };
                let step_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_z), int_ty)?.i()? };

                let values_obj = unsafe {
                    env.get_field_unchecked(buf, JFieldID::from_raw(ids.values), ReturnType::Array)?
                        .l()?
                };
                if values_obj.is_null() {
                    return Ok(false);
                }
                let values_arr = JFloatArray::from(values_obj);

                // SAFETY: `values_arr` is a live `float[]`; no JNI calls occur inside the critical section.
                let mut elems = unsafe {
                    env.get_array_elements_critical(&values_arr, ReleaseMode::CopyBack)?
                };
                let slice = unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr(), elems.len()) };

                add_perlin_to_volume_f32(
                    &perms_u8,
                    offset_x,
                    offset_y,
                    offset_z,
                    slice,
                    size_x,
                    size_y,
                    size_z,
                    min_x,
                    min_y,
                    min_z,
                    step_x,
                    step_y,
                    step_z,
                    xz_scale,
                    y_scale,
                    amplitude,
                );
                drop(elems);

                stats::record_noise();
                Ok(true)
            })
        })
    })
}


/// Process-lifetime cached JNI IDs for MC 26.3 `NoiseStack`, `NoiseStack$Layer`,
/// `PerlinNoise`, `SmearedPerlinNoise`, `DensityVolume`, `DensityBuffer`, and
/// `System.identityHashCode`.
struct StackFieldIds {
    system_cls: GlobalRef,
    identity_hash: jmethodID,
    perlin_cls: GlobalRef,
    smeared_cls: GlobalRef,
    stack_layers: jfieldID,
    layer_noise: jfieldID,
    layer_freq: jfieldID,
    layer_amp: jfieldID,
    perms: jfieldID,
    offset_x: jfieldID,
    offset_y: jfieldID,
    offset_z: jfieldID,
    fudge_y_scale: jfieldID,
    size_x: jfieldID,
    size_y: jfieldID,
    size_z: jfieldID,
    min_x: jfieldID,
    min_y: jfieldID,
    min_z: jfieldID,
    step_x: jfieldID,
    step_y: jfieldID,
    step_z: jfieldID,
    values: jfieldID,
}

// SAFETY: GlobalRefs and `jfieldID`/`jmethodID` handles are valid across threads
// for the lifetime of the JVM.
unsafe impl Send for StackFieldIds {}
unsafe impl Sync for StackFieldIds {}

static STACK_FIELD_IDS: OnceLock<Option<StackFieldIds>> = OnceLock::new();

fn resolve_stack_field_ids(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    stack: &JObject<'_>,
    buf: &JObject<'_>,
    vol: &JObject<'_>,
) -> Option<&'static StackFieldIds> {
    STACK_FIELD_IDS
        .get_or_init(|| {
            let sys_cls = env.find_class("java/lang/System").ok()?;
            let identity_hash = env
                .get_static_method_id(&sys_cls, "identityHashCode", "(Ljava/lang/Object;)I")
                .ok()?
                .into_raw();
            let system_cls = env.new_global_ref(&sys_cls).ok()?;

            let perlin_local = env
                .find_class("net/minecraft/world/level/levelgen/synth/PerlinNoise")
                .ok()?;
            let smeared_local = env
                .find_class("net/minecraft/world/level/levelgen/synth/SmearedPerlinNoise")
                .ok()?;
            let layer_cls = env
                .find_class("net/minecraft/world/level/levelgen/synth/NoiseStack$Layer")
                .ok()?;

            let stack_cls = env.get_object_class(stack).ok()?;
            let buf_cls = env.get_object_class(buf).ok()?;
            let vol_cls = env.get_object_class(vol).ok()?;

            let stack_layers = env
                .get_field_id(
                    &stack_cls,
                    "layers",
                    "[Lnet/minecraft/world/level/levelgen/synth/NoiseStack$Layer;",
                )
                .ok()?
                .into_raw();
            let layer_noise = env
                .get_field_id(
                    &layer_cls,
                    "noise",
                    "Lnet/minecraft/world/level/levelgen/synth/Noise;",
                )
                .ok()?
                .into_raw();
            let layer_freq = env.get_field_id(&layer_cls, "frequency", "D").ok()?.into_raw();
            let layer_amp = env.get_field_id(&layer_cls, "amplitude", "F").ok()?.into_raw();

            let perms = env.get_field_id(&perlin_local, "perms", "[B").ok()?.into_raw();
            let offset_x = env.get_field_id(&perlin_local, "offsetX", "D").ok()?.into_raw();
            let offset_y = env.get_field_id(&perlin_local, "offsetY", "D").ok()?.into_raw();
            let offset_z = env.get_field_id(&perlin_local, "offsetZ", "D").ok()?.into_raw();
            let fudge_y_scale = env
                .get_field_id(&smeared_local, "fudgeYScale", "D")
                .ok()?
                .into_raw();

            let perlin_cls = env.new_global_ref(&perlin_local).ok()?;
            let smeared_cls = env.new_global_ref(&smeared_local).ok()?;

            Some(StackFieldIds {
                system_cls,
                identity_hash,
                perlin_cls,
                smeared_cls,
                stack_layers,
                layer_noise,
                layer_freq,
                layer_amp,
                perms,
                offset_x,
                offset_y,
                offset_z,
                fudge_y_scale,
                size_x: env.get_field_id(&vol_cls, "sizeX", "I").ok()?.into_raw(),
                size_y: env.get_field_id(&vol_cls, "sizeY", "I").ok()?.into_raw(),
                size_z: env.get_field_id(&vol_cls, "sizeZ", "I").ok()?.into_raw(),
                min_x: env.get_field_id(&vol_cls, "minBlockX", "I").ok()?.into_raw(),
                min_y: env.get_field_id(&vol_cls, "minBlockY", "I").ok()?.into_raw(),
                min_z: env.get_field_id(&vol_cls, "minBlockZ", "I").ok()?.into_raw(),
                step_x: env.get_field_id(&vol_cls, "stepBlockX", "I").ok()?.into_raw(),
                step_y: env.get_field_id(&vol_cls, "stepBlockY", "I").ok()?.into_raw(),
                step_z: env.get_field_id(&vol_cls, "stepBlockZ", "I").ok()?.into_raw(),
                values: env.get_field_id(&buf_cls, "values", "[F").ok()?.into_raw(),
            })
        })
        .as_ref()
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
    ids: &StackFieldIds,
    stack: &JObject<'_>,
) -> Result<Option<Arc<Vec<NoiseLayerSpec>>>, NativeError> {
    let sys_cls: &JClass<'_> = ids.system_cls.as_obj().into();
    // SAFETY: `identity_hash` is `System.identityHashCode(Object)I`.
    let id_hash = unsafe {
        env.call_static_method_unchecked(
            sys_cls,
            JStaticMethodID::from_raw(ids.identity_hash),
            ReturnType::Primitive(Primitive::Int),
            &[JValue::Object(stack).as_jni()],
        )?
        .i()?
    };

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
    let layers_obj = unsafe {
        env.get_field_unchecked(stack, JFieldID::from_raw(ids.stack_layers), ReturnType::Array)?
            .l()?
    };
    if layers_obj.is_null() {
        return Ok(None);
    }
    let layers_arr = JObjectArray::from(layers_obj);
    let len = env.get_array_length(&layers_arr)? as usize;
    let mut specs = Vec::with_capacity(len);
    let mut all_supported = len > 0;

    let perlin_cls: &JClass<'_> = ids.perlin_cls.as_obj().into();
    let smeared_cls: &JClass<'_> = ids.smeared_cls.as_obj().into();

    for i in 0..len {
        let layer_obj = env.get_object_array_element(&layers_arr, i as i32)?;
        if layer_obj.is_null() {
            all_supported = false;
            break;
        }
        let noise_obj = unsafe {
            env.get_field_unchecked(
                &layer_obj,
                JFieldID::from_raw(ids.layer_noise),
                ReturnType::Object,
            )?
            .l()?
        };
        if noise_obj.is_null() || !env.is_instance_of(&noise_obj, perlin_cls)? {
            all_supported = false;
            break;
        }
        let is_smeared = env.is_instance_of(&noise_obj, smeared_cls)?;
        let fudge_y_scale = if is_smeared {
            Some(unsafe {
                env.get_field_unchecked(
                    &noise_obj,
                    JFieldID::from_raw(ids.fudge_y_scale),
                    ReturnType::Primitive(Primitive::Double),
                )?
                .d()?
            })
        } else {
            None
        };

        let frequency = unsafe {
            env.get_field_unchecked(
                &layer_obj,
                JFieldID::from_raw(ids.layer_freq),
                ReturnType::Primitive(Primitive::Double),
            )?
            .d()?
        };
        let amplitude = unsafe {
            env.get_field_unchecked(
                &layer_obj,
                JFieldID::from_raw(ids.layer_amp),
                ReturnType::Primitive(Primitive::Float),
            )?
            .f()?
        };

        let perms_obj = unsafe {
            env.get_field_unchecked(&noise_obj, JFieldID::from_raw(ids.perms), ReturnType::Array)?
                .l()?
        };
        if perms_obj.is_null() {
            all_supported = false;
            break;
        }
        let perms_arr = JByteArray::from(perms_obj);
        let mut perms_i8 = [0i8; 256];
        env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
        let perms_u8: [u8; 256] = unsafe { std::mem::transmute(perms_i8) };

        let offset_x = unsafe {
            env.get_field_unchecked(
                &noise_obj,
                JFieldID::from_raw(ids.offset_x),
                ReturnType::Primitive(Primitive::Double),
            )?
            .d()?
        };
        let offset_y = unsafe {
            env.get_field_unchecked(
                &noise_obj,
                JFieldID::from_raw(ids.offset_y),
                ReturnType::Primitive(Primitive::Double),
            )?
            .d()?
        };
        let offset_z = unsafe {
            env.get_field_unchecked(
                &noise_obj,
                JFieldID::from_raw(ids.offset_z),
                ReturnType::Primitive(Primitive::Double),
            )?
            .d()?
        };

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
/// **one** JNI call, **one** `WeakGlobalRef` cache lookup, **one**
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
                let Some(ids) = resolve_stack_field_ids(&mut env, stack, buf, vol) else {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    return Ok(false);
                };
                let Some(layers) = extract_or_lookup_stack_layers(&mut env, ids, stack)? else {
                    return Ok(false);
                };

                let int_ty = ReturnType::Primitive(Primitive::Int);
                let size_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_x), int_ty.clone())?.i()? } as usize;
                let size_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_y), int_ty.clone())?.i()? } as usize;
                let size_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_z), int_ty.clone())?.i()? } as usize;
                let min_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_x), int_ty.clone())?.i()? };
                let min_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_y), int_ty.clone())?.i()? };
                let min_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_z), int_ty.clone())?.i()? };
                let step_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_x), int_ty.clone())?.i()? };
                let step_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_y), int_ty.clone())?.i()? };
                let step_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_z), int_ty)?.i()? };

                let values_obj = unsafe {
                    env.get_field_unchecked(buf, JFieldID::from_raw(ids.values), ReturnType::Array)?
                        .l()?
                };
                if values_obj.is_null() {
                    return Ok(false);
                }
                let values_arr = JFloatArray::from(values_obj);

                // SAFETY: `values_arr` is a live `float[]`; no JNI calls occur inside the critical section.
                let mut elems = unsafe {
                    env.get_array_elements_critical(&values_arr, ReleaseMode::CopyBack)?
                };
                let slice = unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr(), elems.len()) };

                add_noise_stack_to_volume_f32(
                    &layers,
                    slice,
                    size_x,
                    size_y,
                    size_z,
                    min_x,
                    min_y,
                    min_z,
                    step_x,
                    step_y,
                    step_z,
                    xz_scale,
                    y_scale,
                    amplitude,
                );
                drop(elems);

                stats::record_noise();
                Ok(true)
            })
        })
    })
}


struct SmearedFieldId(jfieldID);
unsafe impl Send for SmearedFieldId {}
unsafe impl Sync for SmearedFieldId {}

static SMEARED_FUDGE_FIELD_ID: OnceLock<Option<SmearedFieldId>> = OnceLock::new();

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
                let Some(ids) = resolve_noise_field_ids(&mut env, noise, buf, vol) else {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    return Ok(false);
                };
                let Some(fudge_fid) = SMEARED_FUDGE_FIELD_ID
                    .get_or_init(|| {
                        let cls = env.get_object_class(noise).ok()?;
                        Some(SmearedFieldId(
                            env.get_field_id(&cls, "fudgeYScale", "D").ok()?.into_raw(),
                        ))
                    })
                    .as_ref()
                    .map(|f| f.0)
                else {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    return Ok(false);
                };

                let perms_obj = unsafe {
                    env.get_field_unchecked(noise, JFieldID::from_raw(ids.perms), ReturnType::Array)?
                        .l()?
                };
                if perms_obj.is_null() {
                    return Ok(false);
                }
                let perms_arr = JByteArray::from(perms_obj);
                let mut perms_i8 = [0i8; 256];
                env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
                let perms_u8: [u8; 256] = unsafe { std::mem::transmute(perms_i8) };

                let dbl_ty = ReturnType::Primitive(Primitive::Double);
                let offset_x = unsafe { env.get_field_unchecked(noise, JFieldID::from_raw(ids.offset_x), dbl_ty.clone())?.d()? };
                let offset_y = unsafe { env.get_field_unchecked(noise, JFieldID::from_raw(ids.offset_y), dbl_ty.clone())?.d()? };
                let offset_z = unsafe { env.get_field_unchecked(noise, JFieldID::from_raw(ids.offset_z), dbl_ty.clone())?.d()? };
                let fudge_y_scale = unsafe { env.get_field_unchecked(noise, JFieldID::from_raw(fudge_fid), dbl_ty)?.d()? };

                let int_ty = ReturnType::Primitive(Primitive::Int);
                let size_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_x), int_ty.clone())?.i()? } as usize;
                let size_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_y), int_ty.clone())?.i()? } as usize;
                let size_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.size_z), int_ty.clone())?.i()? } as usize;
                let min_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_x), int_ty.clone())?.i()? };
                let min_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_y), int_ty.clone())?.i()? };
                let min_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.min_z), int_ty.clone())?.i()? };
                let step_x = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_x), int_ty.clone())?.i()? };
                let step_y = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_y), int_ty.clone())?.i()? };
                let step_z = unsafe { env.get_field_unchecked(vol, JFieldID::from_raw(ids.step_z), int_ty)?.i()? };

                let values_obj = unsafe {
                    env.get_field_unchecked(buf, JFieldID::from_raw(ids.values), ReturnType::Array)?
                        .l()?
                };
                if values_obj.is_null() {
                    return Ok(false);
                }
                let values_arr = JFloatArray::from(values_obj);

                let mut elems = unsafe {
                    env.get_array_elements_critical(&values_arr, ReleaseMode::CopyBack)?
                };
                let slice = unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr(), elems.len()) };

                let spec = NoiseLayerSpec::from_perms_256(
                    &perms_u8,
                    offset_x,
                    offset_y,
                    offset_z,
                    1.0,
                    1.0,
                    Some(fudge_y_scale),
                );
                add_noise_stack_to_volume_f32(
                    &[spec],
                    slice,
                    size_x,
                    size_y,
                    size_z,
                    min_x,
                    min_y,
                    min_z,
                    step_x,
                    step_y,
                    step_z,
                    xz_scale,
                    y_scale,
                    amplitude,
                );
                drop(elems);

                stats::record_noise();
                Ok(true)
            })
        })
    })
}

/// Pure-Rust trilinear interpolation kernel for MC 26.3 `InterpolatedFunction$Sampler`.
///
/// Expands a coarse `(c_sz, c_sx, c_sy)` grid into a block-stepped `(d_sz, d_sx, d_sy)`
/// `DensityBuffer`, collapsing X and Z lerps per Y-cell so each output voxel costs
/// a single FMA instruction, parallelized across `(iz, ix)` columns via Rayon.
#[allow(clippy::too_many_arguments)]
pub fn trilinear_interpolate_volume_f32(
    coarse: &[f32],
    c_sx: usize,
    c_sy: usize,
    c_sz: usize,
    c_min_x: i32,
    c_min_y: i32,
    c_min_z: i32,
    dst: &mut [f32],
    d_sx: usize,
    d_sy: usize,
    d_sz: usize,
    d_min_x: i32,
    d_min_y: i32,
    d_min_z: i32,
    cell_xz: usize,
    cell_y: usize,
) {
    let total = d_sx * d_sy * d_sz;
    if total == 0
        || c_sx == 0
        || c_sy == 0
        || c_sz == 0
        || cell_xz == 0
        || cell_y == 0
        || dst.len() < total
        || coarse.len() < c_sx * c_sy * c_sz
    {
        return;
    }

    let inv_xz = 1.0f32 / (cell_xz as f32);
    let inv_y = 1.0f32 / (cell_y as f32);

    // Precompute contiguous Y cell runs `(cy0, cy1, start, end)` for branchless AVX2 FMA.
    let mut cy0_tab = Vec::with_capacity(d_sy);
    let mut cy1_tab = Vec::with_capacity(d_sy);
    let mut fy_tab = Vec::with_capacity(d_sy);
    let max_cy = c_sy - 1;
    for iy in 0..d_sy {
        let rel_y = (d_min_y + iy as i32 - c_min_y).max(0) as usize;
        let cy0 = (rel_y / cell_y).min(max_cy);
        let cy1 = (cy0 + 1).min(max_cy);
        let fy = (rel_y % cell_y) as f32 * inv_y;
        cy0_tab.push(cy0);
        cy1_tab.push(cy1);
        fy_tab.push(fy);
    }

    let mut y_runs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(c_sy + 1);
    let mut run_start = 0usize;
    while run_start < d_sy {
        let cur_cy0 = cy0_tab[run_start];
        let cur_cy1 = cy1_tab[run_start];
        let mut run_end = run_start + 1;
        while run_end < d_sy && cy0_tab[run_end] == cur_cy0 {
            run_end += 1;
        }
        y_runs.push((cur_cy0, cur_cy1, run_start, run_end));
        run_start = run_end;
    }

    #[inline(always)]
    fn eval_interp_col_inner(
        coarse: &[f32],
        y_runs: &[(usize, usize, usize, usize)],
        fy_tab: &[f32],
        base00: usize,
        base10: usize,
        base01: usize,
        base11: usize,
        fx: f32,
        fz: f32,
        col: &mut [f32],
    ) {
        for &(cy0, cy1, start, end) in y_runs {
            let b0 = lerp_f32(fx, coarse[base00 + cy0], coarse[base10 + cy0]);
            let b1 = lerp_f32(fx, coarse[base01 + cy0], coarse[base11 + cy0]);
            let v_bot = lerp_f32(fz, b0, b1);

            let t0 = lerp_f32(fx, coarse[base00 + cy1], coarse[base10 + cy1]);
            let t1 = lerp_f32(fx, coarse[base01 + cy1], coarse[base11 + cy1]);
            let v_top = lerp_f32(fz, t0, t1);
            let delta = v_top - v_bot;

            let dst_run = &mut col[start..end];
            let fy_run = &fy_tab[start..end];
            for i in 0..dst_run.len() {
                dst_run[i] = fy_run[i].mul_add(delta, v_bot);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn eval_interp_col_avx2(
        coarse: &[f32],
        y_runs: &[(usize, usize, usize, usize)],
        fy_tab: &[f32],
        base00: usize,
        base10: usize,
        base01: usize,
        base11: usize,
        fx: f32,
        fz: f32,
        col: &mut [f32],
    ) {
        eval_interp_col_inner(
            coarse, y_runs, fy_tab, base00, base10, base01, base11, fx, fz, col,
        );
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let use_avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let use_avx2 = false;

    let max_cx = c_sx - 1;
    let max_cz = c_sz - 1;

    let eval_col = |col_idx: usize, col: &mut [f32]| {
        let iz = col_idx / d_sx;
        let ix = col_idx % d_sx;

        let rel_x = (d_min_x + ix as i32 - c_min_x).max(0) as usize;
        let cx0 = (rel_x / cell_xz).min(max_cx);
        let cx1 = (cx0 + 1).min(max_cx);
        let fx = (rel_x % cell_xz) as f32 * inv_xz;

        let rel_z = (d_min_z + iz as i32 - c_min_z).max(0) as usize;
        let cz0 = (rel_z / cell_xz).min(max_cz);
        let cz1 = (cz0 + 1).min(max_cz);
        let fz = (rel_z % cell_xz) as f32 * inv_xz;

        let base00 = (cz0 * c_sx + cx0) * c_sy;
        let base10 = (cz0 * c_sx + cx1) * c_sy;
        let base01 = (cz1 * c_sx + cx0) * c_sy;
        let base11 = (cz1 * c_sx + cx1) * c_sy;

        if use_avx2 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
            unsafe {
                eval_interp_col_avx2(
                    coarse, &y_runs, &fy_tab, base00, base10, base01, base11, fx, fz, col,
                );
            }
        } else {
            eval_interp_col_inner(
                coarse, &y_runs, &fy_tab, base00, base10, base01, base11, fx, fz, col,
            );
        }
    };

    if total >= 8192 && d_sx * d_sz >= 4 {
        dst[..total]
            .par_chunks_mut(d_sy)
            .enumerate()
            .for_each(|(col_idx, col)| eval_col(col_idx, col));
    } else {
        for (col_idx, col) in dst[..total].chunks_mut(d_sy).enumerate() {
            eval_col(col_idx, col);
        }
    }
}

struct InterpIds {
    input_field: jfieldID,
    cell_xz_field: jfieldID,
    cell_y_field: jfieldID,
    vol_cls: GlobalRef,
    vol_ctor: jmethodID,
    size_x: jfieldID,
    size_y: jfieldID,
    size_z: jfieldID,
    min_x: jfieldID,
    min_y: jfieldID,
    min_z: jfieldID,
    buf_values: jfieldID,
    acquire_buf: jmethodID,
    scoped_close: jmethodID,
    sampler_sample_vol: jmethodID,
}

unsafe impl Send for InterpIds {}
unsafe impl Sync for InterpIds {}

static INTERP_IDS: OnceLock<Option<InterpIds>> = OnceLock::new();

fn resolve_interp_ids(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    sampler: &JObject<'_>,
    ctx_obj: &JObject<'_>,
    buf: &JObject<'_>,
    vol: &JObject<'_>,
) -> Option<&'static InterpIds> {
    INTERP_IDS
        .get_or_init(|| {
            let s_cls = env.get_object_class(sampler).ok()?;
            let c_cls = env.get_object_class(ctx_obj).ok()?;
            let b_cls = env.get_object_class(buf).ok()?;
            let v_cls = env.get_object_class(vol).ok()?;
            let ds_cls = env
                .find_class("net/minecraft/world/level/levelgen/densityfunction/DensitySampler")
                .ok()?;
            let sb_cls = env
                .find_class("net/minecraft/world/level/levelgen/densityfunction/ScopedDensityBuffer")
                .ok()?;

            Some(InterpIds {
                input_field: env
                    .get_field_id(
                        &s_cls,
                        "input",
                        "Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;",
                    )
                    .ok()?
                    .into_raw(),
                cell_xz_field: env.get_field_id(&s_cls, "cellSizeXz", "I").ok()?.into_raw(),
                cell_y_field: env.get_field_id(&s_cls, "cellSizeY", "I").ok()?.into_raw(),
                vol_ctor: env.get_method_id(&v_cls, "<init>", "(IIIIIIIII)V").ok()?.into_raw(),
                size_x: env.get_field_id(&v_cls, "sizeX", "I").ok()?.into_raw(),
                size_y: env.get_field_id(&v_cls, "sizeY", "I").ok()?.into_raw(),
                size_z: env.get_field_id(&v_cls, "sizeZ", "I").ok()?.into_raw(),
                min_x: env.get_field_id(&v_cls, "minBlockX", "I").ok()?.into_raw(),
                min_y: env.get_field_id(&v_cls, "minBlockY", "I").ok()?.into_raw(),
                min_z: env.get_field_id(&v_cls, "minBlockZ", "I").ok()?.into_raw(),
                vol_cls: env.new_global_ref(&v_cls).ok()?,
                buf_values: env.get_field_id(&b_cls, "values", "[F").ok()?.into_raw(),
                acquire_buf: env
                    .get_method_id(
                        &c_cls,
                        "acquireBuffer",
                        "(Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)Lnet/minecraft/world/level/levelgen/densityfunction/ScopedDensityBuffer;",
                    )
                    .ok()?
                    .into_raw(),
                scoped_close: env.get_method_id(&sb_cls, "close", "()V").ok()?.into_raw(),
                sampler_sample_vol: env
                    .get_method_id(
                        &ds_cls,
                        "sampleVolume",
                        "(Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)V",
                    )
                    .ok()?
                    .into_raw(),
            })
        })
        .as_ref()
}

/// Real MC 26.3 Mixin entrypoint for `InterpolatedFunction$Sampler#sampleWithBlockStep`.
///
/// Samples the coarse grid once via `input.sampleVolume(...)`, then expands the
/// entire 3D density volume (e.g. 16×384×16 = 98,304 floats) using a collapsed-XZ
/// Rayon trilinear interpolation kernel.
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn interpolate_block_step_object(
    ctx: &mut NativeContext,
    sampler_obj: JvmObject,
    sampler_ctx_obj: JvmObject,
    dst_buf_obj: JvmObject,
    dst_vol_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    sampler_obj.with_jobject(|sampler| {
        sampler_ctx_obj.with_jobject(|s_ctx| {
            dst_buf_obj.with_jobject(|dst_buf| {
                dst_vol_obj.with_jobject(|dst_vol| {
                    if sampler.is_null()
                        || s_ctx.is_null()
                        || dst_buf.is_null()
                        || dst_vol.is_null()
                    {
                        return Ok::<_, NativeError>(false);
                    }
                    let Some(ids) = resolve_interp_ids(&mut env, sampler, s_ctx, dst_buf, dst_vol)
                    else {
                        if env.exception_check().unwrap_or(false) {
                            let _ = env.exception_clear();
                        }
                        return Ok(false);
                    };

                    let int_ty = ReturnType::Primitive(Primitive::Int);
                    let cell_xz = unsafe {
                        env.get_field_unchecked(
                            sampler,
                            JFieldID::from_raw(ids.cell_xz_field),
                            int_ty.clone(),
                        )?
                        .i()?
                    };
                    let cell_y = unsafe {
                        env.get_field_unchecked(
                            sampler,
                            JFieldID::from_raw(ids.cell_y_field),
                            int_ty.clone(),
                        )?
                        .i()?
                    };
                    if cell_xz <= 0 || cell_y <= 0 {
                        return Ok(false);
                    }

                    let d_sx = unsafe { env.get_field_unchecked(dst_vol, JFieldID::from_raw(ids.size_x), int_ty.clone())?.i()? };
                    let d_sy = unsafe { env.get_field_unchecked(dst_vol, JFieldID::from_raw(ids.size_y), int_ty.clone())?.i()? };
                    let d_sz = unsafe { env.get_field_unchecked(dst_vol, JFieldID::from_raw(ids.size_z), int_ty.clone())?.i()? };
                    let d_min_x = unsafe { env.get_field_unchecked(dst_vol, JFieldID::from_raw(ids.min_x), int_ty.clone())?.i()? };
                    let d_min_y = unsafe { env.get_field_unchecked(dst_vol, JFieldID::from_raw(ids.min_y), int_ty.clone())?.i()? };
                    let d_min_z = unsafe { env.get_field_unchecked(dst_vol, JFieldID::from_raw(ids.min_z), int_ty)?.i()? };

                    if d_sx <= 0 || d_sy <= 0 || d_sz <= 0 {
                        return Ok(false);
                    }

                    let max_x = d_min_x + d_sx - 1;
                    let max_y = d_min_y + d_sy - 1;
                    let max_z = d_min_z + d_sz - 1;

                    let min_cx = d_min_x.div_euclid(cell_xz);
                    let min_cy = d_min_y.div_euclid(cell_y);
                    let min_cz = d_min_z.div_euclid(cell_xz);
                    let max_cx = max_x.div_euclid(cell_xz);
                    let max_cy = max_y.div_euclid(cell_y);
                    let max_cz = max_z.div_euclid(cell_xz);

                    let c_sx = (max_cx - min_cx + 1) + if max_x.rem_euclid(cell_xz) != 0 { 1 } else { 0 };
                    let c_sy = (max_cy - min_cy + 1) + if max_y.rem_euclid(cell_y) != 0 { 1 } else { 0 };
                    let c_sz = (max_cz - min_cz + 1) + if max_z.rem_euclid(cell_xz) != 0 { 1 } else { 0 };

                    let c_min_x = min_cx * cell_xz;
                    let c_min_y = min_cy * cell_y;
                    let c_min_z = min_cz * cell_xz;

                    let vol_cls: &JClass<'_> = ids.vol_cls.as_obj().into();
                    let coarse_vol = unsafe {
                        env.new_object_unchecked(
                            vol_cls,
                            JMethodID::from_raw(ids.vol_ctor),
                            &[
                                JValue::Int(c_sx).as_jni(),
                                JValue::Int(c_sy).as_jni(),
                                JValue::Int(c_sz).as_jni(),
                                JValue::Int(c_min_x).as_jni(),
                                JValue::Int(c_min_y).as_jni(),
                                JValue::Int(c_min_z).as_jni(),
                                JValue::Int(cell_xz).as_jni(),
                                JValue::Int(cell_y).as_jni(),
                                JValue::Int(cell_xz).as_jni(),
                            ],
                        )?
                    };

                    let coarse_buf = unsafe {
                        env.call_method_unchecked(
                            s_ctx,
                            JMethodID::from_raw(ids.acquire_buf),
                            ReturnType::Object,
                            &[JValue::Object(&coarse_vol).as_jni()],
                        )?
                        .l()?
                    };
                    if coarse_buf.is_null() {
                        return Ok(false);
                    }

                    let input_sampler = unsafe {
                        env.get_field_unchecked(
                            sampler,
                            JFieldID::from_raw(ids.input_field),
                            ReturnType::Object,
                        )?
                        .l()?
                    };
                    let sample_res = unsafe {
                        env.call_method_unchecked(
                            &input_sampler,
                            JMethodID::from_raw(ids.sampler_sample_vol),
                            ReturnType::Primitive(Primitive::Void),
                            &[
                                JValue::Object(s_ctx).as_jni(),
                                JValue::Object(&coarse_buf).as_jni(),
                                JValue::Object(&coarse_vol).as_jni(),
                            ],
                        )
                    };

                    let mut ok = false;
                    if sample_res.is_ok() {
                        let c_vals_obj = unsafe {
                            env.get_field_unchecked(
                                &coarse_buf,
                                JFieldID::from_raw(ids.buf_values),
                                ReturnType::Array,
                            )?
                            .l()?
                        };
                        let d_vals_obj = unsafe {
                            env.get_field_unchecked(
                                dst_buf,
                                JFieldID::from_raw(ids.buf_values),
                                ReturnType::Array,
                            )?
                            .l()?
                        };
                        if !c_vals_obj.is_null() && !d_vals_obj.is_null() {
                            let c_arr = JFloatArray::from(c_vals_obj);
                            let d_arr = JFloatArray::from(d_vals_obj);
                            // Copy small coarse grid (~2.5 KiB) first, then pin dst_buf with Critical.
                            let c_len = (c_sx * c_sy * c_sz) as usize;
                            let mut c_vec = vec![0.0f32; c_len];
                            env.get_float_array_region(&c_arr, 0, &mut c_vec)?;

                            {
                                let mut d_elems = unsafe {
                                    env.get_array_elements_critical(&d_arr, ReleaseMode::CopyBack)?
                                };
                                let d_slice = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        d_elems.as_mut_ptr(),
                                        d_elems.len(),
                                    )
                                };
                                trilinear_interpolate_volume_f32(
                                    &c_vec,
                                    c_sx as usize,
                                    c_sy as usize,
                                    c_sz as usize,
                                    c_min_x,
                                    c_min_y,
                                    c_min_z,
                                    d_slice,
                                    d_sx as usize,
                                    d_sy as usize,
                                    d_sz as usize,
                                    d_min_x,
                                    d_min_y,
                                    d_min_z,
                                    cell_xz as usize,
                                    cell_y as usize,
                                );
                            }
                            ok = true;
                        }
                    }

                    // Always return the ScopedDensityBuffer to the pool.
                    let _ = unsafe {
                        env.call_method_unchecked(
                            &coarse_buf,
                            JMethodID::from_raw(ids.scoped_close),
                            ReturnType::Primitive(Primitive::Void),
                            &[],
                        )
                    };

                    if ok {
                        stats::record_noise();
                    }
                    Ok(ok)
                })
            })
        })
    })
}
