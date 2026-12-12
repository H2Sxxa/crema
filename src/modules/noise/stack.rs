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
use crate::package::{pkg, root};
use crate::stats;

const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");

use super::perlin::{
    GRAD_XF, GRAD_YF, GRAD_ZF, compute_fudge_y, lerp_f32, smoothstep_f32,
    wrap_coord,
};
use super::{NoiseScale, Vec3, VolumeGrid};

/// (or standalone `PerlinNoise` / `SmearedPerlinNoise`).
#[derive(Clone)]
pub struct NoiseLayerSpec {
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
    eval_noise_layers_point_shifted(layers, bx, by, bz, 0.0, 0.0, 0.0, xz_scale, y_scale)
}

/// Evaluates a shifted noise node. MC applies the shift after scaling the
/// block coordinate: `noise.get(x * xzScale + shiftX, ...)`.
#[inline(always)]
pub(crate) fn eval_noise_layers_point_shifted(
    layers: &[NoiseLayerSpec],
    bx: f64,
    by: f64,
    bz: f64,
    shift_x: f64,
    shift_y: f64,
    shift_z: f64,
    xz_scale: f64,
    y_scale: f64,
) -> f32 {
    let mut sum = 0.0f32;
    for layer in layers {
        let f_xz = xz_scale * layer.frequency;
        let f_y = y_scale * layer.frequency;
        let x = bx * f_xz + shift_x * layer.frequency + layer.offset_x;
        let y = by * f_y + shift_y * layer.frequency + layer.offset_y;
        let z = bz * f_xz + shift_z * layer.frequency + layer.offset_z;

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
    p16: &'a [u16; 512],
    gy_pair: &'a [[f32; 2]; 512],
    amplitude: f32,
    xi: Vec<usize>,
    xf: Vec<f32>,
    u: Vec<f32>,
    zi: Vec<usize>,
    zf: Vec<f32>,
    w: Vec<f32>,
    /// Precomputed contiguous `(yi, start, end)` runs for branchless AVX2 inner loops.
    y_runs: Vec<(usize, usize, usize)>,
    yi: Vec<usize>,
    /// Per-voxel Y fraction, stored separately for contiguous AVX2 loads.
    yf: Vec<f32>,
    /// Per-voxel smoothstep factor, stored separately for contiguous AVX2 loads.
    v: Vec<f32>,
    /// One flag per 8-lane packet: all lanes land in the same Y lattice cell.
    uniform_cell: Vec<bool>,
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
        let mut yf_out = Vec::with_capacity(size_y);
        let mut v_out = Vec::with_capacity(size_y);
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
                    yf_out.push(y_fudged);
                    v_out.push(smoothstep_f32(yf));
                }
            }
            None => {
                for iy in 0..size_y {
                    let wy =
                        wrap_coord((min_y + (iy as i32) * step_y) as f64 * eff_y) + layer.offset_y;
                    let y_floor = wy.floor();
                    let yf = (wy - y_floor) as f32;
                    yi.push((y_floor as i32 & 255) as usize);
                    yf_out.push(yf);
                    v_out.push(smoothstep_f32(yf));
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
        let mut uniform_cell = Vec::with_capacity(size_y.div_ceil(8));
        let max_y = size_y.saturating_sub(1);
        let mut iy0 = 0usize;
        while iy0 < size_y {
            let first = yi[iy0.min(max_y)];
            let mut uniform = true;
            for lane in 1..8 {
                if yi[(iy0 + lane).min(max_y)] != first {
                    uniform = false;
                    break;
                }
            }
            uniform_cell.push(uniform);
            iy0 += 8;
        }
        Self {
            p16: &layer.p16,
            gy_pair: &layer.gy_pair,
            amplitude: eff_amp,
            xi,
            xf,
            u,
            zi,
            zf,
            w,
            y_runs,
            yi,
            yf: yf_out,
            v: v_out,
            uniform_cell,
        }
    }
}

/// Per-column X/Z gradient dot products. For a fixed `(ix, iz)` the X/Z
/// factors are constant, so the four Y-corner planes reduce to table lookups.
#[inline(always)]
fn build_dot_tables(xf: f32, zf: f32, xf1: f32, zf1: f32) -> [[f32; 16]; 4] {
    let mut t = [[0f32; 16]; 4];
    for h in 0..16 {
        let gx = GRAD_XF[h];
        let gz = GRAD_ZF[h];
        t[0][h] = gx * xf + gz * zf;
        t[1][h] = gx * xf1 + gz * zf;
        t[2][h] = gx * xf + gz * zf1;
        t[3][h] = gx * xf1 + gz * zf1;
    }
    t
}

/// Collapses one Y-lattice face into `[xz, y]`.
///
/// Adjacent Y-cells share a face: the top face of cell `yi` is the bottom
/// face of cell `yi + 1`, so the column walker computes each face once.
#[inline(always)]
fn prepare_face(
    p16: &[u16; 512],
    gy_pair: &[[f32; 2]; 512],
    dot: &[[f32; 16]; 4],
    u: f32,
    w: f32,
    px0: usize,
    px1: usize,
    y_face: usize,
    zi: usize,
) -> [f32; 2] {
    let t = y_face & 255;
    let ra = p16[px0 + t];
    let rb = p16[px1 + t];
    let aa = (ra & 0xff) as usize + zi;
    let ba = (rb & 0xff) as usize + zi;

    let qaa = p16[aa];
    let qba = p16[ba];

    let h00 = (qaa & 0xf) as usize;
    let h01 = ((qaa >> 8) & 0xf) as usize;
    let h10 = (qba & 0xf) as usize;
    let h11 = ((qba >> 8) & 0xf) as usize;

    let xz = lerp_f32(
        w,
        lerp_f32(u, dot[0][h00], dot[1][h10]),
        lerp_f32(u, dot[2][h01], dot[3][h11]),
    );
    let gy_a = gy_pair[aa];
    let gy_b = gy_pair[ba];
    let y = lerp_f32(w, lerp_f32(u, gy_a[0], gy_b[0]), lerp_f32(u, gy_a[1], gy_b[1]));
    [xz, y]
}

#[inline(always)]
fn apply_cell_coeff(
    col: &mut [f32],
    yf_s: &[f32],
    v_s: &[f32],
    amp: f32,
    start: usize,
    end: usize,
    coeff: [f32; 4],
) {
    let [bot_xz, bot_y, top_xz, top_y] = coeff;
    let dst_run = &mut col[start..end];
    let yf_run = &yf_s[start..end];
    let v_run = &v_s[start..end];
    for ((dst, &yf), &v) in dst_run.iter_mut().zip(yf_run).zip(v_run) {
        let y_bot = bot_y.mul_add(yf, bot_xz);
        let y_top = top_y.mul_add(yf - 1.0, top_xz);
        let sample = v.mul_add(y_top - y_bot, y_bot);
        *dst = sample.mul_add(amp, *dst);
    }
}

#[inline(always)]
fn apply_cell_coeff_pair(
    col: &mut [f32],
    yf_s: &[f32],
    v_s: &[f32],
    amp: f32,
    start: usize,
    coeff: [f32; 4],
) {
    let [bot_xz, bot_y, top_xz, top_y] = coeff;

    let yf0 = yf_s[start];
    let v0 = v_s[start];
    let y_bot0 = bot_y.mul_add(yf0, bot_xz);
    let y_top0 = top_y.mul_add(yf0 - 1.0, top_xz);
    let sample0 = v0.mul_add(y_top0 - y_bot0, y_bot0);
    col[start] = sample0.mul_add(amp, col[start]);

    let i1 = start + 1;
    let yf1 = yf_s[i1];
    let v1 = v_s[i1];
    let y_bot1 = bot_y.mul_add(yf1, bot_xz);
    let y_top1 = top_y.mul_add(yf1 - 1.0, top_xz);
    let sample1 = v1.mul_add(y_top1 - y_bot1, y_bot1);
    col[i1] = sample1.mul_add(amp, col[i1]);
}

/// Evaluates one `(iz, ix)` Y-column using per-cell gradient caching.
///
/// Inside each Y-cell (`yi == prev_yi`), the entire 3D Perlin evaluation
/// reduces to 4 FMA operations per voxel while remaining mathematically
/// equivalent to `Mth.lerp3`.
#[inline(always)]
fn eval_prepared_layer_column_scalar(
    layer: &PreparedLayer,
    iz: usize,
    ix: usize,
    col: &mut [f32],
) {
    let xi = layer.xi[ix];
    let xf = layer.xf[ix];
    let u = layer.u[ix];
    let zi = layer.zi[iz];
    let zf = layer.zf[iz];
    let w = layer.w[iz];
    let dot = build_dot_tables(xf, zf, xf - 1.0, zf - 1.0);

    let pair = layer.p16[xi];
    let px0 = (pair & 0xff) as usize;
    let px1 = (pair >> 8) as usize;
    let amp = layer.amplitude;
    let yf_s = &layer.yf;
    let v_s = &layer.v;

    let mut cached_face_y = usize::MAX;
    let mut cached_face = [0.0f32; 2];
    for &(yi, start, end) in &layer.y_runs {
        let bot = if cached_face_y == yi {
            cached_face
        } else {
            prepare_face(&layer.p16, &layer.gy_pair, &dot, u, w, px0, px1, yi, zi)
        };
        let top_y = (yi + 1) & 255;
        let top = prepare_face(&layer.p16, &layer.gy_pair, &dot, u, w, px0, px1, top_y, zi);
        cached_face_y = top_y;
        cached_face = top;

        let coeff = [bot[0], bot[1], top[0], top[1]];
        if end - start == 2 {
            apply_cell_coeff_pair(col, yf_s, v_s, amp, start, coeff);
        } else {
            apply_cell_coeff(col, yf_s, v_s, amp, start, end, coeff);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_prepared_layers_column_avx2(
    layers: &[PreparedLayer],
    iz: usize,
    ix: usize,
    col: &mut [f32],
) {
    for layer in layers {
        eval_prepared_layer_column_scalar(layer, iz, ix, col);
    }
}

/// Evaluates one `(iz, ix)` column through the selected kernel.
///
/// Keep this forced inline: the Rayon closure otherwise becomes an opaque call
/// boundary that prevents LLVM from specializing the hot column loop.
#[inline(always)]
fn eval_prepared_column(
    layers: &[PreparedLayer],
    use_avx2: bool,
    size_x: usize,
    col_idx: usize,
    col: &mut [f32],
) {
    let iz = col_idx / size_x;
    let ix = col_idx % size_x;
    if use_avx2 {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
        unsafe {
            eval_prepared_layers_column_avx2(layers, iz, ix, col);
        }
    } else {
        for layer in layers {
            eval_prepared_layer_column_scalar(layer, iz, ix, col);
        }
    }
}

/// Precomputed multi-octave Perlin tables for zero-allocation L1-hot 8-lane packet evaluation.
#[derive(Clone, Copy)]
pub(crate) struct FaceCarry {
    /// Y lattice cell whose bottom/top faces are cached, or `usize::MAX`.
    pub(crate) cell: usize,
    pub(crate) bot: [f32; 2],
    pub(crate) top: [f32; 2],
}

impl FaceCarry {
    pub(crate) const EMPTY: Self = Self {
        cell: usize::MAX,
        bot: [0.0; 2],
        top: [0.0; 2],
    };
}

/// Returns the four interpolation coefficients for one Y lattice cell.
///
/// `FaceCarry` keeps both faces of the current cell, so walking many packets
/// inside a tall low-frequency cell prepares at most two faces per cell
/// instead of two per packet.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cell_faces(
    p16: &[u16; 512],
    gy_pair: &[[f32; 2]; 512],
    dot: &[[f32; 16]; 4],
    u: f32,
    w: f32,
    px0: usize,
    px1: usize,
    yi: usize,
    zi: usize,
    state: &mut FaceCarry,
) -> [f32; 4] {
    if state.cell == yi {
        return [state.bot[0], state.bot[1], state.top[0], state.top[1]];
    }
    let bot = if state.cell != usize::MAX && (state.cell + 1) & 255 == yi {
        state.top
    } else {
        prepare_face(p16, gy_pair, dot, u, w, px0, px1, yi, zi)
    };
    let top_y = (yi + 1) & 255;
    let top = prepare_face(p16, gy_pair, dot, u, w, px0, px1, top_y, zi);
    *state = FaceCarry {
        cell: yi,
        bot,
        top,
    };
    [bot[0], bot[1], top[0], top[1]]
}

/// Scalar fallback for one layer over 8 (possibly clamped) Y lanes.
#[inline(always)]
fn apply_layer_scalar(
    layer: &PreparedLayer,
    column: &ColumnLayer,
    iz: usize,
    ys: &[usize; 8],
    lanes: usize,
    state: &mut FaceCarry,
    out: &mut [f32; 8],
) {
    let zi = layer.zi[iz];
    let mut cur_yi = usize::MAX;
    let mut coeff = [0.0f32; 4];
    for (lane, &iy) in ys.iter().take(lanes).enumerate() {
        let yi = layer.yi[iy];
        if yi != cur_yi {
            cur_yi = yi;
            coeff = cell_faces(
                &layer.p16,
                &layer.gy_pair,
                &column.dot,
                column.u,
                column.w,
                column.px0,
                column.px1,
                yi,
                zi,
                state,
            );
        }

        let [bot_xz, bot_y, top_xz, top_y] = coeff;
        let yf = layer.yf[iy];
        let v = layer.v[iy];
        let y_bot = bot_y.mul_add(yf, bot_xz);
        let y_top = top_y.mul_add(yf - 1.0, top_xz);
        let sample = v.mul_add(y_top - y_bot, y_bot);
        out[lane] = sample.mul_add(column.amp, out[lane]);
    }
}

pub struct PreparedNoiseStack<'a> {
    layers: Vec<PreparedLayer<'a>>,
    size_y: usize,
    use_avx2: bool,
}

/// Per-column constants shared by every 8-lane packet of one layer.
#[derive(Clone, Copy)]
pub(crate) struct ColumnLayer {
    pub(crate) dot: [[f32; 16]; 4],
    pub(crate) px0: usize,
    pub(crate) px1: usize,
    pub(crate) u: f32,
    pub(crate) w: f32,
    pub(crate) amp: f32,
}

impl ColumnLayer {
    pub(crate) const EMPTY: Self = Self {
        dot: [[0.0; 16]; 4],
        px0: 0,
        px1: 0,
        u: 0.0,
        w: 0.0,
        amp: 0.0,
    };
}

impl<'a> PreparedNoiseStack<'a> {
    pub fn prepare(layers: &'a [NoiseLayerSpec], grid: VolumeGrid, scale: NoiseScale) -> Self {
        let prepared: Vec<PreparedLayer<'_>> = layers
            .iter()
            .map(|l| PreparedLayer::prepare(l, grid, scale))
            .collect();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;
        Self {
            layers: prepared,
            size_y: grid.size.y,
            use_avx2,
        }
    }

    /// Number of layers in this prepared stack.
    #[inline]
    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Fills the per-layer column constants for the given `(iz, ix)`.
    ///
    /// These depend only on `ix`/`iz`, so a column walker builds them once and
    /// reuses them for every 8-lane packet.
    pub(crate) fn fill_column_state(
        &self,
        iz: usize,
        ix: usize,
        out: &mut [ColumnLayer],
    ) {
        debug_assert!(out.len() >= self.layers.len());
        for (dst, layer) in out.iter_mut().zip(&self.layers) {
            let xf = layer.xf[ix];
            let zf = layer.zf[iz];
            let pair = layer.p16[layer.xi[ix]];
            *dst = ColumnLayer {
                dot: build_dot_tables(xf, zf, xf - 1.0, zf - 1.0),
                px0: (pair & 0xff) as usize,
                px1: (pair >> 8) as usize,
                u: layer.u[ix],
                w: layer.w[iz],
                amp: layer.amplitude,
            };
        }
    }

    #[inline(always)]
    fn eval_packet8_inner(
        &self,
        iz: usize,
        iy0: usize,
        carry: &mut [FaceCarry],
        columns: &[ColumnLayer],
    ) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        if self.size_y == 0 {
            return out;
        }
        let lanes = (self.size_y - iy0).min(8);
        let max_y = self.size_y - 1;
        let ys: [usize; 8] = [
            iy0.min(max_y),
            (iy0 + 1).min(max_y),
            (iy0 + 2).min(max_y),
            (iy0 + 3).min(max_y),
            (iy0 + 4).min(max_y),
            (iy0 + 5).min(max_y),
            (iy0 + 6).min(max_y),
            (iy0 + 7).min(max_y),
        ];
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            apply_layer_scalar(
                layer,
                &columns[layer_idx],
                iz,
                &ys,
                lanes,
                &mut carry[layer_idx],
                &mut out,
            );
        }
        out
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn eval_packet8_avx2(
        &self,
        iz: usize,
        iy0: usize,
        carry: &mut [FaceCarry],
        columns: &[ColumnLayer],
    ) -> [f32; 8] {
        use std::arch::x86_64::{
            _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
            _mm256_storeu_ps, _mm256_sub_ps,
        };

        let mut out = [0.0f32; 8];
        if self.size_y == 0 {
            return out;
        }
        let lanes = (self.size_y - iy0).min(8);
        let max_y = self.size_y - 1;
        let ys: [usize; 8] = [
            iy0.min(max_y),
            (iy0 + 1).min(max_y),
            (iy0 + 2).min(max_y),
            (iy0 + 3).min(max_y),
            (iy0 + 4).min(max_y),
            (iy0 + 5).min(max_y),
            (iy0 + 6).min(max_y),
            (iy0 + 7).min(max_y),
        ];

        let mut acc = _mm256_setzero_ps();
        let mut in_vec = true;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let column = &columns[layer_idx];
            let full_packet = iy0 + 8 <= self.size_y;
            let uniform = full_packet && layer.uniform_cell[iy0 >> 3];
            if !full_packet {
                if in_vec {
                    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc) };
                    in_vec = false;
                }
                apply_layer_scalar(
                    layer,
                    column,
                    iz,
                    &ys,
                    lanes,
                    &mut carry[layer_idx],
                    &mut out,
                );
                continue;
            }
            if !in_vec {
                acc = unsafe { _mm256_loadu_ps(out.as_ptr()) };
                in_vec = true;
            }
            let zi = layer.zi[iz];
            let (bot_xz, bot_y, top_xz, top_y) = if uniform {
                let coeff = cell_faces(
                    &layer.p16,
                    &layer.gy_pair,
                    &column.dot,
                    column.u,
                    column.w,
                    column.px0,
                    column.px1,
                    layer.yi[iy0],
                    zi,
                    &mut carry[layer_idx],
                );
                (
                    _mm256_set1_ps(coeff[0]),
                    _mm256_set1_ps(coeff[1]),
                    _mm256_set1_ps(coeff[2]),
                    _mm256_set1_ps(coeff[3]),
                )
            } else {
                let mut bot_xz = [0.0f32; 8];
                let mut bot_y = [0.0f32; 8];
                let mut top_xz = [0.0f32; 8];
                let mut top_y = [0.0f32; 8];
                let mut cur_yi = usize::MAX;
                let mut coeff = [0.0f32; 4];
                for lane in 0..8 {
                    let yi = layer.yi[iy0 + lane];
                    if yi != cur_yi {
                        cur_yi = yi;
                        coeff = cell_faces(
                            &layer.p16,
                            &layer.gy_pair,
                            &column.dot,
                            column.u,
                            column.w,
                            column.px0,
                            column.px1,
                            yi,
                            zi,
                            &mut carry[layer_idx],
                        );
                    }
                    bot_xz[lane] = coeff[0];
                    bot_y[lane] = coeff[1];
                    top_xz[lane] = coeff[2];
                    top_y[lane] = coeff[3];
                }
                unsafe {
                    (
                        _mm256_loadu_ps(bot_xz.as_ptr()),
                        _mm256_loadu_ps(bot_y.as_ptr()),
                        _mm256_loadu_ps(top_xz.as_ptr()),
                        _mm256_loadu_ps(top_y.as_ptr()),
                    )
                }
            };
            let sample = unsafe {
                let yf = _mm256_loadu_ps(layer.yf.as_ptr().add(iy0));
                let v = _mm256_loadu_ps(layer.v.as_ptr().add(iy0));
                let y_bot = _mm256_fmadd_ps(bot_y, yf, bot_xz);
                let y_top =
                    _mm256_fmadd_ps(top_y, _mm256_sub_ps(yf, _mm256_set1_ps(1.0)), top_xz);
                _mm256_fmadd_ps(v, _mm256_sub_ps(y_top, y_bot), y_bot)
            };
            acc = _mm256_fmadd_ps(sample, _mm256_set1_ps(column.amp), acc);
        }
        if in_vec {
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc) };
        }
        out
    }

    /// Evaluates 8 contiguous Y voxels starting at `iy0` (clamping tail lanes to
    /// `size_y - 1`) directly into an L1-resident `[f32; 8]` packet, keeping one
    /// face cache per layer across consecutive packets in the same Y column.
    #[inline]
    pub(crate) fn eval_packet8_cached(
        &self,
        iz: usize,
        iy0: usize,
        carry: &mut [FaceCarry],
        columns: &[ColumnLayer],
    ) -> [f32; 8] {
        debug_assert_eq!(iy0 % 8, 0, "uniform_cell is indexed by packet");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.use_avx2 {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
            return unsafe { self.eval_packet8_avx2(iz, iy0, carry, columns) };
        }
        self.eval_packet8_inner(iz, iy0, carry, columns)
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

    let (_guard, par_pool) =
        crate::pool::enter_adaptive(total.saturating_mul(layers.len()) >= 2048 && size_x * size_z >= 4);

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
    let spec = NoiseLayerSpec::from_perms_256(
        perms_256, offset.x, offset.y, offset.z, 1.0, 1.0, None,
    );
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
    add_noise_stack_to_volume_f32(&[spec], values, grid, NoiseScale::new(xz_scale, y_scale, amplitude));
    stats::record_noise();
    true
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

