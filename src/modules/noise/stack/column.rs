//! Full-column fused noise evaluation.

use super::prepare::{PreparedLayer, build_dot_tables, prepare_face};
use crate::versions::DensityLayout;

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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn apply_cell_coeff_avx2(
    col: &mut [f32],
    yf_s: &[f32],
    v_s: &[f32],
    amp: f32,
    start: usize,
    end: usize,
    coeff: [f32; 4],
) {
    unsafe {
        use core::arch::x86_64::*;
        let [bot_xz, bot_y, top_xz, top_y] = coeff;
        let bot_xz_v = _mm256_set1_ps(bot_xz);
        let bot_y_v = _mm256_set1_ps(bot_y);
        let top_xz_v = _mm256_set1_ps(top_xz);
        let top_y_v = _mm256_set1_ps(top_y);
        let amp_v = _mm256_set1_ps(amp);
        let one = _mm256_set1_ps(1.0);

        let mut i = start;
        while i + 8 <= end {
            let yf = _mm256_loadu_ps(yf_s.as_ptr().add(i));
            let v = _mm256_loadu_ps(v_s.as_ptr().add(i));
            let y_bot = _mm256_fmadd_ps(bot_y_v, yf, bot_xz_v);
            let y_top = _mm256_fmadd_ps(top_y_v, _mm256_sub_ps(yf, one), top_xz_v);
            let sample = _mm256_fmadd_ps(v, _mm256_sub_ps(y_top, y_bot), y_bot);
            let dst = _mm256_loadu_ps(col.as_ptr().add(i));
            let out = _mm256_fmadd_ps(sample, amp_v, dst);
            _mm256_storeu_ps(col.as_mut_ptr().add(i), out);
            i += 8;
        }
        apply_cell_coeff(col, yf_s, v_s, amp, i, end, coeff);
    }
}

/// Evaluates one `(iz, ix)` Y-column using per-cell gradient caching.
///
/// Inside each Y-cell (`yi == prev_yi`), the entire 3D Perlin evaluation
/// reduces to 4 FMA operations per voxel while remaining mathematically
/// equivalent to `Mth.lerp3`.
#[inline(always)]
fn eval_prepared_layer_column_scalar(layer: &PreparedLayer, iz: usize, ix: usize, col: &mut [f32]) {
    let x = layer.x.get(ix);
    let z = layer.z.get(iz);
    let dot = build_dot_tables(x.f, z.f, x.f - 1.0, z.f - 1.0);

    let pair = layer.p16[x.i];
    let px0 = (pair & 0xff) as usize;
    let px1 = (pair >> 8) as usize;
    let amp = layer.amplitude;
    let zi = z.i;
    let (u, w) = (x.u, z.u);
    let yf_s = &layer.y.yf;
    let v_s = &layer.y.v;

    let mut cached_face_y = usize::MAX;
    let mut cached_face = [0.0f32; 2];
    for &(yi, start, end) in &layer.y.y_runs {
        let bot = if cached_face_y == yi {
            cached_face
        } else {
            prepare_face(&layer.p16, &dot, u, w, px0, px1, yi, zi)
        };
        let top_y = (yi + 1) & 255;
        let top = prepare_face(&layer.p16, &dot, u, w, px0, px1, top_y, zi);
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
    unsafe {
        for layer in layers {
            let x = layer.x.get(ix);
            let z = layer.z.get(iz);
            let dot = build_dot_tables(x.f, z.f, x.f - 1.0, z.f - 1.0);
            let pair = layer.p16[x.i];
            let px0 = (pair & 0xff) as usize;
            let px1 = (pair >> 8) as usize;
            let amp = layer.amplitude;
            let zi = z.i;
            let (u, w) = (x.u, z.u);
            let yf_s = &layer.y.yf;
            let v_s = &layer.y.v;

            let mut cached_face_y = usize::MAX;
            let mut cached_face = [0.0f32; 2];
            for &(yi, start, end) in &layer.y.y_runs {
                let bot = if cached_face_y == yi {
                    cached_face
                } else {
                    prepare_face(&layer.p16, &dot, u, w, px0, px1, yi, zi)
                };
                let top_y = (yi + 1) & 255;
                let top = prepare_face(&layer.p16, &dot, u, w, px0, px1, top_y, zi);
                cached_face_y = top_y;
                cached_face = top;

                let coeff = [bot[0], bot[1], top[0], top[1]];
                if end - start >= 8 {
                    apply_cell_coeff_avx2(col, yf_s, v_s, amp, start, end, coeff);
                } else if end - start == 2 {
                    apply_cell_coeff_pair(col, yf_s, v_s, amp, start, coeff);
                } else {
                    apply_cell_coeff(col, yf_s, v_s, amp, start, end, coeff);
                }
            }
        }
    }
}

/// Evaluates one `(iz, ix)` column through the selected kernel.
///
/// Keep this forced inline: the Rayon closure otherwise becomes an opaque call
/// boundary that prevents LLVM from specializing the hot column loop.
#[inline(always)]
pub(super) fn eval_prepared_column(
    layers: &[PreparedLayer],
    use_avx2: bool,
    size_x: usize,
    size_z: usize,
    layout: DensityLayout,
    col_idx: usize,
    col: &mut [f32],
) {
    let (ix, iz) = layout.column_coords(col_idx, size_x, size_z);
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
