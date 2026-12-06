//! Collapsed-XZ AVX2+FMA+Rayon trilinear interpolation for MC 26.3 `InterpolatedFunction$Sampler`.

use mocha_jvm::jni::objects::JFloatArray;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};
use rayon::prelude::*;

use crate::bindings::mc::{
    McDensityBuffer, McDensitySampler, McDensityVolume, McInterpolatedSampler, McSamplerContext,
    McScopedDensityBuffer,
};
use crate::config::CremaModule;
use crate::stats;

use super::perlin::lerp_f32;
use super::{Vec3, VolumeGrid};

/// Pure-Rust trilinear interpolation kernel for MC 26.3 `InterpolatedFunction$Sampler`.
///
/// Expands a coarse `(c_sz, c_sx, c_sy)` grid into a block-stepped `(d_sz, d_sx, d_sy)`
/// `DensityBuffer`, collapsing X and Z lerps per Y-cell so each output voxel costs
/// a single FMA instruction, parallelized across `(iz, ix)` columns via Rayon.
pub fn trilinear_interpolate_volume_f32(
    coarse: &[f32],
    coarse_grid: VolumeGrid,
    dst: &mut [f32],
    dst_grid: VolumeGrid,
    cell_xz: usize,
    cell_y: usize,
) {
    let (c_sx, c_sy, c_sz) = (coarse_grid.size.x, coarse_grid.size.y, coarse_grid.size.z);
    let (c_min_x, c_min_y, c_min_z) = (coarse_grid.min.x, coarse_grid.min.y, coarse_grid.min.z);
    let (d_sx, d_sy, d_sz) = (dst_grid.size.x, dst_grid.size.y, dst_grid.size.z);
    let (d_min_x, d_min_y, d_min_z) = (dst_grid.min.x, dst_grid.min.y, dst_grid.min.z);
    let total = dst_grid.total();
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
        bases: [usize; 4],
        frac: (f32, f32),
        col: &mut [f32],
    ) {
        let [base00, base10, base01, base11] = bases;
        let (fx, fz) = frac;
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
        bases: [usize; 4],
        frac: (f32, f32),
        col: &mut [f32],
    ) {
        eval_interp_col_inner(coarse, y_runs, fy_tab, bases, frac, col);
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

        let bases = [
            (cz0 * c_sx + cx0) * c_sy,
            (cz0 * c_sx + cx1) * c_sy,
            (cz1 * c_sx + cx0) * c_sy,
            (cz1 * c_sx + cx1) * c_sy,
        ];
        let frac = (fx, fz);

        if use_avx2 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
            unsafe {
                eval_interp_col_avx2(coarse, &y_runs, &fy_tab, bases, frac, col);
            }
        } else {
            eval_interp_col_inner(coarse, &y_runs, &fy_tab, bases, frac, col);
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

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) trilinear interpolation over `float[]`.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn trilinear_interpolate_raw(
    coarse: &[f32],
    c_sx: i32,
    c_sy: i32,
    c_sz: i32,
    c_min_x: i32,
    c_min_y: i32,
    c_min_z: i32,
    dst: &mut [f32],
    d_sx: i32,
    d_sy: i32,
    d_sz: i32,
    d_min_x: i32,
    d_min_y: i32,
    d_min_z: i32,
    cell_xz: i32,
    cell_y: i32,
) -> bool {
    if !CremaModule::Noise.is_enabled()
        || c_sx <= 0
        || c_sy <= 0
        || c_sz <= 0
        || d_sx <= 0
        || d_sy <= 0
        || d_sz <= 0
        || cell_xz <= 0
        || cell_y <= 0
    {
        return false;
    }
    let coarse_grid = VolumeGrid::new(
        Vec3::new(c_sx as usize, c_sy as usize, c_sz as usize),
        Vec3::new(c_min_x, c_min_y, c_min_z),
        Vec3::new(cell_xz, cell_y, cell_xz),
    );
    let dst_grid = VolumeGrid::new(
        Vec3::new(d_sx as usize, d_sy as usize, d_sz as usize),
        Vec3::new(d_min_x, d_min_y, d_min_z),
        Vec3::new(1, 1, 1),
    );
    trilinear_interpolate_volume_f32(
        coarse,
        coarse_grid,
        dst,
        dst_grid,
        cell_xz as usize,
        cell_y as usize,
    );
    stats::record_noise();
    true
}

/// Real MC 26.3 Mixin entrypoint for `InterpolatedFunction$Sampler#sampleWithBlockStep`.
///
/// Samples the coarse grid once via `input.sampleVolume(...)`, then expands the
/// entire 3D density volume (e.g. 16×384×16 = 98,304 floats) using a collapsed-XZ
/// Rayon trilinear interpolation kernel and declarative `#[mocha_bind]` bindings.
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

                    let cell_xz = McInterpolatedSampler::cell_size_xz(&mut env, sampler)?;
                    let cell_y = McInterpolatedSampler::cell_size_y(&mut env, sampler)?;
                    if cell_xz <= 0 || cell_y <= 0 {
                        return Ok(false);
                    }

                    let d_sx = McDensityVolume::size_x(&mut env, dst_vol)?;
                    let d_sy = McDensityVolume::size_y(&mut env, dst_vol)?;
                    let d_sz = McDensityVolume::size_z(&mut env, dst_vol)?;
                    let d_min_x = McDensityVolume::min_x(&mut env, dst_vol)?;
                    let d_min_y = McDensityVolume::min_y(&mut env, dst_vol)?;
                    let d_min_z = McDensityVolume::min_z(&mut env, dst_vol)?;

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

                    let c_sx =
                        (max_cx - min_cx + 1) + if max_x.rem_euclid(cell_xz) != 0 { 1 } else { 0 };
                    let c_sy =
                        (max_cy - min_cy + 1) + if max_y.rem_euclid(cell_y) != 0 { 1 } else { 0 };
                    let c_sz =
                        (max_cz - min_cz + 1) + if max_z.rem_euclid(cell_xz) != 0 { 1 } else { 0 };

                    let c_min_x = min_cx * cell_xz;
                    let c_min_y = min_cy * cell_y;
                    let c_min_z = min_cz * cell_xz;

                    let coarse_vol = McDensityVolume::new(
                        &mut env, c_sx, c_sy, c_sz, c_min_x, c_min_y, c_min_z, cell_xz, cell_y,
                        cell_xz,
                    )?;

                    let coarse_buf = McSamplerContext::acquire_buffer(&mut env, s_ctx, &coarse_vol)?;
                    if coarse_buf.is_null() {
                        return Ok(false);
                    }

                    let input_sampler = McInterpolatedSampler::input(&mut env, sampler)?;
                    let sample_res = McDensitySampler::sample_volume(
                        &mut env,
                        &input_sampler,
                        s_ctx,
                        &coarse_buf,
                        &coarse_vol,
                    );

                    let mut ok = false;
                    if sample_res.is_ok() {
                        let c_vals_obj = McDensityBuffer::values(&mut env, &coarse_buf)?;
                        let d_vals_obj = McDensityBuffer::values(&mut env, dst_buf)?;
                        if !c_vals_obj.is_null() && !d_vals_obj.is_null() {
                            let c_arr = JFloatArray::from(c_vals_obj);
                            let c_len = (c_sx * c_sy * c_sz) as usize;
                            let mut c_vec = vec![0.0f32; c_len];
                            env.get_float_array_region(&c_arr, 0, &mut c_vec)?;

                            let coarse_grid = VolumeGrid::new(
                                Vec3::new(c_sx as usize, c_sy as usize, c_sz as usize),
                                Vec3::new(c_min_x, c_min_y, c_min_z),
                                Vec3::new(cell_xz, cell_y, cell_xz),
                            );
                            let dst_grid = VolumeGrid::new(
                                Vec3::new(d_sx as usize, d_sy as usize, d_sz as usize),
                                Vec3::new(d_min_x, d_min_y, d_min_z),
                                Vec3::new(1, 1, 1),
                            );
                            with_array_critical_mut::<f32, _>(&mut env, &d_vals_obj, |d_slice| {
                                trilinear_interpolate_volume_f32(
                                    &c_vec,
                                    coarse_grid,
                                    d_slice,
                                    dst_grid,
                                    cell_xz as usize,
                                    cell_y as usize,
                                );
                            })?;
                            ok = true;
                        }
                    }

                    let _ = McScopedDensityBuffer::close(&mut env, &coarse_buf);

                    if ok {
                        stats::record_noise();
                    }
                    Ok(ok)
                })
            })
        })
    })
}
