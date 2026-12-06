//! L1-cache-hot column-fused Rayon + SIMD executor for [`CompiledDag`].

use std::cell::RefCell;

use rayon::prelude::*;

use crate::modules::noise::{
    add_noise_stack_to_volume_f32, eval_noise_layers_point, trilinear_interpolate_volume_f32,
};

use super::ir::{BinaryOp, CompiledDag, DagOp, UnaryOp};


thread_local! {
    static VM_REG_FILE: RefCell<Vec<f32>> = RefCell::new(Vec::with_capacity(64 * 384));
    static VM_SCALARS: RefCell<Vec<f32>> = RefCell::new(Vec::with_capacity(256));
}

#[inline(always)]
fn apply_unary(op: UnaryOp, x: f32, param: f32) -> f32 {
    match op {
        UnaryOp::Abs => x.abs(),
        UnaryOp::Square => x * x,
        UnaryOp::Cube => x * x * x,
        UnaryOp::Squeeze => {
            let c = x.clamp(-1.0, 1.0);
            c * 0.5 - (c * c * c) * (1.0 / 24.0)
        }
        UnaryOp::Negate => -x,
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Reciprocal => 1.0 / x,
        UnaryOp::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        UnaryOp::Log => x.ln(),
        UnaryOp::LeakyRelu => {
            if x > 0.0 {
                x
            } else {
                x * param
            }
        }
    }
}

#[inline(always)]
fn apply_binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Mul => a * b,
        BinaryOp::Min => a.min(b),
        BinaryOp::Max => a.max(b),
        BinaryOp::Div => a / b,
        BinaryOp::Pow => (a as f64).powf(b as f64) as f32,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn binary_col_avx2(op: BinaryOp, dst: &mut [f32], lhs: &[f32], rhs: &[f32]) {
    let n = dst.len();
    match op {
        BinaryOp::Add => {
            for i in 0..n {
                dst[i] = lhs[i] + rhs[i];
            }
        }
        BinaryOp::Mul => {
            for i in 0..n {
                dst[i] = lhs[i] * rhs[i];
            }
        }
        BinaryOp::Min => {
            for i in 0..n {
                dst[i] = lhs[i].min(rhs[i]);
            }
        }
        BinaryOp::Max => {
            for i in 0..n {
                dst[i] = lhs[i].max(rhs[i]);
            }
        }
        BinaryOp::Div => {
            for i in 0..n {
                dst[i] = lhs[i] / rhs[i];
            }
        }
        BinaryOp::Pow => {
            for i in 0..n {
                dst[i] = (lhs[i] as f64).powf(rhs[i] as f64) as f32;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn binary_const_col_avx2(op: BinaryOp, dst: &mut [f32], src: &[f32], c: f32) {
    let n = dst.len();
    match op {
        BinaryOp::Add => {
            for i in 0..n {
                dst[i] = src[i] + c;
            }
        }
        BinaryOp::Mul => {
            for i in 0..n {
                dst[i] = src[i] * c;
            }
        }
        BinaryOp::Min => {
            for i in 0..n {
                dst[i] = src[i].min(c);
            }
        }
        BinaryOp::Max => {
            for i in 0..n {
                dst[i] = src[i].max(c);
            }
        }
        BinaryOp::Div => {
            let inv = 1.0 / c;
            for i in 0..n {
                dst[i] = src[i] * inv;
            }
        }
        BinaryOp::Pow => {
            let exp = c as f64;
            for i in 0..n {
                dst[i] = (src[i] as f64).powf(exp) as f32;
            }
        }
    }
}

#[inline]
fn eval_interval_index(thresholds: &[f32], v: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = thresholds.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if v < thresholds[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Evaluates an entire [`CompiledDag`] into `dst` (layout `(iz * size_x + ix) * size_y + iy`).
#[allow(clippy::too_many_arguments)]
pub fn eval_compiled_dag(
    dag: &CompiledDag,
    dst: &mut [f32],
    size_x: usize,
    size_y: usize,
    size_z: usize,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
) {
    let total = size_x * size_y * size_z;
    if total == 0 || dst.len() < total {
        return;
    }

    // 1. Pre-evaluate any `Interpolated` or `Slice` sub-DAGs into compact buffers.
    let num_insts = dag.insts.len();
    let mut precomputed: Vec<Option<Vec<f32>>> = vec![None; num_insts];
    for (idx, inst) in dag.insts.iter().enumerate() {
        match &inst.op {
            DagOp::Interpolated {
                sub_dag,
                cell_xz,
                cell_y,
            } => {
                if step_x == 1 && step_y == 1 && step_z == 1 && *cell_xz > 0 && *cell_y > 0 {
                    let max_x = min_x + size_x as i32 - 1;
                    let max_y = min_y + size_y as i32 - 1;
                    let max_z = min_z + size_z as i32 - 1;
                    let min_cx = min_x.div_euclid(*cell_xz);
                    let min_cy = min_y.div_euclid(*cell_y);
                    let min_cz = min_z.div_euclid(*cell_xz);
                    let max_cx = max_x.div_euclid(*cell_xz);
                    let max_cy = max_y.div_euclid(*cell_y);
                    let max_cz = max_z.div_euclid(*cell_xz);
                    let c_sx = ((max_cx - min_cx + 1)
                        + if max_x.rem_euclid(*cell_xz) != 0 { 1 } else { 0 })
                        as usize;
                    let c_sy = ((max_cy - min_cy + 1)
                        + if max_y.rem_euclid(*cell_y) != 0 { 1 } else { 0 })
                        as usize;
                    let c_sz = ((max_cz - min_cz + 1)
                        + if max_z.rem_euclid(*cell_xz) != 0 { 1 } else { 0 })
                        as usize;
                    let c_min_x = min_cx * *cell_xz;
                    let c_min_y = min_cy * *cell_y;
                    let c_min_z = min_cz * *cell_xz;

                    let mut coarse = vec![0.0f32; c_sx * c_sy * c_sz];
                    eval_compiled_dag(
                        sub_dag, &mut coarse, c_sx, c_sy, c_sz, c_min_x, c_min_y, c_min_z,
                        *cell_xz, *cell_y, *cell_xz,
                    );
                    let mut expanded = vec![0.0f32; total];
                    trilinear_interpolate_volume_f32(
                        &coarse,
                        c_sx,
                        c_sy,
                        c_sz,
                        c_min_x,
                        c_min_y,
                        c_min_z,
                        &mut expanded,
                        size_x,
                        size_y,
                        size_z,
                        min_x,
                        min_y,
                        min_z,
                        *cell_xz as usize,
                        *cell_y as usize,
                    );
                    precomputed[idx] = Some(expanded);
                } else {
                    let mut vol_buf = vec![0.0f32; total];
                    eval_compiled_dag(
                        sub_dag, &mut vol_buf, size_x, size_y, size_z, min_x, min_y, min_z, step_x,
                        step_y, step_z,
                    );
                    precomputed[idx] = Some(vol_buf);
                }
            }
            DagOp::Slice {
                sub_dag,
                fixed_x,
                fixed_y,
                fixed_z,
            } => {
                let s_sx = if fixed_x.is_some() { 1 } else { size_x };
                let s_sy = if fixed_y.is_some() { 1 } else { size_y };
                let s_sz = if fixed_z.is_some() { 1 } else { size_z };
                let s_min_x = fixed_x.unwrap_or(min_x);
                let s_min_y = fixed_y.unwrap_or(min_y);
                let s_min_z = fixed_z.unwrap_or(min_z);
                let mut slice_buf = vec![0.0f32; s_sx * s_sy * s_sz];
                eval_compiled_dag(
                    sub_dag, &mut slice_buf, s_sx, s_sy, s_sz, s_min_x, s_min_y, s_min_z, step_x,
                    step_y, step_z,
                );
                precomputed[idx] = Some(slice_buf);
            }
            // Pure 3D Noise (non-2D) with large volume: evaluate with our AVX2+FMA batch kernel!
            DagOp::Noise {
                layers,
                xz_scale,
                y_scale,
            } if !inst.y_invariant && total >= 4096 => {
                let mut noise_buf = vec![0.0f32; total];
                add_noise_stack_to_volume_f32(
                    layers,
                    &mut noise_buf,
                    size_x,
                    size_y,
                    size_z,
                    min_x,
                    min_y,
                    min_z,
                    step_x,
                    step_y,
                    step_z,
                    *xz_scale,
                    *y_scale,
                    1.0,
                );
                precomputed[idx] = Some(noise_buf);
            }
            _ => {}
        }
    }

    // 2. Column-fused parallel evaluation (each column = size_y floats, L1-hot!).
    let num_cols = size_z * size_x;
    let eval_col = |col_idx: usize, col_out: &mut [f32]| {
        let iz = col_idx / size_x;
        let ix = col_idx % size_x;
        let bx = min_x + (ix as i32) * step_x;
        let bz = min_z + (iz as i32) * step_z;
        let col_base = col_idx * size_y;

        VM_REG_FILE.with(|rf_cell| {
            VM_SCALARS.with(|sc_cell| {
                let mut regs = rf_cell.borrow_mut();
                let mut scalars = sc_cell.borrow_mut();
                let needed = num_insts * size_y;
                if regs.len() < needed {
                    regs.resize(needed, 0.0);
                }
                if scalars.len() < num_insts {
                    scalars.resize(num_insts, 0.0);
                }

                for (r, inst) in dag.insts.iter().enumerate() {
                    if inst.y_invariant {
                        let val = match &inst.op {
                            DagOp::Const(c) => *c,
                            DagOp::GradientClamped {
                                axis,
                                from_coord,
                                min_coord,
                                max_coord,
                                from_val,
                                factor,
                            } => {
                                let coord = if *axis == 0 { bx } else { bz };
                                let delta = coord.clamp(*min_coord, *max_coord) - *from_coord;
                                *from_val + (delta as f32) * *factor
                            }
                            DagOp::Noise {
                                layers,
                                xz_scale,
                                y_scale,
                            } => eval_noise_layers_point(
                                layers,
                                bx as f64,
                                min_y as f64,
                                bz as f64,
                                *xz_scale,
                                *y_scale,
                            ),
                            DagOp::ShiftedXzNoise {
                                shift_x,
                                shift_z,
                                layers,
                                xz_scale,
                                y_scale,
                            } => {
                                let sx = scalars[*shift_x as usize] as f64;
                                let sz = scalars[*shift_z as usize] as f64;
                                eval_noise_layers_point(
                                    layers,
                                    bx as f64 + sx,
                                    min_y as f64,
                                    bz as f64 + sz,
                                    *xz_scale,
                                    *y_scale,
                                )
                            }
                            DagOp::ShiftedXyzNoise {
                                shift_x,
                                shift_y,
                                shift_z,
                                layers,
                                xz_scale,
                                y_scale,
                            } => {
                                let sx = scalars[*shift_x as usize] as f64;
                                let sy = scalars[*shift_y as usize] as f64;
                                let sz = scalars[*shift_z as usize] as f64;
                                eval_noise_layers_point(
                                    layers,
                                    bx as f64 + sx,
                                    min_y as f64 + sy,
                                    bz as f64 + sz,
                                    *xz_scale,
                                    *y_scale,
                                )
                            }
                            DagOp::Unary { op, src, param } => {
                                apply_unary(*op, scalars[*src as usize], *param)
                            }
                            DagOp::Binary { op, lhs, rhs } => {
                                apply_binary(*op, scalars[*lhs as usize], scalars[*rhs as usize])
                            }
                            DagOp::BinaryConst { op, src, c } => {
                                apply_binary(*op, scalars[*src as usize], *c)
                            }
                            DagOp::Clamp { src, min, max } => {
                                scalars[*src as usize].clamp(*min, *max)
                            }
                            DagOp::Lerp {
                                alpha,
                                first,
                                second,
                            } => {
                                let a = scalars[*alpha as usize];
                                let f = scalars[*first as usize];
                                let s = scalars[*second as usize];
                                f + a * (s - f)
                            }
                            DagOp::LerpConstFirst {
                                alpha,
                                first,
                                second,
                            } => {
                                let a = scalars[*alpha as usize];
                                let s = scalars[*second as usize];
                                *first + a * (s - *first)
                            }
                            DagOp::LerpConstSecond {
                                alpha,
                                first,
                                second,
                            } => {
                                let a = scalars[*alpha as usize];
                                let f = scalars[*first as usize];
                                f + a * (*second - f)
                            }
                            DagOp::RangeChoice {
                                input,
                                min_inc,
                                max_exc,
                                in_range,
                                out_range,
                            } => {
                                let v = scalars[*input as usize];
                                if v >= *min_inc && v < *max_exc {
                                    scalars[*in_range as usize]
                                } else {
                                    scalars[*out_range as usize]
                                }
                            }
                            DagOp::RangeChoiceConst {
                                input,
                                min_inc,
                                max_exc,
                                in_range,
                                out_range,
                            } => {
                                let v = scalars[*input as usize];
                                if v >= *min_inc && v < *max_exc {
                                    *in_range
                                } else {
                                    *out_range
                                }
                            }
                            DagOp::SingleThreshold {
                                input,
                                threshold,
                                if_below,
                                if_above,
                            } => {
                                if scalars[*input as usize] < *threshold {
                                    scalars[*if_below as usize]
                                } else {
                                    scalars[*if_above as usize]
                                }
                            }
                            DagOp::IntervalSelect {
                                input,
                                thresholds,
                                samplers,
                            } => {
                                let idx = eval_interval_index(thresholds, scalars[*input as usize]);
                                scalars[samplers[idx] as usize]
                            }
                            DagOp::PowConstBase { base, exp } => {
                                base.powf(scalars[*exp as usize] as f64) as f32
                            }
                            DagOp::PowConstExp { base, exp } => {
                                (scalars[*base as usize] as f64).powf(*exp) as f32
                            }
                            DagOp::Spline(sp) => sp.eval(&|reg| scalars[reg as usize]),
                            DagOp::Slice {
                                fixed_x,
                                fixed_y,
                                fixed_z,
                                ..
                            } => {
                                let buf = precomputed[r].as_ref().unwrap();
                                let sx = if fixed_x.is_some() { 1 } else { size_x };
                                let sy = if fixed_y.is_some() { 1 } else { size_y };
                                let qx = if fixed_x.is_some() { 0 } else { ix };
                                let qz = if fixed_z.is_some() { 0 } else { iz };
                                buf[(qz * sx + qx) * sy]
                            }
                            DagOp::Interpolated { .. } => {
                                precomputed[r].as_ref().unwrap()[col_base]
                            }
                        };
                        scalars[r] = val;
                        continue;
                    }

                    // 3D (Y-varying) instruction: compute `size_y` floats into `regs[r*size_y..]`.
                    let dst_off = r * size_y;
                    match &inst.op {
                        DagOp::Interpolated { .. } => {
                            let src_vol = precomputed[r].as_ref().unwrap();
                            regs[dst_off..dst_off + size_y]
                                .copy_from_slice(&src_vol[col_base..col_base + size_y]);
                        }
                        DagOp::Slice {
                            fixed_x,
                            fixed_y,
                            fixed_z,
                            ..
                        } => {
                            let buf = precomputed[r].as_ref().unwrap();
                            let sx = if fixed_x.is_some() { 1 } else { size_x };
                            let sy = if fixed_y.is_some() { 1 } else { size_y };
                            let qx = if fixed_x.is_some() { 0 } else { ix };
                            let qz = if fixed_z.is_some() { 0 } else { iz };
                            let base = (qz * sx + qx) * sy;
                            if fixed_y.is_some() {
                                regs[dst_off..dst_off + size_y].fill(buf[base]);
                            } else {
                                regs[dst_off..dst_off + size_y]
                                    .copy_from_slice(&buf[base..base + size_y]);
                            }
                        }
                        DagOp::Noise {
                            layers,
                            xz_scale,
                            y_scale,
                        } => {
                            if let Some(src_vol) = precomputed[r].as_ref() {
                                regs[dst_off..dst_off + size_y]
                                    .copy_from_slice(&src_vol[col_base..col_base + size_y]);
                            } else {
                                let dst_col = &mut regs[dst_off..dst_off + size_y];
                                for iy in 0..size_y {
                                    let by = min_y + (iy as i32) * step_y;
                                    dst_col[iy] = eval_noise_layers_point(
                                        layers,
                                        bx as f64,
                                        by as f64,
                                        bz as f64,
                                        *xz_scale,
                                        *y_scale,
                                    );
                                }
                            }
                        }
                        DagOp::ShiftedXzNoise {
                            shift_x,
                            shift_z,
                            layers,
                            xz_scale,
                            y_scale,
                        } => {
                            let sx_inv = dag.insts[*shift_x as usize].y_invariant;
                            let sz_inv = dag.insts[*shift_z as usize].y_invariant;
                            let sx_off = (*shift_x as usize) * size_y;
                            let sz_off = (*shift_z as usize) * size_y;
                            let sx_s = scalars[*shift_x as usize];
                            let sz_s = scalars[*shift_z as usize];
                            for iy in 0..size_y {
                                let by = min_y + (iy as i32) * step_y;
                                let sx = if sx_inv { sx_s } else { regs[sx_off + iy] } as f64;
                                let sz = if sz_inv { sz_s } else { regs[sz_off + iy] } as f64;
                                regs[dst_off + iy] = eval_noise_layers_point(
                                    layers,
                                    bx as f64 + sx,
                                    by as f64,
                                    bz as f64 + sz,
                                    *xz_scale,
                                    *y_scale,
                                );
                            }
                        }
                        DagOp::ShiftedXyzNoise {
                            shift_x,
                            shift_y,
                            shift_z,
                            layers,
                            xz_scale,
                            y_scale,
                        } => {
                            let sx_inv = dag.insts[*shift_x as usize].y_invariant;
                            let sy_inv = dag.insts[*shift_y as usize].y_invariant;
                            let sz_inv = dag.insts[*shift_z as usize].y_invariant;
                            let sx_off = (*shift_x as usize) * size_y;
                            let sy_off = (*shift_y as usize) * size_y;
                            let sz_off = (*shift_z as usize) * size_y;
                            let sx_s = scalars[*shift_x as usize];
                            let sy_s = scalars[*shift_y as usize];
                            let sz_s = scalars[*shift_z as usize];
                            for iy in 0..size_y {
                                let by = min_y + (iy as i32) * step_y;
                                let sx = if sx_inv { sx_s } else { regs[sx_off + iy] } as f64;
                                let sy = if sy_inv { sy_s } else { regs[sy_off + iy] } as f64;
                                let sz = if sz_inv { sz_s } else { regs[sz_off + iy] } as f64;
                                regs[dst_off + iy] = eval_noise_layers_point(
                                    layers,
                                    bx as f64 + sx,
                                    by as f64 + sy,
                                    bz as f64 + sz,
                                    *xz_scale,
                                    *y_scale,
                                );
                            }
                        }
                        DagOp::GradientClamped {
                            from_coord,
                            min_coord,
                            max_coord,
                            from_val,
                            factor,
                            ..
                        } => {
                            let dst_col = &mut regs[dst_off..dst_off + size_y];
                            for iy in 0..size_y {
                                let by = min_y + (iy as i32) * step_y;
                                let delta = by.clamp(*min_coord, *max_coord) - *from_coord;
                                dst_col[iy] = *from_val + (delta as f32) * *factor;
                            }
                        }
                        DagOp::Unary { op, src, param } => {
                            let src_off = (*src as usize) * size_y;
                            for iy in 0..size_y {
                                regs[dst_off + iy] = apply_unary(*op, regs[src_off + iy], *param);
                            }
                        }
                        DagOp::Binary { op, lhs, rhs } => {
                            let l_inv = dag.insts[*lhs as usize].y_invariant;
                            let r_inv = dag.insts[*rhs as usize].y_invariant;
                            let l_off = (*lhs as usize) * size_y;
                            let r_off = (*rhs as usize) * size_y;
                            let l_s = scalars[*lhs as usize];
                            let r_s = scalars[*rhs as usize];
                            match (l_inv, r_inv) {
                                (false, false) => {
                                    #[cfg(target_arch = "x86_64")]
                                    if std::is_x86_feature_detected!("avx2")
                                        && std::is_x86_feature_detected!("fma")
                                    {
                                        let (head, tail) = regs.split_at_mut(dst_off);
                                        let dst_s = &mut tail[..size_y];
                                        let lhs_s = &head[l_off..l_off + size_y];
                                        let rhs_s = &head[r_off..r_off + size_y];
                                        unsafe { binary_col_avx2(*op, dst_s, lhs_s, rhs_s) };
                                    } else {
                                        for iy in 0..size_y {
                                            regs[dst_off + iy] = apply_binary(
                                                *op,
                                                regs[l_off + iy],
                                                regs[r_off + iy],
                                            );
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    for iy in 0..size_y {
                                        regs[dst_off + iy] =
                                            apply_binary(*op, regs[l_off + iy], regs[r_off + iy]);
                                    }
                                }
                                (true, false) => {
                                    for iy in 0..size_y {
                                        regs[dst_off + iy] =
                                            apply_binary(*op, l_s, regs[r_off + iy]);
                                    }
                                }
                                (false, true) => {
                                    #[cfg(target_arch = "x86_64")]
                                    if std::is_x86_feature_detected!("avx2")
                                        && std::is_x86_feature_detected!("fma")
                                    {
                                        let (head, tail) = regs.split_at_mut(dst_off);
                                        let dst_s = &mut tail[..size_y];
                                        let lhs_s = &head[l_off..l_off + size_y];
                                        unsafe { binary_const_col_avx2(*op, dst_s, lhs_s, r_s) };
                                    } else {
                                        for iy in 0..size_y {
                                            regs[dst_off + iy] =
                                                apply_binary(*op, regs[l_off + iy], r_s);
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    for iy in 0..size_y {
                                        regs[dst_off + iy] =
                                            apply_binary(*op, regs[l_off + iy], r_s);
                                    }
                                }
                                (true, true) => unreachable!(),
                            }
                        }
                        DagOp::BinaryConst { op, src, c } => {
                            let src_off = (*src as usize) * size_y;
                            #[cfg(target_arch = "x86_64")]
                            if std::is_x86_feature_detected!("avx2")
                                && std::is_x86_feature_detected!("fma")
                            {
                                let (head, tail) = regs.split_at_mut(dst_off);
                                let dst_s = &mut tail[..size_y];
                                let src_s = &head[src_off..src_off + size_y];
                                unsafe { binary_const_col_avx2(*op, dst_s, src_s, *c) };
                            } else {
                                for iy in 0..size_y {
                                    regs[dst_off + iy] = apply_binary(*op, regs[src_off + iy], *c);
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            for iy in 0..size_y {
                                regs[dst_off + iy] = apply_binary(*op, regs[src_off + iy], *c);
                            }
                        }
                        DagOp::Clamp { src, min, max } => {
                            let src_off = (*src as usize) * size_y;
                            for iy in 0..size_y {
                                regs[dst_off + iy] = regs[src_off + iy].clamp(*min, *max);
                            }
                        }
                        DagOp::Lerp {
                            alpha,
                            first,
                            second,
                        } => {
                            let a_inv = dag.insts[*alpha as usize].y_invariant;
                            let f_inv = dag.insts[*first as usize].y_invariant;
                            let s_inv = dag.insts[*second as usize].y_invariant;
                            let a_off = (*alpha as usize) * size_y;
                            let f_off = (*first as usize) * size_y;
                            let s_off = (*second as usize) * size_y;
                            let a_s = scalars[*alpha as usize];
                            let f_s = scalars[*first as usize];
                            let s_s = scalars[*second as usize];
                            for iy in 0..size_y {
                                let a = if a_inv { a_s } else { regs[a_off + iy] };
                                let f = if f_inv { f_s } else { regs[f_off + iy] };
                                let s = if s_inv { s_s } else { regs[s_off + iy] };
                                regs[dst_off + iy] = f + a * (s - f);
                            }
                        }
                        DagOp::LerpConstFirst {
                            alpha,
                            first,
                            second,
                        } => {
                            let a_inv = dag.insts[*alpha as usize].y_invariant;
                            let s_inv = dag.insts[*second as usize].y_invariant;
                            let a_off = (*alpha as usize) * size_y;
                            let s_off = (*second as usize) * size_y;
                            let a_s = scalars[*alpha as usize];
                            let s_s = scalars[*second as usize];
                            for iy in 0..size_y {
                                let a = if a_inv { a_s } else { regs[a_off + iy] };
                                let s = if s_inv { s_s } else { regs[s_off + iy] };
                                regs[dst_off + iy] = *first + a * (s - *first);
                            }
                        }
                        DagOp::LerpConstSecond {
                            alpha,
                            first,
                            second,
                        } => {
                            let a_inv = dag.insts[*alpha as usize].y_invariant;
                            let f_inv = dag.insts[*first as usize].y_invariant;
                            let a_off = (*alpha as usize) * size_y;
                            let f_off = (*first as usize) * size_y;
                            let a_s = scalars[*alpha as usize];
                            let f_s = scalars[*first as usize];
                            for iy in 0..size_y {
                                let a = if a_inv { a_s } else { regs[a_off + iy] };
                                let f = if f_inv { f_s } else { regs[f_off + iy] };
                                regs[dst_off + iy] = f + a * (*second - f);
                            }
                        }
                        DagOp::RangeChoice {
                            input,
                            min_inc,
                            max_exc,
                            in_range,
                            out_range,
                        } => {
                            let i_inv = dag.insts[*input as usize].y_invariant;
                            let a_inv = dag.insts[*in_range as usize].y_invariant;
                            let b_inv = dag.insts[*out_range as usize].y_invariant;
                            let i_off = (*input as usize) * size_y;
                            let a_off = (*in_range as usize) * size_y;
                            let b_off = (*out_range as usize) * size_y;
                            let i_s = scalars[*input as usize];
                            let a_s = scalars[*in_range as usize];
                            let b_s = scalars[*out_range as usize];
                            for iy in 0..size_y {
                                let v = if i_inv { i_s } else { regs[i_off + iy] };
                                regs[dst_off + iy] = if v >= *min_inc && v < *max_exc {
                                    if a_inv { a_s } else { regs[a_off + iy] }
                                } else if b_inv {
                                    b_s
                                } else {
                                    regs[b_off + iy]
                                };
                            }
                        }
                        DagOp::RangeChoiceConst {
                            input,
                            min_inc,
                            max_exc,
                            in_range,
                            out_range,
                        } => {
                            let i_off = (*input as usize) * size_y;
                            for iy in 0..size_y {
                                let v = regs[i_off + iy];
                                regs[dst_off + iy] = if v >= *min_inc && v < *max_exc {
                                    *in_range
                                } else {
                                    *out_range
                                };
                            }
                        }
                        DagOp::SingleThreshold {
                            input,
                            threshold,
                            if_below,
                            if_above,
                        } => {
                            let i_inv = dag.insts[*input as usize].y_invariant;
                            let a_inv = dag.insts[*if_below as usize].y_invariant;
                            let b_inv = dag.insts[*if_above as usize].y_invariant;
                            let i_off = (*input as usize) * size_y;
                            let a_off = (*if_below as usize) * size_y;
                            let b_off = (*if_above as usize) * size_y;
                            let i_s = scalars[*input as usize];
                            let a_s = scalars[*if_below as usize];
                            let b_s = scalars[*if_above as usize];
                            for iy in 0..size_y {
                                let v = if i_inv { i_s } else { regs[i_off + iy] };
                                regs[dst_off + iy] = if v < *threshold {
                                    if a_inv { a_s } else { regs[a_off + iy] }
                                } else if b_inv {
                                    b_s
                                } else {
                                    regs[b_off + iy]
                                };
                            }
                        }
                        DagOp::IntervalSelect {
                            input,
                            thresholds,
                            samplers,
                        } => {
                            let i_inv = dag.insts[*input as usize].y_invariant;
                            let i_off = (*input as usize) * size_y;
                            let i_s = scalars[*input as usize];
                            for iy in 0..size_y {
                                let v = if i_inv { i_s } else { regs[i_off + iy] };
                                let s_reg = samplers[eval_interval_index(thresholds, v)] as usize;
                                regs[dst_off + iy] = if dag.insts[s_reg].y_invariant {
                                    scalars[s_reg]
                                } else {
                                    regs[s_reg * size_y + iy]
                                };
                            }
                        }
                        DagOp::PowConstBase { base, exp } => {
                            let e_off = (*exp as usize) * size_y;
                            for iy in 0..size_y {
                                regs[dst_off + iy] = base.powf(regs[e_off + iy] as f64) as f32;
                            }
                        }
                        DagOp::PowConstExp { base, exp } => {
                            let b_off = (*base as usize) * size_y;
                            for iy in 0..size_y {
                                regs[dst_off + iy] = (regs[b_off + iy] as f64).powf(*exp) as f32;
                            }
                        }
                        DagOp::Spline(sp) => {
                            for iy in 0..size_y {
                                let val = sp.eval(&|reg| {
                                    if dag.insts[reg as usize].y_invariant {
                                        scalars[reg as usize]
                                    } else {
                                        regs[(reg as usize) * size_y + iy]
                                    }
                                });
                                regs[dst_off + iy] = val;
                            }
                        }
                        DagOp::Const(_) => unreachable!(),
                    }
                }

                let root = dag.root as usize;
                if dag.insts[root].y_invariant {
                    col_out.fill(scalars[root]);
                } else {
                    let roff = root * size_y;
                    col_out.copy_from_slice(&regs[roff..roff + size_y]);
                }
            });
        });
    };

    if num_cols >= 16 && total >= 4096 {
        dst[..total]
            .par_chunks_exact_mut(size_y)
            .enumerate()
            .for_each(|(col_idx, col_out)| eval_col(col_idx, col_out));
    } else {
        dst[..total]
            .chunks_exact_mut(size_y)
            .enumerate()
            .for_each(|(col_idx, col_out)| eval_col(col_idx, col_out));
    }
}

