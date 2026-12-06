//! Whole-DAG native Rust compiler and L1-hot AVX2+FMA+Rayon executor for
//! Minecraft 26.3's `DensitySampler` expression graph.
//!
//! Vanilla MC 26.3 evaluates terrain density by recursively walking 150–300
//! Java `DensitySampler` record nodes per chunk, allocating dozens of 384 KiB
//! `ScopedDensityBuffer`s and streaming tens of megabytes through L3 cache.
//!
//! Crema reflects and compiles each unique `DensitySampler` DAG **once** into a
//! flat SSA register program with:
//! - Automatic CSE (shared `CachingDensitySampler` / identical nodes evaluated once)
//! - **2D-invariant hoisting** (continents, erosion, weirdness, ridges, splines
//!   evaluated **1× per XZ column instead of 384× per Y**)
//! - L1-cache-hot per-column Rayon + SIMD execution
//! - Recursive `Interpolated` coarse-grid sub-DAG fusion

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JFloatArray, JObject, JString};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};
use rayon::prelude::*;

use crate::bindings::jdk::{JavaSystem, JavaUtilList};
use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::config::CremaModule;
use crate::modules::noise::{
    NoiseLayerSpec, add_noise_stack_to_volume_f32, eval_noise_layers_point,
    extract_any_noise_layers, trilinear_interpolate_volume_f32,
};
use crate::stats;

// ---------------------------------------------------------------------------
// Compiled SSA IR
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub enum UnaryOp {
    Abs,
    Square,
    Cube,
    Squeeze,
    Negate,
    Sqrt,
    Reciprocal,
    Sign,
    Log,
    LeakyRelu,
}

#[derive(Clone, Copy, Debug)]
pub enum BinaryOp {
    Add,
    Mul,
    Min,
    Max,
    Div,
}

#[derive(Clone)]
pub enum CompiledSpline {
    Constant(f32),
    Multipoint {
        coord_reg: u16,
        locations: Vec<f32>,
        values: Vec<CompiledSpline>,
        derivatives: Vec<f32>,
    },
}

impl CompiledSpline {
    #[inline]
    fn eval(&self, get_reg: &impl Fn(u16) -> f32) -> f32 {
        match self {
            Self::Constant(v) => *v,
            Self::Multipoint {
                coord_reg,
                locations,
                values,
                derivatives,
            } => {
                let c = get_reg(*coord_reg);
                let n = locations.len();
                if n == 0 {
                    return 0.0;
                }
                if c < locations[0] {
                    let v0 = values[0].eval(get_reg);
                    let d0 = derivatives[0];
                    return if d0 == 0.0 {
                        v0
                    } else {
                        v0 + d0 * (c - locations[0])
                    };
                }
                let last = n - 1;
                if c >= locations[last] {
                    let vl = values[last].eval(get_reg);
                    let dl = derivatives[last];
                    return if dl == 0.0 {
                        vl
                    } else {
                        vl + dl * (c - locations[last])
                    };
                }
                // Binary search for interval `locations[i] <= c < locations[i + 1]`
                let mut lo = 0usize;
                let mut hi = last;
                while lo + 1 < hi {
                    let mid = (lo + hi) >> 1;
                    if locations[mid] <= c {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let loc0 = locations[lo];
                let loc1 = locations[lo + 1];
                let span = loc1 - loc0;
                let t = (c - loc0) / span;
                let v0 = values[lo].eval(get_reg);
                let v1 = values[lo + 1].eval(get_reg);
                let d0 = derivatives[lo];
                let d1 = derivatives[lo + 1];
                let p = d0 * span - (v1 - v0);
                let q = -d1 * span + (v1 - v0);
                v0 + t * (v1 - v0) + t * (1.0 - t) * (p * (1.0 - t) + q * t)
            }
        }
    }

    fn is_y_invariant(&self, y_inv: &[bool]) -> bool {
        match self {
            Self::Constant(_) => true,
            Self::Multipoint {
                coord_reg, values, ..
            } => y_inv[*coord_reg as usize] && values.iter().all(|v| v.is_y_invariant(y_inv)),
        }
    }
}

#[derive(Clone)]
pub enum DagOp {
    Const(f32),
    GradientClamped {
        /// 0 = X, 1 = Y, 2 = Z
        axis: u8,
        from_coord: i32,
        min_coord: i32,
        max_coord: i32,
        from_val: f32,
        factor: f32,
    },
    Noise {
        layers: Arc<Vec<NoiseLayerSpec>>,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedXzNoise {
        shift_x: u16,
        shift_z: u16,
        layers: Arc<Vec<NoiseLayerSpec>>,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedXyzNoise {
        shift_x: u16,
        shift_y: u16,
        shift_z: u16,
        layers: Arc<Vec<NoiseLayerSpec>>,
        xz_scale: f64,
        y_scale: f64,
    },
    Unary {
        op: UnaryOp,
        src: u16,
        param: f32,
    },
    Binary {
        op: BinaryOp,
        lhs: u16,
        rhs: u16,
    },
    BinaryConst {
        op: BinaryOp,
        src: u16,
        c: f32,
    },
    Clamp {
        src: u16,
        min: f32,
        max: f32,
    },
    Lerp {
        alpha: u16,
        first: u16,
        second: u16,
    },
    LerpConstFirst {
        alpha: u16,
        first: f32,
        second: u16,
    },
    LerpConstSecond {
        alpha: u16,
        first: u16,
        second: f32,
    },
    RangeChoice {
        input: u16,
        min_inc: f32,
        max_exc: f32,
        in_range: u16,
        out_range: u16,
    },
    RangeChoiceConst {
        input: u16,
        min_inc: f32,
        max_exc: f32,
        in_range: f32,
        out_range: f32,
    },
    SingleThreshold {
        input: u16,
        threshold: f32,
        if_below: u16,
        if_above: u16,
    },
    Spline(CompiledSpline),
    /// Pre-evaluated 3D volume op (`InterpolatedFunction$Sampler`) referenced by index
    /// into `precomputed_volumes` during column execution.
    Interpolated {
        sub_dag: Arc<CompiledDag>,
        cell_xz: i32,
        cell_y: i32,
    },
    /// Fixed-coordinate slice (`SliceFunction$XzSampler` / `YSampler` / `XSampler` / `ZSampler`).
    Slice {
        sub_dag: Arc<CompiledDag>,
        fixed_x: Option<i32>,
        fixed_y: Option<i32>,
        fixed_z: Option<i32>,
    },
}

#[derive(Clone)]
pub struct DagInst {
    pub op: DagOp,
    pub y_invariant: bool,
}

#[derive(Clone)]
pub struct CompiledDag {
    pub insts: Vec<DagInst>,
    pub root: u16,
    pub has_blend_density: bool,
    pub hoisted_2d_count: usize,
    pub interp_count: usize,
}

// ---------------------------------------------------------------------------
// L1-Hot Column-Fused Executor (Rayon + SIMD)
// ---------------------------------------------------------------------------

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
    }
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

// ---------------------------------------------------------------------------
// Reflective One-Time Java DensitySampler DAG Compiler (0 unsafe!)
// ---------------------------------------------------------------------------

struct DagCompileState<'a> {
    insts: Vec<DagInst>,
    seen: Vec<(i32, JObject<'a>, u16)>,
    has_blend_density: bool,
    unsupported_class: Option<String>,
}

impl<'a> DagCompileState<'a> {
    fn new() -> Self {
        Self {
            insts: Vec::with_capacity(64),
            seen: Vec::with_capacity(64),
            has_blend_density: false,
            unsupported_class: None,
        }
    }

    fn push(&mut self, op: DagOp, y_invariant: bool) -> u16 {
        let idx = self.insts.len() as u16;
        self.insts.push(DagInst { op, y_invariant });
        idx
    }

    fn y_inv(&self, reg: u16) -> bool {
        self.insts[reg as usize].y_invariant
    }
}

fn jclass_name(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<String, NativeError> {
    let cls = env.get_object_class(obj)?;
    let name_obj = env
        .call_method(&cls, "getName", "()Ljava/lang/String;", &[])?
        .l()?;
    let jstr = JString::from(name_obj);
    let s = env.get_string(&jstr)?;
    Ok(s.to_string_lossy().into_owned())
}

fn get_obj_field<'local>(
    env: &mut JNIEnv<'local>,
    obj: &JObject<'_>,
    name: &str,
    desc: &str,
) -> Result<JObject<'local>, NativeError> {
    Ok(env.get_field(obj, name, desc)?.l()?)
}

fn compile_spline_node<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<CompiledSpline>, NativeError> {
    if node.is_null() || depth > 48 {
        return Ok(None);
    }
    let cname = jclass_name(env, node)?;
    if cname == "net.minecraft.util.CubicSpline$Constant" {
        let v = env.get_field(node, "value", "F")?.f()?;
        return Ok(Some(CompiledSpline::Constant(v)));
    }
    if cname == "net.minecraft.util.CubicSpline$Multipoint" {
        let coord_obj = get_obj_field(env, node, "coordinate", "Lnet/minecraft/util/BoundedFloatFunction;")?;
        let coord_sampler = get_obj_field(
            env,
            &coord_obj,
            "sampler",
            "Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;",
        )?;
        let Some(coord_reg) = compile_node(env, &coord_sampler, state, depth + 1)? else {
            return Ok(None);
        };

        let locs_obj = get_obj_field(env, node, "locations", "[F")?;
        let locs_arr = JFloatArray::from(locs_obj);
        let len = env.get_array_length(&locs_arr)? as usize;
        let mut locations = vec![0.0f32; len];
        env.get_float_array_region(&locs_arr, 0, &mut locations)?;

        let derivs_obj = get_obj_field(env, node, "derivatives", "[F")?;
        let derivs_arr = JFloatArray::from(derivs_obj);
        let dlen = env.get_array_length(&derivs_arr)? as usize;
        let mut derivatives = vec![0.0f32; dlen];
        env.get_float_array_region(&derivs_arr, 0, &mut derivatives)?;

        let vals_list = get_obj_field(env, node, "values", "Ljava/util/List;")?;
        let vlen = JavaUtilList::size(env, &vals_list)? as usize;
        let mut values = Vec::with_capacity(vlen);
        for i in 0..vlen {
            let child = JavaUtilList::get(env, &vals_list, i as i32)?;
            let Some(cs) = compile_spline_node(env, &child, state, depth + 1)? else {
                return Ok(None);
            };
            values.push(cs);
        }
        return Ok(Some(CompiledSpline::Multipoint {
            coord_reg,
            locations,
            values,
            derivatives,
        }));
    }
    state.unsupported_class = Some(cname);
    Ok(None)
}

fn compile_sub_dag<'local>(
    env: &mut JNIEnv<'local>,
    sampler: &JObject<'local>,
    depth: usize,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    let mut sub = DagCompileState::new();
    let Some(root) = compile_node(env, sampler, &mut sub, depth + 1)? else {
        return Ok(None);
    };
    let hoisted_2d_count = sub.insts.iter().filter(|i| i.y_invariant).count();
    let interp_count = sub
        .insts
        .iter()
        .filter(|i| matches!(i.op, DagOp::Interpolated { .. }))
        .count();
    Ok(Some(Arc::new(CompiledDag {
        insts: sub.insts,
        root,
        has_blend_density: sub.has_blend_density,
        hoisted_2d_count,
        interp_count,
    })))
}

const DS_DESC: &str = "Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;";
const NOISE_DESC: &str = "Lnet/minecraft/world/level/levelgen/synth/Noise;";

fn compile_node<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    if node.is_null() || depth > 96 || state.insts.len() >= 1024 {
        return Ok(None);
    }

    // CSE: reuse SSA register if we already compiled this exact Java object.
    let id_hash = JavaSystem::identity_hash_code(env, node)?;
    for (h, existing, reg) in &state.seen {
        if *h == id_hash && env.is_same_object(existing, node).unwrap_or(false) {
            return Ok(Some(*reg));
        }
    }

    let cname = jclass_name(env, node)?;
    let reg_opt: Option<u16> = match cname.as_str() {
        "net.minecraft.world.level.levelgen.densityfunction.CachingDensitySampler" => {
            let inner = get_obj_field(env, node, "input", DS_DESC)?;
            return compile_node(env, &inner, state, depth + 1);
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.BlendDensityFunction$Sampler" => {
            state.has_blend_density = true;
            let inner = get_obj_field(env, node, "input", DS_DESC)?;
            return compile_node(env, &inner, state, depth + 1);
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.ConstantFunction$Sampler" => {
            let v = env.get_field(node, "value", "F")?.f()?;
            Some(state.push(DagOp::Const(v), true))
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.GradientFunction$ClampedSampler" => {
            let axis_obj = get_obj_field(env, node, "axis", "Lnet/minecraft/core/Direction$Axis;")?;
            let ord = env.call_method(&axis_obj, "ordinal", "()I", &[])?.i()?;
            let axis = ord as u8; // 0=X, 1=Y, 2=Z
            let from_coord = env.get_field(node, "fromCoordinate", "I")?.i()?;
            let min_coord = env.get_field(node, "minCoordinate", "I")?.i()?;
            let max_coord = env.get_field(node, "maxCoordinate", "I")?.i()?;
            let from_val = env.get_field(node, "fromValue", "F")?.f()?;
            let factor = env.get_field(node, "coordinateFactor", "F")?.f()?;
            let y_inv = axis != 1;
            Some(state.push(
                DagOp::GradientClamped {
                    axis,
                    from_coord,
                    min_coord,
                    max_coord,
                    from_val,
                    factor,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$Sampler" => {
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let Some(layers) = extract_any_noise_layers(env, &noise_obj)? else {
                state.unsupported_class = Some(format!("{cname}(noise)"));
                return Ok(None);
            };
            let y_inv = y_scale == 0.0;
            Some(state.push(
                DagOp::Noise {
                    layers,
                    xz_scale,
                    y_scale,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXzSampler" => {
            let sx_obj = get_obj_field(env, node, "shiftX", DS_DESC)?;
            let sz_obj = get_obj_field(env, node, "shiftZ", DS_DESC)?;
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let (Some(shift_x), Some(shift_z), Some(layers)) = (
                compile_node(env, &sx_obj, state, depth + 1)?,
                compile_node(env, &sz_obj, state, depth + 1)?,
                extract_any_noise_layers(env, &noise_obj)?,
            ) else {
                return Ok(None);
            };
            let y_inv = y_scale == 0.0 && state.y_inv(shift_x) && state.y_inv(shift_z);
            Some(state.push(
                DagOp::ShiftedXzNoise {
                    shift_x,
                    shift_z,
                    layers,
                    xz_scale,
                    y_scale,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXyzSampler" => {
            let sx_obj = get_obj_field(env, node, "shiftX", DS_DESC)?;
            let sy_obj = get_obj_field(env, node, "shiftY", DS_DESC)?;
            let sz_obj = get_obj_field(env, node, "shiftZ", DS_DESC)?;
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let (Some(shift_x), Some(shift_y), Some(shift_z), Some(layers)) = (
                compile_node(env, &sx_obj, state, depth + 1)?,
                compile_node(env, &sy_obj, state, depth + 1)?,
                compile_node(env, &sz_obj, state, depth + 1)?,
                extract_any_noise_layers(env, &noise_obj)?,
            ) else {
                return Ok(None);
            };
            let y_inv = y_scale == 0.0
                && state.y_inv(shift_x)
                && state.y_inv(shift_y)
                && state.y_inv(shift_z);
            Some(state.push(
                DagOp::ShiftedXyzNoise {
                    shift_x,
                    shift_y,
                    shift_z,
                    layers,
                    xz_scale,
                    y_scale,
                },
                y_inv,
            ))
        }
        // Unary samplers
        "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$AbsSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SquareSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$CubeSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SqueezeSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$NegateSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SqrtSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$ReciprocalSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SignSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$LogSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$LeakyReLUSampler" => {
            let input_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let Some(src) = compile_node(env, &input_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let (op, param) = match cname.rsplit('$').next().unwrap_or("") {
                "AbsSampler" => (UnaryOp::Abs, 0.0),
                "SquareSampler" => (UnaryOp::Square, 0.0),
                "CubeSampler" => (UnaryOp::Cube, 0.0),
                "SqueezeSampler" => (UnaryOp::Squeeze, 0.0),
                "NegateSampler" => (UnaryOp::Negate, 0.0),
                "SqrtSampler" => (UnaryOp::Sqrt, 0.0),
                "ReciprocalSampler" => (UnaryOp::Reciprocal, 0.0),
                "SignSampler" => (UnaryOp::Sign, 0.0),
                "LogSampler" => (UnaryOp::Log, 0.0),
                "LeakyReLUSampler" => (
                    UnaryOp::LeakyRelu,
                    env.get_field(node, "negativeFactor", "F")?.f()?,
                ),
                _ => return Ok(None),
            };
            let y_inv = state.y_inv(src);
            Some(state.push(DagOp::Unary { op, src, param }, y_inv))
        }
        // Binary (two samplers)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$AddSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MulSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MinSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MaxSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$DivSampler" => {
            let l_obj = get_obj_field(env, node, "left", DS_DESC)?;
            let r_obj = get_obj_field(env, node, "right", DS_DESC)?;
            let (Some(lhs), Some(rhs)) = (
                compile_node(env, &l_obj, state, depth + 1)?,
                compile_node(env, &r_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let op = match cname.rsplit('$').next().unwrap_or("") {
                "AddSampler" => BinaryOp::Add,
                "MulSampler" => BinaryOp::Mul,
                "MinSampler" => BinaryOp::Min,
                "MaxSampler" => BinaryOp::Max,
                "DivSampler" => BinaryOp::Div,
                _ => return Ok(None),
            };
            let y_inv = state.y_inv(lhs) && state.y_inv(rhs);
            Some(state.push(DagOp::Binary { op, lhs, rhs }, y_inv))
        }
        // Binary (sampler + const float)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstAddSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMulSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMinSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMaxSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstDivSampler" => {
            let l_obj = get_obj_field(env, node, "left", DS_DESC)?;
            let c = env.get_field(node, "right", "F")?.f()?;
            let Some(src) = compile_node(env, &l_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let op = match cname.rsplit('$').next().unwrap_or("") {
                "ConstAddSampler" => BinaryOp::Add,
                "ConstMulSampler" => BinaryOp::Mul,
                "ConstMinSampler" => BinaryOp::Min,
                "ConstMaxSampler" => BinaryOp::Max,
                "ConstDivSampler" => BinaryOp::Div,
                _ => return Ok(None),
            };
            let y_inv = state.y_inv(src);
            Some(state.push(DagOp::BinaryConst { op, src, c }, y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.ClampFunction$Sampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let min = env.get_field(node, "min", "F")?.f()?;
            let max = env.get_field(node, "max", "F")?.f()?;
            let Some(src) = compile_node(env, &in_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(src);
            Some(state.push(DagOp::Clamp { src, min, max }, y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$Sampler" => {
            let a_obj = get_obj_field(env, node, "alpha", DS_DESC)?;
            let f_obj = get_obj_field(env, node, "first", DS_DESC)?;
            let s_obj = get_obj_field(env, node, "second", DS_DESC)?;
            let (Some(alpha), Some(first), Some(second)) = (
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &f_obj, state, depth + 1)?,
                compile_node(env, &s_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(alpha) && state.y_inv(first) && state.y_inv(second);
            Some(state.push(
                DagOp::Lerp {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$ConstFirstSampler" => {
            let a_obj = get_obj_field(env, node, "alpha", DS_DESC)?;
            let first = env.get_field(node, "first", "F")?.f()?;
            let s_obj = get_obj_field(env, node, "second", DS_DESC)?;
            let (Some(alpha), Some(second)) = (
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &s_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(alpha) && state.y_inv(second);
            Some(state.push(
                DagOp::LerpConstFirst {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$ConstSecondSampler" => {
            let a_obj = get_obj_field(env, node, "alpha", DS_DESC)?;
            let f_obj = get_obj_field(env, node, "first", DS_DESC)?;
            let second = env.get_field(node, "second", "F")?.f()?;
            let (Some(alpha), Some(first)) = (
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &f_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(alpha) && state.y_inv(first);
            Some(state.push(
                DagOp::LerpConstSecond {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction$Sampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let min_inc = env.get_field(node, "minInclusive", "F")?.f()?;
            let max_exc = env.get_field(node, "maxExclusive", "F")?.f()?;
            let a_obj = get_obj_field(env, node, "whenInRange", DS_DESC)?;
            let b_obj = get_obj_field(env, node, "whenOutOfRange", DS_DESC)?;
            let (Some(input), Some(in_range), Some(out_range)) = (
                compile_node(env, &in_obj, state, depth + 1)?,
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &b_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(input) && state.y_inv(in_range) && state.y_inv(out_range);
            Some(state.push(
                DagOp::RangeChoice {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction$ConstSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let min_inc = env.get_field(node, "minInclusive", "F")?.f()?;
            let max_exc = env.get_field(node, "maxExclusive", "F")?.f()?;
            let in_range = env.get_field(node, "whenInRange", "F")?.f()?;
            let out_range = env.get_field(node, "whenOutOfRange", "F")?.f()?;
            let Some(input) = compile_node(env, &in_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(input);
            Some(state.push(
                DagOp::RangeChoiceConst {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.IntervalSelectFunction$SingleThresholdSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let threshold = env.get_field(node, "threshold", "F")?.f()?;
            let a_obj = get_obj_field(env, node, "ifBelow", DS_DESC)?;
            let b_obj = get_obj_field(env, node, "ifAbove", DS_DESC)?;
            let (Some(input), Some(if_below), Some(if_above)) = (
                compile_node(env, &in_obj, state, depth + 1)?,
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &b_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(input) && state.y_inv(if_below) && state.y_inv(if_above);
            Some(state.push(
                DagOp::SingleThreshold {
                    input,
                    threshold,
                    if_below,
                    if_above,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SplineFunction$Sampler" => {
            let sp_obj = get_obj_field(env, node, "sampler", "Lnet/minecraft/util/BoundedFloatFunction;")?;
            let Some(compiled_sp) = compile_spline_node(env, &sp_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv_flags: Vec<bool> = state.insts.iter().map(|i| i.y_invariant).collect();
            let y_inv = compiled_sp.is_y_invariant(&y_inv_flags);
            Some(state.push(DagOp::Spline(compiled_sp), y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.InterpolatedFunction$Sampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let cell_xz = env.get_field(node, "cellSizeXz", "I")?.i()?;
            let cell_y = env.get_field(node, "cellSizeY", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            if sub_dag.has_blend_density {
                state.has_blend_density = true;
            }
            Some(state.push(
                DagOp::Interpolated {
                    sub_dag,
                    cell_xz,
                    cell_y,
                },
                false,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$XzSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let x = env.get_field(node, "x", "I")?.i()?;
            let z = env.get_field(node, "z", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = sub_dag.insts[sub_dag.root as usize].y_invariant;
            Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: Some(x),
                    fixed_y: None,
                    fixed_z: Some(z),
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$YSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let y = env.get_field(node, "y", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: None,
                    fixed_y: Some(y),
                    fixed_z: None,
                },
                true,
            ))
        }
        _ => {
            state.unsupported_class = Some(cname);
            None
        }
    };

    if let Some(reg) = reg_opt {
        let local_ref = env.new_local_ref(node)?;
        state.seen.push((id_hash, local_ref, reg));
    }
    Ok(reg_opt)
}

// ---------------------------------------------------------------------------
// GlobalRef Compiled-DAG Cache + MC 26.3 Mixin Entrypoint
// ---------------------------------------------------------------------------

struct CachedDag {
    id_hash: i32,
    sampler_ref: GlobalRef,
    dag: Option<Arc<CompiledDag>>,
}

static DAG_CACHE: OnceLock<RwLock<Vec<CachedDag>>> = OnceLock::new();
static COMPILED_LOG_COUNT: AtomicUsize = AtomicUsize::new(0);

fn dag_cache() -> &'static RwLock<Vec<CachedDag>> {
    DAG_CACHE.get_or_init(|| RwLock::new(Vec::with_capacity(64)))
}

fn get_or_compile_dag<'a>(
    env: &mut JNIEnv<'a>,
    sampler: &JObject<'a>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    let id_hash = JavaSystem::identity_hash_code(env, sampler)?;
    {
        let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
        for entry in cache.iter() {
            if entry.id_hash == id_hash
                && env
                    .is_same_object(entry.sampler_ref.as_obj(), sampler)
                    .unwrap_or(false)
            {
                return Ok(entry.dag.clone());
            }
        }
    }

    let mut state = DagCompileState::new();
    let compiled = match compile_node(env, sampler, &mut state, 0)? {
        Some(root) if state.insts.len() >= 2 => {
            let hoisted_2d_count = state.insts.iter().filter(|i| i.y_invariant).count();
            let interp_count = state
                .insts
                .iter()
                .filter(|i| matches!(i.op, DagOp::Interpolated { .. }))
                .count();
            let n = COMPILED_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
            if n < 8 {
                eprintln!(
                    "[crema] compiled DensitySampler DAG #{}: {} ops ({} 2D-hoisted, {} interpolated)",
                    n + 1,
                    state.insts.len(),
                    hoisted_2d_count,
                    interp_count,
                );
            }
            Some(Arc::new(CompiledDag {
                insts: state.insts,
                root,
                has_blend_density: state.has_blend_density,
                hoisted_2d_count,
                interp_count,
            }))
        }
        _ => {
            if let Some(ref unsup) = state.unsupported_class {
                let n = COMPILED_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
                if n < 8 {
                    eprintln!("[crema] DensitySampler DAG fallback (unsupported node: {unsup})");
                }
            }
            None
        }
    };

    if let Ok(sampler_ref) = env.new_global_ref(sampler) {
        let mut cache = dag_cache().write().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 128 {
            cache.remove(0);
        }
        cache.push(CachedDag {
            id_hash,
            sampler_ref,
            dag: compiled.clone(),
        });
    }
    Ok(compiled)
}

/// Real MC 26.3 Mixin entrypoint for `DensitySampler$Bound#sampleVolume(DensityBuffer, DensityVolume)`.
///
/// Compiles the entire Java `DensitySampler` DAG once into a fused SSA register program
/// with 2D-invariant hoisting and executes it in L1-hot Rayon columns in a single call.
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn eval_bound_density_dag_object(
    ctx: &mut NativeContext,
    bound_obj: JvmObject,
    buffer_obj: JvmObject,
    volume_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = bound_obj.with_jobject(|bound| {
        buffer_obj.with_jobject(|buf| {
            volume_obj.with_jobject(|vol| {
                if bound.is_null() || buf.is_null() || vol.is_null() {
                    return Ok::<_, NativeError>(false);
                }
                let sampler = get_obj_field(&mut env, bound, "sampler", DS_DESC)?;
                if sampler.is_null() {
                    return Ok(false);
                }
                let Some(dag) = get_or_compile_dag(&mut env, &sampler)? else {
                    return Ok(false);
                };

                // If the DAG contains BlendDensityFunction, skip when chunk blending is active.
                if dag.has_blend_density {
                    let s_ctx = get_obj_field(
                        &mut env,
                        bound,
                        "context",
                        "Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;",
                    )?;
                    if !s_ctx.is_null() {
                        let uf = get_obj_field(
                            &mut env,
                            &s_ctx,
                            "userFields",
                            "Lnet/minecraft/util/context/ContextMap;",
                        )?;
                        if !uf.is_null() {
                            let keys = env
                                .call_method(&uf, "keySet", "()Ljava/util/Set;", &[])?
                                .l()?;
                            if !keys.is_null() {
                                let empty = env.call_method(&keys, "isEmpty", "()Z", &[])?.z()?;
                                if !empty {
                                    return Ok(false);
                                }
                            }
                        }
                    }
                }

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

                with_array_critical_mut::<f32, _>(&mut env, &values_obj, |dst| {
                    eval_compiled_dag(
                        &dag, dst, size_x, size_y, size_z, min_x, min_y, min_z, step_x, step_y,
                        step_z,
                    );
                })?;

                stats::record_noise();
                Ok(true)
            })
        })
    });

    match handled {
        Ok(v) => Ok(v),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(false)
        }
    }
}
