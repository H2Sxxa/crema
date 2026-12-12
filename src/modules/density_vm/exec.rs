//! Two-stage L1-cache-hot 8-lane packet Rayon + AVX2/FMA + micro-JIT executor for [`CompiledDag`].
//!
//! - **Stage 2D**: Evaluates all `y_invariant` instructions once per `(iz, ix)` column into
//!   `scalars[r]`.
//! - **Stage 3D**: Streams Y in fixed 8-lane packets (`slots: [[f32; 8]; num_insts]`, locked in L1
//!   cache) using coordinate-clamping tail padding so every `size_y` (`1`, `17`, `33`, `49`, `384`)
//!   executes the exact same branchless 8-lane AVX2 / register-resident micro-JIT path with zero
//!   384 KB full-volume intermediate allocations.

use std::cell::RefCell;

use rayon::prelude::*;

use crate::modules::noise::{
    ColumnLayer, FaceCarry, NoiseScale, PreparedNoiseStack, Vec3, VolumeGrid,
    eval_noise_layers_point, eval_noise_layers_point_shifted, lerp_f32,
};

use super::interval::{IntervalPlan, analyze_dag_intervals};
use super::ir::{CompiledDag, DagOp};
use super::point::find_top_surface;
use super::scalar::{
    apply_binary, apply_distance, apply_round, apply_unary, eval_interval_index,
};

thread_local! {
    static VM_SLOTS: RefCell<Vec<[f32; 8]>> = RefCell::new(Vec::with_capacity(256));
    static VM_SCALARS: RefCell<Vec<f32>> = RefCell::new(Vec::with_capacity(256));
    static VM_NOISE_SCRATCH: RefCell<NoiseScratch> = RefCell::new(NoiseScratch::new());
}

struct NoiseScratch {
    carry: Vec<FaceCarry>,
    columns: Vec<ColumnLayer>,
}

impl NoiseScratch {
    fn new() -> Self {
        Self {
            carry: Vec::with_capacity(256),
            columns: Vec::with_capacity(256),
        }
    }
}

/// Compact coarse grid for on-the-fly 8-lane trilinear interpolation (eliminates 384 KB expansion).
#[derive(Clone, Copy)]
struct InterpColumn {
    base00: u32,
    base10: u32,
    base01: u32,
    base11: u32,
    fx: f32,
    fz: f32,
}

struct PreparedInterpolated {
    coarse: Vec<f32>,
    columns: Vec<InterpColumn>,
    cy0: Vec<usize>,
    cy1: Vec<usize>,
    fy: Vec<f32>,
}

impl PreparedInterpolated {
    fn prepare(
        coarse: Vec<f32>,
        coarse_grid: VolumeGrid,
        dst_grid: VolumeGrid,
        cell_xz: usize,
        cell_y: usize,
    ) -> Self {
        let (c_sx, c_sy, c_sz) = (coarse_grid.size.x, coarse_grid.size.y, coarse_grid.size.z);
        let d_sx = dst_grid.size.x;
        let d_sz = dst_grid.size.z;
        let d_sy = dst_grid.size.y;
        let inv_xz = 1.0f32 / (cell_xz as f32);
        let inv_y = 1.0f32 / (cell_y as f32);
        let max_cx = c_sx.saturating_sub(1);
        let max_cz = c_sz.saturating_sub(1);
        let max_cy = c_sy.saturating_sub(1);

        let mut columns = Vec::with_capacity(d_sx * d_sz);
        for col in 0..d_sx * d_sz {
            let ix = col % d_sx;
            let iz = col / d_sx;
            let rel_x = (dst_grid.min.x + ix as i32 - coarse_grid.min.x).max(0) as usize;
            let rel_z = (dst_grid.min.z + iz as i32 - coarse_grid.min.z).max(0) as usize;
            let cx0 = (rel_x / cell_xz).min(max_cx);
            let cx1 = (cx0 + 1).min(max_cx);
            let cz0 = (rel_z / cell_xz).min(max_cz);
            let cz1 = (cz0 + 1).min(max_cz);
            columns.push(InterpColumn {
                base00: ((cz0 * c_sx + cx0) * c_sy) as u32,
                base10: ((cz0 * c_sx + cx1) * c_sy) as u32,
                base01: ((cz1 * c_sx + cx0) * c_sy) as u32,
                base11: ((cz1 * c_sx + cx1) * c_sy) as u32,
                fx: (rel_x % cell_xz) as f32 * inv_xz,
                fz: (rel_z % cell_xz) as f32 * inv_xz,
            });
        }

        let mut cy0 = Vec::with_capacity(d_sy);
        let mut cy1 = Vec::with_capacity(d_sy);
        let mut fy = Vec::with_capacity(d_sy);
        for iy in 0..d_sy {
            let rel_y = (dst_grid.min.y + iy as i32 - coarse_grid.min.y).max(0) as usize;
            let y0 = (rel_y / cell_y).min(max_cy);
            let y1 = (y0 + 1).min(max_cy);
            cy0.push(y0);
            cy1.push(y1);
            fy.push((rel_y % cell_y) as f32 * inv_y);
        }

        Self {
            coarse,
            columns,
            cy0,
            cy1,
            fy,
        }
    }

    #[inline(always)]
    fn eval_packet8(&self, col: usize, iy0: usize, size_y: usize) -> [f32; 8] {
        let c = &self.columns[col];
        let (base00, base10, base01, base11) = (
            c.base00 as usize,
            c.base10 as usize,
            c.base01 as usize,
            c.base11 as usize,
        );

        let max_y = size_y - 1;
        let mut out = [0.0f32; 8];
        let first_iy = iy0.min(max_y);
        let last_iy = (iy0 + 7).min(max_y);
        let y0 = self.cy0[first_iy];

        if y0 == self.cy0[last_iy] {
            let y1 = self.cy1[first_iy];
            let b0 = lerp_f32(c.fx, self.coarse[base00 + y0], self.coarse[base10 + y0]);
            let b1 = lerp_f32(c.fx, self.coarse[base01 + y0], self.coarse[base11 + y0]);
            let v_bot = lerp_f32(c.fz, b0, b1);
            let t0 = lerp_f32(c.fx, self.coarse[base00 + y1], self.coarse[base10 + y1]);
            let t1 = lerp_f32(c.fx, self.coarse[base01 + y1], self.coarse[base11 + y1]);
            let v_top = lerp_f32(c.fz, t0, t1);
            let delta = v_top - v_bot;
            for lane in 0..8 {
                let iy = (iy0 + lane).min(max_y);
                out[lane] = self.fy[iy].mul_add(delta, v_bot);
            }
            return out;
        }

        let mut cur_cy0 = usize::MAX;
        let mut v_bot = 0.0f32;
        let mut delta = 0.0f32;

        for lane in 0..8 {
            let iy = (iy0 + lane).min(max_y);
            let y0 = self.cy0[iy];
            if y0 != cur_cy0 {
                cur_cy0 = y0;
                let y1 = self.cy1[iy];
                let b0 = lerp_f32(c.fx, self.coarse[base00 + y0], self.coarse[base10 + y0]);
                let b1 = lerp_f32(c.fx, self.coarse[base01 + y0], self.coarse[base11 + y0]);
                v_bot = lerp_f32(c.fz, b0, b1);

                let t0 = lerp_f32(c.fx, self.coarse[base00 + y1], self.coarse[base10 + y1]);
                let t1 = lerp_f32(c.fx, self.coarse[base01 + y1], self.coarse[base11 + y1]);
                let v_top = lerp_f32(c.fz, t0, t1);
                delta = v_top - v_bot;
            }
            out[lane] = self.fy[iy].mul_add(delta, v_bot);
        }
        out
    }

    /// Single sample for Stage 2D hoisted nodes, avoiding the 8-lane padding
    /// work when only one Y value is needed.
    #[inline(always)]
    fn eval_at(&self, col: usize, iy: usize, size_y: usize) -> f32 {
        let c = &self.columns[col];
        let iy = iy.min(size_y.saturating_sub(1));
        let y0 = self.cy0[iy];
        let y1 = self.cy1[iy];
        let b0 = lerp_f32(
            c.fx,
            self.coarse[c.base00 as usize + y0],
            self.coarse[c.base10 as usize + y0],
        );
        let b1 = lerp_f32(
            c.fx,
            self.coarse[c.base01 as usize + y0],
            self.coarse[c.base11 as usize + y0],
        );
        let v_bot = lerp_f32(c.fz, b0, b1);
        let t0 = lerp_f32(
            c.fx,
            self.coarse[c.base00 as usize + y1],
            self.coarse[c.base10 as usize + y1],
        );
        let t1 = lerp_f32(
            c.fx,
            self.coarse[c.base01 as usize + y1],
            self.coarse[c.base11 as usize + y1],
        );
        let v_top = lerp_f32(c.fz, t0, t1);
        self.fy[iy].mul_add(v_top - v_bot, v_bot)
    }
}

enum PreparedNode<'a> {
    None,
    InterpolatedCoarse(PreparedInterpolated),
    FullVolume(Vec<f32>),
    NoiseStack(PreparedNoiseStack<'a>),
}

/// One pre-scheduled step of a slab's 3D packet program.
#[derive(Clone, Copy)]
enum SlabStep {
    /// Interpret a single live, Y-varying SSA instruction.
    Inst(usize),
    /// Execute a fully-live register-resident JIT kernel.
    Kernel(usize),
}

/// Collapses the full instruction stream into only the work a slab actually
/// needs. The result is reused by every 8-lane packet in the slab, so the hot
/// loop no longer scans dead instructions or re-checks JIT liveness.
fn build_slab_steps(dag: &CompiledDag, plan: &IntervalPlan) -> Vec<SlabStep> {
    let mut steps = Vec::new();
    let mut jit_idx = 0usize;
    let mut r = 0usize;
    while r < dag.insts.len() {
        while jit_idx < dag.jit_kernels.len() && dag.jit_kernels[jit_idx].end_inst <= r {
            jit_idx += 1;
        }
        if jit_idx < dag.jit_kernels.len() && dag.jit_kernels[jit_idx].start_inst == r {
            let kernel = &dag.jit_kernels[jit_idx];
            if plan.live[kernel.start_inst..kernel.end_inst]
                .iter()
                .all(|&live| live)
            {
                steps.push(SlabStep::Kernel(jit_idx));
                r = kernel.end_inst;
                jit_idx += 1;
                continue;
            }
            jit_idx += 1;
        }
        if plan.live[r] && !dag.insts[r].y_invariant {
            steps.push(SlabStep::Inst(r));
        }
        r += 1;
    }
    steps
}

/// Evaluates an entire [`CompiledDag`] into `dst` (layout `(iz * size_x + ix) * size_y + iy`).
pub fn eval_compiled_dag(dag: &CompiledDag, dst: &mut [f32], grid: VolumeGrid) {
    let (size_x, size_y, size_z) = (grid.size.x, grid.size.y, grid.size.z);
    let (min_x, min_y, min_z) = (grid.min.x, grid.min.y, grid.min.z);
    let (step_x, step_y, step_z) = (grid.step.x, grid.step.y, grid.step.z);
    let total = grid.total();
    if total == 0 || dst.len() < total {
        return;
    }
    // 0. Hierarchical Interval Arithmetic pruning (`libfive`-style Y-slab subdivision):
    //    First check the whole volume; if non-constant and `size_y >= 64`, subdivide into
    //    32-voxel Y slabs so constant sky/deep bands collapse in O(1) and per-slab dead
    //    `RangeChoice`/`SingleThreshold`/`IntervalSelect` branches are pruned without
    //    re-evaluating Stage 2D.
    let root_plan = analyze_dag_intervals(dag, grid);
    if let Some(c) = root_plan.const_root {
        dst[..total].fill(c);
        return;
    }

    let num_insts = dag.insts.len();
    const SLAB_Y: usize = 32;
    let slabs: Vec<(usize, usize, IntervalPlan)> = if size_y >= 64 {
        let mut out = Vec::with_capacity(size_y.div_ceil(SLAB_Y));
        let mut y0 = 0usize;
        while y0 < size_y {
            let y1 = (y0 + SLAB_Y).min(size_y);
            let slab_grid = VolumeGrid::new(
                Vec3::new(size_x, y1 - y0, size_z),
                Vec3::new(min_x, min_y + (y0 as i32) * step_y, min_z),
                grid.step,
            );
            out.push((y0, y1, analyze_dag_intervals(dag, slab_grid)));
            y0 = y1;
        }
        out
    } else {
        vec![(0, size_y, root_plan)]
    };
    let slab_steps: Vec<Vec<SlabStep>> = slabs
        .iter()
        .map(|(_, _, plan)| {
            if plan.const_root.is_some() {
                Vec::new()
            } else {
                build_slab_steps(dag, plan)
            }
        })
        .collect();

    // Fast path: if every Y-slab independently collapsed to a constant, fill in O(1).
    if slabs.iter().all(|(_, _, p)| p.const_root.is_some()) {
        for col_out in dst[..total].chunks_exact_mut(size_y) {
            for &(y0, y1, ref p) in &slabs {
                if let Some(c) = p.const_root {
                    col_out[y0..y1].fill(c);
                }
            }
        }
        return;
    }

    // Union of liveness across all non-constant slabs (gates Stage 2D & precomputed buffers).
    let mut union_live = vec![false; num_insts];
    for (_, _, p) in &slabs {
        if p.const_root.is_some() {
            continue;
        }
        for (u, &l) in union_live.iter_mut().zip(p.live.iter()) {
            *u |= l;
        }
    }

    // 1. Prepare compact L1-friendly descriptors for live `Interpolated`, `Slice`, and 3D `Noise` nodes.
    let mut prepared: Vec<PreparedNode<'_>> = Vec::with_capacity(num_insts);
    for (idx, inst) in dag.insts.iter().enumerate() {
        if !union_live[idx] {
            prepared.push(PreparedNode::None);
            continue;
        }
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
                    let coarse_grid = VolumeGrid::new(
                        Vec3::new(c_sx, c_sy, c_sz),
                        Vec3::new(min_cx * *cell_xz, min_cy * *cell_y, min_cz * *cell_xz),
                        Vec3::new(*cell_xz, *cell_y, *cell_xz),
                    );

                    let mut coarse = vec![0.0f32; coarse_grid.total()];
                    eval_compiled_dag(sub_dag, &mut coarse, coarse_grid);
                    prepared.push(PreparedNode::InterpolatedCoarse(
                        PreparedInterpolated::prepare(
                            coarse,
                            coarse_grid,
                            grid,
                            *cell_xz as usize,
                            *cell_y as usize,
                        ),
                    ));
                } else {
                    let mut vol_buf = vec![0.0f32; total];
                    eval_compiled_dag(sub_dag, &mut vol_buf, grid);
                    prepared.push(PreparedNode::FullVolume(vol_buf));
                }
            }
            DagOp::Slice {
                sub_dag,
                fixed_x,
                fixed_y,
                fixed_z,
            } => {
                let slice_grid = VolumeGrid::new(
                    Vec3::new(
                        if fixed_x.is_some() { 1 } else { size_x },
                        if fixed_y.is_some() { 1 } else { size_y },
                        if fixed_z.is_some() { 1 } else { size_z },
                    ),
                    Vec3::new(
                        fixed_x.unwrap_or(min_x),
                        fixed_y.unwrap_or(min_y),
                        fixed_z.unwrap_or(min_z),
                    ),
                    grid.step,
                );
                let mut slice_buf = vec![0.0f32; slice_grid.total()];
                eval_compiled_dag(sub_dag, &mut slice_buf, slice_grid);
                prepared.push(PreparedNode::FullVolume(slice_buf));
            }
            DagOp::Noise {
                layers,
                xz_scale,
                y_scale,
            } if !inst.y_invariant && !layers.is_empty() => {
                prepared.push(PreparedNode::NoiseStack(PreparedNoiseStack::prepare(
                    layers,
                    grid,
                    NoiseScale::new(*xz_scale, *y_scale, 1.0),
                )));
            }
            _ => prepared.push(PreparedNode::None),
        }
    }

    let max_noise_layers = dag
        .insts
        .iter()
        .map(|inst| match &inst.op {
            DagOp::Noise { layers, .. } if !inst.y_invariant && !layers.is_empty() => layers.len(),
            _ => 0,
        })
        .max()
        .unwrap_or(0);

    // 2. Two-stage per-column evaluation: Stage 2D -> Stage 3D fixed 8-lane packets.
    let num_cols = size_z * size_x;
    let root = dag.root as usize;
    let root_is_2d = dag.insts[root].y_invariant;

    let eval_col = |col_idx: usize, col_out: &mut [f32]| {
        let iz = col_idx / size_x;
        let ix = col_idx % size_x;
        let bx = min_x + (ix as i32) * step_x;
        let bz = min_z + (iz as i32) * step_z;
        let col_base = col_idx * size_y;
        let max_y = size_y - 1;

        VM_NOISE_SCRATCH.with(|scratch_cell| {
            let mut scratch_guard = scratch_cell.borrow_mut();
            let NoiseScratch {
                carry: carry_buf,
                columns: column_buf,
            } = &mut *scratch_guard;
            let carry_len = num_insts * max_noise_layers;
            if carry_buf.len() < carry_len {
                carry_buf.resize(carry_len, FaceCarry::EMPTY);
            }
            if column_buf.len() < carry_len {
                column_buf.resize(carry_len, ColumnLayer::EMPTY);
            }
            carry_buf[..carry_len].fill(FaceCarry::EMPTY);
            for r in 0..num_insts {
                if let PreparedNode::NoiseStack(pns) = &prepared[r] {
                    let base = r * max_noise_layers;
                    let len = pns.layer_count();
                    pns.fill_column_state(iz, ix, &mut column_buf[base..base + len]);
                }
            }
            let columns = column_buf[..carry_len].as_ref();
            let carry = &mut carry_buf[..carry_len];

            VM_SLOTS.with(|sl_cell| {
                VM_SCALARS.with(|sc_cell| {
                let mut slots = sl_cell.borrow_mut();
                let mut scalars = sc_cell.borrow_mut();
                if slots.len() < num_insts {
                    slots.resize(num_insts, [0.0f32; 8]);
                }
                if scalars.len() < num_insts {
                    scalars.resize(num_insts, 0.0);
                }

                // --- Stage 2D: evaluate all live `y_invariant` instructions once per column ---
                for r in 0..num_insts {
                    if !union_live[r] || !dag.insts[r].y_invariant {
                        continue;
                    }
                    let val = match &dag.insts[r].op {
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
                            eval_noise_layers_point_shifted(
                                layers,
                                bx as f64,
                                min_y as f64,
                                bz as f64,
                                sx,
                                0.0,
                                sz,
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
                            eval_noise_layers_point_shifted(
                                layers,
                                bx as f64,
                                min_y as f64,
                                bz as f64,
                                sx,
                                sy,
                                sz,
                                *xz_scale,
                                *y_scale,
                            )
                        }
                        DagOp::ShiftBNoise { layers } => {
                            4.0 * eval_noise_layers_point(
                                layers,
                                bz as f64,
                                bx as f64,
                                0.0,
                                0.25,
                                0.25,
                            )
                        }
                        DagOp::DistanceToPoint { x, y, z, metric } => apply_distance(
                            *metric,
                            *x as f32 - bx as f32,
                            *y as f32 - min_y as f32,
                            *z as f32 - bz as f32,
                        ),
                        DagOp::Round {
                            kind,
                            input,
                            multiple,
                        } => apply_round(
                            *kind,
                            scalars[*input as usize],
                            scalars[*multiple as usize],
                        ),
                        DagOp::FindTopSurface {
                            density,
                            upper,
                            lower_bound,
                            cell_height,
                        } => find_top_surface(
                            density,
                            bx,
                            bz,
                            scalars[*upper as usize],
                            *lower_bound,
                            *cell_height,
                        ),
                        DagOp::EndIsland { noise } => noise.end_island_value(bx, bz),
                        DagOp::Unary { op, src, param } => {
                            apply_unary(*op, scalars[*src as usize], *param)
                        }
                        DagOp::Binary { op, lhs, rhs } => {
                            apply_binary(*op, scalars[*lhs as usize], scalars[*rhs as usize])
                        }
                        DagOp::BinaryConst { op, src, c } => {
                            apply_binary(*op, scalars[*src as usize], *c)
                        }
                        DagOp::Clamp { src, min, max } => scalars[*src as usize].clamp(*min, *max),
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
                        } => match &prepared[r] {
                            PreparedNode::FullVolume(buf) => {
                                let sx = if fixed_x.is_some() { 1 } else { size_x };
                                let sy = if fixed_y.is_some() { 1 } else { size_y };
                                let qx = if fixed_x.is_some() { 0 } else { ix };
                                let qz = if fixed_z.is_some() { 0 } else { iz };
                                buf[(qz * sx + qx) * sy]
                            }
                            _ => 0.0,
                        },
                        DagOp::Interpolated { .. } => match &prepared[r] {
                            PreparedNode::FullVolume(buf) => buf[col_base],
                            PreparedNode::InterpolatedCoarse(pi) => pi.eval_at(col_idx, 0, size_y),
                            _ => 0.0,
                        },
                    };
                    scalars[r] = val;
                }

                if root_is_2d {
                    col_out.fill(scalars[root]);
                    return;
                }

                // --- Stage 3D: stream Y per slab in fixed 8-lane L1-resident packets ---
                for (slab_idx, &(slab_y0, slab_y1, ref slab_plan)) in slabs.iter().enumerate() {
                    if let Some(c) = slab_plan.const_root {
                        col_out[slab_y0..slab_y1].fill(c);
                        continue;
                    }
                    let mut iy0 = slab_y0;
                    while iy0 < slab_y1 {
                        for &step in &slab_steps[slab_idx] {
                            let r = match step {
                                SlabStep::Kernel(kernel) => {
                                    dag.jit_kernels[kernel]
                                        .execute_packet8(&mut slots, &scalars);
                                    continue;
                                }
                                SlabStep::Inst(r) => r,
                            };

                        let out_pkt: [f32; 8] = match &dag.insts[r].op {
                            DagOp::Interpolated { .. } => match &prepared[r] {
                                PreparedNode::InterpolatedCoarse(pi) => {
                                    pi.eval_packet8(col_idx, iy0, size_y)
                                }
                                PreparedNode::FullVolume(buf) => {
                                    let mut p = [0.0f32; 8];
                                    for lane in 0..8 {
                                        p[lane] = buf[col_base + (iy0 + lane).min(max_y)];
                                    }
                                    p
                                }
                                _ => [0.0f32; 8],
                            },
                            DagOp::Slice {
                                fixed_x,
                                fixed_y,
                                fixed_z,
                                ..
                            } => match &prepared[r] {
                                PreparedNode::FullVolume(buf) => {
                                    let sx = if fixed_x.is_some() { 1 } else { size_x };
                                    let sy = if fixed_y.is_some() { 1 } else { size_y };
                                    let qx = if fixed_x.is_some() { 0 } else { ix };
                                    let qz = if fixed_z.is_some() { 0 } else { iz };
                                    let base = (qz * sx + qx) * sy;
                                    if fixed_y.is_some() {
                                        [buf[base]; 8]
                                    } else {
                                        let mut p = [0.0f32; 8];
                                        for lane in 0..8 {
                                            p[lane] = buf[base + (iy0 + lane).min(max_y)];
                                        }
                                        p
                                    }
                                }
                                _ => [0.0f32; 8],
                            },
                            DagOp::Noise {
                                layers,
                                xz_scale,
                                y_scale,
                            } => match &prepared[r] {
                                PreparedNode::NoiseStack(pns) => {
                                    let base = r * max_noise_layers;
                                    pns.eval_packet8_cached(
                                        iz,
                                        iy0,
                                        &mut carry[base..base + layers.len()],
                                        &columns[base..base + layers.len()],
                                    )
                                }
                                _ => {
                                    let mut p = [0.0f32; 8];
                                    for lane in 0..8 {
                                        let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                                        p[lane] = eval_noise_layers_point(
                                            layers,
                                            bx as f64,
                                            by as f64,
                                            bz as f64,
                                            *xz_scale,
                                            *y_scale,
                                        );
                                    }
                                    p
                                }
                            },
                            DagOp::ShiftedXzNoise {
                                shift_x,
                                shift_z,
                                layers,
                                xz_scale,
                                y_scale,
                            } => {
                                let sx_p = load_pkt(&dag.insts, &slots, &scalars, *shift_x);
                                let sz_p = load_pkt(&dag.insts, &slots, &scalars, *shift_z);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                                    p[lane] = eval_noise_layers_point_shifted(
                                        layers,
                                        bx as f64,
                                        by as f64,
                                        bz as f64,
                                        sx_p[lane] as f64,
                                        0.0,
                                        sz_p[lane] as f64,
                                        *xz_scale,
                                        *y_scale,
                                    );
                                }
                                p
                            }
                            DagOp::ShiftedXyzNoise {
                                shift_x,
                                shift_y,
                                shift_z,
                                layers,
                                xz_scale,
                                y_scale,
                            } => {
                                let sx_p = load_pkt(&dag.insts, &slots, &scalars, *shift_x);
                                let sy_p = load_pkt(&dag.insts, &slots, &scalars, *shift_y);
                                let sz_p = load_pkt(&dag.insts, &slots, &scalars, *shift_z);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                                    p[lane] = eval_noise_layers_point_shifted(
                                        layers,
                                        bx as f64,
                                        by as f64,
                                        bz as f64,
                                        sx_p[lane] as f64,
                                        sy_p[lane] as f64,
                                        sz_p[lane] as f64,
                                        *xz_scale,
                                        *y_scale,
                                    );
                                }
                                p
                            }
                            DagOp::ShiftBNoise { layers } => {
                                let v = 4.0 * eval_noise_layers_point(
                                    layers,
                                    bz as f64,
                                    bx as f64,
                                    0.0,
                                    0.25,
                                    0.25,
                                );
                                [v; 8]
                            }
                            DagOp::DistanceToPoint { x, y, z, metric } => {
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    let by =
                                        min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                                    p[lane] = apply_distance(
                                        *metric,
                                        *x as f32 - bx as f32,
                                        *y as f32 - by as f32,
                                        *z as f32 - bz as f32,
                                    );
                                }
                                p
                            }
                            DagOp::Round {
                                kind,
                                input,
                                multiple,
                            } => {
                                let input_p = load_pkt(&dag.insts, &slots, &scalars, *input);
                                let multiple_p = load_pkt(&dag.insts, &slots, &scalars, *multiple);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] =
                                        apply_round(*kind, input_p[lane], multiple_p[lane]);
                                }
                                p
                            }
                            DagOp::FindTopSurface {
                                density,
                                upper,
                                lower_bound,
                                cell_height,
                            } => {
                                let upper_p = load_pkt(&dag.insts, &slots, &scalars, *upper);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = find_top_surface(
                                        density,
                                        bx,
                                        bz,
                                        upper_p[lane],
                                        *lower_bound,
                                        *cell_height,
                                    );
                                }
                                p
                            }
                            DagOp::EndIsland { noise } => {
                                [noise.end_island_value(bx, bz); 8]
                            }
                            DagOp::GradientClamped {
                                from_coord,
                                min_coord,
                                max_coord,
                                from_val,
                                factor,
                                ..
                            } => {
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                                    let delta = by.clamp(*min_coord, *max_coord) - *from_coord;
                                    p[lane] = *from_val + (delta as f32) * *factor;
                                }
                                p
                            }
                            DagOp::Unary { op, src, param } => {
                                let s = load_pkt(&dag.insts, &slots, &scalars, *src);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = apply_unary(*op, s[lane], *param);
                                }
                                p
                            }
                            DagOp::Binary { op, lhs, rhs } => {
                                let l = load_pkt(&dag.insts, &slots, &scalars, *lhs);
                                let r_v = load_pkt(&dag.insts, &slots, &scalars, *rhs);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = apply_binary(*op, l[lane], r_v[lane]);
                                }
                                p
                            }
                            DagOp::BinaryConst { op, src, c } => {
                                let s = load_pkt(&dag.insts, &slots, &scalars, *src);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = apply_binary(*op, s[lane], *c);
                                }
                                p
                            }
                            DagOp::Clamp { src, min, max } => {
                                let s = load_pkt(&dag.insts, &slots, &scalars, *src);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = s[lane].clamp(*min, *max);
                                }
                                p
                            }
                            DagOp::Lerp {
                                alpha,
                                first,
                                second,
                            } => {
                                let a = load_pkt(&dag.insts, &slots, &scalars, *alpha);
                                let f = load_pkt(&dag.insts, &slots, &scalars, *first);
                                let s = load_pkt(&dag.insts, &slots, &scalars, *second);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = f[lane] + a[lane] * (s[lane] - f[lane]);
                                }
                                p
                            }
                            DagOp::LerpConstFirst {
                                alpha,
                                first,
                                second,
                            } => {
                                let a = load_pkt(&dag.insts, &slots, &scalars, *alpha);
                                let s = load_pkt(&dag.insts, &slots, &scalars, *second);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = *first + a[lane] * (s[lane] - *first);
                                }
                                p
                            }
                            DagOp::LerpConstSecond {
                                alpha,
                                first,
                                second,
                            } => {
                                let a = load_pkt(&dag.insts, &slots, &scalars, *alpha);
                                let f = load_pkt(&dag.insts, &slots, &scalars, *first);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = f[lane] + a[lane] * (*second - f[lane]);
                                }
                                p
                            }
                            DagOp::RangeChoice {
                                input,
                                min_inc,
                                max_exc,
                                in_range,
                                out_range,
                            } => {
                                let v = load_pkt(&dag.insts, &slots, &scalars, *input);
                                let a = load_pkt(&dag.insts, &slots, &scalars, *in_range);
                                let b = load_pkt(&dag.insts, &slots, &scalars, *out_range);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = if v[lane] >= *min_inc && v[lane] < *max_exc {
                                        a[lane]
                                    } else {
                                        b[lane]
                                    };
                                }
                                p
                            }
                            DagOp::RangeChoiceConst {
                                input,
                                min_inc,
                                max_exc,
                                in_range,
                                out_range,
                            } => {
                                let v = load_pkt(&dag.insts, &slots, &scalars, *input);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = if v[lane] >= *min_inc && v[lane] < *max_exc {
                                        *in_range
                                    } else {
                                        *out_range
                                    };
                                }
                                p
                            }
                            DagOp::SingleThreshold {
                                input,
                                threshold,
                                if_below,
                                if_above,
                            } => {
                                let v = load_pkt(&dag.insts, &slots, &scalars, *input);
                                let a = load_pkt(&dag.insts, &slots, &scalars, *if_below);
                                let b = load_pkt(&dag.insts, &slots, &scalars, *if_above);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = if v[lane] < *threshold {
                                        a[lane]
                                    } else {
                                        b[lane]
                                    };
                                }
                                p
                            }
                            DagOp::IntervalSelect {
                                input,
                                thresholds,
                                samplers,
                            } => {
                                let v = load_pkt(&dag.insts, &slots, &scalars, *input);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    let s_reg =
                                        samplers[eval_interval_index(thresholds, v[lane])] as usize;
                                    p[lane] = if dag.insts[s_reg].y_invariant {
                                        scalars[s_reg]
                                    } else {
                                        slots[s_reg][lane]
                                    };
                                }
                                p
                            }
                            DagOp::PowConstBase { base, exp } => {
                                let e = load_pkt(&dag.insts, &slots, &scalars, *exp);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = base.powf(e[lane] as f64) as f32;
                                }
                                p
                            }
                            DagOp::PowConstExp { base, exp } => {
                                let b = load_pkt(&dag.insts, &slots, &scalars, *base);
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = (b[lane] as f64).powf(*exp) as f32;
                                }
                                p
                            }
                            DagOp::Spline(sp) => {
                                let mut p = [0.0f32; 8];
                                for lane in 0..8 {
                                    p[lane] = sp.eval(&|reg| {
                                        if dag.insts[reg as usize].y_invariant {
                                            scalars[reg as usize]
                                        } else {
                                            slots[reg as usize][lane]
                                        }
                                    });
                                }
                                p
                            }
                            DagOp::Const(c) => [*c; 8],
                        };
                        slots[r] = out_pkt;
                    }

                    let rem = (slab_y1 - iy0).min(8);
                    col_out[iy0..iy0 + rem].copy_from_slice(&slots[root][..rem]);
                    iy0 += 8;
                }
                }
                });
            });
        });
    };

    let (_guard, par_pool) = crate::pool::enter_adaptive(num_cols >= 16 && total >= 4096);
    if let Some(pool) = par_pool {
        pool.install(|| {
            dst[..total]
                .par_chunks_exact_mut(size_y)
                .enumerate()
                .for_each(|(col_idx, col_out)| eval_col(col_idx, col_out));
        });
    } else {
        dst[..total]
            .chunks_exact_mut(size_y)
            .enumerate()
            .for_each(|(col_idx, col_out)| eval_col(col_idx, col_out));
    }
}

#[inline(always)]
fn load_pkt(
    insts: &[super::ir::DagInst],
    slots: &[[f32; 8]],
    scalars: &[f32],
    reg: u16,
) -> [f32; 8] {
    let ri = reg as usize;
    if insts[ri].y_invariant {
        [scalars[ri]; 8]
    } else {
        slots[ri]
    }
}
