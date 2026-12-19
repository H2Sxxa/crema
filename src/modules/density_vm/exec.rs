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

mod interp;
mod packet_eval;
mod prepare;
mod scalar_eval;
mod schedule;
mod upscale;

use packet_eval::PacketCtx;
use prepare::{PreparedNode, prepare_nodes};
use scalar_eval::ScalarCtx;
use schedule::build_slab_steps;

use crate::modules::noise::{ColumnLayer, FaceCarry, Vec3, VolumeGrid};

use super::interval::{IntervalPlan, analyze_dag_intervals};
use super::ir::{CompiledDag, DagOp, DagStep};
use crate::modules::beardifier::BeardifierData;
use crate::versions::density_layout;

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

/// Evaluates an entire [`CompiledDag`] into `dst` using the active Minecraft
/// `DensityBuffer` layout.
pub(crate) fn eval_compiled_dag(
    dag: &CompiledDag,
    dst: &mut [f32],
    grid: VolumeGrid,
    beardifier: Option<&BeardifierData>,
) {
    let layout = density_layout();
    let (size_x, size_y, size_z) = (grid.size.x, grid.size.y, grid.size.z);
    let (min_x, min_y, min_z) = (grid.min.x, grid.min.y, grid.min.z);
    let (step_x, step_y, step_z) = (grid.step.x, grid.step.y, grid.step.z);
    let total = grid.total();
    if total == 0 || dst.len() < total {
        return;
    }
    if total <= 64 && dag.insts.len() <= 16 && super::point::supports_point_eval(dag) {
        super::point::eval_dag_points_small(dag, dst, grid, layout);
        return;
    }
    // 0. Hierarchical Interval Arithmetic pruning (`libfive`-style Y-slab subdivision):
    //    First check the whole volume; if non-constant and `size_y >= 64`, subdivide into
    //    32-voxel Y slabs so constant sky/deep bands collapse in O(1) and per-slab dead
    //    `RangeChoice`/`SingleThreshold`/`IntervalSelect` branches are pruned without
    //    re-evaluating Stage 2D.
    let single_column = size_x == 1 && size_z == 1;
    let root_plan = if single_column {
        None
    } else {
        Some(analyze_dag_intervals(dag, grid, beardifier.is_some()))
    };
    if let Some(c) = root_plan.as_ref().and_then(|plan| plan.const_root) {
        dst[..total].fill(c);
        return;
    }

    let num_insts = dag.insts.len();
    const SLAB_Y: usize = 32;
    let slabs: Vec<(usize, usize, IntervalPlan)> = if single_column {
        Vec::new()
    } else if size_y >= 64 {
        let mut out = Vec::with_capacity(size_y.div_ceil(SLAB_Y));
        let mut y0 = 0usize;
        while y0 < size_y {
            let y1 = (y0 + SLAB_Y).min(size_y);
            let slab_grid = VolumeGrid::new(
                Vec3::new(size_x, y1 - y0, size_z),
                Vec3::new(min_x, min_y + (y0 as i32) * step_y, min_z),
                grid.step,
            );
            out.push((
                y0,
                y1,
                analyze_dag_intervals(dag, slab_grid, beardifier.is_some()),
            ));
            y0 = y1;
        }
        out
    } else {
        vec![(0, size_y, root_plan.expect("non-column plan"))]
    };
    let mut slab_steps: Vec<Vec<DagStep>> = slabs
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
    if !slabs.is_empty() && slabs.iter().all(|(_, _, p)| p.const_root.is_some()) {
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
    let union_live = if single_column {
        Vec::new()
    } else {
        let mut live = vec![false; num_insts];
        for (_, _, p) in &slabs {
            if p.const_root.is_some() {
                continue;
            }
            for (u, &l) in live.iter_mut().zip(p.live.iter()) {
                *u |= l;
            }
        }
        live
    };

    let prepared = prepare_nodes(dag, grid, &union_live, total, beardifier, layout);

    // A grouped interpolated node is emitted once at its leader register. If
    // per-slab liveness kept only a non-leader member, force the leader into
    // that slab's program so the group still produces the live member.
    let group_members: Vec<(usize, Vec<usize>)> = prepared
        .iter()
        .enumerate()
        .filter_map(|(reg, node)| match node {
            PreparedNode::InterpGroupLeader(group) => Some((reg, group.members().to_vec())),
            _ => None,
        })
        .collect();
    if !group_members.is_empty() {
        for steps in &mut slab_steps {
            if steps.is_empty() {
                continue;
            }
            let mut present = vec![false; num_insts];
            for step in steps.iter() {
                if let DagStep::Inst(reg) = step {
                    present[*reg] = true;
                }
            }
            for (leader, members) in &group_members {
                if present[*leader] {
                    continue;
                }
                if let Some(pos) = steps
                    .iter()
                    .position(|step| matches!(step, DagStep::Inst(reg) if members.contains(reg)))
                {
                    steps.insert(pos, DagStep::Inst(*leader));
                    present[*leader] = true;
                }
            }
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
        let (ix, iz) = layout.column_coords(col_idx, size_x, size_z);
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
                    let scalar_ctx = ScalarCtx {
                        dag,
                        prepared: &prepared,
                        bx,
                        bz,
                        min_y,
                        size_x,
                        size_y,
                        size_z,
                        layout,
                        col_idx,
                        ix,
                        iz,
                        col_base,
                    };
                    let packet_ctx = PacketCtx {
                        dag,
                        prepared: &prepared,
                        bx,
                        bz,
                        min_y,
                        step_y,
                        size_x,
                        size_y,
                        size_z,
                        layout,
                        max_y,
                        col_idx,
                        col_base,
                        ix,
                        iz,
                        max_noise_layers,
                    };

                    // --- Stage 2D: evaluate all live `y_invariant` instructions once per column ---
                    for r in 0..num_insts {
                        if !dag.insts[r].y_invariant || (!single_column && !union_live[r]) {
                            continue;
                        }
                        let val = scalar_ctx.eval(r, &scalars);
                        scalars[r] = val;
                    }

                    if root_is_2d {
                        col_out.fill(scalars[root]);
                        return;
                    }

                    // --- Stage 3D: stream Y per slab in fixed 8-lane L1-resident packets ---
                    if single_column {
                        let mut iy0 = 0usize;
                        while iy0 < size_y {
                            for &step in dag.all_live_steps() {
                                let r = match step {
                                    DagStep::Kernel(kernel) => {
                                        dag.jit_kernels[kernel]
                                            .execute_packet8(&mut slots, &scalars);
                                        continue;
                                    }
                                    DagStep::Inst(r) => r,
                                };
                                if let PreparedNode::InterpGroupLeader(group) = &prepared[r] {
                                    group.eval_packet8_into(col_idx, iy0, size_y, &mut slots);
                                    continue;
                                }
                                if matches!(prepared[r], PreparedNode::InterpGroupMember) {
                                    continue;
                                }
                                let out_pkt = packet_ctx.eval(
                                    r,
                                    iy0,
                                    &slots[..],
                                    &scalars[..],
                                    carry,
                                    columns,
                                );
                                slots[r] = out_pkt;
                            }

                            let rem = (size_y - iy0).min(8);
                            col_out[iy0..iy0 + rem].copy_from_slice(&slots[root][..rem]);
                            iy0 += 8;
                        }
                    } else {
                        for (slab_idx, &(slab_y0, slab_y1, ref slab_plan)) in
                            slabs.iter().enumerate()
                        {
                            if let Some(c) = slab_plan.const_root {
                                col_out[slab_y0..slab_y1].fill(c);
                                continue;
                            }
                            let mut iy0 = slab_y0;
                            while iy0 < slab_y1 {
                                for &step in &slab_steps[slab_idx] {
                                    let r = match step {
                                        DagStep::Kernel(kernel) => {
                                            dag.jit_kernels[kernel]
                                                .execute_packet8(&mut slots, &scalars);
                                            continue;
                                        }
                                        DagStep::Inst(r) => r,
                                    };
                                    if let PreparedNode::InterpGroupLeader(group) = &prepared[r] {
                                        group.eval_packet8_into(col_idx, iy0, size_y, &mut slots);
                                        continue;
                                    }
                                    if matches!(prepared[r], PreparedNode::InterpGroupMember) {
                                        continue;
                                    }
                                    let out_pkt = packet_ctx.eval(
                                        r,
                                        iy0,
                                        &slots[..],
                                        &scalars[..],
                                        carry,
                                        columns,
                                    );
                                    slots[r] = out_pkt;
                                }

                                let rem = (slab_y1 - iy0).min(8);
                                col_out[iy0..iy0 + rem].copy_from_slice(&slots[root][..rem]);
                                iy0 += 8;
                            }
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
