//! Per-slab packet program scheduling.

use super::super::interval::IntervalPlan;
use super::super::ir::{CompiledDag, DagStep};

/// Collapses the full instruction stream into only the work a slab actually
/// needs. The result is reused by every 8-lane packet in the slab, so the hot
/// loop no longer scans dead instructions or re-checks JIT liveness.
pub(super) fn build_slab_steps(dag: &CompiledDag, plan: &IntervalPlan) -> Vec<DagStep> {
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
                steps.push(DagStep::Kernel(jit_idx));
                r = kernel.end_inst;
                jit_idx += 1;
                continue;
            }
            jit_idx += 1;
        }
        if plan.live[r] && !dag.insts[r].y_invariant {
            steps.push(DagStep::Inst(r));
        }
        r += 1;
    }
    steps
}
