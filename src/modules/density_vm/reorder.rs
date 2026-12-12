//! Dependency-preserving instruction reordering that groups JIT-eligible
//! arithmetic into contiguous runs.
//!
//! The compiler emits instructions in source order, so independent
//! interpolations, noises, and unary arithmetic interleave. The micro-JIT can
//! only compile contiguous eligible runs, which leaves most arithmetic in the
//! scalar packet interpreter. Scheduling hard (non-eligible) producers first
//! and arithmetic afterwards keeps every dependency intact while collapsing
//! those arithmetic ops into one kernel.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::ir::DagInst;
use super::jit::{is_jit_supported_op, visit_op_inputs, visit_op_inputs_mut};

#[inline]
fn jit_eligible(inst: &DagInst) -> bool {
    !inst.y_invariant && is_jit_supported_op(&inst.op)
}

/// Reorders `insts` topologically, preferring non-JIT producers before
/// JIT-eligible arithmetic. Returns the remapped root index.
pub(crate) fn reorder_for_jit(insts: &mut Vec<DagInst>, root: u16) -> u16 {
    let n = insts.len();
    if n < 3 {
        return root;
    }

    let mut indegree = vec![0usize; n];
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, inst) in insts.iter().enumerate() {
        visit_op_inputs(&inst.op, |src| {
            let src = src as usize;
            if src < n && src != idx {
                indegree[idx] += 1;
                consumers[src].push(idx);
            }
        });
    }

    let mut hard_ready = BinaryHeap::new();
    let mut jit_ready = BinaryHeap::new();
    for idx in 0..n {
        if indegree[idx] == 0 {
            if jit_eligible(&insts[idx]) {
                jit_ready.push(Reverse(idx));
            } else {
                hard_ready.push(Reverse(idx));
            }
        }
    }

    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let next = match hard_ready.pop().or_else(|| jit_ready.pop()) {
            Some(Reverse(idx)) => idx,
            None => return root,
        };
        order.push(next);
        for &consumer in &consumers[next] {
            indegree[consumer] -= 1;
            if indegree[consumer] == 0 {
                if jit_eligible(&insts[consumer]) {
                    jit_ready.push(Reverse(consumer));
                } else {
                    hard_ready.push(Reverse(consumer));
                }
            }
        }
    }

    let mut remap = vec![0u16; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        remap[old_idx] = new_idx as u16;
    }

    let mut old: Vec<Option<DagInst>> = insts.drain(..).map(Some).collect();
    let mut reordered = Vec::with_capacity(n);
    for &old_idx in &order {
        let mut inst = old[old_idx]
            .take()
            .expect("each instruction scheduled once");
        visit_op_inputs_mut(&mut inst.op, |reg| {
            *reg = remap[*reg as usize];
        });
        reordered.push(inst);
    }
    *insts = reordered;
    remap[root as usize]
}

#[cfg(test)]
mod tests {
    use super::super::ir::{DagOp, UnaryOp};
    use super::*;

    fn unary(src: u16) -> DagInst {
        DagInst {
            op: DagOp::Unary {
                op: UnaryOp::Abs,
                src,
                param: 0.0,
            },
            y_invariant: false,
        }
    }

    fn hard() -> DagInst {
        DagInst {
            op: DagOp::Noise {
                layers: std::sync::Arc::new(Vec::new()),
                xz_scale: 1.0,
                y_scale: 1.0,
            },
            y_invariant: false,
        }
    }

    #[test]
    fn groups_arithmetic_after_hard_producers() {
        // 0 noise (hard), 1 abs(0) (jit), 2 noise (hard), 3 abs(2) (jit), 4 add(1,3)
        let mut insts = vec![
            hard(),
            unary(0),
            hard(),
            unary(2),
            DagInst {
                op: DagOp::Binary {
                    op: super::super::ir::BinaryOp::Add,
                    lhs: 1,
                    rhs: 3,
                },
                y_invariant: false,
            },
        ];
        let root = reorder_for_jit(&mut insts, 4);
        assert_eq!(root, 4);
        assert!(matches!(insts[2].op, DagOp::Unary { src: 0, .. }));
        assert!(matches!(insts[3].op, DagOp::Unary { src: 1, .. }));
        assert!(matches!(insts[4].op, DagOp::Binary { lhs: 2, rhs: 3, .. }));
    }
}
