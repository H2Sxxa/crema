//! Mutable state shared by the DAG compiler and its per-family node handlers.

use mocha_jvm::jni::objects::JObject;

use crate::modules::density_vm::ir::{ContextBoundCheck, DagInst, DagOp};

pub(super) struct DagCompileState<'a> {
    pub(super) insts: Vec<DagInst>,
    pub(super) seen: Vec<(i32, JObject<'a>, u16)>,
    pub(super) has_blend_density: bool,
    pub(super) has_beardifier: bool,
    pub(super) context_checks: Vec<ContextBoundCheck>,
    pub(super) requires_single_y: bool,
    pub(super) unsupported_class: Option<String>,
}

impl<'a> DagCompileState<'a> {
    pub(super) fn new() -> Self {
        Self {
            insts: Vec::with_capacity(64),
            seen: Vec::with_capacity(64),
            has_blend_density: false,
            has_beardifier: false,
            context_checks: Vec::new(),
            requires_single_y: false,
            unsupported_class: None,
        }
    }

    pub(super) fn push(&mut self, op: DagOp, y_invariant: bool) -> u16 {
        let idx = self.insts.len() as u16;
        self.insts.push(DagInst { op, y_invariant });
        idx
    }

    pub(super) fn y_inv(&self, reg: u16) -> bool {
        self.insts[reg as usize].y_invariant
    }
}
