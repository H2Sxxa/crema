//! Zero-dependency W^X x86-64 AVX2+FMA register-resident 8-lane micro-JIT for [`CompiledDag`].
//!
//! Compiles contiguous 3D arithmetic runs into native 8-wide AVX2+FMA machine code operating
//! directly on L1-resident `slots: *mut [f32; 8]` (fixed 32-byte stride, no loop, no `imul`)
//! and hoisted 2D scalars `scalars: *const f32` via `vbroadcastss`.
//!
//! Uses only volatile registers (`rax`, `rcx`, `rdx`, `r8`, `ymm0`–`ymm5`) so it is 100% ABI-safe
//! on both Windows x64 and System V AMD64 with zero callee-saved register spills, and keeps
//! intermediate SSA values resident in `ymm0`–`ymm5`, storing only live-out slots to memory.

use std::sync::Arc;

use super::ir::{CompiledDag, DagInst};

use ops::is_jit_eligible_inst;

#[cfg(target_arch = "x86_64")]
use emitter::X64Avx2Emitter;
#[cfg(target_arch = "x86_64")]
use ops::emit_op;
#[cfg(target_arch = "x86_64")]
use platform::{alloc_rw_pages, free_exec_pages, make_rx_pages};
#[cfg(target_arch = "x86_64")]
use regalloc::RegAlloc6;

#[cfg(target_arch = "x86_64")]
mod emitter;
mod ops;
#[cfg(target_arch = "x86_64")]
mod platform;
#[cfg(target_arch = "x86_64")]
mod regalloc;

pub use ops::is_jit_supported_op;
pub(crate) use ops::{visit_op_inputs, visit_op_inputs_mut};

/// Executable W^X x86-64 AVX2+FMA micro-kernel covering `start_inst..end_inst` of a [`CompiledDag`].
pub struct JitKernel {
    #[cfg(target_arch = "x86_64")]
    code_ptr: *mut u8,
    #[cfg(target_arch = "x86_64")]
    code_len: usize,
    #[cfg(target_arch = "x86_64")]
    consts: Vec<f32>,
    pub start_inst: usize,
    pub end_inst: usize,
}

// SAFETY: `code_ptr` points to immutable `PAGE_EXECUTE_READ` memory after compilation,
// and `consts` is read-only. Safe to share across Rayon worker threads.
unsafe impl Send for JitKernel {}
unsafe impl Sync for JitKernel {}

#[cfg(target_arch = "x86_64")]
impl Drop for JitKernel {
    fn drop(&mut self) {
        if !self.code_ptr.is_null() {
            unsafe {
                free_exec_pages(self.code_ptr, self.code_len);
            }
        }
    }
}

/// Scans `insts` for maximal contiguous runs (`>= 2` instructions) of JIT-eligible 3D
/// arithmetic instructions and compiles each run into a register-resident [`JitKernel`].
pub fn compile_dag_kernels(insts: &[DagInst], root: u16) -> Vec<Arc<JitKernel>> {
    let mut kernels = Vec::new();
    let n = insts.len();
    let mut i = 0usize;
    while i < n {
        if !is_jit_eligible_inst(&insts[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_jit_eligible_inst(&insts[i]) {
            i += 1;
        }
        if i - start >= 2
            && let Some(kernel) = JitKernel::compile_insts(insts, root, start, i)
        {
            kernels.push(kernel);
        }
    }
    kernels
}

impl JitKernel {
    /// Compiles a contiguous range `start_inst..end_inst` of 3D arithmetic instructions
    /// from `dag` into a register-resident 8-lane x86-64 AVX2+FMA micro-kernel.
    pub fn compile_range(
        dag: &CompiledDag,
        start_inst: usize,
        end_inst: usize,
    ) -> Option<Arc<Self>> {
        Self::compile_insts(&dag.insts, dag.root, start_inst, end_inst)
    }

    #[cfg(target_arch = "x86_64")]
    pub fn compile_insts(
        insts: &[DagInst],
        root: u16,
        start_inst: usize,
        end_inst: usize,
    ) -> Option<Arc<Self>> {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
            || start_inst >= end_inst
            || end_inst > insts.len()
        {
            return None;
        }
        for inst in &insts[start_inst..end_inst] {
            if !is_jit_eligible_inst(inst) {
                return None;
            }
        }

        // Compute `last_use` inside `start_inst..end_inst` and `live_out` for instructions after `end_inst`.
        let n = insts.len();
        let mut last_use = vec![0usize; n];
        let mut live_out = vec![false; n];
        if (root as usize) < n {
            live_out[root as usize] = true;
        }
        for (idx, inst) in insts.iter().enumerate() {
            if idx >= start_inst && idx < end_inst {
                visit_op_inputs(&inst.op, |r| {
                    let ri = r as usize;
                    if ri < n && idx > last_use[ri] {
                        last_use[ri] = idx;
                    }
                });
            } else if idx >= end_inst {
                visit_op_inputs(&inst.op, |r| {
                    let ri = r as usize;
                    if ri < n {
                        live_out[ri] = true;
                    }
                });
            }
        }

        let mut em = X64Avx2Emitter::new();

        // Normalize ABI arguments into (rcx=slots, rdx=scalars, r8=consts).
        // Win64 already passes (rcx, rdx, r8) in exact order -> zero prologue instructions!
        #[cfg(not(windows))]
        {
            // SysV: rdi=slots, rsi=scalars, rdx=consts
            em.buf.extend_from_slice(&[0x48, 0x89, 0xF9]); // mov rcx, rdi
            em.buf.extend_from_slice(&[0x49, 0x89, 0xD0]); // mov r8, rdx
            em.buf.extend_from_slice(&[0x48, 0x89, 0xF2]); // mov rdx, rsi
        }

        let mut ra = RegAlloc6::new(&last_use, &live_out);

        for cur in start_inst..end_inst {
            ra.unpin_all();
            emit_op(&mut em, &mut ra, insts, cur, cur as u16, &insts[cur].op)?;
        }

        // Flush only live-out dirty registers to `slots[r]`.
        ra.flush_live_outs(&mut em);

        em.vzeroupper();
        em.buf.push(0xC3); // ret

        let page_size = 4096usize;
        let alloc_len = (em.buf.len() + page_size - 1) & !(page_size - 1);
        // SAFETY: Allocates RW memory, copies verified x86-64 AVX2 bytes, then flips to RX (W^X).
        let ptr = unsafe { alloc_rw_pages(alloc_len) };
        if ptr.is_null() {
            return None;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(em.buf.as_ptr(), ptr, em.buf.len());
            if !make_rx_pages(ptr, alloc_len) {
                free_exec_pages(ptr, alloc_len);
                return None;
            }
        }

        Some(Arc::new(Self {
            code_ptr: ptr,
            code_len: alloc_len,
            consts: em.consts,
            start_inst,
            end_inst,
        }))
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn compile_insts(
        _insts: &[DagInst],
        _root: u16,
        _start_inst: usize,
        _end_inst: usize,
    ) -> Option<Arc<Self>> {
        None
    }

    /// Executes the compiled AVX2+FMA micro-kernel on a single L1-resident 8-lane packet.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn execute_packet8(&self, slots: &mut [[f32; 8]], scalars: &[f32]) {
        type JitFn = unsafe extern "C" fn(*mut [f32; 8], *const f32, *const f32);
        // SAFETY: `self.code_ptr` points to valid `PAGE_EXECUTE_READ` x86-64 AVX2 machine code
        // honoring the exact C ABI signature and touching only volatile registers.
        let func: JitFn = unsafe { std::mem::transmute(self.code_ptr) };
        unsafe { func(slots.as_mut_ptr(), scalars.as_ptr(), self.consts.as_ptr()) };
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    pub fn execute_packet8(&self, _slots: &mut [[f32; 8]], _scalars: &[f32]) {}
}
