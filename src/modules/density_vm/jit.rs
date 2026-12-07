//! Zero-dependency native x86-64 AVX2+FMA machine-code JIT compiler for [`CompiledDag`].
//!
//! Compiles pure-arithmetic SSA register programs (Add, Mul, Min, Max, Div, Abs, Square,
//! Cube, Negate, Sqrt, Clamp, Lerp/FMA, SingleThreshold, RangeChoice) directly into
//! W^X-safe native AVX2 machine code processing 8 `f32` lanes per instruction with zero
//! interpreter dispatch loop.
//!
//! Uses only volatile caller-saved registers (`rax`, `rcx`, `rdx`, `r8`..`r11`, `ymm0`..`ymm5`)
//! so no callee-saved spills or stack frames are required on either Windows x64 or SysV x64.

use std::sync::Arc;

use super::ir::{BinaryOp, CompiledDag, DagOp, UnaryOp};

/// Compiled executable AVX2 machine-code buffer (W^X: `RW` during emission, `RX` at runtime).
pub struct JitKernel {
    #[cfg(target_arch = "x86_64")]
    code_ptr: *mut u8,
    #[cfg(target_arch = "x86_64")]
    code_len: usize,
    #[cfg(target_arch = "x86_64")]
    consts: Vec<f32>,
    /// Bitmask / list of instructions compiled into this kernel (start..end in `dag.insts`).
    pub start_inst: usize,
    pub end_inst: usize,
}

// SAFETY: `code_ptr` is immutable `PAGE_EXECUTE_READ` memory owned exclusively by `JitKernel`.
unsafe impl Send for JitKernel {}
unsafe impl Sync for JitKernel {}

#[cfg(target_arch = "x86_64")]
impl Drop for JitKernel {
    fn drop(&mut self) {
        if !self.code_ptr.is_null() && self.code_len > 0 {
            // SAFETY: `code_ptr` was allocated by `alloc_rw_pages` with length `code_len`.
            unsafe { free_exec_pages(self.code_ptr, self.code_len) };
        }
    }
}

#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn alloc_rw_pages(size: usize) -> *mut u8 {
    unsafe extern "system" {
        fn VirtualAlloc(
            lp_address: *mut u8,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut u8;
    }
    const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_COMMIT_RESERVE, PAGE_READWRITE) }
}

#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn make_rx_pages(ptr: *mut u8, size: usize) -> bool {
    unsafe extern "system" {
        fn VirtualProtect(
            lp_address: *mut u8,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
    }
    const PAGE_EXECUTE_READ: u32 = 0x20;
    let mut old = 0u32;
    unsafe { VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut old) != 0 }
}

#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn free_exec_pages(ptr: *mut u8, _size: usize) {
    unsafe extern "system" {
        fn VirtualFree(lp_address: *mut u8, dw_size: usize, dw_free_type: u32) -> i32;
    }
    const MEM_RELEASE: u32 = 0x8000;
    unsafe {
        let _ = VirtualFree(ptr, 0, MEM_RELEASE);
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
unsafe fn alloc_rw_pages(size: usize) -> *mut u8 {
    unsafe extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut u8;
    }
    const PROT_RW: i32 = 0x1 | 0x2;
    #[cfg(target_os = "macos")]
    const MAP_PRIVATE_ANON: i32 = 0x0002 | 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
    let p = unsafe { mmap(std::ptr::null_mut(), size, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
    if p as isize == -1 {
        std::ptr::null_mut()
    } else {
        p
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
unsafe fn make_rx_pages(ptr: *mut u8, size: usize) -> bool {
    unsafe extern "C" {
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }
    const PROT_RX: i32 = 0x1 | 0x4;
    unsafe { mprotect(ptr, size, PROT_RX) == 0 }
}

#[cfg(all(target_arch = "x86_64", unix))]
unsafe fn free_exec_pages(ptr: *mut u8, size: usize) {
    unsafe extern "C" {
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    unsafe {
        let _ = munmap(ptr, size);
    }
}

#[cfg(target_arch = "x86_64")]
struct X64Avx2Emitter {
    buf: Vec<u8>,
    consts: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
impl X64Avx2Emitter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
            consts: Vec::with_capacity(64),
        }
    }

    fn push_const(&mut self, v: f32) -> u32 {
        let bits = v.to_bits();
        if let Some(pos) = self.consts.iter().position(|c| c.to_bits() == bits) {
            return (pos * 4) as u32;
        }
        let off = (self.consts.len() * 4) as u32;
        self.consts.push(v);
        off
    }

    /// Emits 3-byte VEX prefix `C4 RXB.mmmmm W.vvvv.L.pp` for 256-bit AVX2/FMA (`L=1`).
    /// `r_ext`, `x_ext`, `b_ext`: true if reg/index/rm is `>= 8` (r8..r15 / ymm8..ymm15).
    #[inline]
    fn vex3(&mut self, r_ext: bool, x_ext: bool, b_ext: bool, mmmmm: u8, w: u8, vvvv: u8, l: u8, pp: u8) {
        let b1 = (if r_ext { 0 } else { 0x80 })
            | (if x_ext { 0 } else { 0x40 })
            | (if b_ext { 0 } else { 0x20 })
            | (mmmmm & 0x1F);
        let b2 = ((w & 1) << 7) | (((!vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 0x03);
        self.buf.extend_from_slice(&[0xC4, b1, b2]);
    }

    /// Computes `rax = r10 + reg_idx * r11 + rcx` (byte address of `reg[reg_idx][i..i+8]`).
    /// Register convention inside JIT loop:
    /// - `r10`: `regs_ptr` (`*mut f32`)
    /// - `r11`: `col_stride_bytes` (`size_y * 4`)
    /// - `r8`:  `consts_ptr` (`*const f32`)
    /// - `r9`:  `loop_count` (remaining 8-float chunks)
    /// - `rcx`: `elem_byte_offset` (`0, 32, 64, ...`)
    fn emit_reg_addr_to_rax(&mut self, reg_idx: u16) {
        if reg_idx == 0 {
            // lea rax, [r10 + rcx] -> 49 8D 04 0A
            self.buf.extend_from_slice(&[0x49, 0x8D, 0x04, 0x0A]);
            return;
        }
        // imul rax, r11, imm32 -> 49 69 C3 <imm32>
        self.buf.extend_from_slice(&[0x49, 0x69, 0xC3]);
        self.buf.extend_from_slice(&(reg_idx as i32).to_le_bytes());
        // add rax, r10 -> 4C 01 D0
        self.buf.extend_from_slice(&[0x4C, 0x01, 0xD0]);
        // add rax, rcx -> 48 01 C8
        self.buf.extend_from_slice(&[0x48, 0x01, 0xC8]);
    }

    /// `vmovups ymm<dst>, [rax]`
    fn vmovups_load_rax(&mut self, dst: u8) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        self.buf.extend_from_slice(&[0x10, (dst & 7) << 3]);
    }

    /// `vmovups [rax], ymm<src>`
    fn vmovups_store_rax(&mut self, src: u8) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        self.buf.extend_from_slice(&[0x11, (src & 7) << 3]);
    }

    /// `vbroadcastss ymm<dst>, dword ptr [r8 + off]`
    fn vbroadcastss_r8(&mut self, dst: u8, off: u32) {
        // VEX.256.66.0F38.W0 18 /r (r8 is b_ext = true, rm = 0)
        self.vex3(false, false, true, 2, 0, 0, 1, 1);
        self.buf.push(0x18);
        self.buf.push(0x80 | ((dst & 7) << 3)); // mod=10 (disp32), rm=0 (r8)
        self.buf.extend_from_slice(&off.to_le_bytes());
    }

    /// `v<op>ps ymm<dst>, ymm<lhs>, ymm<rhs>` (0F map, pp=0)
    fn vps_rr(&mut self, opcode: u8, dst: u8, lhs: u8, rhs: u8) {
        self.vex3(false, false, false, 1, 0, lhs, 1, 0);
        self.buf.extend_from_slice(&[opcode, 0xC0 | ((dst & 7) << 3) | (rhs & 7)]);
    }

    /// `vsqrtps ymm<dst>, ymm<src>`
    fn vsqrtps(&mut self, dst: u8, src: u8) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        self.buf.extend_from_slice(&[0x51, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `vfmadd213ps ymm<dst>, ymm<src1>, ymm<src2>` -> `dst = dst * src1 + src2`
    fn vfmadd213ps(&mut self, dst: u8, src1: u8, src2: u8) {
        // VEX.256.66.0F38.W0 A8 /r
        self.vex3(false, false, false, 2, 0, src1, 1, 1);
        self.buf.extend_from_slice(&[0xA8, 0xC0 | ((dst & 7) << 3) | (src2 & 7)]);
    }

    /// `vcmpps ymm<dst>, ymm<lhs>, ymm<rhs>, imm8`
    fn vcmpps(&mut self, dst: u8, lhs: u8, rhs: u8, pred: u8) {
        self.vex3(false, false, false, 1, 0, lhs, 1, 0);
        self.buf
            .extend_from_slice(&[0xC2, 0xC0 | ((dst & 7) << 3) | (rhs & 7), pred]);
    }

    /// `vblendvps ymm<dst>, ymm<false_src>, ymm<true_src>, ymm<mask>`
    fn vblendvps(&mut self, dst: u8, false_src: u8, true_src: u8, mask: u8) {
        // VEX.256.66.0F3A.W0 4A /r /is4
        self.vex3(false, false, false, 3, 0, false_src, 1, 1);
        self.buf
            .extend_from_slice(&[0x4A, 0xC0 | ((dst & 7) << 3) | (true_src & 7), (mask & 7) << 4]);
    }

    fn vzeroupper(&mut self) {
        self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }
}

/// Returns `true` if `op` can be compiled directly into native 8-wide AVX2+FMA machine code.
#[inline]
pub fn is_jit_supported_op(op: &DagOp) -> bool {
    match op {
        DagOp::Const(_) => true,
        DagOp::Binary { op, .. } | DagOp::BinaryConst { op, .. } => matches!(
            op,
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::Min | BinaryOp::Max | BinaryOp::Div
        ),
        DagOp::Unary { op, .. } => matches!(
            op,
            UnaryOp::Abs
                | UnaryOp::Square
                | UnaryOp::Cube
                | UnaryOp::Negate
                | UnaryOp::Sqrt
                | UnaryOp::Squeeze
                | UnaryOp::LeakyRelu
        ),
        DagOp::Clamp { .. }
        | DagOp::Lerp { .. }
        | DagOp::LerpConstFirst { .. }
        | DagOp::LerpConstSecond { .. }
        | DagOp::SingleThreshold { .. }
        | DagOp::RangeChoice { .. }
        | DagOp::RangeChoiceConst { .. } => true,
        _ => false,
    }
}

impl JitKernel {
    /// Compiles a contiguous range `start_inst..end_inst` of pure-arithmetic 3D instructions
    /// from `dag` into native x86-64 AVX2+FMA machine code.
    ///
    /// Returns `None` on non-x86_64 CPUs, CPUs without AVX2+FMA, or if any instruction in
    /// the range is not JIT-eligible.
    #[cfg(target_arch = "x86_64")]
    pub fn compile_range(
        dag: &CompiledDag,
        start_inst: usize,
        end_inst: usize,
    ) -> Option<Arc<Self>> {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
            || start_inst >= end_inst
            || end_inst > dag.insts.len()
        {
            return None;
        }
        for inst in &dag.insts[start_inst..end_inst] {
            if inst.y_invariant || !is_jit_supported_op(&inst.op) {
                return None;
            }
        }

        let mut em = X64Avx2Emitter::new();

        // Prologue: normalize ABI arguments into (r10=regs, r11=stride_bytes, r8=consts, r9=count).
        #[cfg(windows)]
        {
            // Win64: rcx=regs, rdx=stride, r8=consts, r9=count
            em.buf.extend_from_slice(&[0x49, 0x89, 0xCA]); // mov r10, rcx
            em.buf.extend_from_slice(&[0x49, 0x89, 0xD3]); // mov r11, rdx
        }
        #[cfg(not(windows))]
        {
            // SysV: rdi=regs, rsi=stride, rdx=consts, rcx=count
            em.buf.extend_from_slice(&[0x49, 0x89, 0xFA]); // mov r10, rdi
            em.buf.extend_from_slice(&[0x49, 0x89, 0xF3]); // mov r11, rsi
            em.buf.extend_from_slice(&[0x49, 0x89, 0xD0]); // mov r8, rdx
            em.buf.extend_from_slice(&[0x49, 0x89, 0xC9]); // mov r9, rcx
        }

        // test r9, r9; jz done (placeholder)
        em.buf.extend_from_slice(&[0x4D, 0x85, 0xC9]);
        em.buf.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
        let jz_done_disp = em.buf.len() - 4;

        // xor ecx, ecx  (rcx = byte offset 0, 32, 64, ...)
        em.buf.extend_from_slice(&[0x31, 0xC9]);

        let loop_top = em.buf.len();

        for (offset, inst) in dag.insts[start_inst..end_inst].iter().enumerate() {
            let dst_reg = (start_inst + offset) as u16;
            match &inst.op {
                DagOp::Const(c) => {
                    let off = em.push_const(*c);
                    em.vbroadcastss_r8(0, off);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::Binary { op, lhs, rhs } => {
                    em.emit_reg_addr_to_rax(*lhs);
                    em.vmovups_load_rax(0);
                    em.emit_reg_addr_to_rax(*rhs);
                    em.vmovups_load_rax(1);
                    let opc = match op {
                        BinaryOp::Add => 0x58,
                        BinaryOp::Mul => 0x59,
                        BinaryOp::Min => 0x5D,
                        BinaryOp::Max => 0x5F,
                        BinaryOp::Div => 0x5E,
                        _ => return None,
                    };
                    em.vps_rr(opc, 0, 0, 1);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::BinaryConst { op, src, c } => {
                    em.emit_reg_addr_to_rax(*src);
                    em.vmovups_load_rax(0);
                    let (opc, val) = match op {
                        BinaryOp::Add => (0x58, *c),
                        BinaryOp::Mul => (0x59, *c),
                        BinaryOp::Min => (0x5D, *c),
                        BinaryOp::Max => (0x5F, *c),
                        BinaryOp::Div => (0x59, 1.0 / *c),
                        _ => return None,
                    };
                    let off = em.push_const(val);
                    em.vbroadcastss_r8(1, off);
                    em.vps_rr(opc, 0, 0, 1);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::Unary { op, src, param } => {
                    em.emit_reg_addr_to_rax(*src);
                    em.vmovups_load_rax(0);
                    match op {
                        UnaryOp::Abs => {
                            let mask = em.push_const(f32::from_bits(0x7FFF_FFFF));
                            em.vbroadcastss_r8(1, mask);
                            em.vps_rr(0x54, 0, 0, 1); // vandps
                        }
                        UnaryOp::Negate => {
                            let mask = em.push_const(f32::from_bits(0x8000_0000));
                            em.vbroadcastss_r8(1, mask);
                            em.vps_rr(0x57, 0, 0, 1); // vxorps
                        }
                        UnaryOp::Square => {
                            em.vps_rr(0x59, 0, 0, 0);
                        }
                        UnaryOp::Cube => {
                            em.vps_rr(0x59, 1, 0, 0);
                            em.vps_rr(0x59, 0, 1, 0);
                        }
                        UnaryOp::Sqrt => {
                            em.vsqrtps(0, 0);
                        }
                        UnaryOp::Squeeze => {
                            let neg1 = em.push_const(-1.0);
                            let pos1 = em.push_const(1.0);
                            let half = em.push_const(0.5);
                            let neg_inv24 = em.push_const(-1.0 / 24.0);
                            em.vbroadcastss_r8(1, neg1);
                            em.vps_rr(0x5F, 0, 0, 1); // vmaxps
                            em.vbroadcastss_r8(1, pos1);
                            em.vps_rr(0x5D, 0, 0, 1); // vminps -> ymm0 = c
                            em.vps_rr(0x59, 1, 0, 0); // ymm1 = c^2
                            em.vps_rr(0x59, 1, 1, 0); // ymm1 = c^3
                            em.vbroadcastss_r8(2, half);
                            em.vps_rr(0x59, 0, 0, 2); // ymm0 = 0.5*c
                            em.vbroadcastss_r8(2, neg_inv24);
                            em.vfmadd213ps(1, 2, 0); // ymm1 = c^3 * (-1/24) + 0.5*c
                            em.emit_reg_addr_to_rax(dst_reg);
                            em.vmovups_store_rax(1);
                            continue;
                        }
                        UnaryOp::LeakyRelu => {
                            let zero = em.push_const(0.0);
                            let slope = em.push_const(*param);
                            em.vbroadcastss_r8(1, zero);
                            em.vbroadcastss_r8(2, slope);
                            em.vps_rr(0x59, 3, 0, 2); // ymm3 = x * param
                            em.vcmpps(4, 0, 1, 14); // GT_OQ: x > 0.0
                            em.vblendvps(0, 3, 0, 4);
                        }
                        _ => return None,
                    }
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::Clamp { src, min, max } => {
                    em.emit_reg_addr_to_rax(*src);
                    em.vmovups_load_rax(0);
                    let lo = em.push_const(*min);
                    let hi = em.push_const(*max);
                    em.vbroadcastss_r8(1, lo);
                    em.vps_rr(0x5F, 0, 0, 1); // vmaxps
                    em.vbroadcastss_r8(1, hi);
                    em.vps_rr(0x5D, 0, 0, 1); // vminps
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::Lerp {
                    alpha,
                    first,
                    second,
                } => {
                    em.emit_reg_addr_to_rax(*alpha);
                    em.vmovups_load_rax(0);
                    em.emit_reg_addr_to_rax(*first);
                    em.vmovups_load_rax(1);
                    em.emit_reg_addr_to_rax(*second);
                    em.vmovups_load_rax(2);
                    em.vps_rr(0x5C, 2, 2, 1); // ymm2 = second - first
                    em.vfmadd213ps(0, 2, 1); // ymm0 = alpha * (second - first) + first
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::LerpConstFirst {
                    alpha,
                    first,
                    second,
                } => {
                    em.emit_reg_addr_to_rax(*alpha);
                    em.vmovups_load_rax(0);
                    let f_off = em.push_const(*first);
                    em.vbroadcastss_r8(1, f_off);
                    em.emit_reg_addr_to_rax(*second);
                    em.vmovups_load_rax(2);
                    em.vps_rr(0x5C, 2, 2, 1);
                    em.vfmadd213ps(0, 2, 1);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::LerpConstSecond {
                    alpha,
                    first,
                    second,
                } => {
                    em.emit_reg_addr_to_rax(*alpha);
                    em.vmovups_load_rax(0);
                    em.emit_reg_addr_to_rax(*first);
                    em.vmovups_load_rax(1);
                    let s_off = em.push_const(*second);
                    em.vbroadcastss_r8(2, s_off);
                    em.vps_rr(0x5C, 2, 2, 1);
                    em.vfmadd213ps(0, 2, 1);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::SingleThreshold {
                    input,
                    threshold,
                    if_below,
                    if_above,
                } => {
                    em.emit_reg_addr_to_rax(*input);
                    em.vmovups_load_rax(0);
                    let th = em.push_const(*threshold);
                    em.vbroadcastss_r8(1, th);
                    em.vcmpps(4, 0, 1, 1); // LT_OS: input < threshold
                    em.emit_reg_addr_to_rax(*if_above);
                    em.vmovups_load_rax(2);
                    em.emit_reg_addr_to_rax(*if_below);
                    em.vmovups_load_rax(3);
                    em.vblendvps(0, 2, 3, 4);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::RangeChoice {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                } => {
                    em.emit_reg_addr_to_rax(*input);
                    em.vmovups_load_rax(0);
                    let lo = em.push_const(*min_inc);
                    let hi = em.push_const(*max_exc);
                    em.vbroadcastss_r8(1, lo);
                    em.vcmpps(4, 0, 1, 13); // GE_OS: input >= min_inc
                    em.vbroadcastss_r8(1, hi);
                    em.vcmpps(5, 0, 1, 1); // LT_OS: input < max_exc
                    em.vps_rr(0x54, 4, 4, 5); // vandps: in_range mask
                    em.emit_reg_addr_to_rax(*out_range);
                    em.vmovups_load_rax(2);
                    em.emit_reg_addr_to_rax(*in_range);
                    em.vmovups_load_rax(3);
                    em.vblendvps(0, 2, 3, 4);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                DagOp::RangeChoiceConst {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                } => {
                    em.emit_reg_addr_to_rax(*input);
                    em.vmovups_load_rax(0);
                    let lo = em.push_const(*min_inc);
                    let hi = em.push_const(*max_exc);
                    em.vbroadcastss_r8(1, lo);
                    em.vcmpps(4, 0, 1, 13);
                    em.vbroadcastss_r8(1, hi);
                    em.vcmpps(5, 0, 1, 1);
                    em.vps_rr(0x54, 4, 4, 5);
                    let out_c = em.push_const(*out_range);
                    let in_c = em.push_const(*in_range);
                    em.vbroadcastss_r8(2, out_c);
                    em.vbroadcastss_r8(3, in_c);
                    em.vblendvps(0, 2, 3, 4);
                    em.emit_reg_addr_to_rax(dst_reg);
                    em.vmovups_store_rax(0);
                }
                _ => return None,
            }
        }

        // add rcx, 32 -> 48 83 C1 20
        em.buf.extend_from_slice(&[0x48, 0x83, 0xC1, 0x20]);
        // dec r9 -> 49 FF C9
        em.buf.extend_from_slice(&[0x49, 0xFF, 0xC9]);
        // jnz loop_top -> 0F 85 <rel32>
        em.buf.extend_from_slice(&[0x0F, 0x85]);
        let rel = (loop_top as isize) - ((em.buf.len() + 4) as isize);
        em.buf.extend_from_slice(&(rel as i32).to_le_bytes());

        // done:
        let done_pos = em.buf.len();
        let jz_rel = (done_pos as isize) - ((jz_done_disp + 4) as isize);
        em.buf[jz_done_disp..jz_done_disp + 4].copy_from_slice(&(jz_rel as i32).to_le_bytes());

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
    pub fn compile_range(
        _dag: &CompiledDag,
        _start_inst: usize,
        _end_inst: usize,
    ) -> Option<Arc<Self>> {
        None
    }

    /// Executes the compiled AVX2 kernel over `chunks8 * 8` floats of the column register file.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn execute_chunks8(&self, regs: &mut [f32], col_stride_elems: usize, chunks8: usize) {
        if chunks8 == 0 {
            return;
        }
        type JitFn = unsafe extern "C" fn(*mut f32, usize, *const f32, usize);
        // SAFETY: `self.code_ptr` points to valid `PAGE_EXECUTE_READ` x86-64 AVX2 machine code
        // honoring the exact C ABI signature and touching only volatile registers.
        let func: JitFn = unsafe { std::mem::transmute(self.code_ptr) };
        let stride_bytes = col_stride_elems * std::mem::size_of::<f32>();
        unsafe { func(regs.as_mut_ptr(), stride_bytes, self.consts.as_ptr(), chunks8) };
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    pub fn execute_chunks8(&self, _regs: &mut [f32], _col_stride_elems: usize, _chunks8: usize) {}
}
