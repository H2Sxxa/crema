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

use super::ir::{BinaryOp, CompiledDag, CompiledSpline, DagInst, DagOp, UnaryOp};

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

#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn alloc_rw_pages(size: usize) -> *mut u8 {
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
    }
    const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_COMMIT_RESERVE, PAGE_READWRITE) }
}

#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn make_rx_pages(ptr: *mut u8, size: usize) -> bool {
    unsafe extern "system" {
        fn VirtualProtect(addr: *mut u8, size: usize, new_protect: u32, old_protect: *mut u32) -> i32;
        fn FlushInstructionCache(process: isize, base: *const u8, size: usize) -> i32;
    }
    const PAGE_EXECUTE_READ: u32 = 0x20;
    let mut old = 0u32;
    let ok = unsafe { VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &mut old) != 0 };
    if ok {
        unsafe {
            let _ = FlushInstructionCache(-1isize, ptr, size);
        }
    }
    ok
}

#[cfg(all(target_arch = "x86_64", windows))]
unsafe fn free_exec_pages(ptr: *mut u8, _size: usize) {
    unsafe extern "system" {
        fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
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
    const PROT_RW: i32 = 1 | 2;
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
    const PROT_RX: i32 = 1 | 4;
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
            buf: Vec::with_capacity(512),
            consts: Vec::with_capacity(32),
        }
    }

    fn push_const(&mut self, val: f32) -> u32 {
        let bits = val.to_bits();
        for (i, c) in self.consts.iter().enumerate() {
            if c.to_bits() == bits {
                return (i as u32) * 4;
            }
        }
        let idx = self.consts.len() as u32;
        self.consts.push(val);
        idx * 4
    }

    /// Emits 3-byte VEX prefix `C4 RXB.mmmmm W.vvvv.L.pp` for 256-bit AVX2/FMA (`L=1`).
    #[inline]
    fn vex3(&mut self, r_ext: bool, x_ext: bool, b_ext: bool, mmmmm: u8, w: u8, vvvv: u8, l: u8, pp: u8) {
        let b1 = (if r_ext { 0 } else { 0x80 })
            | (if x_ext { 0 } else { 0x40 })
            | (if b_ext { 0 } else { 0x20 })
            | (mmmmm & 0x1F);
        let b2 = ((w & 1) << 7) | (((!vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 0x03);
        self.buf.extend_from_slice(&[0xC4, b1, b2]);
    }

    /// `vmovups ymm<dst>, [rcx + off]` (`slots[reg]`, 32 bytes per slot)
    fn vmovups_load_rcx(&mut self, dst: u8, off: u32) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        if off == 0 {
            self.buf.extend_from_slice(&[0x10, 0x01 | ((dst & 7) << 3)]);
        } else {
            self.buf.extend_from_slice(&[0x10, 0x81 | ((dst & 7) << 3)]);
            self.buf.extend_from_slice(&off.to_le_bytes());
        }
    }

    /// `vmovups [rcx + off], ymm<src>` (`slots[reg]`, 32 bytes per slot)
    fn vmovups_store_rcx(&mut self, src: u8, off: u32) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        if off == 0 {
            self.buf.extend_from_slice(&[0x11, 0x01 | ((src & 7) << 3)]);
        } else {
            self.buf.extend_from_slice(&[0x11, 0x81 | ((src & 7) << 3)]);
            self.buf.extend_from_slice(&off.to_le_bytes());
        }
    }

    /// `vbroadcastss ymm<dst>, dword ptr [r8 + off]` (constant pool)
    fn vbroadcastss_r8(&mut self, dst: u8, off: u32) {
        self.vex3(false, false, true, 2, 0, 0, 1, 1);
        self.buf.push(0x18);
        self.buf.push(0x80 | ((dst & 7) << 3));
        self.buf.extend_from_slice(&off.to_le_bytes());
    }

    /// `vbroadcastss ymm<dst>, dword ptr [rdx + off]` (hoisted 2D scalar from `scalars[reg]`)
    fn vbroadcastss_rdx(&mut self, dst: u8, off: u32) {
        self.vex3(false, false, false, 2, 0, 0, 1, 1);
        self.buf.push(0x18);
        self.buf.push(0x82 | ((dst & 7) << 3));
        self.buf.extend_from_slice(&off.to_le_bytes());
    }

    /// `v<op>ps ymm<dst>, ymm<lhs>, ymm<rhs>` (0F map, pp=0)
    fn vps_rr(&mut self, opcode: u8, dst: u8, lhs: u8, rhs: u8) {
        self.vex3(false, false, false, 1, 0, lhs, 1, 0);
        self.buf
            .extend_from_slice(&[opcode, 0xC0 | ((dst & 7) << 3) | (rhs & 7)]);
    }

    /// `vsqrtps ymm<dst>, ymm<src>`
    fn vsqrtps(&mut self, dst: u8, src: u8) {
        self.vex3(false, false, false, 1, 0, 0, 1, 0);
        self.buf
            .extend_from_slice(&[0x51, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// `vfmadd213ps ymm<dst>, ymm<src1>, ymm<src2>` -> `dst = dst * src1 + src2`
    fn vfmadd213ps(&mut self, dst: u8, src1: u8, src2: u8) {
        self.vex3(false, false, false, 2, 0, src1, 1, 1);
        self.buf
            .extend_from_slice(&[0xA8, 0xC0 | ((dst & 7) << 3) | (src2 & 7)]);
    }

    /// `vcmpps ymm<dst>, ymm<lhs>, ymm<rhs>, imm8`
    fn vcmpps(&mut self, dst: u8, lhs: u8, rhs: u8, pred: u8) {
        self.vex3(false, false, false, 1, 0, lhs, 1, 0);
        self.buf
            .extend_from_slice(&[0xC2, 0xC0 | ((dst & 7) << 3) | (rhs & 7), pred]);
    }

    /// `vblendvps ymm<dst>, ymm<false_src>, ymm<true_src>, ymm<mask>`
    fn vblendvps(&mut self, dst: u8, false_src: u8, true_src: u8, mask: u8) {
        self.vex3(false, false, false, 3, 0, false_src, 1, 1);
        self.buf
            .extend_from_slice(&[0x4A, 0xC0 | ((dst & 7) << 3) | (true_src & 7), (mask & 7) << 4]);
    }

    fn vzeroupper(&mut self) {
        self.buf.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }
}

/// Local 6-register (`ymm0`–`ymm5`) allocator keeping SSA intermediates off memory.
///
/// Only volatile registers are used (100% Win64 and SysV ABI safe without callee-save spills).
#[cfg(target_arch = "x86_64")]
struct RegAlloc6<'a> {
    owner: [Option<u16>; 6],
    dirty: [bool; 6],
    pinned: [bool; 6],
    last_use: &'a [usize],
    live_out: &'a [bool],
}

#[cfg(target_arch = "x86_64")]
impl<'a> RegAlloc6<'a> {
    fn new(last_use: &'a [usize], live_out: &'a [bool]) -> Self {
        Self {
            owner: [None; 6],
            dirty: [false; 6],
            pinned: [false; 6],
            last_use,
            live_out,
        }
    }

    fn unpin_all(&mut self) {
        self.pinned = [false; 6];
    }

    fn evict_one(&mut self, em: &mut X64Avx2Emitter, cur_inst: usize) -> u8 {
        // 1. Free slot
        for y in 0..6 {
            if !self.pinned[y] && self.owner[y].is_none() {
                return y as u8;
            }
        }
        // 2. Dead intermediate (past last use and not live-out)
        for y in 0..6 {
            if !self.pinned[y]
                && let Some(r) = self.owner[y]
            {
                let ri = r as usize;
                if self.last_use[ri] < cur_inst && !self.live_out[ri] {
                    self.owner[y] = None;
                    self.dirty[y] = false;
                    return y as u8;
                }
            }
        }
        // 3. Clean slot (already in memory or 2D scalar)
        for y in 0..6 {
            if !self.pinned[y] && !self.dirty[y] {
                self.owner[y] = None;
                return y as u8;
            }
        }
        // 4. Spill oldest dirty unpinned slot to `slots[r]`
        for y in 0..6 {
            if !self.pinned[y] {
                if let Some(r) = self.owner[y] {
                    em.vmovups_store_rcx(y as u8, (r as u32) * 32);
                }
                self.owner[y] = None;
                self.dirty[y] = false;
                return y as u8;
            }
        }
        unreachable!("RegAlloc6: all 6 YMM registers pinned simultaneously")
    }

    fn load(&mut self, em: &mut X64Avx2Emitter, insts: &[DagInst], reg: u16, cur_inst: usize) -> u8 {
        for y in 0..6 {
            if self.owner[y] == Some(reg) {
                self.pinned[y] = true;
                return y as u8;
            }
        }
        let y = self.evict_one(em, cur_inst) as usize;
        if insts[reg as usize].y_invariant {
            em.vbroadcastss_rdx(y as u8, (reg as u32) * 4);
        } else {
            em.vmovups_load_rcx(y as u8, (reg as u32) * 32);
        }
        self.owner[y] = Some(reg);
        self.dirty[y] = false;
        self.pinned[y] = true;
        y as u8
    }

    fn alloc_temp(&mut self, em: &mut X64Avx2Emitter, cur_inst: usize) -> u8 {
        let y = self.evict_one(em, cur_inst) as usize;
        self.owner[y] = None;
        self.dirty[y] = false;
        self.pinned[y] = true;
        y as u8
    }

    fn bind_dst(&mut self, y: u8, dst_reg: u16) {
        for slot in &mut self.owner {
            if *slot == Some(dst_reg) {
                *slot = None;
            }
        }
        let yi = y as usize;
        self.owner[yi] = Some(dst_reg);
        self.dirty[yi] = true;
    }

    fn flush_live_outs(&mut self, em: &mut X64Avx2Emitter) {
        for y in 0..6 {
            if self.dirty[y]
                && let Some(r) = self.owner[y]
                && self.live_out[r as usize]
            {
                em.vmovups_store_rcx(y as u8, (r as u32) * 32);
                self.dirty[y] = false;
            }
        }
    }
}

/// Calls `f(reg)` for every SSA source register read by `op`.
fn visit_op_inputs(op: &DagOp, mut f: impl FnMut(u16)) {
    fn visit_spline(sp: &CompiledSpline, f: &mut impl FnMut(u16)) {
        if let CompiledSpline::Multipoint {
            coord_reg, values, ..
        } = sp
        {
            f(*coord_reg);
            for v in values {
                visit_spline(v, f);
            }
        }
    }

    match op {
        DagOp::Const(_)
        | DagOp::GradientClamped { .. }
        | DagOp::Noise { .. }
        | DagOp::Interpolated { .. }
        | DagOp::Slice { .. }
        | DagOp::ShiftBNoise { .. }
        | DagOp::DistanceToPoint { .. }
        | DagOp::EndIsland { .. } => {}
        DagOp::ShiftedXzNoise {
            shift_x, shift_z, ..
        } => {
            f(*shift_x);
            f(*shift_z);
        }
        DagOp::ShiftedXyzNoise {
            shift_x,
            shift_y,
            shift_z,
            ..
        } => {
            f(*shift_x);
            f(*shift_y);
            f(*shift_z);
        }
        DagOp::Unary { src, .. }
        | DagOp::BinaryConst { src, .. }
        | DagOp::Clamp { src, .. }
        | DagOp::RangeChoiceConst { input: src, .. }
        | DagOp::PowConstBase { exp: src, .. }
        | DagOp::PowConstExp { base: src, .. } => f(*src),
        DagOp::Binary { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        DagOp::Lerp {
            alpha,
            first,
            second,
        } => {
            f(*alpha);
            f(*first);
            f(*second);
        }
        DagOp::LerpConstFirst { alpha, second, .. } => {
            f(*alpha);
            f(*second);
        }
        DagOp::LerpConstSecond { alpha, first, .. } => {
            f(*alpha);
            f(*first);
        }
        DagOp::SingleThreshold {
            input,
            if_below,
            if_above,
            ..
        } => {
            f(*input);
            f(*if_below);
            f(*if_above);
        }
        DagOp::RangeChoice {
            input,
            in_range,
            out_range,
            ..
        } => {
            f(*input);
            f(*in_range);
            f(*out_range);
        }
        DagOp::IntervalSelect {
            input, samplers, ..
        } => {
            f(*input);
            for &s in samplers {
                f(s);
            }
        }
        DagOp::Spline(sp) => visit_spline(sp, &mut f),
        DagOp::Round {
            input, multiple, ..
        } => {
            f(*input);
            f(*multiple);
        }
        DagOp::FindTopSurface { upper, .. } => f(*upper),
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
                | UnaryOp::Reciprocal
                | UnaryOp::Sign
                | UnaryOp::Squeeze
                | UnaryOp::LeakyRelu
        ),
        DagOp::Clamp { .. }
        | DagOp::Lerp { .. }
        | DagOp::LerpConstFirst { .. }
        | DagOp::LerpConstSecond { .. }
        | DagOp::SingleThreshold { .. }
        | DagOp::RangeChoice { .. }
        | DagOp::RangeChoiceConst { .. }
        | DagOp::IntervalSelect { .. } => true,
        DagOp::PowConstExp { exp, .. } => pow_const_exp_supported(*exp),
        _ => false,
    }
}

#[inline]
fn pow_const_exp_supported(exp: f64) -> bool {
    matches!(exp, 0.0 | 0.5 | 2.0 | 3.0 | -1.0 | -2.0)
}

/// Emits the value of `x.powf(exp)` for exponents that reduce to exact AVX2
/// multiply/divide/sqrt sequences. `x` is already resident in a YMM register.
#[cfg(target_arch = "x86_64")]
fn emit_pow_const_exp(
    em: &mut X64Avx2Emitter,
    ra: &mut RegAlloc6<'_>,
    insts: &[DagInst],
    src: u16,
    exp: f64,
    cur: usize,
) -> Option<u8> {
    let y_s = ra.load(em, insts, src, cur);
    match exp {
        0.0 => {
            let off = em.push_const(1.0);
            let dst = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(dst, off);
            Some(dst)
        }
        0.5 => {
            let dst = ra.alloc_temp(em, cur);
            em.vsqrtps(dst, y_s);
            Some(dst)
        }
        2.0 => {
            let dst = ra.alloc_temp(em, cur);
            em.vps_rr(0x59, dst, y_s, y_s);
            Some(dst)
        }
        3.0 => {
            let dst = ra.alloc_temp(em, cur);
            em.vps_rr(0x59, dst, y_s, y_s);
            em.vps_rr(0x59, dst, dst, y_s);
            Some(dst)
        }
        -1.0 => {
            let one = em.push_const(1.0);
            let dst = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(dst, one);
            em.vps_rr(0x5E, dst, dst, y_s);
            Some(dst)
        }
        -2.0 => {
            let one = em.push_const(1.0);
            let y_one = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(y_one, one);
            let dst = ra.alloc_temp(em, cur);
            em.vps_rr(0x59, dst, y_s, y_s);
            em.vps_rr(0x5E, dst, y_one, dst);
            Some(dst)
        }
        _ => None,
    }
}

#[inline]
fn is_jit_eligible_inst(inst: &DagInst) -> bool {
    !inst.y_invariant && is_jit_supported_op(&inst.op)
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
            let inst = &insts[cur];
            let dst_reg = cur as u16;
            ra.unpin_all();

            match &inst.op {
                DagOp::Const(c) => {
                    let off = em.push_const(*c);
                    let dst = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(dst, off);
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::Binary { op, lhs, rhs } => {
                    let y_l = ra.load(&mut em, insts, *lhs, cur);
                    let y_r = ra.load(&mut em, insts, *rhs, cur);
                    let dst = ra.alloc_temp(&mut em, cur);
                    let opc = match op {
                        BinaryOp::Add => 0x58,
                        BinaryOp::Mul => 0x59,
                        BinaryOp::Min => 0x5D,
                        BinaryOp::Max => 0x5F,
                        BinaryOp::Div => 0x5E,
                        _ => return None,
                    };
                    em.vps_rr(opc, dst, y_l, y_r);
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::BinaryConst { op, src, c } => {
                    let y_s = ra.load(&mut em, insts, *src, cur);
                    let (opc, val) = match op {
                        BinaryOp::Add => (0x58, *c),
                        BinaryOp::Mul => (0x59, *c),
                        BinaryOp::Min => (0x5D, *c),
                        BinaryOp::Max => (0x5F, *c),
                        BinaryOp::Div => (0x59, 1.0 / *c),
                        _ => return None,
                    };
                    let off = em.push_const(val);
                    let y_c = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(y_c, off);
                    em.vps_rr(opc, y_c, y_s, y_c);
                    ra.bind_dst(y_c, dst_reg);
                }
                DagOp::Unary { op, src, param } => {
                    let y_s = ra.load(&mut em, insts, *src, cur);
                    match op {
                        UnaryOp::Abs => {
                            let mask = em.push_const(f32::from_bits(0x7FFF_FFFF));
                            let dst = ra.alloc_temp(&mut em, cur);
                            em.vbroadcastss_r8(dst, mask);
                            em.vps_rr(0x54, dst, y_s, dst);
                            ra.bind_dst(dst, dst_reg);
                        }
                        UnaryOp::Negate => {
                            let mask = em.push_const(f32::from_bits(0x8000_0000));
                            let dst = ra.alloc_temp(&mut em, cur);
                            em.vbroadcastss_r8(dst, mask);
                            em.vps_rr(0x57, dst, y_s, dst);
                            ra.bind_dst(dst, dst_reg);
                        }
                        UnaryOp::Square => {
                            let dst = ra.alloc_temp(&mut em, cur);
                            em.vps_rr(0x59, dst, y_s, y_s);
                            ra.bind_dst(dst, dst_reg);
                        }
                        UnaryOp::Cube => {
                            let dst = ra.alloc_temp(&mut em, cur);
                            em.vps_rr(0x59, dst, y_s, y_s);
                            em.vps_rr(0x59, dst, dst, y_s);
                            ra.bind_dst(dst, dst_reg);
                        }
                        UnaryOp::Sqrt => {
                            let dst = ra.alloc_temp(&mut em, cur);
                            em.vsqrtps(dst, y_s);
                            ra.bind_dst(dst, dst_reg);
                        }
                        UnaryOp::Reciprocal => {
                            let one = em.push_const(1.0);
                            let dst = ra.alloc_temp(&mut em, cur);
                            em.vbroadcastss_r8(dst, one);
                            em.vps_rr(0x5E, dst, dst, y_s);
                            ra.bind_dst(dst, dst_reg);
                        }
                        UnaryOp::Sign => {
                            let zero = em.push_const(0.0);
                            let y_zero = ra.alloc_temp(&mut em, cur);
                            em.vbroadcastss_r8(y_zero, zero);
                            let y_pos = ra.alloc_temp(&mut em, cur);
                            em.vcmpps(y_pos, y_s, y_zero, 14); // GT_OS: x > 0
                            let y_neg = ra.alloc_temp(&mut em, cur);
                            em.vcmpps(y_neg, y_s, y_zero, 1); // LT_OS: x < 0
                            let one = em.push_const(1.0);
                            let y_one = ra.alloc_temp(&mut em, cur);
                            em.vbroadcastss_r8(y_one, one);
                            em.vps_rr(0x54, y_pos, y_pos, y_one); // mask & 1.0
                            em.vps_rr(0x54, y_neg, y_neg, y_one); // mask & 1.0
                            em.vps_rr(0x5C, y_zero, y_pos, y_neg); // pos - neg
                            ra.bind_dst(y_zero, dst_reg);
                        }
                        UnaryOp::Squeeze => {
                            let neg1 = em.push_const(-1.0);
                            let pos1 = em.push_const(1.0);
                            let half = em.push_const(0.5);
                            let neg_inv24 = em.push_const(-1.0 / 24.0);
                            let y_c = ra.alloc_temp(&mut em, cur);
                            let y_t = ra.alloc_temp(&mut em, cur);
                            let y_c3 = ra.alloc_temp(&mut em, cur);
                            em.vbroadcastss_r8(y_t, neg1);
                            em.vps_rr(0x5F, y_c, y_s, y_t); // vmaxps
                            em.vbroadcastss_r8(y_t, pos1);
                            em.vps_rr(0x5D, y_c, y_c, y_t); // vminps -> c
                            em.vps_rr(0x59, y_c3, y_c, y_c); // c^2
                            em.vps_rr(0x59, y_c3, y_c3, y_c); // c^3
                            em.vbroadcastss_r8(y_t, half);
                            em.vps_rr(0x59, y_c, y_c, y_t); // 0.5*c
                            em.vbroadcastss_r8(y_t, neg_inv24);
                            em.vfmadd213ps(y_c3, y_t, y_c); // c^3 * (-1/24) + 0.5*c
                            ra.bind_dst(y_c3, dst_reg);
                        }
                        UnaryOp::LeakyRelu => {
                            let zero = em.push_const(0.0);
                            let slope = em.push_const(*param);
                            let y_z = ra.alloc_temp(&mut em, cur);
                            let y_sc = ra.alloc_temp(&mut em, cur);
                            let y_m = ra.alloc_temp(&mut em, cur);
                            em.vbroadcastss_r8(y_z, zero);
                            em.vbroadcastss_r8(y_sc, slope);
                            em.vps_rr(0x59, y_sc, y_s, y_sc); // x * param
                            em.vcmpps(y_m, y_s, y_z, 14); // GT_OQ: x > 0
                            em.vblendvps(y_sc, y_sc, y_s, y_m);
                            ra.bind_dst(y_sc, dst_reg);
                        }
                        _ => return None,
                    }
                }
                DagOp::Clamp { src, min, max } => {
                    let y_s = ra.load(&mut em, insts, *src, cur);
                    let lo = em.push_const(*min);
                    let hi = em.push_const(*max);
                    let y_t = ra.alloc_temp(&mut em, cur);
                    let dst = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(y_t, lo);
                    em.vps_rr(0x5F, dst, y_s, y_t);
                    em.vbroadcastss_r8(y_t, hi);
                    em.vps_rr(0x5D, dst, dst, y_t);
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::Lerp {
                    alpha,
                    first,
                    second,
                } => {
                    let y_a = ra.load(&mut em, insts, *alpha, cur);
                    let y_f = ra.load(&mut em, insts, *first, cur);
                    let y_s = ra.load(&mut em, insts, *second, cur);
                    let dst = ra.alloc_temp(&mut em, cur);
                    em.vps_rr(0x5C, dst, y_s, y_f); // dst = second - first
                    em.vfmadd213ps(dst, y_a, y_f); // dst = (second - first) * alpha + first
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::LerpConstFirst {
                    alpha,
                    first,
                    second,
                } => {
                    let y_a = ra.load(&mut em, insts, *alpha, cur);
                    let y_s = ra.load(&mut em, insts, *second, cur);
                    let f_off = em.push_const(*first);
                    let y_f = ra.alloc_temp(&mut em, cur);
                    let dst = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(y_f, f_off);
                    em.vps_rr(0x5C, dst, y_s, y_f);
                    em.vfmadd213ps(dst, y_a, y_f);
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::LerpConstSecond {
                    alpha,
                    first,
                    second,
                } => {
                    let y_a = ra.load(&mut em, insts, *alpha, cur);
                    let y_f = ra.load(&mut em, insts, *first, cur);
                    let s_off = em.push_const(*second);
                    let dst = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(dst, s_off);
                    em.vps_rr(0x5C, dst, dst, y_f);
                    em.vfmadd213ps(dst, y_a, y_f);
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::SingleThreshold {
                    input,
                    threshold,
                    if_below,
                    if_above,
                } => {
                    let y_in = ra.load(&mut em, insts, *input, cur);
                    let th = em.push_const(*threshold);
                    let y_mask = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(y_mask, th);
                    em.vcmpps(y_mask, y_in, y_mask, 1); // LT_OS: input < threshold
                    ra.pinned[y_in as usize] = false;
                    let y_abv = ra.load(&mut em, insts, *if_above, cur);
                    let y_blw = ra.load(&mut em, insts, *if_below, cur);
                    let dst = ra.alloc_temp(&mut em, cur);
                    em.vblendvps(dst, y_abv, y_blw, y_mask);
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::RangeChoice {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                } => {
                    let y_in = ra.load(&mut em, insts, *input, cur);
                    let lo = em.push_const(*min_inc);
                    let hi = em.push_const(*max_exc);
                    let y_m1 = ra.alloc_temp(&mut em, cur);
                    let y_m2 = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(y_m1, lo);
                    em.vcmpps(y_m1, y_in, y_m1, 13); // GE_OS: input >= min_inc
                    em.vbroadcastss_r8(y_m2, hi);
                    em.vcmpps(y_m2, y_in, y_m2, 1); // LT_OS: input < max_exc
                    em.vps_rr(0x54, y_m1, y_m1, y_m2); // vandps -> in_range mask in y_m1
                    ra.pinned[y_in as usize] = false;
                    ra.pinned[y_m2 as usize] = false;
                    let y_out = ra.load(&mut em, insts, *out_range, cur);
                    let y_inr = ra.load(&mut em, insts, *in_range, cur);
                    let dst = ra.alloc_temp(&mut em, cur);
                    em.vblendvps(dst, y_out, y_inr, y_m1);
                    ra.bind_dst(dst, dst_reg);
                }
                DagOp::RangeChoiceConst {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                } => {
                    let y_in = ra.load(&mut em, insts, *input, cur);
                    let lo = em.push_const(*min_inc);
                    let hi = em.push_const(*max_exc);
                    let y_m1 = ra.alloc_temp(&mut em, cur);
                    let y_m2 = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(y_m1, lo);
                    em.vcmpps(y_m1, y_in, y_m1, 13);
                    em.vbroadcastss_r8(y_m2, hi);
                    em.vcmpps(y_m2, y_in, y_m2, 1);
                    em.vps_rr(0x54, y_m1, y_m1, y_m2);
                    ra.pinned[y_in as usize] = false;
                    let out_c = em.push_const(*out_range);
                    let in_c = em.push_const(*in_range);
                    let y_out = ra.alloc_temp(&mut em, cur);
                    em.vbroadcastss_r8(y_out, out_c);
                    em.vbroadcastss_r8(y_m2, in_c);
                    em.vblendvps(y_out, y_out, y_m2, y_m1);
                    ra.bind_dst(y_out, dst_reg);
                }
                DagOp::IntervalSelect {
                    input,
                    thresholds,
                    samplers,
                } => {
                    if samplers.is_empty() {
                        return None;
                    }
                    let y_in = ra.load(&mut em, insts, *input, cur);
                    let mut y_out = ra.load(&mut em, insts, samplers[0], cur);
                    for (idx, &threshold) in thresholds.iter().enumerate() {
                        let next = *samplers.get(idx + 1)?;
                        let th = em.push_const(threshold);
                        let y_mask = ra.alloc_temp(&mut em, cur);
                        em.vbroadcastss_r8(y_mask, th);
                        em.vcmpps(y_mask, y_in, y_mask, 1); // LT_OS: input < threshold
                        let y_next = ra.load(&mut em, insts, next, cur);
                        let y_cur = y_out;
                        y_out = ra.alloc_temp(&mut em, cur);
                        em.vblendvps(y_out, y_next, y_cur, y_mask);
                        ra.pinned[y_mask as usize] = false;
                        ra.pinned[y_next as usize] = false;
                        ra.pinned[y_cur as usize] = false;
                    }
                    ra.pinned[y_in as usize] = false;
                    ra.bind_dst(y_out, dst_reg);
                }
                DagOp::PowConstExp { base, exp } => {
                    let dst = emit_pow_const_exp(&mut em, &mut ra, insts, *base, *exp, cur)?;
                    ra.bind_dst(dst, dst_reg);
                }
                _ => return None,
            }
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
