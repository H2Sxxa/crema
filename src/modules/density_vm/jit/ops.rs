use super::super::ir::{BinaryOp, CompiledSpline, DagInst, DagOp, UnaryOp};

#[cfg(target_arch = "x86_64")]
use super::emitter::X64Avx2Emitter;
#[cfg(target_arch = "x86_64")]
use super::regalloc::RegAlloc6;

/// Calls `f(reg)` for every SSA source register read by `op`.
pub(crate) fn visit_op_inputs(op: &DagOp, mut f: impl FnMut(u16)) {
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
        | DagOp::Upscaled { .. }
        | DagOp::Slice { .. }
        | DagOp::ShiftBNoise { .. }
        | DagOp::DistanceToPoint { .. }
        | DagOp::Beardifier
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

/// Calls `f(reg)` for every mutable SSA source register read by `op`.
pub(crate) fn visit_op_inputs_mut(op: &mut DagOp, mut f: impl FnMut(&mut u16)) {
    fn visit_spline(sp: &mut CompiledSpline, f: &mut impl FnMut(&mut u16)) {
        if let CompiledSpline::Multipoint {
            coord_reg, values, ..
        } = sp
        {
            f(coord_reg);
            for value in values {
                visit_spline(value, f);
            }
        }
    }

    match op {
        DagOp::Const(_)
        | DagOp::GradientClamped { .. }
        | DagOp::Noise { .. }
        | DagOp::Interpolated { .. }
        | DagOp::Upscaled { .. }
        | DagOp::Slice { .. }
        | DagOp::ShiftBNoise { .. }
        | DagOp::DistanceToPoint { .. }
        | DagOp::Beardifier
        | DagOp::EndIsland { .. } => {}
        DagOp::ShiftedXzNoise {
            shift_x, shift_z, ..
        } => {
            f(shift_x);
            f(shift_z);
        }
        DagOp::ShiftedXyzNoise {
            shift_x,
            shift_y,
            shift_z,
            ..
        } => {
            f(shift_x);
            f(shift_y);
            f(shift_z);
        }
        DagOp::Unary { src, .. }
        | DagOp::BinaryConst { src, .. }
        | DagOp::Clamp { src, .. }
        | DagOp::RangeChoiceConst { input: src, .. }
        | DagOp::PowConstBase { exp: src, .. }
        | DagOp::PowConstExp { base: src, .. } => f(src),
        DagOp::Binary { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        DagOp::Lerp {
            alpha,
            first,
            second,
        } => {
            f(alpha);
            f(first);
            f(second);
        }
        DagOp::LerpConstFirst { alpha, second, .. } => {
            f(alpha);
            f(second);
        }
        DagOp::LerpConstSecond { alpha, first, .. } => {
            f(alpha);
            f(first);
        }
        DagOp::SingleThreshold {
            input,
            if_below,
            if_above,
            ..
        } => {
            f(input);
            f(if_below);
            f(if_above);
        }
        DagOp::RangeChoice {
            input,
            in_range,
            out_range,
            ..
        } => {
            f(input);
            f(in_range);
            f(out_range);
        }
        DagOp::IntervalSelect {
            input, samplers, ..
        } => {
            f(input);
            for sampler in samplers {
                f(sampler);
            }
        }
        DagOp::Spline(sp) => visit_spline(sp, &mut f),
        DagOp::Round {
            input, multiple, ..
        } => {
            f(input);
            f(multiple);
        }
        DagOp::FindTopSurface { upper, .. } => f(upper),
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
pub(super) fn is_jit_eligible_inst(inst: &DagInst) -> bool {
    !inst.y_invariant && is_jit_supported_op(&inst.op)
}

/// Emits one SSA instruction into the current kernel and binds its destination register.
#[cfg(target_arch = "x86_64")]
pub(super) fn emit_op(
    em: &mut X64Avx2Emitter,
    ra: &mut RegAlloc6<'_>,
    insts: &[DagInst],
    cur: usize,
    dst_reg: u16,
    op: &DagOp,
) -> Option<()> {
    match op {
        DagOp::Const(c) => {
            let off = em.push_const(*c);
            let dst = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(dst, off);
            ra.bind_dst(dst, dst_reg);
        }
        DagOp::Binary { op, lhs, rhs } => {
            let y_l = ra.load(em, insts, *lhs, cur);
            let y_r = ra.load(em, insts, *rhs, cur);
            let dst = ra.alloc_temp(em, cur);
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
            let y_s = ra.load(em, insts, *src, cur);
            let (opc, val) = match op {
                BinaryOp::Add => (0x58, *c),
                BinaryOp::Mul => (0x59, *c),
                BinaryOp::Min => (0x5D, *c),
                BinaryOp::Max => (0x5F, *c),
                BinaryOp::Div => (0x59, 1.0 / *c),
                _ => return None,
            };
            let off = em.push_const(val);
            let y_c = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(y_c, off);
            em.vps_rr(opc, y_c, y_s, y_c);
            ra.bind_dst(y_c, dst_reg);
        }
        DagOp::Unary { op, src, param } => {
            let y_s = ra.load(em, insts, *src, cur);
            match op {
                UnaryOp::Abs => {
                    let mask = em.push_const(f32::from_bits(0x7FFF_FFFF));
                    let dst = ra.alloc_temp(em, cur);
                    em.vbroadcastss_r8(dst, mask);
                    em.vps_rr(0x54, dst, y_s, dst);
                    ra.bind_dst(dst, dst_reg);
                }
                UnaryOp::Negate => {
                    let mask = em.push_const(f32::from_bits(0x8000_0000));
                    let dst = ra.alloc_temp(em, cur);
                    em.vbroadcastss_r8(dst, mask);
                    em.vps_rr(0x57, dst, y_s, dst);
                    ra.bind_dst(dst, dst_reg);
                }
                UnaryOp::Square => {
                    let dst = ra.alloc_temp(em, cur);
                    em.vps_rr(0x59, dst, y_s, y_s);
                    ra.bind_dst(dst, dst_reg);
                }
                UnaryOp::Cube => {
                    let dst = ra.alloc_temp(em, cur);
                    em.vps_rr(0x59, dst, y_s, y_s);
                    em.vps_rr(0x59, dst, dst, y_s);
                    ra.bind_dst(dst, dst_reg);
                }
                UnaryOp::Sqrt => {
                    let dst = ra.alloc_temp(em, cur);
                    em.vsqrtps(dst, y_s);
                    ra.bind_dst(dst, dst_reg);
                }
                UnaryOp::Reciprocal => {
                    let one = em.push_const(1.0);
                    let dst = ra.alloc_temp(em, cur);
                    em.vbroadcastss_r8(dst, one);
                    em.vps_rr(0x5E, dst, dst, y_s);
                    ra.bind_dst(dst, dst_reg);
                }
                UnaryOp::Sign => {
                    let zero = em.push_const(0.0);
                    let y_zero = ra.alloc_temp(em, cur);
                    em.vbroadcastss_r8(y_zero, zero);
                    let y_pos = ra.alloc_temp(em, cur);
                    em.vcmpps(y_pos, y_s, y_zero, 14); // GT_OS: x > 0
                    let y_neg = ra.alloc_temp(em, cur);
                    em.vcmpps(y_neg, y_s, y_zero, 1); // LT_OS: x < 0
                    let one = em.push_const(1.0);
                    let y_one = ra.alloc_temp(em, cur);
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
                    let y_c = ra.alloc_temp(em, cur);
                    let y_t = ra.alloc_temp(em, cur);
                    let y_c3 = ra.alloc_temp(em, cur);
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
                    let y_z = ra.alloc_temp(em, cur);
                    let y_sc = ra.alloc_temp(em, cur);
                    let y_m = ra.alloc_temp(em, cur);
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
            let y_s = ra.load(em, insts, *src, cur);
            let lo = em.push_const(*min);
            let hi = em.push_const(*max);
            let y_t = ra.alloc_temp(em, cur);
            let dst = ra.alloc_temp(em, cur);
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
            let y_a = ra.load(em, insts, *alpha, cur);
            let y_f = ra.load(em, insts, *first, cur);
            let y_s = ra.load(em, insts, *second, cur);
            let dst = ra.alloc_temp(em, cur);
            em.vps_rr(0x5C, dst, y_s, y_f); // dst = second - first
            em.vfmadd213ps(dst, y_a, y_f); // dst = (second - first) * alpha + first
            ra.bind_dst(dst, dst_reg);
        }
        DagOp::LerpConstFirst {
            alpha,
            first,
            second,
        } => {
            let y_a = ra.load(em, insts, *alpha, cur);
            let y_s = ra.load(em, insts, *second, cur);
            let f_off = em.push_const(*first);
            let y_f = ra.alloc_temp(em, cur);
            let dst = ra.alloc_temp(em, cur);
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
            let y_a = ra.load(em, insts, *alpha, cur);
            let y_f = ra.load(em, insts, *first, cur);
            let s_off = em.push_const(*second);
            let dst = ra.alloc_temp(em, cur);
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
            let y_in = ra.load(em, insts, *input, cur);
            let th = em.push_const(*threshold);
            let y_mask = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(y_mask, th);
            em.vcmpps(y_mask, y_in, y_mask, 1); // LT_OS: input < threshold
            ra.pinned[y_in as usize] = false;
            let y_abv = ra.load(em, insts, *if_above, cur);
            let y_blw = ra.load(em, insts, *if_below, cur);
            let dst = ra.alloc_temp(em, cur);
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
            let y_in = ra.load(em, insts, *input, cur);
            let lo = em.push_const(*min_inc);
            let hi = em.push_const(*max_exc);
            let y_m1 = ra.alloc_temp(em, cur);
            let y_m2 = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(y_m1, lo);
            em.vcmpps(y_m1, y_in, y_m1, 13); // GE_OS: input >= min_inc
            em.vbroadcastss_r8(y_m2, hi);
            em.vcmpps(y_m2, y_in, y_m2, 1); // LT_OS: input < max_exc
            em.vps_rr(0x54, y_m1, y_m1, y_m2); // vandps -> in_range mask in y_m1
            ra.pinned[y_in as usize] = false;
            ra.pinned[y_m2 as usize] = false;
            let y_out = ra.load(em, insts, *out_range, cur);
            let y_inr = ra.load(em, insts, *in_range, cur);
            let dst = ra.alloc_temp(em, cur);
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
            let y_in = ra.load(em, insts, *input, cur);
            let lo = em.push_const(*min_inc);
            let hi = em.push_const(*max_exc);
            let y_m1 = ra.alloc_temp(em, cur);
            let y_m2 = ra.alloc_temp(em, cur);
            em.vbroadcastss_r8(y_m1, lo);
            em.vcmpps(y_m1, y_in, y_m1, 13);
            em.vbroadcastss_r8(y_m2, hi);
            em.vcmpps(y_m2, y_in, y_m2, 1);
            em.vps_rr(0x54, y_m1, y_m1, y_m2);
            ra.pinned[y_in as usize] = false;
            let out_c = em.push_const(*out_range);
            let in_c = em.push_const(*in_range);
            let y_out = ra.alloc_temp(em, cur);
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
            let y_in = ra.load(em, insts, *input, cur);
            let mut y_out = ra.load(em, insts, samplers[0], cur);
            for (idx, &threshold) in thresholds.iter().enumerate() {
                let next = *samplers.get(idx + 1)?;
                let th = em.push_const(threshold);
                let y_mask = ra.alloc_temp(em, cur);
                em.vbroadcastss_r8(y_mask, th);
                em.vcmpps(y_mask, y_in, y_mask, 1); // LT_OS: input < threshold
                let y_next = ra.load(em, insts, next, cur);
                let y_cur = y_out;
                y_out = ra.alloc_temp(em, cur);
                em.vblendvps(y_out, y_next, y_cur, y_mask);
                ra.pinned[y_mask as usize] = false;
                ra.pinned[y_next as usize] = false;
                ra.pinned[y_cur as usize] = false;
            }
            ra.pinned[y_in as usize] = false;
            ra.bind_dst(y_out, dst_reg);
        }
        DagOp::PowConstExp { base, exp } => {
            let dst = emit_pow_const_exp(em, ra, insts, *base, *exp, cur)?;
            ra.bind_dst(dst, dst_reg);
        }
        _ => return None,
    }
    Some(())
}
