//! Scalar semantics shared by the packet executor and point evaluator.

use super::ir::{BinaryOp, DistanceMetric, RoundKind, UnaryOp};

#[inline(always)]
pub(super) fn apply_unary(op: UnaryOp, x: f32, param: f32) -> f32 {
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
pub(super) fn apply_binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Mul => a * b,
        BinaryOp::Min => a.min(b),
        BinaryOp::Max => a.max(b),
        BinaryOp::Div => a / b,
        BinaryOp::Pow => (a as f64).powf(b as f64) as f32,
    }
}

#[inline(always)]
pub(super) fn apply_distance(metric: DistanceMetric, dx: f32, dy: f32, dz: f32) -> f32 {
    match metric {
        DistanceMetric::Euclidean => (dx * dx + dy * dy + dz * dz).sqrt(),
        DistanceMetric::EuclideanSquared => dx * dx + dy * dy + dz * dz,
        DistanceMetric::Manhattan => dx.abs() + dy.abs() + dz.abs(),
        DistanceMetric::Chebyshev => dx.abs().max(dy.abs()).max(dz.abs()),
    }
}

#[inline(always)]
fn round_to_integer(kind: RoundKind, v: f32) -> f32 {
    match kind {
        RoundKind::Floor => v.floor(),
        RoundKind::Round => (v + 0.5).floor(),
        RoundKind::Ceil => v.ceil(),
        RoundKind::Truncate => {
            if v > 0.0 {
                v.floor()
            } else {
                v.ceil()
            }
        }
    }
}

#[inline(always)]
pub(super) fn apply_round(kind: RoundKind, input: f32, multiple: f32) -> f32 {
    if multiple == 0.0 {
        return input;
    }
    round_to_integer(kind, input / multiple) * multiple
}

#[inline]
pub(super) fn eval_interval_index(thresholds: &[f32], v: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = thresholds.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if v < thresholds[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}
