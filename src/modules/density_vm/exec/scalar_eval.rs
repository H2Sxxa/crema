//! Stage 2D: single-point evaluation of `y_invariant` SSA instructions.

use crate::modules::noise::{eval_noise_layers_point, eval_noise_layers_point_shifted};
use crate::versions::DensityLayout;

use super::super::ir::{CompiledDag, DagOp};
use super::super::point::find_top_surface;
use super::super::scalar::{
    apply_binary, apply_distance, apply_round, apply_unary, eval_interval_index,
};
use super::prepare::PreparedNode;

pub(super) struct ScalarCtx<'a, 'p> {
    pub(super) dag: &'a CompiledDag,
    pub(super) prepared: &'p [PreparedNode<'a>],
    pub(super) bx: i32,
    pub(super) bz: i32,
    pub(super) min_y: i32,
    pub(super) size_x: usize,
    pub(super) size_y: usize,
    pub(super) size_z: usize,
    pub(super) layout: DensityLayout,
    pub(super) col_idx: usize,
    pub(super) ix: usize,
    pub(super) iz: usize,
    pub(super) col_base: usize,
}

impl<'a, 'p> ScalarCtx<'a, 'p> {
    pub(super) fn eval(&self, r: usize, scalars: &[f32]) -> f32 {
        let (bx, bz, min_y) = (self.bx, self.bz, self.min_y);
        let (size_x, size_y, size_z) = (self.size_x, self.size_y, self.size_z);
        let (ix, iz, col_base, col_idx) = (self.ix, self.iz, self.col_base, self.col_idx);
        match &self.dag.insts[r].op {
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
                4.0 * eval_noise_layers_point(layers, bz as f64, bx as f64, 0.0, 0.25, 0.25)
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
            } => apply_round(*kind, scalars[*input as usize], scalars[*multiple as usize]),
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
            DagOp::Unary { op, src, param } => apply_unary(*op, scalars[*src as usize], *param),
            DagOp::Binary { op, lhs, rhs } => {
                apply_binary(*op, scalars[*lhs as usize], scalars[*rhs as usize])
            }
            DagOp::BinaryConst { op, src, c } => apply_binary(*op, scalars[*src as usize], *c),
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
            DagOp::PowConstBase { base, exp } => base.powf(scalars[*exp as usize] as f64) as f32,
            DagOp::PowConstExp { base, exp } => (scalars[*base as usize] as f64).powf(*exp) as f32,
            DagOp::Spline(sp) => sp.eval(&|reg| scalars[reg as usize]),
            DagOp::Slice {
                fixed_x,
                fixed_y,
                fixed_z,
                ..
            } => match &self.prepared[r] {
                PreparedNode::FullVolume(buf) => {
                    let sx = if fixed_x.is_some() { 1 } else { size_x };
                    let sy = if fixed_y.is_some() { 1 } else { size_y };
                    let sz = if fixed_z.is_some() { 1 } else { size_z };
                    let qx = if fixed_x.is_some() { 0 } else { ix };
                    let qz = if fixed_z.is_some() { 0 } else { iz };
                    buf[self.layout.volume_index(qx, 0, qz, sx, sy, sz)]
                }
                _ => 0.0,
            },
            DagOp::Interpolated { .. } => match &self.prepared[r] {
                PreparedNode::FullVolume(buf) => buf[col_base],
                PreparedNode::InterpolatedCoarse(pi) => pi.eval_at(col_idx, 0, size_y),
                _ => 0.0,
            },
            DagOp::Upscaled { .. } => match &self.prepared[r] {
                PreparedNode::FullVolume(buf) => buf[col_base],
                _ => 0.0,
            },
            DagOp::Beardifier => match &self.prepared[r] {
                PreparedNode::FullVolume(buf) => buf[col_base],
                _ => 0.0,
            },
        }
    }
}
