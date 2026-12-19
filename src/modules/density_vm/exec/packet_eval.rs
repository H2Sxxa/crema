//! Stage 3D: 8-lane packet evaluation of Y-varying SSA instructions.

use crate::modules::noise::{
    ColumnLayer, FaceCarry, eval_noise_layers_point, eval_noise_layers_point_shifted,
};
use crate::versions::DensityLayout;

use super::super::ir::{CompiledDag, DagOp};
use super::super::point::find_top_surface;
use super::super::scalar::{
    apply_binary, apply_distance, apply_round, apply_unary, eval_interval_index,
};
use super::prepare::PreparedNode;

/// Loads eight Y-contiguous samples. Interior packets become one 32-byte copy;
/// only the clamped tail falls back to per-lane indexing.
#[inline(always)]
fn load_packet8(buf: &[f32], base: usize, iy0: usize, size_y: usize) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    if iy0 + 8 <= size_y {
        out.copy_from_slice(&buf[base + iy0..base + iy0 + 8]);
    } else {
        let last = size_y - 1;
        for (lane, dst) in out.iter_mut().enumerate() {
            *dst = buf[base + (iy0 + lane).min(last)];
        }
    }
    out
}

pub(super) struct PacketCtx<'a, 'p> {
    pub(super) dag: &'a CompiledDag,
    pub(super) prepared: &'p [PreparedNode<'a>],
    pub(super) bx: i32,
    pub(super) bz: i32,
    pub(super) min_y: i32,
    pub(super) step_y: i32,
    pub(super) size_x: usize,
    pub(super) size_y: usize,
    pub(super) size_z: usize,
    pub(super) layout: DensityLayout,
    pub(super) max_y: usize,
    pub(super) col_idx: usize,
    pub(super) col_base: usize,
    pub(super) ix: usize,
    pub(super) iz: usize,
    pub(super) max_noise_layers: usize,
}

impl<'a, 'p> PacketCtx<'a, 'p> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval(
        &self,
        r: usize,
        iy0: usize,
        slots: &[[f32; 8]],
        scalars: &[f32],
        carry: &mut [FaceCarry],
        columns: &[ColumnLayer],
    ) -> [f32; 8] {
        let (bx, bz, min_y, step_y) = (self.bx, self.bz, self.min_y, self.step_y);
        let (size_x, size_y, size_z, max_y) =
            (self.size_x, self.size_y, self.size_z, self.max_y);
        let (col_idx, col_base, ix, iz) = (self.col_idx, self.col_base, self.ix, self.iz);
        let dag = self.dag;
        match &dag.insts[r].op {
            DagOp::Beardifier => match &self.prepared[r] {
                PreparedNode::FullVolume(buf) => load_packet8(buf, col_base, iy0, size_y),
                _ => [0.0f32; 8],
            },
            DagOp::Interpolated { .. } => match &self.prepared[r] {
                PreparedNode::InterpolatedCoarse(pi) => pi.eval_packet8(col_idx, iy0, size_y),
                PreparedNode::FullVolume(buf) => load_packet8(buf, col_base, iy0, size_y),
                _ => [0.0f32; 8],
            },
            DagOp::Upscaled { .. } => match &self.prepared[r] {
                PreparedNode::FullVolume(buf) => load_packet8(buf, col_base, iy0, size_y),
                _ => [0.0f32; 8],
            },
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
                    let base = self.layout.volume_index(qx, 0, qz, sx, sy, sz);
                    if fixed_y.is_some() {
                        [buf[base]; 8]
                    } else {
                        load_packet8(buf, base, iy0, size_y)
                    }
                }
                _ => [0.0f32; 8],
            },
            DagOp::Noise {
                layers,
                xz_scale,
                y_scale,
            } => match &self.prepared[r] {
                PreparedNode::NoiseStack(pns) => {
                    let base = r * self.max_noise_layers;
                    pns.eval_packet8_cached(
                        iz,
                        iy0,
                        &mut carry[base..base + layers.len()],
                        &columns[base..base + layers.len()],
                    )
                }
                PreparedNode::FullVolume(buf) => load_packet8(buf, col_base, iy0, size_y),
                _ => {
                    let mut p = [0.0f32; 8];
                    for lane in 0..8 {
                        let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                        p[lane] = eval_noise_layers_point(
                            layers, bx as f64, by as f64, bz as f64, *xz_scale, *y_scale,
                        );
                    }
                    p
                }
            },
            DagOp::ShiftedXzNoise {
                shift_x,
                shift_z,
                layers,
                xz_scale,
                y_scale,
            } => {
                let sx_p = load_pkt(&dag.insts, slots, scalars, *shift_x);
                let sz_p = load_pkt(&dag.insts, slots, scalars, *shift_z);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                    p[lane] = eval_noise_layers_point_shifted(
                        layers,
                        bx as f64,
                        by as f64,
                        bz as f64,
                        sx_p[lane] as f64,
                        0.0,
                        sz_p[lane] as f64,
                        *xz_scale,
                        *y_scale,
                    );
                }
                p
            }
            DagOp::ShiftedXyzNoise {
                shift_x,
                shift_y,
                shift_z,
                layers,
                xz_scale,
                y_scale,
            } => {
                let sx_p = load_pkt(&dag.insts, slots, scalars, *shift_x);
                let sy_p = load_pkt(&dag.insts, slots, scalars, *shift_y);
                let sz_p = load_pkt(&dag.insts, slots, scalars, *shift_z);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                    p[lane] = eval_noise_layers_point_shifted(
                        layers,
                        bx as f64,
                        by as f64,
                        bz as f64,
                        sx_p[lane] as f64,
                        sy_p[lane] as f64,
                        sz_p[lane] as f64,
                        *xz_scale,
                        *y_scale,
                    );
                }
                p
            }
            DagOp::ShiftBNoise { layers } => {
                let v =
                    4.0 * eval_noise_layers_point(layers, bz as f64, bx as f64, 0.0, 0.25, 0.25);
                [v; 8]
            }
            DagOp::DistanceToPoint { x, y, z, metric } => {
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                    p[lane] = apply_distance(
                        *metric,
                        *x as f32 - bx as f32,
                        *y as f32 - by as f32,
                        *z as f32 - bz as f32,
                    );
                }
                p
            }
            DagOp::Round {
                kind,
                input,
                multiple,
            } => {
                let input_p = load_pkt(&dag.insts, slots, scalars, *input);
                let multiple_p = load_pkt(&dag.insts, slots, scalars, *multiple);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = apply_round(*kind, input_p[lane], multiple_p[lane]);
                }
                p
            }
            DagOp::FindTopSurface {
                density,
                upper,
                lower_bound,
                cell_height,
            } => {
                let upper_p = load_pkt(&dag.insts, slots, scalars, *upper);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = find_top_surface(
                        density,
                        bx,
                        bz,
                        upper_p[lane],
                        *lower_bound,
                        *cell_height,
                    );
                }
                p
            }
            DagOp::EndIsland { noise } => [noise.end_island_value(bx, bz); 8],
            DagOp::GradientClamped {
                from_coord,
                min_coord,
                max_coord,
                from_val,
                factor,
                ..
            } => {
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    let by = min_y + ((iy0 + lane).min(max_y) as i32) * step_y;
                    let delta = by.clamp(*min_coord, *max_coord) - *from_coord;
                    p[lane] = *from_val + (delta as f32) * *factor;
                }
                p
            }
            DagOp::Unary { op, src, param } => {
                let s = load_pkt(&dag.insts, slots, scalars, *src);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = apply_unary(*op, s[lane], *param);
                }
                p
            }
            DagOp::Binary { op, lhs, rhs } => {
                let l = load_pkt(&dag.insts, slots, scalars, *lhs);
                let r_v = load_pkt(&dag.insts, slots, scalars, *rhs);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = apply_binary(*op, l[lane], r_v[lane]);
                }
                p
            }
            DagOp::BinaryConst { op, src, c } => {
                let s = load_pkt(&dag.insts, slots, scalars, *src);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = apply_binary(*op, s[lane], *c);
                }
                p
            }
            DagOp::Clamp { src, min, max } => {
                let s = load_pkt(&dag.insts, slots, scalars, *src);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = s[lane].clamp(*min, *max);
                }
                p
            }
            DagOp::Lerp {
                alpha,
                first,
                second,
            } => {
                let a = load_pkt(&dag.insts, slots, scalars, *alpha);
                let f = load_pkt(&dag.insts, slots, scalars, *first);
                let s = load_pkt(&dag.insts, slots, scalars, *second);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = f[lane] + a[lane] * (s[lane] - f[lane]);
                }
                p
            }
            DagOp::LerpConstFirst {
                alpha,
                first,
                second,
            } => {
                let a = load_pkt(&dag.insts, slots, scalars, *alpha);
                let s = load_pkt(&dag.insts, slots, scalars, *second);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = *first + a[lane] * (s[lane] - *first);
                }
                p
            }
            DagOp::LerpConstSecond {
                alpha,
                first,
                second,
            } => {
                let a = load_pkt(&dag.insts, slots, scalars, *alpha);
                let f = load_pkt(&dag.insts, slots, scalars, *first);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = f[lane] + a[lane] * (*second - f[lane]);
                }
                p
            }
            DagOp::RangeChoice {
                input,
                min_inc,
                max_exc,
                in_range,
                out_range,
            } => {
                let v = load_pkt(&dag.insts, slots, scalars, *input);
                let a = load_pkt(&dag.insts, slots, scalars, *in_range);
                let b = load_pkt(&dag.insts, slots, scalars, *out_range);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = if v[lane] >= *min_inc && v[lane] < *max_exc {
                        a[lane]
                    } else {
                        b[lane]
                    };
                }
                p
            }
            DagOp::RangeChoiceConst {
                input,
                min_inc,
                max_exc,
                in_range,
                out_range,
            } => {
                let v = load_pkt(&dag.insts, slots, scalars, *input);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = if v[lane] >= *min_inc && v[lane] < *max_exc {
                        *in_range
                    } else {
                        *out_range
                    };
                }
                p
            }
            DagOp::SingleThreshold {
                input,
                threshold,
                if_below,
                if_above,
            } => {
                let v = load_pkt(&dag.insts, slots, scalars, *input);
                let a = load_pkt(&dag.insts, slots, scalars, *if_below);
                let b = load_pkt(&dag.insts, slots, scalars, *if_above);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = if v[lane] < *threshold {
                        a[lane]
                    } else {
                        b[lane]
                    };
                }
                p
            }
            DagOp::IntervalSelect {
                input,
                thresholds,
                samplers,
            } => {
                let v = load_pkt(&dag.insts, slots, scalars, *input);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    let s_reg = samplers[eval_interval_index(thresholds, v[lane])] as usize;
                    p[lane] = if dag.insts[s_reg].y_invariant {
                        scalars[s_reg]
                    } else {
                        slots[s_reg][lane]
                    };
                }
                p
            }
            DagOp::PowConstBase { base, exp } => {
                let e = load_pkt(&dag.insts, slots, scalars, *exp);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = base.powf(e[lane] as f64) as f32;
                }
                p
            }
            DagOp::PowConstExp { base, exp } => {
                let b = load_pkt(&dag.insts, slots, scalars, *base);
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = (b[lane] as f64).powf(*exp) as f32;
                }
                p
            }
            DagOp::Spline(sp) => {
                let mut p = [0.0f32; 8];
                for lane in 0..8 {
                    p[lane] = sp.eval(&|reg| {
                        if dag.insts[reg as usize].y_invariant {
                            scalars[reg as usize]
                        } else {
                            slots[reg as usize][lane]
                        }
                    });
                }
                p
            }
            DagOp::Const(c) => [*c; 8],
        }
    }
}

#[inline(always)]
fn load_pkt(
    insts: &[super::super::ir::DagInst],
    slots: &[[f32; 8]],
    scalars: &[f32],
    reg: u16,
) -> [f32; 8] {
    let ri = reg as usize;
    if insts[ri].y_invariant {
        [scalars[ri]; 8]
    } else {
        slots[ri]
    }
}
