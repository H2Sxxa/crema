//! Conservative Interval Arithmetic & dead-branch liveness pruning for [`CompiledDag`].
//!
//! Computes mathematically sound `[lo, hi]` value bounds for every SSA register over a
//! given [`VolumeGrid`] coordinate box before evaluating any noise, spline, or sub-DAG:
//! - **Constant-collapse pruning**: if the root interval collapses to `[c, c]`, the entire
//!   3D volume is filled in O(1) without executing a single noise octave.
//! - **Dead-branch pruning**: for `RangeChoice`, `SingleThreshold`, and `IntervalSelect`,
//!   subtrees whose condition can never be satisfied on the current volume (including
//!   nested `Interpolated` 3D sub-volumes and `Noise` stacks) are marked dead and skipped
//!   with 100% vanilla-exact mathematical soundness.

use crate::modules::noise::{NoiseLayerSpec, VolumeGrid};

use super::ir::{BinaryOp, CompiledDag, CompiledSpline, DagOp, UnaryOp};

/// Conservative closed floating-point interval `[lo, hi]`.
#[derive(Clone, Copy, Debug)]
pub struct Interval {
    pub lo: f32,
    pub hi: f32,
}

impl Interval {
    pub const UNBOUNDED: Self = Self {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
    };

    #[inline(always)]
    pub fn point(v: f32) -> Self {
        if v.is_finite() {
            Self { lo: v, hi: v }
        } else {
            Self::UNBOUNDED
        }
    }

    #[inline(always)]
    pub fn new(lo: f32, hi: f32) -> Self {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            Self::UNBOUNDED
        } else {
            Self { lo, hi }
        }
    }

    #[inline(always)]
    pub fn exact_const(self) -> Option<f32> {
        if self.lo == self.hi && self.lo.is_finite() {
            Some(self.lo)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn union(self, other: Self) -> Self {
        Self::new(self.lo.min(other.lo), self.hi.max(other.hi))
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.lo + other.lo, self.hi + other.hi)
    }

    #[inline(always)]
    pub fn mul(self, other: Self) -> Self {
        if !self.lo.is_finite()
            || !self.hi.is_finite()
            || !other.lo.is_finite()
            || !other.hi.is_finite()
        {
            return Self::UNBOUNDED;
        }
        let p0 = self.lo * other.lo;
        let p1 = self.lo * other.hi;
        let p2 = self.hi * other.lo;
        let p3 = self.hi * other.hi;
        Self::new(p0.min(p1).min(p2).min(p3), p0.max(p1).max(p2).max(p3))
    }

    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self::new(self.lo.min(other.lo), self.hi.min(other.hi))
    }

    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self::new(self.lo.max(other.lo), self.hi.max(other.hi))
    }

    #[inline(always)]
    pub fn div(self, other: Self) -> Self {
        if other.lo <= 0.0 && other.hi >= 0.0 {
            return Self::UNBOUNDED;
        }
        self.mul(Self::new(1.0 / other.hi, 1.0 / other.lo))
    }

    #[inline(always)]
    pub fn clamp(self, min: f32, max: f32) -> Self {
        Self::new(self.lo.clamp(min, max), self.hi.clamp(min, max))
    }

    #[inline]
    pub fn unary(self, op: UnaryOp, param: f32) -> Self {
        match op {
            UnaryOp::Abs => {
                if self.lo >= 0.0 {
                    self
                } else if self.hi <= 0.0 {
                    Self::new(-self.hi, -self.lo)
                } else {
                    Self::new(0.0, (-self.lo).max(self.hi))
                }
            }
            UnaryOp::Square => {
                let a = self.unary(UnaryOp::Abs, 0.0);
                Self::new(a.lo * a.lo, a.hi * a.hi)
            }
            UnaryOp::Cube => Self::new(self.lo * self.lo * self.lo, self.hi * self.hi * self.hi),
            UnaryOp::Squeeze => {
                // Monotonically increasing on [-1, 1]: f(c) = c/2 - c^3/24.
                let c = self.clamp(-1.0, 1.0);
                let f = |v: f32| v * 0.5 - (v * v * v) * (1.0 / 24.0);
                Self::new(f(c.lo), f(c.hi))
            }
            UnaryOp::Negate => Self::new(-self.hi, -self.lo),
            UnaryOp::Sqrt => {
                if self.lo < 0.0 {
                    Self::UNBOUNDED
                } else {
                    Self::new(self.lo.sqrt(), self.hi.sqrt())
                }
            }
            UnaryOp::Reciprocal => Self::point(1.0).div(self),
            UnaryOp::Sign => {
                let lo = if self.lo > 0.0 {
                    1.0
                } else if self.lo < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let hi = if self.hi > 0.0 {
                    1.0
                } else if self.hi < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                Self::new(lo, hi)
            }
            UnaryOp::Log => {
                if self.lo <= 0.0 {
                    Self::UNBOUNDED
                } else {
                    Self::new(self.lo.ln(), self.hi.ln())
                }
            }
            UnaryOp::LeakyRelu => {
                let f = |v: f32| if v > 0.0 { v } else { v * param };
                if param >= 0.0 {
                    Self::new(f(self.lo), f(self.hi))
                } else {
                    Self::UNBOUNDED
                }
            }
        }
    }

    #[inline]
    pub fn binary(self, op: BinaryOp, rhs: Self) -> Self {
        match op {
            BinaryOp::Add => self.add(rhs),
            BinaryOp::Mul => self.mul(rhs),
            BinaryOp::Min => self.min(rhs),
            BinaryOp::Max => self.max(rhs),
            BinaryOp::Div => self.div(rhs),
            BinaryOp::Pow => Self::UNBOUNDED,
        }
    }

    #[inline]
    pub fn lerp(alpha: Self, first: Self, second: Self) -> Self {
        if let Some(a) = alpha.exact_const() {
            if a == 0.0 {
                return first;
            }
            if a == 1.0 {
                return second;
            }
        }
        // Standard lerp: first + alpha * (second - first)
        let diff = Self::new(second.lo - first.hi, second.hi - first.lo);
        first.add(alpha.mul(diff))
    }
}

/// Result of interval analysis over a [`CompiledDag`] for a specific [`VolumeGrid`].
pub struct IntervalPlan {
    pub bounds: Vec<Interval>,
    pub live: Vec<bool>,
    pub const_root: Option<f32>,
}

/// Conservative analytical envelope for a multi-octave Perlin/SmearedPerlin noise stack.
///
/// Each 3D Perlin gradient dot product on `[0, 1]^3` is bounded in `[-1.0, 1.0]`;
/// we multiply by `1.05` for strict floating-point safety.
#[inline]
fn noise_stack_bound(layers: &[NoiseLayerSpec]) -> Interval {
    let mut amp_sum = 0.0f64;
    for l in layers {
        amp_sum += (l.amplitude.abs() as f64) * 1.05;
    }
    if !amp_sum.is_finite() {
        Interval::UNBOUNDED
    } else {
        let b = amp_sum as f32;
        Interval::new(-b, b)
    }
}

fn eval_spline_interval(spline: &CompiledSpline, bounds: &[Interval]) -> Interval {
    match spline {
        CompiledSpline::Constant(v) => Interval::point(*v),
        CompiledSpline::Multipoint {
            coord_reg,
            locations,
            values,
            derivatives,
        } => {
            if locations.is_empty() || values.is_empty() {
                return Interval::point(0.0);
            }
            let c = bounds[*coord_reg as usize];
            let last = locations.len() - 1;
            if c.hi < locations[0] && derivatives[0] == 0.0 {
                return eval_spline_interval(&values[0], bounds);
            }
            if c.lo >= locations[last] && derivatives[last] == 0.0 {
                return eval_spline_interval(&values[last], bounds);
            }
            // Conservative union over all child splines when non-constant derivatives exist.
            if derivatives.iter().any(|&d| d != 0.0) {
                return Interval::UNBOUNDED;
            }
            let mut acc = eval_spline_interval(&values[0], bounds);
            for v in &values[1..] {
                acc = acc.union(eval_spline_interval(v, bounds));
            }
            acc
        }
    }
}

fn mark_spline_live(spline: &CompiledSpline, live: &mut [bool]) {
    if let CompiledSpline::Multipoint {
        coord_reg, values, ..
    } = spline
    {
        live[*coord_reg as usize] = true;
        for v in values {
            mark_spline_live(v, live);
        }
    }
}

/// Runs forward conservative interval propagation followed by backward dead-branch
/// liveness pruning over `dag` for `grid`.
pub fn analyze_dag_intervals(
    dag: &CompiledDag,
    grid: VolumeGrid,
    beardifier_active: bool,
) -> IntervalPlan {
    let n = dag.insts.len();
    let mut bounds = vec![Interval::UNBOUNDED; n];
    if n == 0 {
        return IntervalPlan {
            bounds,
            live: Vec::new(),
            const_root: None,
        };
    }

    let max_x = grid.min.x + ((grid.size.x.saturating_sub(1)) as i32) * grid.step.x;
    let max_y = grid.min.y + ((grid.size.y.saturating_sub(1)) as i32) * grid.step.y;
    let max_z = grid.min.z + ((grid.size.z.saturating_sub(1)) as i32) * grid.step.z;

    for (idx, inst) in dag.insts.iter().enumerate() {
        bounds[idx] = match &inst.op {
            DagOp::Const(c) => Interval::point(*c),
            DagOp::GradientClamped {
                axis,
                from_coord,
                min_coord,
                max_coord,
                from_val,
                factor,
            } => {
                let (c_lo, c_hi) = match *axis {
                    0 => (grid.min.x, max_x),
                    1 => (grid.min.y, max_y),
                    _ => (grid.min.z, max_z),
                };
                let lo_c = c_lo.clamp(*min_coord, *max_coord);
                let hi_c = c_hi.clamp(*min_coord, *max_coord);
                let v0 = *from_val + ((lo_c - *from_coord) as f32) * *factor;
                let v1 = *from_val + ((hi_c - *from_coord) as f32) * *factor;
                Interval::new(v0.min(v1), v0.max(v1))
            }
            DagOp::Noise { layers, .. }
            | DagOp::ShiftedXzNoise { layers, .. }
            | DagOp::ShiftedXyzNoise { layers, .. } => noise_stack_bound(layers),
            DagOp::ShiftBNoise { layers } => {
                noise_stack_bound(layers).binary(BinaryOp::Mul, Interval::point(4.0))
            }
            DagOp::DistanceToPoint { x, y, z, metric } => {
                let dx = (*x - grid.min.x).abs().max((*x - max_x).abs()) as f32;
                let dy = (*y - grid.min.y).abs().max((*y - max_y).abs()) as f32;
                let dz = (*z - grid.min.z).abs().max((*z - max_z).abs()) as f32;
                let hi = match metric {
                    super::ir::DistanceMetric::Euclidean => (dx * dx + dy * dy + dz * dz).sqrt(),
                    super::ir::DistanceMetric::EuclideanSquared => dx * dx + dy * dy + dz * dz,
                    super::ir::DistanceMetric::Manhattan => dx + dy + dz,
                    super::ir::DistanceMetric::Chebyshev => dx.max(dy).max(dz),
                };
                Interval::new(0.0, hi)
            }
            DagOp::Round { .. } | DagOp::FindTopSurface { .. } => Interval::UNBOUNDED,
            DagOp::Upscaled { .. } => Interval::UNBOUNDED,
            DagOp::EndIsland { .. } => Interval::new(-0.84375, 0.5625),
            DagOp::Beardifier => {
                if beardifier_active {
                    Interval::UNBOUNDED
                } else {
                    Interval::point(0.0)
                }
            }
            DagOp::Unary { op, src, param } => bounds[*src as usize].unary(*op, *param),
            DagOp::Binary { op, lhs, rhs } => {
                bounds[*lhs as usize].binary(*op, bounds[*rhs as usize])
            }
            DagOp::BinaryConst { op, src, c } => {
                bounds[*src as usize].binary(*op, Interval::point(*c))
            }
            DagOp::Clamp { src, min, max } => bounds[*src as usize].clamp(*min, *max),
            DagOp::Lerp {
                alpha,
                first,
                second,
            } => Interval::lerp(
                bounds[*alpha as usize],
                bounds[*first as usize],
                bounds[*second as usize],
            ),
            DagOp::LerpConstFirst {
                alpha,
                first,
                second,
            } => Interval::lerp(
                bounds[*alpha as usize],
                Interval::point(*first),
                bounds[*second as usize],
            ),
            DagOp::LerpConstSecond {
                alpha,
                first,
                second,
            } => Interval::lerp(
                bounds[*alpha as usize],
                bounds[*first as usize],
                Interval::point(*second),
            ),
            DagOp::RangeChoice {
                input,
                min_inc,
                max_exc,
                in_range,
                out_range,
            } => {
                let iv = bounds[*input as usize];
                if iv.hi < *min_inc || iv.lo >= *max_exc {
                    bounds[*out_range as usize]
                } else if iv.lo >= *min_inc && iv.hi < *max_exc {
                    bounds[*in_range as usize]
                } else {
                    bounds[*in_range as usize].union(bounds[*out_range as usize])
                }
            }
            DagOp::RangeChoiceConst {
                input,
                min_inc,
                max_exc,
                in_range,
                out_range,
            } => {
                let iv = bounds[*input as usize];
                if iv.hi < *min_inc || iv.lo >= *max_exc {
                    Interval::point(*out_range)
                } else if iv.lo >= *min_inc && iv.hi < *max_exc {
                    Interval::point(*in_range)
                } else {
                    Interval::point(*in_range).union(Interval::point(*out_range))
                }
            }
            DagOp::SingleThreshold {
                input,
                threshold,
                if_below,
                if_above,
            } => {
                let iv = bounds[*input as usize];
                if iv.hi < *threshold {
                    bounds[*if_below as usize]
                } else if iv.lo >= *threshold {
                    bounds[*if_above as usize]
                } else {
                    bounds[*if_below as usize].union(bounds[*if_above as usize])
                }
            }
            DagOp::IntervalSelect {
                input,
                thresholds,
                samplers,
            } => {
                if samplers.is_empty() {
                    Interval::point(0.0)
                } else {
                    let iv = bounds[*input as usize];
                    let mut acc: Option<Interval> = None;
                    for (si, &reg) in samplers.iter().enumerate() {
                        let lo_ok = si == 0 || iv.hi >= thresholds[si - 1];
                        let hi_ok = si >= thresholds.len() || iv.lo < thresholds[si];
                        if lo_ok && hi_ok {
                            let b = bounds[reg as usize];
                            acc = Some(match acc {
                                Some(prev) => prev.union(b),
                                None => b,
                            });
                        }
                    }
                    acc.unwrap_or(Interval::UNBOUNDED)
                }
            }
            DagOp::PowConstBase { .. } | DagOp::PowConstExp { .. } => Interval::UNBOUNDED,
            DagOp::Spline(sp) => eval_spline_interval(sp, &bounds),
            DagOp::Interpolated {
                sub_dag,
                cell_xz,
                cell_y,
            } => {
                // Trilinear interpolation is a convex combination of coarse corner values,
                // so its value range is strictly contained within the coarse grid's interval!
                let coarse_grid = if *cell_xz > 0 && *cell_y > 0 {
                    let min_cx = grid.min.x.div_euclid(*cell_xz);
                    let min_cy = grid.min.y.div_euclid(*cell_y);
                    let min_cz = grid.min.z.div_euclid(*cell_xz);
                    let max_cx = max_x.div_euclid(*cell_xz);
                    let max_cy = max_y.div_euclid(*cell_y);
                    let max_cz = max_z.div_euclid(*cell_xz);
                    let c_sx = ((max_cx - min_cx + 1)
                        + if max_x.rem_euclid(*cell_xz) != 0 {
                            1
                        } else {
                            0
                        }) as usize;
                    let c_sy = ((max_cy - min_cy + 1)
                        + if max_y.rem_euclid(*cell_y) != 0 { 1 } else { 0 })
                        as usize;
                    let c_sz = ((max_cz - min_cz + 1)
                        + if max_z.rem_euclid(*cell_xz) != 0 {
                            1
                        } else {
                            0
                        }) as usize;
                    VolumeGrid::new(
                        crate::modules::noise::Vec3::new(c_sx, c_sy, c_sz),
                        crate::modules::noise::Vec3::new(
                            min_cx * *cell_xz,
                            min_cy * *cell_y,
                            min_cz * *cell_xz,
                        ),
                        crate::modules::noise::Vec3::new(*cell_xz, *cell_y, *cell_xz),
                    )
                } else {
                    grid
                };
                let sub = analyze_dag_intervals(sub_dag, coarse_grid, beardifier_active);
                sub.bounds
                    .get(sub_dag.root as usize)
                    .copied()
                    .unwrap_or(Interval::UNBOUNDED)
            }
            DagOp::Slice {
                sub_dag,
                fixed_x,
                fixed_y,
                fixed_z,
            } => {
                let slice_grid = VolumeGrid::new(
                    crate::modules::noise::Vec3::new(
                        if fixed_x.is_some() { 1 } else { grid.size.x },
                        if fixed_y.is_some() { 1 } else { grid.size.y },
                        if fixed_z.is_some() { 1 } else { grid.size.z },
                    ),
                    crate::modules::noise::Vec3::new(
                        fixed_x.unwrap_or(grid.min.x),
                        fixed_y.unwrap_or(grid.min.y),
                        fixed_z.unwrap_or(grid.min.z),
                    ),
                    grid.step,
                );
                let sub = analyze_dag_intervals(sub_dag, slice_grid, beardifier_active);
                sub.bounds
                    .get(sub_dag.root as usize)
                    .copied()
                    .unwrap_or(Interval::UNBOUNDED)
            }
        };
    }

    let root = dag.root as usize;
    let const_root = bounds.get(root).and_then(|b| b.exact_const());
    let mut live = vec![false; n];
    if const_root.is_some() {
        return IntervalPlan {
            bounds,
            live,
            const_root,
        };
    }

    // Backward dead-branch liveness pass from `dag.root`.
    if root < n {
        live[root] = true;
    }
    for idx in (0..n).rev() {
        if !live[idx] {
            continue;
        }
        // If this register is provably constant, its inputs are not needed if we short-circuit,
        // but keeping inputs for non-branch ops is cheap; the big win is pruning dead branches.
        match &dag.insts[idx].op {
            DagOp::Const(_)
            | DagOp::GradientClamped { .. }
            | DagOp::Noise { .. }
            | DagOp::ShiftBNoise { .. }
            | DagOp::DistanceToPoint { .. } => {}
            DagOp::ShiftedXzNoise {
                shift_x, shift_z, ..
            } => {
                live[*shift_x as usize] = true;
                live[*shift_z as usize] = true;
            }
            DagOp::ShiftedXyzNoise {
                shift_x,
                shift_y,
                shift_z,
                ..
            } => {
                live[*shift_x as usize] = true;
                live[*shift_y as usize] = true;
                live[*shift_z as usize] = true;
            }
            DagOp::Unary { src, .. }
            | DagOp::BinaryConst { src, .. }
            | DagOp::Clamp { src, .. }
            | DagOp::PowConstBase { exp: src, .. }
            | DagOp::PowConstExp { base: src, .. }
            | DagOp::RangeChoiceConst { input: src, .. } => {
                live[*src as usize] = true;
            }
            DagOp::Binary { lhs, rhs, .. } => {
                live[*lhs as usize] = true;
                live[*rhs as usize] = true;
            }
            DagOp::Lerp {
                alpha,
                first,
                second,
            } => {
                live[*alpha as usize] = true;
                live[*first as usize] = true;
                live[*second as usize] = true;
            }
            DagOp::LerpConstFirst { alpha, second, .. } => {
                live[*alpha as usize] = true;
                live[*second as usize] = true;
            }
            DagOp::LerpConstSecond { alpha, first, .. } => {
                live[*alpha as usize] = true;
                live[*first as usize] = true;
            }
            DagOp::RangeChoice {
                input,
                min_inc,
                max_exc,
                in_range,
                out_range,
            } => {
                live[*input as usize] = true;
                let iv = bounds[*input as usize];
                if iv.hi < *min_inc || iv.lo >= *max_exc {
                    // Always out-of-range: `in_range` subtree is mathematically dead!
                    live[*out_range as usize] = true;
                } else if iv.lo >= *min_inc && iv.hi < *max_exc {
                    // Always in-range: `out_range` subtree is mathematically dead!
                    live[*in_range as usize] = true;
                } else {
                    live[*in_range as usize] = true;
                    live[*out_range as usize] = true;
                }
            }
            DagOp::SingleThreshold {
                input,
                threshold,
                if_below,
                if_above,
            } => {
                live[*input as usize] = true;
                let iv = bounds[*input as usize];
                if iv.hi < *threshold {
                    live[*if_below as usize] = true;
                } else if iv.lo >= *threshold {
                    live[*if_above as usize] = true;
                } else {
                    live[*if_below as usize] = true;
                    live[*if_above as usize] = true;
                }
            }
            DagOp::IntervalSelect {
                input,
                thresholds,
                samplers,
            } => {
                live[*input as usize] = true;
                let iv = bounds[*input as usize];
                for (si, &reg) in samplers.iter().enumerate() {
                    let lo_ok = si == 0 || iv.hi >= thresholds[si - 1];
                    let hi_ok = si >= thresholds.len() || iv.lo < thresholds[si];
                    if lo_ok && hi_ok {
                        live[reg as usize] = true;
                    }
                }
            }
            DagOp::Spline(sp) => mark_spline_live(sp, &mut live),
            DagOp::Round {
                input, multiple, ..
            } => {
                live[*input as usize] = true;
                live[*multiple as usize] = true;
            }
            DagOp::FindTopSurface { upper, .. } => {
                live[*upper as usize] = true;
            }
            DagOp::EndIsland { .. } | DagOp::Beardifier => {}
            DagOp::Interpolated { .. } | DagOp::Upscaled { .. } | DagOp::Slice { .. } => {}
        }
    }

    IntervalPlan {
        bounds,
        live,
        const_root,
    }
}
