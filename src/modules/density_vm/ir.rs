//! Flat SSA intermediate representation for compiled MC 26.3 `DensitySampler` DAGs.

use std::sync::Arc;

use crate::modules::noise::NoiseLayerSpec;

use super::jit::JitKernel;


#[derive(Clone, Copy, Debug)]
pub enum UnaryOp {
    Abs,
    Square,
    Cube,
    Squeeze,
    Negate,
    Sqrt,
    Reciprocal,
    Sign,
    Log,
    LeakyRelu,
}

#[derive(Clone, Copy, Debug)]
pub enum BinaryOp {
    Add,
    Mul,
    Min,
    Max,
    Div,
    Pow,
}

#[derive(Clone)]
pub enum CompiledSpline {
    Constant(f32),
    Multipoint {
        coord_reg: u16,
        locations: Vec<f32>,
        values: Vec<CompiledSpline>,
        derivatives: Vec<f32>,
    },
}

impl CompiledSpline {
    #[inline]
    pub(super) fn eval(&self, get_reg: &impl Fn(u16) -> f32) -> f32 {
        match self {
            Self::Constant(v) => *v,
            Self::Multipoint {
                coord_reg,
                locations,
                values,
                derivatives,
            } => {
                let c = get_reg(*coord_reg);
                let n = locations.len();
                if n == 0 {
                    return 0.0;
                }
                if c < locations[0] {
                    let v0 = values[0].eval(get_reg);
                    let d0 = derivatives[0];
                    return if d0 == 0.0 {
                        v0
                    } else {
                        v0 + d0 * (c - locations[0])
                    };
                }
                let last = n - 1;
                if c >= locations[last] {
                    let vl = values[last].eval(get_reg);
                    let dl = derivatives[last];
                    return if dl == 0.0 {
                        vl
                    } else {
                        vl + dl * (c - locations[last])
                    };
                }
                // Binary search for interval `locations[i] <= c < locations[i + 1]`
                let mut lo = 0usize;
                let mut hi = last;
                while lo + 1 < hi {
                    let mid = (lo + hi) >> 1;
                    if locations[mid] <= c {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let loc0 = locations[lo];
                let loc1 = locations[lo + 1];
                let span = loc1 - loc0;
                let t = (c - loc0) / span;
                let v0 = values[lo].eval(get_reg);
                let v1 = values[lo + 1].eval(get_reg);
                let d0 = derivatives[lo];
                let d1 = derivatives[lo + 1];
                let p = d0 * span - (v1 - v0);
                let q = -d1 * span + (v1 - v0);
                v0 + t * (v1 - v0) + t * (1.0 - t) * (p * (1.0 - t) + q * t)
            }
        }
    }

    pub(super) fn is_y_invariant(&self, y_inv: &[bool]) -> bool {
        match self {
            Self::Constant(_) => true,
            Self::Multipoint {
                coord_reg, values, ..
            } => y_inv[*coord_reg as usize] && values.iter().all(|v| v.is_y_invariant(y_inv)),
        }
    }
}

#[derive(Clone)]
pub enum DagOp {
    Const(f32),
    GradientClamped {
        /// 0 = X, 1 = Y, 2 = Z
        axis: u8,
        from_coord: i32,
        min_coord: i32,
        max_coord: i32,
        from_val: f32,
        factor: f32,
    },
    Noise {
        layers: Arc<Vec<NoiseLayerSpec>>,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedXzNoise {
        shift_x: u16,
        shift_z: u16,
        layers: Arc<Vec<NoiseLayerSpec>>,
        xz_scale: f64,
        y_scale: f64,
    },
    ShiftedXyzNoise {
        shift_x: u16,
        shift_y: u16,
        shift_z: u16,
        layers: Arc<Vec<NoiseLayerSpec>>,
        xz_scale: f64,
        y_scale: f64,
    },
    Unary {
        op: UnaryOp,
        src: u16,
        param: f32,
    },
    Binary {
        op: BinaryOp,
        lhs: u16,
        rhs: u16,
    },
    BinaryConst {
        op: BinaryOp,
        src: u16,
        c: f32,
    },
    Clamp {
        src: u16,
        min: f32,
        max: f32,
    },
    Lerp {
        alpha: u16,
        first: u16,
        second: u16,
    },
    LerpConstFirst {
        alpha: u16,
        first: f32,
        second: u16,
    },
    LerpConstSecond {
        alpha: u16,
        first: u16,
        second: f32,
    },
    RangeChoice {
        input: u16,
        min_inc: f32,
        max_exc: f32,
        in_range: u16,
        out_range: u16,
    },
    RangeChoiceConst {
        input: u16,
        min_inc: f32,
        max_exc: f32,
        in_range: f32,
        out_range: f32,
    },
    SingleThreshold {
        input: u16,
        threshold: f32,
        if_below: u16,
        if_above: u16,
    },
    IntervalSelect {
        input: u16,
        thresholds: Vec<f32>,
        samplers: Vec<u16>,
    },
    PowConstBase {
        base: f64,
        exp: u16,
    },
    PowConstExp {
        base: u16,
        exp: f64,
    },
    Spline(CompiledSpline),
    /// Pre-evaluated 3D volume op (`InterpolatedFunction$Sampler`) referenced by index
    /// into `precomputed_volumes` during column execution.
    Interpolated {
        sub_dag: Arc<CompiledDag>,
        cell_xz: i32,
        cell_y: i32,
    },
    /// Fixed-coordinate slice (`SliceFunction$XzSampler` / `YSampler` / `XSampler` / `ZSampler`).
    Slice {
        sub_dag: Arc<CompiledDag>,
        fixed_x: Option<i32>,
        fixed_y: Option<i32>,
        fixed_z: Option<i32>,
    },
}

#[derive(Clone)]
pub struct DagInst {
    pub op: DagOp,
    pub y_invariant: bool,
}

#[derive(Clone)]
pub struct CompiledDag {
    pub insts: Vec<DagInst>,
    pub root: u16,
    pub has_blend_density: bool,
    pub hoisted_2d_count: usize,
    pub interp_count: usize,
    pub jit_kernels: Vec<Arc<JitKernel>>,
}

