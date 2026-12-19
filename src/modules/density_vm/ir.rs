//! Flat SSA intermediate representation for compiled MC 26.3 `DensitySampler` DAGs.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use mocha_jvm::jni::objects::GlobalRef;

use crate::modules::noise::NoiseLayerSpec;
use crate::modules::noise::SimplexPerm;
use crate::modules::noise::UpscaleAxisSpec;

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

#[derive(Clone, Copy, Debug)]
pub enum DistanceMetric {
    Euclidean,
    EuclideanSquared,
    Manhattan,
    Chebyshev,
}

#[derive(Clone, Copy, Debug)]
pub enum RoundKind {
    Floor,
    Round,
    Ceil,
    Truncate,
}

/// Runtime identity check for a `ContextBoundSampler` node.
///
/// Native evaluation is only valid when the bound context resolves `key` to
/// `fallback` (or omits the key entirely, which also yields `fallback`).
#[derive(Clone)]
pub struct ContextBoundCheck {
    pub key: GlobalRef,
    pub fallback: GlobalRef,
    pub fallback_is_zero_constant: bool,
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
                let base = v0 + t * (v1 - v0);
                let slope = p + t * (q - p);
                base + t * (1.0 - t) * slope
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
    /// MC 26.4 `UpscaleFunction$Sampler` / `NearestNeighborSampler`: sample the
    /// input on a coarse cell lattice, then upscale to the output volume.
    Upscaled {
        sub_dag: Arc<CompiledDag>,
        axes: [UpscaleAxisSpec; 3],
    },
    /// Fixed-coordinate slice (`SliceFunction$XzSampler` / `YSampler` / `XSampler` / `ZSampler`).
    Slice {
        sub_dag: Arc<CompiledDag>,
        fixed_x: Option<i32>,
        fixed_y: Option<i32>,
        fixed_z: Option<i32>,
    },
    /// `ShiftNoiseFunction$ShiftB$1`: `noise.get(z * 0.25, x * 0.25, 0) * 4`.
    ShiftBNoise {
        layers: Arc<Vec<NoiseLayerSpec>>,
    },
    /// `DistanceToPointFunction$Sampler`.
    DistanceToPoint {
        x: i32,
        y: i32,
        z: i32,
        metric: DistanceMetric,
    },
    /// `RoundFunction$Sampler` / `RoundFunction$IntegerMultipleSampler`.
    Round {
        kind: RoundKind,
        input: u16,
        multiple: u16,
    },
    /// `FindTopSurfaceFunction$Sampler`; Y-invariant when `upper` is Y-invariant.
    FindTopSurface {
        density: Arc<CompiledDag>,
        upper: u16,
        lower_bound: i32,
        cell_height: i32,
    },
    /// `EndIslandFunction$Sampler`: height from a 2D simplex-noise island field.
    EndIsland {
        noise: Arc<SimplexPerm>,
    },
    /// `ContextBoundSampler(BEARDIFIER, zero)`: the per-chunk beard offset.
    /// Evaluated from a precomputed volume supplied by the bound context.
    Beardifier,
}

#[derive(Clone)]
pub struct DagInst {
    pub op: DagOp,
    pub y_invariant: bool,
}

/// One scheduled step of an 8-lane packet program.
#[derive(Clone, Copy, Debug)]
pub enum DagStep {
    Inst(usize),
    Kernel(usize),
}

#[derive(Clone)]
pub struct CompiledDag {
    /// Process-unique identity for caches that outlive one sampler instance.
    pub(crate) uid: u64,
    pub insts: Vec<DagInst>,
    pub root: u16,
    pub has_blend_density: bool,
    pub has_beardifier: bool,
    pub context_checks: Arc<Vec<ContextBoundCheck>>,
    /// A Y-dependent `FindTopSurfaceFunction$Sampler` requires a `sizeY == 1`
    /// volume at the JNI entrypoints; callers must fall back to Java when this
    /// is set and `sizeY != 1`.
    pub requires_single_y: bool,
    pub hoisted_2d_count: usize,
    pub interp_count: usize,
    pub jit_kernels: Vec<Arc<JitKernel>>,
    pub(crate) all_live_steps: OnceLock<Vec<DagStep>>,
    pub(crate) point_supported: OnceLock<bool>,
}

static NEXT_DAG_UID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_dag_uid() -> u64 {
    NEXT_DAG_UID.fetch_add(1, Ordering::Relaxed)
}

#[cfg(test)]
impl Default for CompiledDag {
    fn default() -> Self {
        Self {
            uid: next_dag_uid(),
            insts: Vec::new(),
            root: 0,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 0,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: OnceLock::new(),
            point_supported: OnceLock::new(),
        }
    }
}

impl CompiledDag {
    /// Native evaluation must re-check the Java context before using this DAG.
    pub fn requires_context_guard(&self) -> bool {
        self.has_blend_density || self.has_beardifier || !self.context_checks.is_empty()
    }

    /// Packet program used by `1 x height x 1` column volumes, where every
    /// reachable instruction is live and Y-slab pruning is pure overhead.
    pub fn all_live_steps(&self) -> &[DagStep] {
        self.all_live_steps.get_or_init(|| {
            let mut steps = Vec::new();
            let mut jit_idx = 0usize;
            let mut r = 0usize;
            while r < self.insts.len() {
                while jit_idx < self.jit_kernels.len() && self.jit_kernels[jit_idx].end_inst <= r {
                    jit_idx += 1;
                }
                if jit_idx < self.jit_kernels.len() && self.jit_kernels[jit_idx].start_inst == r {
                    steps.push(DagStep::Kernel(jit_idx));
                    r = self.jit_kernels[jit_idx].end_inst;
                    jit_idx += 1;
                    continue;
                }
                if !self.insts[r].y_invariant {
                    steps.push(DagStep::Inst(r));
                }
                r += 1;
            }
            steps
        })
    }
}

/// Returns whether every reachable node can be evaluated at a single `(x, y, z)` point.
///
/// `InterpolatedFunction` needs a coarse volume and is therefore only volume-evaluable.
pub fn insts_point_evaluable(insts: &[DagInst]) -> bool {
    insts.iter().all(|inst| match &inst.op {
        DagOp::Interpolated { .. } | DagOp::Upscaled { .. } | DagOp::Beardifier => false,
        DagOp::Slice { sub_dag, .. }
        | DagOp::FindTopSurface {
            density: sub_dag, ..
        } => insts_point_evaluable(&sub_dag.insts),
        _ => true,
    })
}
