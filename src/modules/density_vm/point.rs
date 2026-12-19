//! Single-point DAG evaluation for `FindTopSurface`-style downward scans.
//!
//! The packet executor is optimized for whole volumes; this evaluator keeps the
//! same op semantics but avoids allocating a 1x1x1 volume for every scan step.

use std::cell::RefCell;

use crate::modules::noise::{VolumeGrid, eval_noise_layers_point, eval_noise_layers_point_shifted};
use crate::versions::DensityLayout;

use super::ir::{CompiledDag, DagOp};
use super::scalar::{apply_binary, apply_distance, apply_round, apply_unary, eval_interval_index};

const POINT_SCALARS_STACK: usize = 128;

thread_local! {
    static POINT_SCRATCH: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
}

/// Returns `true` when every instruction can be evaluated pointwise.
pub(super) fn supports_point_eval(dag: &CompiledDag) -> bool {
    fn visit(dag: &CompiledDag, depth: usize, inside_interpolated: bool) -> bool {
        if depth > 32 || dag.has_beardifier {
            return false;
        }
        dag.insts.iter().all(|inst| match &inst.op {
            // Nested interpolation would need the inner sampler's coarse-volume
            // semantics rather than its pointwise form, so keep it conservative.
            DagOp::Interpolated {
                sub_dag,
                cell_xz,
                cell_y,
            } => {
                !inside_interpolated
                    && *cell_xz > 0
                    && *cell_y > 0
                    && visit(sub_dag, depth + 1, true)
            }
            DagOp::Upscaled { .. } => false,
            DagOp::Slice { sub_dag, .. } => visit(sub_dag, depth + 1, inside_interpolated),
            DagOp::FindTopSurface { density, .. } => visit(density, depth + 1, inside_interpolated),
            _ => true,
        })
    }
    visit(dag, 0, false)
}

/// Evaluates one block position through the thread-local scratch pool.
///
/// Returns `None` when the DAG contains nodes the point evaluator cannot
/// reproduce (interpolated volumes, beardifier contributions, or nesting that
/// is too deep).
pub(super) fn eval_dag_point_cached(dag: &CompiledDag, x: i32, y: i32, z: i32) -> Option<f32> {
    if !supports_point_eval_cached(dag) {
        return None;
    }
    if dag.insts.len() <= POINT_SCALARS_STACK {
        let mut scalars = [0.0f32; POINT_SCALARS_STACK];
        let mut pool = Vec::new();
        return Some(eval_dag_point_into(
            dag,
            &mut scalars[..dag.insts.len()],
            x,
            y,
            z,
            0,
            &mut pool,
        ));
    }
    POINT_SCRATCH.with(|pool| {
        let mut pool = pool.borrow_mut();
        Some(eval_dag_point(dag, x, y, z, 0, &mut pool))
    })
}

fn supports_point_eval_cached(dag: &CompiledDag) -> bool {
    *dag.point_supported.get_or_init(|| supports_point_eval(dag))
}

/// Pointwise evaluation for tiny volumes, avoiding slab/prepared setup.
pub(super) fn eval_dag_points_small(
    dag: &CompiledDag,
    dst: &mut [f32],
    grid: VolumeGrid,
    layout: DensityLayout,
) {
    let (size_x, size_y, size_z) = (grid.size.x, grid.size.y, grid.size.z);
    let (min_x, min_y, min_z) = (grid.min.x, grid.min.y, grid.min.z);
    let (step_x, step_y, step_z) = (grid.step.x, grid.step.y, grid.step.z);
    let mut pool = Vec::new();
    let mut idx = 0usize;
    let mut emit_column = |ix: usize, iz: usize| {
        let x = min_x + (ix as i32) * step_x;
        let z = min_z + (iz as i32) * step_z;
        for iy in 0..size_y {
            let y = min_y + (iy as i32) * step_y;
            dst[idx] = eval_dag_point(dag, x, y, z, 0, &mut pool);
            idx += 1;
        }
    };
    match layout {
        DensityLayout::Zxy => {
            for iz in 0..size_z {
                for ix in 0..size_x {
                    emit_column(ix, iz);
                }
            }
        }
        DensityLayout::Xzy => {
            for ix in 0..size_x {
                for iz in 0..size_z {
                    emit_column(ix, iz);
                }
            }
        }
    }
}

/// Scans downward for the first `density > 0` sample, mirroring
/// `FindTopSurfaceFunction$Sampler#findSurfaceFrom`.
pub(super) fn find_top_surface(
    density: &CompiledDag,
    bx: i32,
    bz: i32,
    upper: f32,
    lower_bound: i32,
    cell_height: i32,
) -> f32 {
    POINT_SCRATCH.with(|pool| {
        let mut pool = pool.borrow_mut();
        find_top_surface_with_pool(
            density,
            bx,
            bz,
            upper,
            lower_bound,
            cell_height,
            0,
            &mut pool,
        )
    })
}

fn find_top_surface_with_pool(
    density: &CompiledDag,
    bx: i32,
    bz: i32,
    upper: f32,
    lower_bound: i32,
    cell_height: i32,
    depth: usize,
    pool: &mut Vec<Vec<f32>>,
) -> f32 {
    if cell_height <= 0 {
        return lower_bound as f32;
    }
    let cell = cell_height as f32;
    let mut y = ((upper / cell).floor() as i32) * cell_height;
    if y <= lower_bound {
        return lower_bound as f32;
    }
    while y >= lower_bound {
        if eval_dag_point(density, bx, y, bz, depth, pool) > 0.0 {
            return y as f32;
        }
        y -= cell_height;
    }
    lower_bound as f32
}

fn eval_dag_point(
    dag: &CompiledDag,
    x: i32,
    y: i32,
    z: i32,
    depth: usize,
    pool: &mut Vec<Vec<f32>>,
) -> f32 {
    if pool.len() <= depth {
        pool.resize_with(depth + 1, Vec::<f32>::new);
    }
    let mut scalars = std::mem::take(&mut pool[depth]);
    scalars.resize(dag.insts.len(), 0.0);
    let value = eval_dag_point_into(dag, &mut scalars, x, y, z, depth, pool);
    pool[depth] = scalars;
    value
}

fn eval_dag_point_into(
    dag: &CompiledDag,
    scalars: &mut [f32],
    x: i32,
    y: i32,
    z: i32,
    depth: usize,
    pool: &mut Vec<Vec<f32>>,
) -> f32 {
    for (idx, inst) in dag.insts.iter().enumerate() {
        let value = match &inst.op {
            DagOp::Const(c) => *c,
            DagOp::GradientClamped {
                axis,
                from_coord,
                min_coord,
                max_coord,
                from_val,
                factor,
            } => {
                let coord = match *axis {
                    0 => x,
                    1 => y,
                    _ => z,
                };
                let delta = coord.clamp(*min_coord, *max_coord) - *from_coord;
                *from_val + (delta as f32) * *factor
            }
            DagOp::Noise {
                layers,
                xz_scale,
                y_scale,
            } => eval_noise_layers_point(layers, x as f64, y as f64, z as f64, *xz_scale, *y_scale),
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
                    layers, x as f64, y as f64, z as f64, sx, 0.0, sz, *xz_scale, *y_scale,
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
                    layers, x as f64, y as f64, z as f64, sx, sy, sz, *xz_scale, *y_scale,
                )
            }
            DagOp::ShiftBNoise { layers } => {
                4.0 * eval_noise_layers_point(layers, z as f64, x as f64, 0.0, 0.25, 0.25)
            }
            DagOp::DistanceToPoint {
                x: tx,
                y: ty,
                z: tz,
                metric,
            } => apply_distance(
                *metric,
                *tx as f32 - x as f32,
                *ty as f32 - y as f32,
                *tz as f32 - z as f32,
            ),
            DagOp::Round {
                kind,
                input,
                multiple,
            } => apply_round(*kind, scalars[*input as usize], scalars[*multiple as usize]),
            DagOp::EndIsland { noise } => noise.end_island_value(x, z),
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
                let branch = eval_interval_index(thresholds, scalars[*input as usize]);
                scalars[samplers[branch] as usize]
            }
            DagOp::PowConstBase { base, exp } => base.powf(scalars[*exp as usize] as f64) as f32,
            DagOp::PowConstExp { base, exp } => (scalars[*base as usize] as f64).powf(*exp) as f32,
            DagOp::Spline(sp) => sp.eval(&|reg| scalars[reg as usize]),
            DagOp::Slice {
                sub_dag,
                fixed_x,
                fixed_y,
                fixed_z,
            } => eval_dag_point(
                sub_dag,
                fixed_x.unwrap_or(x),
                fixed_y.unwrap_or(y),
                fixed_z.unwrap_or(z),
                depth + 1,
                pool,
            ),
            DagOp::FindTopSurface {
                density,
                upper,
                lower_bound,
                cell_height,
            } => find_top_surface_with_pool(
                density,
                x,
                z,
                scalars[*upper as usize],
                *lower_bound,
                *cell_height,
                depth + 1,
                pool,
            ),
            DagOp::Interpolated {
                sub_dag,
                cell_xz,
                cell_y,
            } => eval_interpolated_point(sub_dag, *cell_xz, *cell_y, x, y, z, depth, pool),
            DagOp::Upscaled { .. } => unreachable!("UpscaleFunction is not point-evaluable"),
            DagOp::Beardifier => 0.0,
        };
        scalars[idx] = value;
    }
    scalars[dag.root as usize]
}

/// Mirrors `InterpolatedFunction$Sampler#sampleValue`: on-cell points delegate
/// to the input sampler; off-cell points sample the 2x2x2 coarse cell and
/// trilinearly interpolate with `Mth.lerp3`.
fn eval_interpolated_point(
    sub_dag: &CompiledDag,
    cell_xz: i32,
    cell_y: i32,
    x: i32,
    y: i32,
    z: i32,
    depth: usize,
    pool: &mut Vec<Vec<f32>>,
) -> f32 {
    let ix = x.rem_euclid(cell_xz);
    let iy = y.rem_euclid(cell_y);
    let iz = z.rem_euclid(cell_xz);
    if ix == 0 && iy == 0 && iz == 0 {
        return eval_dag_point(sub_dag, x, y, z, depth + 1, pool);
    }
    let bx = x - ix;
    let by = y - iy;
    let bz = z - iz;
    let v000 = eval_dag_point(sub_dag, bx, by, bz, depth + 1, pool);
    let v100 = eval_dag_point(sub_dag, bx + cell_xz, by, bz, depth + 1, pool);
    let v010 = eval_dag_point(sub_dag, bx, by + cell_y, bz, depth + 1, pool);
    let v110 = eval_dag_point(sub_dag, bx + cell_xz, by + cell_y, bz, depth + 1, pool);
    let v001 = eval_dag_point(sub_dag, bx, by, bz + cell_xz, depth + 1, pool);
    let v101 = eval_dag_point(sub_dag, bx + cell_xz, by, bz + cell_xz, depth + 1, pool);
    let v011 = eval_dag_point(sub_dag, bx, by + cell_y, bz + cell_xz, depth + 1, pool);
    let v111 = eval_dag_point(
        sub_dag,
        bx + cell_xz,
        by + cell_y,
        bz + cell_xz,
        depth + 1,
        pool,
    );
    let dx = ix as f32 / cell_xz as f32;
    let dy = iy as f32 / cell_y as f32;
    let dz = iz as f32 / cell_xz as f32;
    let low = lerp(dy, lerp(dx, v000, v100), lerp(dx, v010, v110));
    let high = lerp(dy, lerp(dx, v001, v101), lerp(dx, v011, v111));
    lerp(dz, low, high)
}

#[inline]
fn lerp(t: f32, a: f32, b: f32) -> f32 {
    a + t * (b - a)
}
