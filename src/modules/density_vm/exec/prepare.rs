//! Pre-evaluated descriptors for expensive DAG nodes.

use std::sync::{Arc, Weak};

use crate::modules::beardifier::BeardifierData;
use crate::modules::noise::{NoiseScale, PreparedNoiseStack, Vec3, VolumeGrid};

use super::super::ir::{CompiledDag, DagOp};
use super::eval_compiled_dag;
use super::interp::PreparedInterpolated;

pub(super) enum PreparedNode<'a> {
    None,
    Zero,
    InterpolatedCoarse(PreparedInterpolated),
    FullVolume(Vec<f32>),
    NoiseStack(PreparedNoiseStack<'a>),
}

struct CoarseCacheEntry {
    dag: Weak<CompiledDag>,
    grid: VolumeGrid,
    beardifier_id: u64,
    values: Arc<Vec<f32>>,
}

thread_local! {
    static COARSE_CACHE: std::cell::RefCell<Vec<CoarseCacheEntry>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

const COARSE_CACHE_CAPACITY: usize = 256;

fn eval_coarse_cached(
    sub_dag: &Arc<CompiledDag>,
    grid: VolumeGrid,
    beardifier: Option<&BeardifierData>,
) -> Arc<Vec<f32>> {
    if let Some(values) = lookup_coarse_cache(sub_dag, grid, beardifier) {
        return values;
    }
    let mut values = vec![0.0f32; grid.total()];
    eval_compiled_dag(sub_dag, &mut values, grid, beardifier);
    let values = Arc::new(values);
    let beardifier_id = beardifier.map_or(0, |data| data.id);
    COARSE_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= COARSE_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push(CoarseCacheEntry {
            dag: Arc::downgrade(sub_dag),
            grid,
            beardifier_id,
            values: values.clone(),
        });
    });
    values
}

fn lookup_coarse_cache(
    sub_dag: &Arc<CompiledDag>,
    grid: VolumeGrid,
    beardifier: Option<&BeardifierData>,
) -> Option<Arc<Vec<f32>>> {
    let beardifier_id = beardifier.map_or(0, |data| data.id);
    COARSE_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let hit = cache.iter().enumerate().rev().find_map(|(index, entry)| {
            if entry.grid != grid || entry.beardifier_id != beardifier_id {
                return None;
            }
            let cached_dag = entry.dag.upgrade()?;
            Arc::ptr_eq(&cached_dag, sub_dag).then_some(index)
        });
        if let Some(index) = hit {
            let entry = cache.remove(index);
            let values = entry.values.clone();
            cache.push(entry);
            return Some(values);
        }
        None
    })
}

/// Builds compact L1-friendly descriptors for live `Interpolated`, `Slice`,
/// and 3D `Noise` nodes.
pub(super) fn prepare_nodes<'a>(
    dag: &'a CompiledDag,
    grid: VolumeGrid,
    union_live: &[bool],
    total: usize,
    beardifier: Option<&BeardifierData>,
) -> Vec<PreparedNode<'a>> {
    let (size_x, size_y, size_z) = (grid.size.x, grid.size.y, grid.size.z);
    let (min_x, min_y, min_z) = (grid.min.x, grid.min.y, grid.min.z);
    let (step_x, step_y, step_z) = (grid.step.x, grid.step.y, grid.step.z);
    let mut prepared = Vec::with_capacity(dag.insts.len());
    let single_column = size_x == 1 && size_z == 1;
    let all_live = union_live.is_empty();
    for (idx, inst) in dag.insts.iter().enumerate() {
        if !all_live && !union_live[idx] {
            prepared.push(PreparedNode::None);
            continue;
        }
        match &inst.op {
            DagOp::Interpolated {
                sub_dag,
                cell_xz,
                cell_y,
            } => {
                if step_x == 1 && step_y == 1 && step_z == 1 && *cell_xz > 0 && *cell_y > 0 {
                    // Coarse values depend only on world position when the
                    // sub-DAG has no context-bound or blend inputs. Everything
                    // else stays uncached so guard changes cannot go stale.
                    let cache_safe =
                        !sub_dag.has_blend_density && sub_dag.context_checks.is_empty();
                    let max_x = min_x + size_x as i32 - 1;
                    let max_y = min_y + size_y as i32 - 1;
                    let max_z = min_z + size_z as i32 - 1;
                    let exact_min_cx = min_x.div_euclid(*cell_xz);
                    let exact_min_cz = min_z.div_euclid(*cell_xz);
                    let min_cy = min_y.div_euclid(*cell_y);
                    let max_cx = max_x.div_euclid(*cell_xz);
                    let max_cy = max_y.div_euclid(*cell_y);
                    let max_cz = max_z.div_euclid(*cell_xz);
                    let c_sy = ((max_cy - min_cy + 1)
                        + if max_y.rem_euclid(*cell_y) != 0 { 1 } else { 0 })
                        as usize;
                    let exact_c_sx = ((max_cx - exact_min_cx + 1)
                        + if max_x.rem_euclid(*cell_xz) != 0 {
                            1
                        } else {
                            0
                        }) as usize;
                    let exact_c_sz = ((max_cz - exact_min_cz + 1)
                        + if max_z.rem_euclid(*cell_xz) != 0 {
                            1
                        } else {
                            0
                        }) as usize;
                    let grid_at = |min_cx: i32, min_cz: i32, c_sx: usize, c_sz: usize| {
                        VolumeGrid::new(
                            Vec3::new(c_sx, c_sy, c_sz),
                            Vec3::new(min_cx * *cell_xz, min_cy * *cell_y, min_cz * *cell_xz),
                            Vec3::new(*cell_xz, *cell_y, *cell_xz),
                        )
                    };

                    // Nearby 1xHx1 columns evaluate the same two-cell
                    // interpolation lattice. Snapping to whole cells lets all
                    // columns in one coarse cell share a cached sub-DAG result
                    // without making sparse single-column samples pay for a
                    // wider chunk lattice.
                    let (c_sx, c_sz) = if cache_safe && single_column {
                        (2usize, 2usize)
                    } else {
                        (exact_c_sx, exact_c_sz)
                    };
                    let coarse_grid = grid_at(exact_min_cx, exact_min_cz, c_sx, c_sz);
                    let coarse = if cache_safe {
                        eval_coarse_cached(sub_dag, coarse_grid, beardifier)
                    } else {
                        let mut values = vec![0.0f32; coarse_grid.total()];
                        eval_compiled_dag(sub_dag, &mut values, coarse_grid, beardifier);
                        Arc::new(values)
                    };
                    prepared.push(PreparedNode::InterpolatedCoarse(
                        PreparedInterpolated::prepare(
                            coarse,
                            coarse_grid,
                            grid,
                            *cell_xz as usize,
                            *cell_y as usize,
                        ),
                    ));
                } else {
                    let mut vol_buf = vec![0.0f32; total];
                    eval_compiled_dag(sub_dag, &mut vol_buf, grid, beardifier);
                    prepared.push(PreparedNode::FullVolume(vol_buf));
                }
            }
            DagOp::Slice {
                sub_dag,
                fixed_x,
                fixed_y,
                fixed_z,
            } => {
                let slice_grid = VolumeGrid::new(
                    Vec3::new(
                        if fixed_x.is_some() { 1 } else { size_x },
                        if fixed_y.is_some() { 1 } else { size_y },
                        if fixed_z.is_some() { 1 } else { size_z },
                    ),
                    Vec3::new(
                        fixed_x.unwrap_or(min_x),
                        fixed_y.unwrap_or(min_y),
                        fixed_z.unwrap_or(min_z),
                    ),
                    grid.step,
                );
                let mut slice_buf = vec![0.0f32; slice_grid.total()];
                eval_compiled_dag(sub_dag, &mut slice_buf, slice_grid, beardifier);
                prepared.push(PreparedNode::FullVolume(slice_buf));
            }
            DagOp::Noise {
                layers,
                xz_scale,
                y_scale,
            } if !inst.y_invariant && !layers.is_empty() => {
                prepared.push(PreparedNode::NoiseStack(PreparedNoiseStack::prepare(
                    layers,
                    grid,
                    NoiseScale::new(*xz_scale, *y_scale, 1.0),
                )));
            }
            DagOp::Beardifier => match beardifier {
                Some(data) => {
                    let mut buf = vec![0.0f32; total];
                    if data.fill_grid(&mut buf, grid) {
                        prepared.push(PreparedNode::FullVolume(buf));
                    } else {
                        prepared.push(PreparedNode::Zero);
                    }
                }
                None => prepared.push(PreparedNode::Zero),
            },
            _ => prepared.push(PreparedNode::None),
        }
    }
    prepared
}
