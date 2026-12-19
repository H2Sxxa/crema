//! Pre-evaluated descriptors for expensive DAG nodes.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Weak};

use crate::modules::beardifier::BeardifierData;
use crate::modules::noise::{NoiseScale, PreparedNoiseStack, Vec3, VolumeGrid};
use crate::versions::DensityLayout;

use super::super::ir::{CompiledDag, DagOp};
use super::eval_compiled_dag;
use super::interp::{InterpGeometry, PreparedInterpGroup, PreparedInterpolated};
use super::upscale::eval_upscaled_volume;

pub(super) enum PreparedNode<'a> {
    None,
    Zero,
    InterpolatedCoarse(PreparedInterpolated),
    InterpGroupLeader(Arc<PreparedInterpGroup>),
    InterpGroupMember,
    FullVolume(Vec<f32>),
    NoiseStack(PreparedNoiseStack<'a>),
}

struct CoarseCacheEntry {
    dag: Weak<CompiledDag>,
    values: Arc<Vec<f32>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CoarseKey {
    dag: usize,
    size: [usize; 3],
    min: [i32; 3],
    step: [i32; 3],
    beardifier_id: u64,
}

impl CoarseKey {
    fn new(dag: &Arc<CompiledDag>, grid: VolumeGrid, beardifier_id: u64) -> Self {
        Self {
            dag: Arc::as_ptr(dag) as usize,
            size: [grid.size.x, grid.size.y, grid.size.z],
            min: [grid.min.x, grid.min.y, grid.min.z],
            step: [grid.step.x, grid.step.y, grid.step.z],
            beardifier_id,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CoarseColumnKey {
    dag: usize,
    cx: i32,
    cz: i32,
    min_cy: i32,
    c_sy: usize,
    cell_xz: i32,
    cell_y: i32,
    beardifier_id: u64,
}

thread_local! {
    static COARSE_CACHE: std::cell::RefCell<(
        HashMap<CoarseKey, CoarseCacheEntry>,
        VecDeque<CoarseKey>,
    )> = std::cell::RefCell::new((HashMap::new(), VecDeque::new()));
    static COARSE_COLUMN_CACHE: std::cell::RefCell<(
        HashMap<CoarseColumnKey, CoarseCacheEntry>,
        VecDeque<CoarseColumnKey>,
    )> = std::cell::RefCell::new((HashMap::new(), VecDeque::new()));
}

const COARSE_CACHE_CAPACITY: usize = 256;
const COARSE_COLUMN_CACHE_CAPACITY: usize = 512;

fn cache_lookup<K: Copy + Eq + Hash>(
    entries: &HashMap<K, CoarseCacheEntry>,
    key: K,
) -> Option<Arc<Vec<f32>>> {
    let entry = entries.get(&key)?;
    entry.dag.upgrade()?;
    Some(entry.values.clone())
}

fn cache_store<K: Copy + Eq + Hash>(
    entries: &mut HashMap<K, CoarseCacheEntry>,
    order: &mut VecDeque<K>,
    key: K,
    dag: &Arc<CompiledDag>,
    values: &Arc<Vec<f32>>,
    capacity: usize,
) {
    if !entries.contains_key(&key) && entries.len() >= capacity {
        if let Some(oldest) = order.pop_front() {
            entries.remove(&oldest);
        }
    }
    if let Some(index) = order.iter().position(|queued| *queued == key) {
        order.remove(index);
    }
    entries.insert(
        key,
        CoarseCacheEntry {
            dag: Arc::downgrade(dag),
            values: values.clone(),
        },
    );
    order.push_back(key);
}

fn eval_coarse_cached(
    sub_dag: &Arc<CompiledDag>,
    grid: VolumeGrid,
    beardifier: Option<&BeardifierData>,
) -> Arc<Vec<f32>> {
    let beardifier_id = beardifier.map_or(0, |data| data.id);
    let key = CoarseKey::new(sub_dag, grid, beardifier_id);
    let cached = COARSE_CACHE.with(|cache| {
        let (entries, _) = &*cache.borrow();
        cache_lookup(entries, key)
    });
    if let Some(values) = cached {
        return values;
    }
    let mut values = vec![0.0f32; grid.total()];
    eval_compiled_dag(sub_dag, &mut values, grid, beardifier);
    let values = Arc::new(values);
    COARSE_CACHE.with(|cache| {
        let (entries, order) = &mut *cache.borrow_mut();
        cache_store(entries, order, key, sub_dag, &values, COARSE_CACHE_CAPACITY);
    });
    values
}

/// Evaluates one coarse `(cx, cz)` column of `c_sy` Y samples. Dense column
/// sampling touches the same corners from neighboring cells, so caching whole
/// columns avoids both the per-cell 2x2 over-fetch for aligned columns and the
/// duplicate work across shared cell boundaries.
#[allow(clippy::too_many_arguments)]
fn eval_coarse_column(
    sub_dag: &Arc<CompiledDag>,
    cx: i32,
    cz: i32,
    min_cy: i32,
    c_sy: usize,
    cell_xz: i32,
    cell_y: i32,
    beardifier: Option<&BeardifierData>,
) -> Arc<Vec<f32>> {
    let beardifier_id = beardifier.map_or(0, |data| data.id);
    let key = CoarseColumnKey {
        dag: Arc::as_ptr(sub_dag) as usize,
        cx,
        cz,
        min_cy,
        c_sy,
        cell_xz,
        cell_y,
        beardifier_id,
    };
    let cached = COARSE_COLUMN_CACHE.with(|cache| {
        let (entries, _) = &*cache.borrow();
        cache_lookup(entries, key)
    });
    if let Some(values) = cached {
        return values;
    }
    let grid = VolumeGrid::new(
        Vec3::new(1, c_sy, 1),
        Vec3::new(cx * cell_xz, min_cy * cell_y, cz * cell_xz),
        Vec3::new(cell_xz, cell_y, cell_xz),
    );
    let mut buf = vec![0.0f32; c_sy];
    eval_compiled_dag(sub_dag, &mut buf, grid, beardifier);
    let values = Arc::new(buf);
    COARSE_COLUMN_CACHE.with(|cache| {
        let (entries, order) = &mut *cache.borrow_mut();
        cache_store(
            entries,
            order,
            key,
            sub_dag,
            &values,
            COARSE_COLUMN_CACHE_CAPACITY,
        );
    });
    values
}

/// Builds compact L1-friendly descriptors for live `Interpolated`, `Slice`,
/// and 3D `Noise` nodes.
pub(super) fn prepare_nodes<'a>(
    dag: &'a CompiledDag,
    grid: VolumeGrid,
    union_live: &[bool],
    total: usize,
    beardifier: Option<&BeardifierData>,
    layout: DensityLayout,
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
                    // Native execution implies the root guard resolved every
                    // context check to its compiled fallback and saw an empty
                    // Blender, so these sub-DAGs are context-free here. Any
                    // context change sends the whole bound back to Java, so a
                    // cached lattice can never be read under different guards.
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

                    // A 1xHx1 sample only needs the corners its own X/Z
                    // fractions touch (one per aligned axis, two otherwise).
                    // Caching whole coarse columns lets neighboring cells and
                    // sparse aligned samples share exactly those corners
                    // instead of over-fetching a fixed 2x2 lattice.
                    let (c_sx, c_sz) = (exact_c_sx, exact_c_sz);
                    let coarse_grid = grid_at(exact_min_cx, exact_min_cz, c_sx, c_sz);
                    let coarse = if single_column {
                        let mut buf = vec![0.0f32; c_sx * c_sy * c_sz];
                        for iz in 0..c_sz {
                            for ix in 0..c_sx {
                                let column = eval_coarse_column(
                                    sub_dag,
                                    exact_min_cx + ix as i32,
                                    exact_min_cz + iz as i32,
                                    min_cy,
                                    c_sy,
                                    *cell_xz,
                                    *cell_y,
                                    beardifier,
                                );
                                let base =
                                    layout.volume_index(ix, 0, iz, c_sx, c_sy, c_sz);
                                let len = column.len().min(c_sy);
                                buf[base..base + len].copy_from_slice(&column[..len]);
                            }
                        }
                        Arc::new(buf)
                    } else {
                        eval_coarse_cached(sub_dag, coarse_grid, beardifier)
                    };
                    prepared.push(PreparedNode::InterpolatedCoarse(
                        PreparedInterpolated::prepare(
                            coarse,
                            coarse_grid,
                            grid,
                            *cell_xz as usize,
                            *cell_y as usize,
                            layout,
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
            DagOp::Upscaled { sub_dag, axes } => {
                prepared.push(PreparedNode::FullVolume(eval_upscaled_volume(
                    sub_dag,
                    axes,
                    grid,
                    beardifier,
                )));
            }
            DagOp::Noise {
                layers,
                xz_scale,
                y_scale,
            } if !inst.y_invariant && !layers.is_empty() => {
                let stack = PreparedNoiseStack::prepare(
                    layers,
                    grid,
                    NoiseScale::new(*xz_scale, *y_scale, 1.0),
                );
                if total <= 2048 {
                    let mut buf = vec![0.0f32; total];
                    stack.eval_volume(&mut buf, grid);
                    prepared.push(PreparedNode::FullVolume(buf));
                } else {
                    prepared.push(PreparedNode::NoiseStack(stack));
                }
            }
            DagOp::Beardifier => match beardifier {
                Some(data) => {
                    let mut buf = vec![0.0f32; total];
                    if data.fill_grid_zeroed(&mut buf, grid) {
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
    group_interpolated(&mut prepared);
    prepared
}

/// Merges interpolated nodes that share an identical coarse lattice into one
/// interleaved 8-lane lattice evaluated by a single AVX2 pass.
fn group_interpolated(prepared: &mut [PreparedNode<'_>]) {
    let mut groups: HashMap<InterpGeometry, Vec<usize>> = HashMap::new();
    for (idx, node) in prepared.iter().enumerate() {
        if let PreparedNode::InterpolatedCoarse(pi) = node {
            if pi.use_avx2() {
                groups.entry(pi.geometry()).or_default().push(idx);
            }
        }
    }
    for idxs in groups.into_values() {
        if idxs.len() < 2 || idxs.len() > 8 {
            continue;
        }
        let mut combined = Vec::new();
        let mut columns = Vec::new();
        let mut y = None;
        let mut use_avx2 = false;
        for (member, &idx) in idxs.iter().enumerate() {
            let pi = match std::mem::replace(&mut prepared[idx], PreparedNode::None) {
                PreparedNode::InterpolatedCoarse(pi) => pi,
                _ => continue,
            };
            if member == 0 {
                let len = pi.coarse().len();
                combined = vec![0.0f32; len * 8];
                columns = pi.columns().to_vec();
                y = Some(pi.y().clone());
                use_avx2 = pi.use_avx2();
            }
            for (point, &value) in pi.coarse().iter().enumerate() {
                combined[point * 8 + member] = value;
            }
        }
        let group = Arc::new(PreparedInterpGroup::new(
            Arc::new(combined),
            columns,
            y.expect("group leader"),
            idxs.clone(),
            use_avx2,
        ));
        prepared[idxs[0]] = PreparedNode::InterpGroupLeader(group);
        for &idx in &idxs[1..] {
            prepared[idx] = PreparedNode::InterpGroupMember;
        }
    }
}
