//! Pre-evaluated descriptors for expensive DAG nodes.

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
    for (idx, inst) in dag.insts.iter().enumerate() {
        if !union_live[idx] {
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
                    let max_x = min_x + size_x as i32 - 1;
                    let max_y = min_y + size_y as i32 - 1;
                    let max_z = min_z + size_z as i32 - 1;
                    let min_cx = min_x.div_euclid(*cell_xz);
                    let min_cy = min_y.div_euclid(*cell_y);
                    let min_cz = min_z.div_euclid(*cell_xz);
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
                    let coarse_grid = VolumeGrid::new(
                        Vec3::new(c_sx, c_sy, c_sz),
                        Vec3::new(min_cx * *cell_xz, min_cy * *cell_y, min_cz * *cell_xz),
                        Vec3::new(*cell_xz, *cell_y, *cell_xz),
                    );

                    let mut coarse = vec![0.0f32; coarse_grid.total()];
                    eval_compiled_dag(sub_dag, &mut coarse, coarse_grid, beardifier);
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
