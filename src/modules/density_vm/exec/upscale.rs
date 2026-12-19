//! Pre-evaluation of MC 26.4 `UpscaleFunction$Sampler` DAG nodes.

use std::sync::Arc;

use crate::modules::beardifier::BeardifierData;
use crate::modules::noise::upscale::{AxisPlan, plan_upsample, upscale_volume_f32};
use crate::modules::noise::{UpscaleAxisSpec, Vec3, VolumeGrid};
use crate::versions::DensityLayout;

use super::super::ir::CompiledDag;
use super::eval_compiled_dag;

pub(super) fn eval_upscaled_volume(
    sub_dag: &Arc<CompiledDag>,
    axes: &[UpscaleAxisSpec; 3],
    grid: VolumeGrid,
    beardifier: Option<&BeardifierData>,
) -> Vec<f32> {
    let sizes = [grid.size.x as i32, grid.size.y as i32, grid.size.z as i32];
    let mins = [grid.min.x, grid.min.y, grid.min.z];
    let steps = [grid.step.x, grid.step.y, grid.step.z];
    let plans = [
        plan_upsample(axes[0], mins[0], sizes[0], steps[0]),
        plan_upsample(axes[1], mins[1], sizes[1], steps[1]),
        plan_upsample(axes[2], mins[2], sizes[2], steps[2]),
    ];
    match plans {
        [Some(px), Some(py), Some(pz)] => eval_plans(sub_dag, grid, [px, py, pz], beardifier),
        _ => eval_unit_step_fallback(sub_dag, axes, grid, beardifier),
    }
}

fn eval_plans(
    sub_dag: &Arc<CompiledDag>,
    grid: VolumeGrid,
    plans: [AxisPlan; 3],
    beardifier: Option<&BeardifierData>,
) -> Vec<f32> {
    let mut output = vec![0.0f32; grid.total()];
    // Vanilla delegates to the input sampler directly when every axis lands on
    // exact cell vertices; otherwise it samples a coarser lattice and upscales.
    if plans.iter().all(|plan| plan.exactly_aligned) {
        eval_compiled_dag(sub_dag, &mut output, grid, beardifier);
        return output;
    }

    let coarse_grid = VolumeGrid::new(
        Vec3::new(
            plans[0].cell_sample_count as usize,
            plans[1].cell_sample_count as usize,
            plans[2].cell_sample_count as usize,
        ),
        Vec3::new(
            plans[0].cell_sample_min_block,
            plans[1].cell_sample_min_block,
            plans[2].cell_sample_min_block,
        ),
        Vec3::new(
            plans[0].cell_sample_step,
            plans[1].cell_sample_step,
            plans[2].cell_sample_step,
        ),
    );
    let mut coarse = vec![0.0f32; coarse_grid.total()];
    eval_compiled_dag(sub_dag, &mut coarse, coarse_grid, beardifier);

    let ok = upscale_volume_f32(
        &coarse,
        &mut output,
        plans[0].cell_sample_count,
        plans[1].cell_sample_count,
        plans[2].cell_sample_count,
        grid.size.x as i32,
        grid.size.y as i32,
        grid.size.z as i32,
        plans[0],
        plans[1],
        plans[2],
    );
    assert!(ok, "validated upscale plan was rejected");
    output
}

fn eval_unit_step_fallback(
    sub_dag: &Arc<CompiledDag>,
    axes: &[UpscaleAxisSpec; 3],
    grid: VolumeGrid,
    beardifier: Option<&BeardifierData>,
) -> Vec<f32> {
    // Mirrors `UpscaleFunction$Sampler#sampleAndUpscaleFallback`: sample the
    // input at every block when an output step is incompatible with a cell size.
    let full_size = [
        (grid.size.x as i32 - 1) * grid.step.x + 1,
        (grid.size.y as i32 - 1) * grid.step.y + 1,
        (grid.size.z as i32 - 1) * grid.step.z + 1,
    ];
    let full_grid = VolumeGrid::new(
        Vec3::new(
            full_size[0] as usize,
            full_size[1] as usize,
            full_size[2] as usize,
        ),
        grid.min,
        Vec3::new(1, 1, 1),
    );
    let full_plans = [
        plan_upsample(axes[0], grid.min.x, full_size[0], 1)
            .expect("unit-step upscale plan must be representable"),
        plan_upsample(axes[1], grid.min.y, full_size[1], 1)
            .expect("unit-step upscale plan must be representable"),
        plan_upsample(axes[2], grid.min.z, full_size[2], 1)
            .expect("unit-step upscale plan must be representable"),
    ];
    let full = eval_plans(sub_dag, full_grid, full_plans, beardifier);

    let layout = DensityLayout::Xzy;
    let mut output = vec![0.0f32; grid.total()];
    for ix in 0..grid.size.x {
        let full_x = ix * grid.step.x as usize;
        for iz in 0..grid.size.z {
            let full_z = iz * grid.step.z as usize;
            for iy in 0..grid.size.y {
                let full_y = iy * grid.step.y as usize;
                let src = layout.volume_index(
                    full_x,
                    full_y,
                    full_z,
                    full_size[0] as usize,
                    full_size[1] as usize,
                    full_size[2] as usize,
                );
                let dst = layout.volume_index(ix, iy, iz, grid.size.x, grid.size.y, grid.size.z);
                output[dst] = full[src];
            }
        }
    }
    output
}
