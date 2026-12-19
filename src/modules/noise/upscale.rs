//! MC 26.4 density upscaling for `UpscaleFunction$Sampler`.
//!
//! Minecraft factors upscaling into independent X/Y/Z modes (nearest, linear,
//! cosine, cubic, and cubic B-spline) and per-axis cell sizes. This module
//! mirrors the same cell walk and floating-point operation order while keeping
//! all scratch buffers on the stack. Constants are compiled once per call.

use mocha_jvm::mocha_native;

use crate::config::CremaModule;
use crate::package::*;
use crate::stats;

const MAX_CELL_SIZE: usize = 64;
const MAX_SAMPLE_COUNT: usize = 4;
const MAX_SAMPLE_PLANE: usize = MAX_SAMPLE_COUNT * MAX_SAMPLE_COUNT;
const MAX_SAMPLES: usize = MAX_SAMPLE_COUNT * MAX_SAMPLE_PLANE;

const MODE_NEAREST: i32 = 0;
const MODE_LINEAR: i32 = 1;
const MODE_COSINE: i32 = 2;
const MODE_CUBIC: i32 = 3;
const MODE_B_SPLINE_CUBIC: i32 = 4;

#[derive(Clone, Copy, Debug)]
pub struct UpscaleAxisSpec {
    pub mode: i32,
    pub cell_size: i32,
}

#[derive(Clone, Copy)]
pub(crate) struct AxisPlan {
    pub(crate) mode: i32,
    pub(crate) output_count: i32,
    pub(crate) min_output: i32,
    pub(crate) cell_size: i32,
    pub(crate) cell_sample_count: i32,
    pub(crate) cell_sample_min_block: i32,
    pub(crate) cell_sample_step: i32,
    pub(crate) exactly_aligned: bool,
}

impl AxisPlan {
    fn from_raw(mode: i32, output_count: i32, min_output: i32, cell_size: i32) -> Self {
        Self {
            mode,
            output_count,
            min_output,
            cell_size,
            cell_sample_count: 0,
            cell_sample_min_block: 0,
            cell_sample_step: 0,
            exactly_aligned: false,
        }
    }
}

#[derive(Clone, Copy)]
struct Coeff {
    count: usize,
    values: [f32; 4],
}

impl Coeff {
    const ZERO: Self = Self {
        count: 0,
        values: [0.0; 4],
    };

    #[inline(always)]
    fn apply(self, samples: &[f32], base: usize, stride: usize) -> f32 {
        if self.count == 1 {
            return samples[base];
        }
        let mut value = self.values[0] * samples[base];
        let mut index = 1;
        while index < self.count {
            value = value + self.values[index] * samples[base + index * stride];
            index += 1;
        }
        value
    }
}

fn sample_count(mode: i32) -> Option<usize> {
    match mode {
        MODE_NEAREST => Some(1),
        MODE_LINEAR | MODE_COSINE => Some(2),
        MODE_CUBIC | MODE_B_SPLINE_CUBIC => Some(4),
        _ => None,
    }
}

#[inline]
fn mode_sampling(mode: i32) -> Option<(i32, i32, bool)> {
    match mode {
        MODE_NEAREST => Some((0, 0, true)),
        MODE_LINEAR | MODE_COSINE => Some((0, 1, true)),
        MODE_CUBIC => Some((1, 2, true)),
        MODE_B_SPLINE_CUBIC => Some((1, 2, false)),
        _ => None,
    }
}

#[inline]
fn is_multiple_of(value: i32, divisor: i32) -> bool {
    value % divisor == 0
}

/// Mirrors `UpscaleFunction$Axis#planUpsample` for one axis of a density volume.
pub(crate) fn plan_upsample(
    axis: UpscaleAxisSpec,
    min_block: i32,
    size: i32,
    step_block: i32,
) -> Option<AxisPlan> {
    let (samples_before, samples_after, exact_value_on_vertex) = mode_sampling(axis.mode)?;
    if !(1..=MAX_CELL_SIZE as i32).contains(&axis.cell_size) || size <= 0 || step_block <= 0 {
        return None;
    }
    let local_cell_size = if size == 1 {
        axis.cell_size
    } else {
        step_block
    };
    let max_block = min_block.checked_add((size - 1).checked_mul(local_cell_size)?)?;
    let min_multiple = is_multiple_of(min_block, axis.cell_size);
    let max_multiple = is_multiple_of(max_block, axis.cell_size);
    let local_multiple = is_multiple_of(local_cell_size, axis.cell_size);

    if local_multiple && min_multiple && exact_value_on_vertex {
        return Some(AxisPlan {
            mode: MODE_NEAREST,
            output_count: size,
            min_output: 0,
            cell_size: 1,
            cell_sample_count: size,
            cell_sample_min_block: min_block,
            cell_sample_step: local_cell_size,
            exactly_aligned: true,
        });
    }
    if !is_multiple_of(axis.cell_size, local_cell_size) {
        return None;
    }

    let first_cell = min_block.div_euclid(axis.cell_size);
    let last_cell = max_block.div_euclid(axis.cell_size);
    let first_sample = first_cell - samples_before;
    let trim_vertex = if exact_value_on_vertex && max_multiple {
        1
    } else {
        0
    };
    let last_sample = last_cell + (samples_after - trim_vertex).max(0);
    let min_cell_output_blocks = first_cell
        .checked_mul(axis.cell_size)?
        .checked_sub(min_block)?;
    let (min_output, output_cell_size) = if local_cell_size == 1 || size == 1 {
        (min_cell_output_blocks, axis.cell_size)
    } else {
        if !is_multiple_of(min_cell_output_blocks, local_cell_size) {
            return None;
        }
        (
            min_cell_output_blocks / local_cell_size,
            axis.cell_size / local_cell_size,
        )
    };

    Some(AxisPlan {
        mode: axis.mode,
        output_count: last_cell - first_cell + 1,
        min_output,
        cell_size: output_cell_size,
        cell_sample_count: last_sample - first_sample + 1,
        cell_sample_min_block: first_sample.checked_mul(axis.cell_size)?,
        cell_sample_step: axis.cell_size,
        exactly_aligned: false,
    })
}

#[inline(always)]
fn square(value: f32) -> f32 {
    value * value
}

#[inline(always)]
fn cube(value: f32) -> f32 {
    value * value * value
}

const SIN_TABLE_SCALE: f64 = 10_430.378_350_470_453;
const SIN_TABLE_SIZE: usize = 65_536;
const SIN_TABLE_QUARTER: usize = SIN_TABLE_SIZE / 4;
const SIN_TABLE_HALF: usize = SIN_TABLE_SIZE / 2;
const SIN_TABLE_THREE_QUARTERS: usize = SIN_TABLE_QUARTER * 3;

// MC's cosine easing reads Mth's 16-bit sine lookup table. Rebuilding just
// the addressed entry keeps the native path free of table-sized static data
// while preserving the same rounding as the Java interpolation.
fn mth_cos(angle: f32) -> f32 {
    let scaled = angle as f64 * SIN_TABLE_SCALE + SIN_TABLE_QUARTER as f64 + 0.5;
    let index = (scaled as i64 as usize) & (SIN_TABLE_SIZE - 1);
    match index {
        0 | SIN_TABLE_HALF => 0.0,
        SIN_TABLE_QUARTER => 1.0,
        SIN_TABLE_THREE_QUARTERS => -1.0,
        _ => (index as f64 / SIN_TABLE_SCALE).sin() as f32,
    }
}

fn coeff(mode: i32, fraction: f32) -> Option<Coeff> {
    match mode {
        MODE_NEAREST => Some(Coeff {
            count: 1,
            values: [1.0, 0.0, 0.0, 0.0],
        }),
        MODE_LINEAR => Some(Coeff {
            count: 2,
            values: [1.0 - fraction, fraction, 0.0, 0.0],
        }),
        MODE_COSINE => {
            let angle = 3.141_592_7f32 * fraction;
            let cosine = mth_cos(angle);
            let eased = -((cosine - 1.0) / 2.0);
            Some(Coeff {
                count: 2,
                values: [1.0 - eased, eased, 0.0, 0.0],
            })
        }
        MODE_CUBIC => {
            let t2 = square(fraction);
            let t3 = cube(fraction);
            Some(Coeff {
                count: 4,
                values: [
                    -0.5f32 * t3 + t2 - 0.5f32 * fraction,
                    1.5f32 * t3 - 2.5f32 * t2 + 1.0f32,
                    -1.5f32 * t3 + 2.0f32 * t2 + 0.5f32 * fraction,
                    0.5f32 * t3 - 0.5f32 * t2,
                ],
            })
        }
        MODE_B_SPLINE_CUBIC => {
            let t2 = square(fraction);
            let t3 = cube(fraction);
            Some(Coeff {
                count: 4,
                values: [
                    cube(1.0f32 - fraction) / 6.0f32,
                    (3.0f32 * t3 - 6.0f32 * t2 + 4.0f32) / 6.0f32,
                    (-3.0f32 * t3 + 3.0f32 * t2 + 3.0f32 * fraction + 1.0f32) / 6.0f32,
                    t3 / 6.0f32,
                ],
            })
        }
        _ => None,
    }
}

fn fill_table(mode: i32, cell_size: i32, table: &mut [Coeff; MAX_CELL_SIZE]) -> Option<()> {
    sample_count(mode)?;
    if !(1..=MAX_CELL_SIZE as i32).contains(&cell_size) {
        return None;
    }
    for (index, entry) in table.iter_mut().take(cell_size as usize).enumerate() {
        *entry = coeff(mode, index as f32 / cell_size as f32)?;
    }
    Some(())
}

#[inline(always)]
fn clip_start(cell_size: i32, cell_output: i32) -> i32 {
    if cell_size == 1 {
        0
    } else {
        0.max(-cell_output)
    }
}

#[inline(always)]
fn clip_end(cell_size: i32, volume_size: i32, cell_output: i32) -> i32 {
    if cell_size == 1 {
        0
    } else {
        cell_size.min(volume_size - cell_output) - 1
    }
}

#[inline(always)]
fn volume_index(x: i32, y: i32, z: i32, size_y: usize, size_z: usize) -> usize {
    (x as usize * size_z + z as usize) * size_y + y as usize
}

#[derive(Clone, Copy)]
struct UpscaleAxis {
    size_x: usize,
    size_y: usize,
    size_z: usize,
    stride_z: usize,
    sample_stride_y: usize,
    sample_stride_z: usize,
    sample_stride_x: usize,
    inv_cell_size_y: f32,
    inv_cell_size_z: f32,
}

fn fill_cell_y(
    output: &mut [f32],
    samples: &[f32],
    mut output_index: usize,
    min_y: i32,
    max_y: i32,
    plan_y: AxisPlan,
    axis: UpscaleAxis,
    table_y: &[Coeff; MAX_CELL_SIZE],
) {
    if plan_y.mode == MODE_NEAREST {
        let value = samples[0];
        let mut y = min_y;
        while y <= max_y {
            output[output_index] = value;
            output_index += 1;
            y += 1;
        }
        return;
    }
    if plan_y.mode == MODE_LINEAR {
        let low = samples[0];
        let high = samples[axis.sample_stride_y];
        let delta = (high - low) * axis.inv_cell_size_y;
        let mut y = min_y;
        while y <= max_y {
            output[output_index] = low + delta * y as f32;
            output_index += 1;
            y += 1;
        }
        return;
    }
    let mut y = min_y;
    while y <= max_y {
        output[output_index] =
            table_y[y as usize].apply(samples, 0, axis.sample_stride_y);
        output_index += 1;
        y += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_cell_zy(
    output: &mut [f32],
    x_samples: &[f32],
    z_samples: &mut [f32],
    mut output_index: usize,
    min_z: i32,
    max_z: i32,
    min_y: i32,
    max_y: i32,
    plan_y: AxisPlan,
    plan_z: AxisPlan,
    axis: UpscaleAxis,
    table_y: &[Coeff; MAX_CELL_SIZE],
    table_z: &[Coeff; MAX_CELL_SIZE],
) {
    if plan_z.mode == MODE_LINEAR && plan_y.mode == MODE_NEAREST {
        let low = x_samples[0];
        let high = x_samples[axis.sample_stride_z];
        let delta = (high - low) * axis.inv_cell_size_z;
        let mut z = min_z;
        while z <= max_z {
            z_samples[0] = low + delta * z as f32;
            fill_cell_y(
                output,
                z_samples,
                output_index,
                min_y,
                max_y,
                plan_y,
                axis,
                table_y,
            );
            output_index += axis.stride_z;
            z += 1;
        }
        return;
    }
    let mut z = min_z;
    while z <= max_z {
        let z_coeff = table_z[z as usize];
        let mut index = 0;
        while index < axis.sample_stride_z {
            z_samples[index] = z_coeff.apply(x_samples, index, axis.sample_stride_z);
            index += 1;
        }
        fill_cell_y(
            output,
            z_samples,
            output_index,
            min_y,
            max_y,
            plan_y,
            axis,
            table_y,
        );
        output_index += axis.stride_z;
        z += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_cell(
    output: &mut [f32],
    samples: &[f32],
    x_samples: &mut [f32],
    z_samples: &mut [f32],
    cell_x: i32,
    cell_y: i32,
    cell_z: i32,
    plan_x: AxisPlan,
    plan_y: AxisPlan,
    plan_z: AxisPlan,
    axis: UpscaleAxis,
    table_x: &[Coeff; MAX_CELL_SIZE],
    table_y: &[Coeff; MAX_CELL_SIZE],
    table_z: &[Coeff; MAX_CELL_SIZE],
) {
    let min_x = clip_start(plan_x.cell_size, cell_x);
    let max_x = clip_end(plan_x.cell_size, axis.size_x as i32, cell_x);
    let min_y = clip_start(plan_y.cell_size, cell_y);
    let max_y = clip_end(plan_y.cell_size, axis.size_y as i32, cell_y);
    let min_z = clip_start(plan_z.cell_size, cell_z);
    let max_z = clip_end(plan_z.cell_size, axis.size_z as i32, cell_z);
    if min_x > max_x || min_y > max_y || min_z > max_z {
        return;
    }
    let mut output_index = volume_index(
        cell_x + min_x,
        cell_y + min_y,
        cell_z + min_z,
        axis.size_y,
        axis.size_z,
    );
    let mut x = min_x;
    while x <= max_x {
        let x_coeff = table_x[x as usize];
        let mut index = 0;
        while index < axis.sample_stride_x {
            x_samples[index] = x_coeff.apply(samples, index, axis.sample_stride_x);
            index += 1;
        }
        fill_cell_zy(
            output,
            x_samples,
            z_samples,
            output_index,
            min_z,
            max_z,
            min_y,
            max_y,
            plan_y,
            plan_z,
            axis,
            table_y,
            table_z,
        );
        output_index += axis.stride_z * axis.size_z;
        x += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn upscale_volume_f32(
    input: &[f32],
    output: &mut [f32],
    input_size_x: i32,
    input_size_y: i32,
    input_size_z: i32,
    output_size_x: i32,
    output_size_y: i32,
    output_size_z: i32,
    plan_x: AxisPlan,
    plan_y: AxisPlan,
    plan_z: AxisPlan,
) -> bool {
    if input_size_x <= 0
        || input_size_y <= 0
        || input_size_z <= 0
        || output_size_x <= 0
        || output_size_y <= 0
        || output_size_z <= 0
    {
        return false;
    }
    let Some(sample_count_x) = sample_count(plan_x.mode) else {
        return false;
    };
    let Some(sample_count_y) = sample_count(plan_y.mode) else {
        return false;
    };
    let Some(sample_count_z) = sample_count(plan_z.mode) else {
        return false;
    };
    let input_total = (input_size_x as usize)
        .saturating_mul(input_size_y as usize)
        .saturating_mul(input_size_z as usize);
    let output_total = (output_size_x as usize)
        .saturating_mul(output_size_y as usize)
        .saturating_mul(output_size_z as usize);
    if input.len() < input_total || output.len() < output_total {
        return false;
    }
    let mut table_x = [Coeff::ZERO; MAX_CELL_SIZE];
    let mut table_y = [Coeff::ZERO; MAX_CELL_SIZE];
    let mut table_z = [Coeff::ZERO; MAX_CELL_SIZE];
    if fill_table(plan_x.mode, plan_x.cell_size, &mut table_x).is_none()
        || fill_table(plan_y.mode, plan_y.cell_size, &mut table_y).is_none()
        || fill_table(plan_z.mode, plan_z.cell_size, &mut table_z).is_none()
    {
        return false;
    }
    let in_sy = input_size_y as usize;
    let in_sz = input_size_z as usize;
    let out_sy = output_size_y as usize;
    let out_sz = output_size_z as usize;
    let axis = UpscaleAxis {
        size_x: output_size_x as usize,
        size_y: out_sy,
        size_z: out_sz,
        stride_z: out_sy,
        sample_stride_y: 1,
        sample_stride_z: sample_count_y,
        sample_stride_x: sample_count_y * sample_count_z,
        inv_cell_size_y: 1.0f32 / plan_y.cell_size as f32,
        inv_cell_size_z: 1.0f32 / plan_z.cell_size as f32,
    };
    let _ = sample_count_x;
    let mut samples = [0.0f32; MAX_SAMPLES];
    let mut x_samples = [0.0f32; MAX_SAMPLE_PLANE];
    let mut z_samples = [0.0f32; MAX_SAMPLE_COUNT];
    let mut cell_z = 0;
    while cell_z < plan_z.output_count {
        let z_base = plan_z.min_output + cell_z * plan_z.cell_size;
        let mut cell_x = 0;
        while cell_x < plan_x.output_count {
            let x_base = plan_x.min_output + cell_x * plan_x.cell_size;
            let mut sx = 0;
            while sx < sample_count_x {
                let input_x = (cell_x + sx as i32).min(input_size_x - 1);
                let mut sz = 0;
                while sz < sample_count_z {
                    let input_z = (cell_z + sz as i32).min(input_size_z - 1);
                    let base = sx * axis.sample_stride_x + sz * axis.sample_stride_z;
                    let mut sy = 0;
                    while sy < sample_count_y {
                        let input_y = (sy as i32).min(input_size_y - 1);
                        samples[base + sy] = input[volume_index(
                            input_x,
                            input_y,
                            input_z,
                            in_sy,
                            in_sz,
                        )];
                        sy += 1;
                    }
                    sz += 1;
                }
                sx += 1;
            }
            fill_cell(
                output,
                &samples,
                &mut x_samples,
                &mut z_samples,
                x_base,
                plan_y.min_output,
                z_base,
                plan_x,
                plan_y,
                plan_z,
                axis,
                &table_x,
                &table_y,
                &table_z,
            );
            let mut cell_y = 1;
            while cell_y < plan_y.output_count {
                let y_base = plan_y.min_output + cell_y * plan_y.cell_size;
                let mut sx = 0;
                while sx < sample_count_x {
                    let input_x = (cell_x + sx as i32).min(input_size_x - 1);
                    let mut sz = 0;
                    while sz < sample_count_z {
                        let input_z = (cell_z + sz as i32).min(input_size_z - 1);
                        let base = sx * axis.sample_stride_x + sz * axis.sample_stride_z;
                        let mut sy = 1;
                        while sy < sample_count_y {
                            samples[base + sy - 1] = samples[base + sy];
                            sy += 1;
                        }
                        let input_y =
                            (cell_y + sample_count_y as i32 - 1).min(input_size_y - 1);
                        samples[base + sample_count_y - 1] = input[volume_index(
                            input_x,
                            input_y,
                            input_z,
                            in_sy,
                            in_sz,
                        )];
                        sz += 1;
                    }
                    sx += 1;
                }
                fill_cell(
                    output,
                    &samples,
                    &mut x_samples,
                    &mut z_samples,
                    x_base,
                    y_base,
                    z_base,
                    plan_x,
                    plan_y,
                    plan_z,
                    axis,
                    &table_x,
                    &table_y,
                    &table_z,
                );
                cell_y += 1;
            }
            cell_x += 1;
        }
        cell_z += 1;
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[mocha_native(class = pkg!("engine/NoiseNative"))]
pub fn upscale_volume_raw(
    input: &[f32],
    output: &mut [f32],
    input_size_x: i32,
    input_size_y: i32,
    input_size_z: i32,
    output_size_x: i32,
    output_size_y: i32,
    output_size_z: i32,
    mode_x: i32,
    output_count_x: i32,
    min_output_x: i32,
    cell_size_x: i32,
    mode_y: i32,
    output_count_y: i32,
    min_output_y: i32,
    cell_size_y: i32,
    mode_z: i32,
    output_count_z: i32,
    min_output_z: i32,
    cell_size_z: i32,
) -> bool {
    if !CremaModule::Noise.is_enabled() {
        return false;
    }
    let ok = upscale_volume_f32(
        input,
        output,
        input_size_x,
        input_size_y,
        input_size_z,
        output_size_x,
        output_size_y,
        output_size_z,
        AxisPlan::from_raw(mode_x, output_count_x, min_output_x, cell_size_x),
        AxisPlan::from_raw(mode_y, output_count_y, min_output_y, cell_size_y),
        AxisPlan::from_raw(mode_z, output_count_z, min_output_z, cell_size_z),
    );
    if ok {
        stats::record_noise();
    }
    ok
}
