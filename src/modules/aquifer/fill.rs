//! Native block-state writer for `NoiseBasedChunkGenerator#doFill`.
//!
//! One coarse JNI call per chunk resolves palette IDs per section and writes
//! every non-air block directly into `SimpleBitStorage`. A fused column pass
//! updates both `doFill` heightmaps, plans touched sections, and compacts fluid
//! post-processing marks into the existing density buffer for JVM replay.

use std::cell::RefCell;

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, with_array_critical, with_array_critical_mut,
};

use super::heightmap::HeightmapPair;
use crate::bindings::mc::{
    McBlock, McBlockState, McChunkAccess, McFluidState, McLevelChunkSection, McMutableBlockPos,
    McPalette, McPaletteResize, McPalettedContainer, McPalettedContainerData, McSimpleBitStorage,
};
use crate::bindings::mc_worldgen::McBlocks;
use crate::config::CremaModule;

#[derive(Clone, Copy, Default)]
struct SectionPlan {
    mask: u8,
    setup: [u16; 3],
}

thread_local! {
    static FILL_VALUES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static FILL_MARKS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    static FILL_SECTION_PLANS: RefCell<Vec<SectionPlan>> = const { RefCell::new(Vec::new()) };
}

fn write_section_storage(
    env: &mut JNIEnv<'_>,
    storage: &JObject<'_>,
    values: &[f32],
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    stride_x: usize,
    stride_z: usize,
    y_start: i32,
    y_end: i32,
    default_is_air: bool,
    ids: [i32; 3],
) -> Result<(), NativeError> {
    let bits = McSimpleBitStorage::bits(env, storage)?;
    let size = McSimpleBitStorage::size(env, storage)?;
    if !(1..=8).contains(&bits) || size != 4096 {
        return Ok(());
    }
    let raw = McSimpleBitStorage::data(env, storage)?;
    let values_per_long = 64 / bits;
    let mask = (1u64 << bits) - 1;
    with_array_critical_mut::<u64, _>(env, &raw, |words| {
        let mut iz = 0;
        while iz < size_z {
            let local_z = (min_z + iz) & 15;
            let mut ix = 0;
            while ix < size_x {
                let local_x = (min_x + ix) & 15;
                let column_base = (ix as usize * stride_x + iz as usize * stride_z)
                    * size_y as usize;
                let mut y = y_start;
                while y <= y_end {
                    let index = column_base + (y - min_y) as usize;
                    let kind = (values[index] as i32) & 3;
                    let id = if kind == 0 {
                        if default_is_air { -1 } else { ids[0] }
                    } else if kind == 2 {
                        ids[1]
                    } else if kind == 3 {
                        ids[2]
                    } else {
                        -1
                    };
                    if id >= 0 {
                        let index = ((y & 15) << 8) | (local_z << 4) | local_x;
                        let cell = (index / values_per_long) as usize;
                        let offset = ((index % values_per_long) * bits) as u32;
                        let shift = mask << offset;
                        words[cell] = (words[cell] & !shift) | ((id as u64 & mask) << offset);
                    }
                    y += 1;
                }
                ix += 1;
            }
            iz += 1;
        }
    })
}

fn fill_blocks(
    env: &mut JNIEnv<'_>,
    chunk: &JObject<'_>,
    default: &JObject<'_>,
    values: &[f32],
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    marks: &mut Vec<u32>,
) -> Result<bool, NativeError> {
    if size_x > 16 || size_z > 16 || (min_x & 15) != 0 || (min_z & 15) != 0 {
        return Ok(false);
    }
    let air_block = McBlocks::air(env)?;
    let water_block = McBlocks::water(env)?;
    let lava_block = McBlocks::lava(env)?;
    let air: JObject<'_> = McBlock::default_block_state(env, &air_block)?;
    let water: JObject<'_> = McBlock::default_block_state(env, &water_block)?;
    let lava: JObject<'_> = McBlock::default_block_state(env, &lava_block)?;
    let default_is_air = env.is_same_object(default, &air)?;
    let default_fluid = McBlockState::get_fluid_state(env, default)?;
    let water_fluid = McBlockState::get_fluid_state(env, &water)?;
    let lava_fluid = McBlockState::get_fluid_state(env, &lava)?;
    let default_has_fluid = !McFluidState::is_empty(env, &default_fluid)?;
    let water_has_fluid = !McFluidState::is_empty(env, &water_fluid)?;
    let lava_has_fluid = !McFluidState::is_empty(env, &lava_fluid)?;
    let min_section_y = McChunkAccess::get_min_section_y(env, chunk)?;
    let section_base = min_y >> 4;
    let max_section_y = (min_y + size_y - 1) >> 4;
    let section_count = (max_section_y - section_base + 1) as usize;
    if section_base < min_section_y
        || max_section_y - min_section_y >= McChunkAccess::get_sections_count(env, chunk)?
    {
        return Ok(false);
    }

    let Some(mut heightmaps) = HeightmapPair::new(env, chunk, [default, &water, &lava], min_y)?
    else {
        return Ok(false);
    };
    let (stride_x, stride_z) =
        crate::versions::density_layout().column_strides(size_x as usize, size_z as usize);

    // The heightmap pass already walks every column top-down, so collect each
    // touched section's state mask and one setup position in that same pass.
    FILL_SECTION_PLANS.with(|plans_cell| -> Result<bool, NativeError> {
        let mut plans = plans_cell.borrow_mut();
        plans.clear();
        plans.resize(section_count, SectionPlan::default());

        let pos = McMutableBlockPos::new(env)?;
        heightmaps.update_and_collect(
            env,
            chunk,
            &pos,
            values,
            min_y,
            size_x,
            size_y,
            size_z,
            default_is_air,
            default_has_fluid,
            water_has_fluid,
            lava_has_fluid,
            marks,
            |kind, y, local_x, local_z| {
                let kind_index = if kind == 0 {
                    0usize
                } else if kind == 2 {
                    1
                } else {
                    2
                };
                let plan = &mut plans[((y >> 4) - section_base) as usize];
                let bit = 1u8 << kind_index;
                if plan.mask & bit == 0 {
                    plan.mask |= bit;
                    plan.setup[kind_index] =
                        ((local_x as u16) << 8) | (((y & 15) as u16) << 4) | local_z as u16;
                }
            },
        )?;

        let states = [default, &water, &lava];
        let no_resize = McPaletteResize::no_resize_expected(env)?;
        for (plan_index, plan) in plans.iter().enumerate() {
            if plan.mask == 0 {
                continue;
            }
            let section_y = section_base + plan_index as i32;
            let section = McChunkAccess::get_section(env, chunk, section_y - min_section_y)?;
            for kind in 0..3 {
                if plan.mask & (1u8 << kind) != 0 {
                    let setup = plan.setup[kind];
                    let x = ((setup >> 8) & 15) as i32;
                    let y = ((setup >> 4) & 15) as i32;
                    let z = (setup & 15) as i32;
                    let _ = McLevelChunkSection::set_block_state(
                        env,
                        &section,
                        x,
                        y,
                        z,
                        states[kind],
                        false,
                    )?;
                }
            }

            let container = McLevelChunkSection::get_states(env, &section)?;
            let data = McPalettedContainer::data(env, &container)?;
            let palette = McPalettedContainerData::palette(env, &data)?;
            let storage = McPalettedContainerData::storage(env, &data)?;
            let mut ids = [0i32; 3];
            for kind in 0..3 {
                if plan.mask & (1u8 << kind) != 0 {
                    ids[kind] = McPalette::id_for(env, &palette, states[kind], &no_resize)?;
                }
            }

            let y_start = (section_y << 4).max(min_y);
            let y_end = ((section_y << 4) + 15).min(min_y + size_y - 1);
            if McSimpleBitStorage::is_instance(env, &storage)? {
                write_section_storage(
                    env,
                    &storage,
                    values,
                    min_x,
                    min_y,
                    min_z,
                    size_x,
                    size_y,
                    size_z,
                    stride_x,
                    stride_z,
                    y_start,
                    y_end,
                    default_is_air,
                    ids,
                )?;
            } else if McPalette::get_size(env, &palette)? > 1 {
                let mut iz = 0;
                while iz < size_z {
                    let local_z = (min_z + iz) & 15;
                    let mut ix = 0;
                    while ix < size_x {
                        let local_x = (min_x + ix) & 15;
                        let column_base = (ix as usize * stride_x + iz as usize * stride_z)
                            * size_y as usize;
                        let mut y = y_start;
                        while y <= y_end {
                            let index = column_base + (y - min_y) as usize;
                            let kind = (values[index] as i32) & 3;
                            let state = if kind == 0 {
                                if default_is_air { None } else { Some(default) }
                            } else if kind == 2 {
                                Some(&water)
                            } else if kind == 3 {
                                Some(&lava)
                            } else {
                                None
                            };
                            if let Some(state) = state {
                                let _ = McLevelChunkSection::set_block_state(
                                    env,
                                    &section,
                                    local_x,
                                    y & 15,
                                    local_z,
                                    state,
                                    false,
                                )?;
                            }
                            y += 1;
                        }
                        ix += 1;
                    }
                    iz += 1;
                }
            }
            McLevelChunkSection::recalc_block_counts(env, &section)?;
        }
        heightmaps.apply(env)?;
        Ok(true)
    })
}

pub(super) fn fill_blocks_impl(
    ctx: &mut NativeContext,
    chunk_obj: JvmObject,
    values_obj: JvmObject,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    default_obj: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaModule::Noise.is_enabled() || size_x <= 0 || size_y <= 0 || size_z <= 0 {
        return Ok(-1);
    }
    let mut env = ctx.env()?;
    FILL_VALUES.with(|cell| {
        let mut values = cell.borrow_mut();
        values.clear();
        values_obj.with_jobject(|array| {
            with_array_critical::<f32, _>(&mut env, array, |src| {
                values.extend_from_slice(src);
            })
        })?;
        FILL_MARKS.with(|mark_cell| {
            let mut marks = mark_cell.borrow_mut();
            marks.clear();
            let filled = chunk_obj.with_jobject(|chunk| {
                default_obj.with_jobject(|default| {
                    fill_blocks(
                        &mut env, chunk, default, &values, min_x, min_y, min_z, size_x, size_y,
                        size_z, &mut marks,
                    )
                })
            })?;
            if !filled {
                return Ok::<_, NativeError>(-1);
            }
            let count = marks.len();
            if count > values.len() {
                return Ok(-1);
            }
            values_obj.with_jobject(|array| {
                with_array_critical_mut::<f32, _>(&mut env, array, |dst| {
                    for (index, &packed) in marks.iter().enumerate() {
                        dst[index] = packed as f32;
                    }
                })
            })?;
            Ok(count as i32)
        })
    })
}
