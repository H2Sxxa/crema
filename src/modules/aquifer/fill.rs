//! Native block-state writer for `NoiseBasedChunkGenerator#doFill`.
//!
//! One coarse JNI call per chunk resolves palette IDs per section and writes
//! every non-air block directly into `SimpleBitStorage`. Heightmaps and fluid
//! post-processing stay in the JVM fill loop so their column-major order is
//! unchanged.

use std::cell::RefCell;

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, with_array_critical, with_array_critical_mut,
};

use crate::bindings::mc::{
    McBlock, McChunkAccess, McLevelChunkSection, McPalette, McPaletteResize,
    McPalettedContainer, McPalettedContainerData, McSimpleBitStorage,
};
use crate::bindings::mc_worldgen::McBlocks;
use crate::config::CremaModule;

thread_local! {
    static FILL_VALUES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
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
                let column_base = (iz * size_x + ix) * size_y;
                let mut y = y_start;
                while y <= y_end {
                    let index = (column_base + (y - min_y)) as usize;
                    let kind = (values[index] as i32) & 3;
                    let id = if kind == 0 {
                        if default_is_air {
                            -1
                        } else {
                            ids[0]
                        }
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
) -> Result<bool, NativeError> {
    let air_block = McBlocks::air(env)?;
    let water_block = McBlocks::water(env)?;
    let lava_block = McBlocks::lava(env)?;
    let air: JObject<'_> = McBlock::default_block_state(env, &air_block)?;
    let water: JObject<'_> = McBlock::default_block_state(env, &water_block)?;
    let lava: JObject<'_> = McBlock::default_block_state(env, &lava_block)?;
    let default_is_air = env.is_same_object(default, &air)?;
    let min_section_y = McChunkAccess::get_min_section_y(env, chunk)?;

    let mut section_y = min_y >> 4;
    let max_section_y = (min_y + size_y - 1) >> 4;
    while section_y <= max_section_y {
        let y_start = (section_y << 4).max(min_y);
        let y_end = ((section_y << 4) + 15).min(min_y + size_y - 1);
        let mut need = [false; 3];
        let mut setup = [(0i32, 0i32, 0i32); 3];

        let mut iz = 0;
        while iz < size_z {
            let local_z = (min_z + iz) & 15;
            let mut ix = 0;
            while ix < size_x {
                let local_x = (min_x + ix) & 15;
                let column_base = (iz * size_x + ix) * size_y;
                let mut y = y_start;
                while y <= y_end {
                    let index = (column_base + (y - min_y)) as usize;
                    let kind = (values[index] as i32) & 3;
                    if kind == 0 {
                        if !default_is_air && !need[0] {
                            need[0] = true;
                            setup[0] = (local_x, y & 15, local_z);
                        }
                    } else if kind == 2 && !need[1] {
                        need[1] = true;
                        setup[1] = (local_x, y & 15, local_z);
                    } else if kind == 3 && !need[2] {
                        need[2] = true;
                        setup[2] = (local_x, y & 15, local_z);
                    }
                    y += 1;
                }
                ix += 1;
            }
            iz += 1;
        }

        if need.iter().any(|needed| *needed) {
            let section =
                McChunkAccess::get_section(env, chunk, section_y - min_section_y)?;
            let states = [default, &water, &lava];
            for kind in 0..3 {
                if need[kind] {
                    let (x, y, z) = setup[kind];
                    let _ = McLevelChunkSection::set_block_state(
                        env, &section, x, y, z, states[kind], false,
                    )?;
                }
            }

            let container = McLevelChunkSection::get_states(env, &section)?;
            let data = McPalettedContainer::data(env, &container)?;
            let palette = McPalettedContainerData::palette(env, &data)?;
            let storage = McPalettedContainerData::storage(env, &data)?;
            let no_resize = McPaletteResize::no_resize_expected(env)?;
            let mut ids = [0i32; 3];
            for kind in 0..3 {
                if need[kind] {
                    ids[kind] = McPalette::id_for(env, &palette, states[kind], &no_resize)?;
                }
            }

            if McSimpleBitStorage::is_instance(env, &storage)? {
                write_section_storage(
                    env, &storage, values, min_x, min_y, min_z, size_x, size_y, size_z,
                    y_start, y_end, default_is_air, ids,
                )?;
            } else if McPalette::get_size(env, &palette)? > 1 {
                let mut iz = 0;
                while iz < size_z {
                    let local_z = (min_z + iz) & 15;
                    let mut ix = 0;
                    while ix < size_x {
                        let local_x = (min_x + ix) & 15;
                        let column_base = (iz * size_x + ix) * size_y;
                        let mut y = y_start;
                        while y <= y_end {
                            let index = (column_base + (y - min_y)) as usize;
                            let kind = (values[index] as i32) & 3;
                            let state = if kind == 0 {
                                if default_is_air {
                                    None
                                } else {
                                    Some(default)
                                }
                            } else if kind == 2 {
                                Some(&water)
                            } else if kind == 3 {
                                Some(&lava)
                            } else {
                                None
                            };
                            if let Some(state) = state {
                                let _ = McLevelChunkSection::set_block_state(
                                    env, &section, local_x, y & 15, local_z, state, false,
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
        section_y += 1;
    }
    Ok(true)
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
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled()
        || size_x <= 0
        || size_y <= 0
        || size_z <= 0
    {
        return Ok(false);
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
        chunk_obj.with_jobject(|chunk| {
            default_obj.with_jobject(|default| {
                fill_blocks(
                    &mut env,
                    chunk,
                    default,
                    &values,
                    min_x,
                    min_y,
                    min_z,
                    size_x,
                    size_y,
                    size_z,
                )
            })
        })
    })
}
