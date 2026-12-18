//! MC 26.3 complete sky-light column solver.
//!
//! Vanilla seeds every sky column with source level 15 from its heightmap, then
//! propagates those sources with the normal 6-neighbour attenuation rule. The
//! heightmap seeding is bulk SIMD-friendly, so this module materializes the complete
//! `16 × height × 16` source field, solves it once, and leaves only outer chunk
//! boundary updates to the vanilla queue.

use mocha_jvm::jni::objects::{JObject, JObjectArray};
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::{with_array_critical, JvmObject, NativeContext, NativeError};

use crate::bindings::mc::{
    McBitStorage, McChunkAccess, McChunkPos, McChunkSkyLightSources, McLightEngine,
    McSkyLightEngine, McSkyLightSectionStorage,
};
use crate::config::CremaModule;
use crate::modules::lighting::chunk::{
    enqueue_boundary_pushes, inject_neighbor_light, load_section_levels, prepare_sections,
    section_pos_long, store_section_levels, with_light_scratch,
};
use crate::modules::lighting::column::propagate_sky_column_simd;
use crate::modules::lighting::txn::{LightEngineTxn, LightStorageTxn};
use crate::stats;

const SKY_SOURCE: u8 = 15;

fn unpack_height_words(words: &[i64], bits: u32, out: &mut [i32]) {
    let per_word = (64 / bits) as usize;
    let mask = (1u64 << bits) - 1;
    let mut written = 0usize;
    for &word in words {
        let mut value = word as u64;
        for _slot in 0..per_word {
            if written == out.len() {
                return;
            }
            out[written] = (value & mask) as i32;
            value >>= bits;
            written += 1;
        }
    }
}

/// Reads the 256 `getLowestSourceY` values from a `ChunkSkyLightSources` object.
///
/// The heightmap stores `lowestSourceY - minY`; a zero entry means "no blocker"
/// and vanilla exposes `Integer.MIN_VALUE` for it.
fn read_lowest_sources(
    env: &mut JNIEnv<'_>,
    sources: &JObject<'_>,
) -> Result<Option<[i32; 256]>, NativeError> {
    if sources.is_null() {
        return Ok(None);
    }
    let min_y = McChunkSkyLightSources::min_y(env, sources)?;
    let heightmap = McChunkSkyLightSources::heightmap(env, sources)?;
    if heightmap.is_null() {
        return Ok(None);
    }
    let bits = McBitStorage::get_bits(env, &heightmap)?;
    let size = McBitStorage::get_size(env, &heightmap)?;
    if bits <= 0 || bits > 16 || size != 256 {
        return Ok(None);
    }
    let raw = McBitStorage::get_raw(env, &heightmap)?;
    if raw.is_null() {
        return Ok(None);
    }
    let mut stored = [0i32; 256];
    with_array_critical::<i64, _>(env, &raw, |words| {
        unpack_height_words(words, bits as u32, &mut stored);
    })?;
    let mut result = [0i32; 256];
    for col in 0..256usize {
        result[col] = if stored[col] == 0 {
            i32::MIN
        } else {
            min_y.saturating_add(stored[col])
        };
    }
    Ok(Some(result))
}

fn get_sources(
    env: &mut JNIEnv<'_>,
    engine: &JObject<'_>,
    cx: i32,
    cz: i32,
) -> Result<Option<[i32; 256]>, NativeError> {
    let sources = McSkyLightEngine::get_chunk_sources(env, engine, cx, cz)?;
    if sources.is_null() {
        return Ok(None);
    }
    read_lowest_sources(env, &sources)
}

pub(crate) fn propagate_sky_light_chunk(
    ctx: &mut NativeContext,
    engine_obj: JvmObject,
    chunk_pos_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Lighting.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = engine_obj.with_jobject(|engine| {
        chunk_pos_obj.with_jobject(|chunk_pos| {
            if engine.is_null() || chunk_pos.is_null() {
                return Ok::<_, NativeError>(false);
            }
            let cx = McChunkPos::x(&mut env, chunk_pos)?;
            let cz = McChunkPos::z(&mut env, chunk_pos)?;
            let chunk_obj = McLightEngine::get_chunk(&mut env, engine, cx, cz)?;
            if chunk_obj.is_null() || !McChunkAccess::is_instance(&mut env, &chunk_obj)? {
                return Ok(false);
            }
            let storage = McLightEngine::storage(&mut env, engine)?;
            if storage.is_null() {
                return Ok(false);
            }
            McLightEngine::set_light_enabled(&mut env, engine, chunk_pos, true)?;
            let target_sources = get_sources(&mut env, engine, cx, cz)?;
            let Some(target_lowest) = target_sources else {
                return Ok(false);
            };
            let north_lowest = get_sources(&mut env, engine, cx, cz - 1)?;
            let south_lowest = get_sources(&mut env, engine, cx, cz + 1)?;
            let west_lowest = get_sources(&mut env, engine, cx - 1, cz)?;
            let east_lowest = get_sources(&mut env, engine, cx + 1, cz)?;
            let zero_node = section_pos_long(cx, 0, cz);
            let top_section_y =
                McSkyLightSectionStorage::get_top_section_y(&mut env, &storage, zero_node)?;
            let bottom_section_y =
                McSkyLightSectionStorage::get_bottom_section_y(&mut env, &storage)?;

            let sections_obj = McChunkAccess::sections(&mut env, &chunk_obj)?;
            if sections_obj.is_null() {
                return Ok(false);
            }
            let min_sec_y = McChunkAccess::get_min_section_y(&mut env, &chunk_obj)?;
            let sections = JObjectArray::from(sections_obj);
            let num_sections = env.get_array_length(&sections)? as usize;
            if num_sections == 0 {
                return Ok(true);
            }
            if bottom_section_y > min_sec_y || top_section_y <= min_sec_y {
                return Ok(false);
            }
            let max_section_y = min_sec_y.saturating_add(num_sections as i32);
            let solved_sections = if top_section_y >= max_section_y {
                num_sections
            } else {
                (top_section_y - min_sec_y) as usize
            };
            if solved_sections == 0 {
                return Ok(true);
            }
            let mut storage_txn = LightStorageTxn::with_capacity(solved_sections, 0);
            let mut engine_txn = LightEngineTxn::with_capacity(solved_sections * 32, 0);
            let solved = with_light_scratch(|scratch| -> Result<bool, NativeError> {
                let total = solved_sections * 4096;
                scratch.opacity.resize(total, 15);
                scratch.opacity.fill(15);
                scratch.emission.resize(total, 0);
                scratch.emission.fill(0);
                scratch.empty_shape.resize(total, 0);
                scratch.empty_shape.fill(0);
                scratch.storing.resize(solved_sections, false);
                scratch.storing.fill(false);

                // SkyLightEngine's empty-section shortcut is only safe when the
                // complete column is materialized. Fall back to vanilla for partial
                // section maps instead of guessing their implicit light values.
                if !prepare_sections(
                    &mut env,
                    &storage,
                    &chunk_obj,
                    cx,
                    cz,
                    min_sec_y,
                    solved_sections,
                    &sections,
                    scratch,
                )? {
                    return Ok(false);
                }
                for s_idx in 0..solved_sections {
                    if !scratch.storing[s_idx] {
                        return Ok(false);
                    }
                }
                // Sky light never seeds from block light emission; its only
                // sources are the heightmap and injected cross-chunk sky levels.
                scratch.emission.fill(0);

                if !load_section_levels(
                    &mut env,
                    &storage,
                    cx,
                    cz,
                    min_sec_y,
                    solved_sections,
                    scratch,
                )? {
                    return Ok(false);
                }

                let height = solved_sections * 16;
                let base_y = min_sec_y << 4;

                // Inject the one-block step from a neighbouring chunk's full-sky
                // column at the seam. The remaining steps are solved inside this
                // chunk; without this, a boundary cave would make no progress until
                // vanilla's queue runs.
                for y in 0..height {
                    let world_y = base_y + y as i32;
                    let row = y << 8;
                    for z in 0..16usize {
                        for x in 0..16usize {
                            if x != 0 && x != 15 && z != 0 && z != 15 {
                                continue;
                            }
                            let idx = row | (z << 4) | x;
                            let candidate = SKY_SOURCE.saturating_sub(scratch.opacity[idx]);
                            if candidate == 0 {
                                continue;
                            }
                            let north =
                                z == 0 && north_lowest.map_or(false, |h| world_y >= h[15 * 16 + x]);
                            let south = z == 15 && south_lowest.map_or(false, |h| world_y >= h[x]);
                            let west =
                                x == 0 && west_lowest.map_or(false, |h| world_y >= h[z * 16 + 15]);
                            let east =
                                x == 15 && east_lowest.map_or(false, |h| world_y >= h[z * 16]);
                            if north || south || west || east {
                                scratch.emission[idx] = scratch.emission[idx].max(candidate);
                            }
                        }
                    }
                }

                scratch.initial.resize(total, 0);
                scratch.initial.copy_from_slice(&scratch.levels[..total]);
                let loaded_faces = inject_neighbor_light(
                    &mut env,
                    engine,
                    &storage,
                    cx,
                    cz,
                    min_sec_y,
                    solved_sections,
                    &scratch.opacity[..total],
                    &mut scratch.emission[..total],
                    &mut scratch.neighbor_levels,
                )?;
                propagate_sky_column_simd(
                    &scratch.opacity[..total],
                    &scratch.emission[..total],
                    &mut scratch.levels[..total],
                    &target_lowest,
                    base_y,
                );

                if !store_section_levels(
                    &mut env,
                    &storage,
                    cx,
                    cz,
                    min_sec_y,
                    solved_sections,
                    scratch,
                )? {
                    return Ok(false);
                }
                for s_idx in 0..solved_sections {
                    let offset = s_idx * 4096;
                    if scratch.levels[offset..offset + 4096]
                        != scratch.initial[offset..offset + 4096]
                    {
                        let sec_y = min_sec_y + s_idx as i32;
                        storage_txn.mark_section_affected(section_pos_long(cx, sec_y, cz));
                    }
                }

                enqueue_boundary_pushes(
                    &mut engine_txn,
                    &scratch.levels[..total],
                    &scratch.empty_shape[..total],
                    &scratch.neighbor_levels,
                    loaded_faces,
                    cx,
                    cz,
                    min_sec_y,
                    solved_sections,
                );
                Ok(true)
            })?;
            if !solved {
                return Ok(false);
            }
            storage_txn.commit(&mut env, &storage)?;
            engine_txn.commit(&mut env, engine)?;

            stats::record_lighting();
            Ok(true)
        })
    });

    match handled {
        Ok(v) => Ok(v),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(false)
        }
    }
}
