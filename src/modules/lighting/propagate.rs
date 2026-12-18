//! Zero-GC 4-bit nibble 3D BFS light propagation for Minecraft `DataLayer` (`byte[2048]`)
//! and `BlockLightEngine#propagateLightSources(ChunkPos)`.

use std::cell::RefCell;

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObjectArray;
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, mocha_native, with_array_critical,
    with_array_critical_mut,
};

use crate::bindings::mc::{
    McBlockPos, McBlockState, McChunkAccess, McChunkPos, McDataLayer, McLayerLightSectionStorage,
    McLevelChunkSection, McLightEngine, McLightQueueEntry, McPalette, McPalettedContainer,
    McPalettedContainerData, McSectionPos, McSimpleBitStorage,
};
use crate::config::CremaModule;
use crate::modules::bitstorage::unpack_bit_storage;
use crate::package::*;
use crate::stats;

const ENGINE_LIGHTING: &str = pkg!("engine/LightingNative");

thread_local! {
    static SEC_OPACITY: RefCell<[u8; 4096]> = const { RefCell::new([1u8; 4096]) };
    static SEC_EMISSION: RefCell<[u8; 4096]> = const { RefCell::new([0u8; 4096]) };
    static SEC_UNPACK: RefCell<Vec<i32>> = RefCell::new(Vec::with_capacity(4096));
    static SEC_BOUNDARY: RefCell<Vec<(u16, u8)>> = RefCell::new(Vec::with_capacity(512));
}

fn section_pos_as_long(env: &mut JNIEnv<'_>, x: i32, y: i32, z: i32) -> Result<i64, NativeError> {
    NativeContext::with_env(env, |ctx| McSectionPos::as_long_ffm(ctx, x, y, z))
}

fn block_pos_as_long(env: &mut JNIEnv<'_>, x: i32, y: i32, z: i32) -> Result<i64, NativeError> {
    NativeContext::with_env(env, |ctx| McBlockPos::as_long_ffm(ctx, x, y, z))
}

fn queued_light_entry(
    env: &mut JNIEnv<'_>,
    level: i32,
    from_empty_shape: bool,
) -> Result<i64, NativeError> {
    NativeContext::with_env(env, |ctx| {
        McLightQueueEntry::increase_light_from_emission_ffm(ctx, level, from_empty_shape)
    })
}

/// Branchless AVX2 Gauss-Seidel SIMD relaxation over a single 16×16×16 Minecraft `DataLayer`
/// (`data.len() == 2048`).
///
/// - `opacity`: 4096 bytes, each `1..=15` (`max(1, blockState.getLightDampening())`).
/// - `emission`: 4096 bytes, each `0..=15` (`blockState.getLightEmission()`).
/// - `data`: 2048 packed nibbles (YZX layout `(y << 8) | (z << 4) | x`), updated in place.
/// - `boundary_out`: receives `(idx, final_level)` for every boundary voxel whose light
///   increased and exceeds `1`, ready to spill across section borders.
///
/// Returns total voxel updates applied inside the section.
pub fn propagate_section_nibble_bfs(
    opacity: &[u8; 4096],
    emission: &[u8; 4096],
    data: &mut [i8],
    boundary_out: &mut Vec<(u16, u8)>,
) -> usize {
    super::simd_light::propagate_section_simd_relax(opacity, emission, data, boundary_out)
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) 16×16×16 `DataLayer` nibble BFS.
///
/// Updates `nibble_data` (`byte[2048]`) in place and returns the number of voxel updates,
/// or `-1` if the lighting module is disabled or buffers are too small.
#[mocha_native(class = ENGINE_LIGHTING)]
pub fn propagate_section_light_raw(opacity: &[i8], emission: &[i8], nibble_data: &mut [i8]) -> i32 {
    if !CremaModule::Lighting.is_enabled()
        || opacity.len() < 4096
        || emission.len() < 4096
        || nibble_data.len() < 2048
    {
        return -1;
    }

    // SAFETY: `opacity.len() >= 4096` and `emission.len() >= 4096` were verified above,
    // and `i8`/`u8` share identical 1-byte layout and alignment.
    let op = unsafe { &*(opacity.as_ptr() as *const [u8; 4096]) };
    let em = unsafe { &*(emission.as_ptr() as *const [u8; 4096]) };
    let updates = super::simd_light::propagate_section_simd_relax_raw(op, em, nibble_data, None);

    stats::record_lighting();
    updates as i32
}

/// Real MC 26.3 Mixin entrypoint for `BlockLightEngine#propagateLightSources(ChunkPos)`.
///
/// Performs palette-first emitter & opacity extraction per section, executes intra-section
/// 3D 4-bit nibble BFS directly on `DataLayer.data` (`byte[2048]`) via `with_array_critical_mut`,
/// and hands off only boundary voxels (`level > 1`) to `LightEngine#enqueueIncrease` so
/// cross-section and cross-chunk propagation stays 100% vanilla-exact.
///
/// Falls back cleanly (`Ok(false)`) if any emitting section contains blocks with
/// `useShapeForLightOcclusion() == true` or missing light storage.
#[mocha_native(class = ENGINE_LIGHTING)]
pub fn propagate_block_light_sources_section_legacy(
    ctx: &mut NativeContext,
    engine_obj: JvmObject,
    chunk_pos_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Lighting.is_enabled() {
        return Ok(false);
    }

    let mut env = ctx.env()?;
    let handled = engine_obj.with_jobject(|engine| {
        chunk_pos_obj.with_jobject(|cpos| {
            if engine.is_null() || cpos.is_null() {
                return Ok::<_, NativeError>(false);
            }

            let cx = McChunkPos::x(&mut env, cpos)?;
            let cz = McChunkPos::z(&mut env, cpos)?;
            let chunk_obj = McLightEngine::get_chunk(&mut env, engine, cx, cz)?;
            if chunk_obj.is_null() || !McChunkAccess::is_instance(&mut env, &chunk_obj)? {
                return Ok(false);
            }

            let storage = McLightEngine::storage(&mut env, engine)?;
            if storage.is_null() {
                return Ok(false);
            }

            let sections_obj = McChunkAccess::sections(&mut env, &chunk_obj)?;
            if sections_obj.is_null() {
                return Ok(false);
            }
            let min_sec_y = McChunkAccess::get_min_section_y(&mut env, &chunk_obj)?;
            let sections_arr = JObjectArray::from(sections_obj);
            let num_sections = env.get_array_length(&sections_arr)?;
            let base_x = cx << 4;
            let base_z = cz << 4;

            // Pre-check sections so if any emitting section has shape-occluding blocks,
            // we bail out cleanly before mutating any DataLayer.
            let mut active_sections: Vec<(i32, i32, Vec<u8>, Vec<u8>)> = Vec::new();
            for s_idx in 0..num_sections {
                let sec = env.get_object_array_element(&sections_arr, s_idx)?;
                if sec.is_null() {
                    continue;
                }
                let states = McLevelChunkSection::states(&mut env, &sec)?;
                if states.is_null() {
                    continue;
                }
                let data = McPalettedContainer::data(&mut env, &states)?;
                if data.is_null() {
                    continue;
                }
                let palette = McPalettedContainerData::palette(&mut env, &data)?;
                if palette.is_null() {
                    continue;
                }
                let pal_size = McPalette::get_size(&mut env, &palette)?;
                if pal_size <= 0 {
                    continue;
                }

                let mut pal_emission = vec![0u8; pal_size as usize];
                let mut pal_opacity = vec![1u8; pal_size as usize];
                let mut has_emitter = false;
                for pid in 0..(pal_size as usize) {
                    let bs = McPalette::value_for(&mut env, &palette, pid as i32)?;
                    if bs.is_null() {
                        continue;
                    }
                    let em = McBlockState::get_light_emission(&mut env, &bs)?;
                    if em > 0 {
                        pal_emission[pid] = (em as u8).min(15);
                        has_emitter = true;
                    }
                    let lb = McBlockState::get_light_block(&mut env, &bs)?;
                    pal_opacity[pid] = (lb.clamp(1, 15)) as u8;
                    if McBlockState::use_shape_for_light_occlusion(&mut env, &bs)? {
                        // Shape-dependent light occlusion exists in this section; fall back
                        // cleanly if this section actually has emitters.
                        if has_emitter {
                            return Ok(false);
                        }
                        pal_opacity[pid] = 0xFF; // sentinel: abort if emitter found later
                    }
                }
                if !has_emitter {
                    continue;
                }
                if pal_opacity.contains(&0xFF) {
                    return Ok(false);
                }
                let sec_y = min_sec_y + s_idx;
                let sec_pos_long = section_pos_as_long(&mut env, cx, sec_y, cz)?;
                if !McLayerLightSectionStorage::storing_light_for_section(
                    &mut env,
                    &storage,
                    sec_pos_long,
                )? {
                    return Ok(false);
                }
                active_sections.push((s_idx, sec_y, pal_opacity, pal_emission));
            }

            if active_sections.is_empty() {
                stats::record_lighting();
                return Ok(true);
            }

            let mut total_updates = 0usize;
            for (s_idx, sec_y, pal_opacity, pal_emission) in active_sections {
                let sec = env.get_object_array_element(&sections_arr, s_idx)?;
                let states = McLevelChunkSection::states(&mut env, &sec)?;
                let data = McPalettedContainer::data(&mut env, &states)?;
                let bit_storage = McPalettedContainerData::storage(&mut env, &data)?;
                let base_y = sec_y << 4;

                let is_simple = !bit_storage.is_null()
                    && McSimpleBitStorage::is_instance(&mut env, &bit_storage)?;

                SEC_OPACITY.with(|op_cell| -> Result<(), NativeError> {
                    SEC_EMISSION.with(|em_cell| -> Result<(), NativeError> {
                        let mut op = op_cell.borrow_mut();
                        let mut em = em_cell.borrow_mut();

                        if is_simple {
                            let bits = McSimpleBitStorage::bits(&mut env, &bit_storage)?;
                            let size = McSimpleBitStorage::size(&mut env, &bit_storage)?;
                            let raw_arr = McSimpleBitStorage::data(&mut env, &bit_storage)?;
                            if bits > 0 && size == 4096 && !raw_arr.is_null() {
                                SEC_UNPACK.with(|u_cell| -> Result<(), NativeError> {
                                    let mut unpacked = u_cell.borrow_mut();
                                    unpacked.resize(4096, 0);
                                    with_array_critical::<u64, _>(&mut env, &raw_arr, |raw| {
                                        unpack_bit_storage(raw, bits as u32, 4096, &mut unpacked);
                                    })?;
                                    for i in 0..4096 {
                                        let pid = unpacked[i] as usize;
                                        op[i] = pal_opacity.get(pid).copied().unwrap_or(1);
                                        em[i] = pal_emission.get(pid).copied().unwrap_or(0);
                                    }
                                    Ok(())
                                })?;
                            } else {
                                let o0 = pal_opacity[0];
                                let e0 = pal_emission[0];
                                op.fill(o0);
                                em.fill(e0);
                            }
                        } else {
                            let o0 = pal_opacity[0];
                            let e0 = pal_emission[0];
                            op.fill(o0);
                            em.fill(e0);
                        }
                        Ok(())
                    })
                })?;

                let sec_pos_long = section_pos_as_long(&mut env, cx, sec_y, cz)?;
                let layer = McLayerLightSectionStorage::get_data_layer_to_write(
                    &mut env,
                    &storage,
                    sec_pos_long,
                )?;
                if layer.is_null() {
                    continue;
                }
                let layer_bytes = McDataLayer::get_data(&mut env, &layer)?;
                if layer_bytes.is_null() {
                    continue;
                }

                SEC_OPACITY.with(|op_cell| -> Result<(), NativeError> {
                    SEC_EMISSION.with(|em_cell| -> Result<(), NativeError> {
                        SEC_BOUNDARY.with(|b_cell| -> Result<(), NativeError> {
                            let op = op_cell.borrow();
                            let em = em_cell.borrow();
                            let mut boundary = b_cell.borrow_mut();
                            with_array_critical_mut::<i8, _>(
                                &mut env,
                                &layer_bytes,
                                |nibble_slice| {
                                    total_updates += propagate_section_nibble_bfs(
                                        &op,
                                        &em,
                                        nibble_slice,
                                        &mut boundary,
                                    );
                                },
                            )?;

                            for &(idx, lvl) in boundary.iter() {
                                let lx = (idx & 15) as i32;
                                let lz = ((idx >> 4) & 15) as i32;
                                let ly = ((idx >> 8) & 15) as i32;
                                let pos_long = block_pos_as_long(
                                    &mut env,
                                    base_x + lx,
                                    base_y + ly,
                                    base_z + lz,
                                )?;
                                let entry = queued_light_entry(&mut env, lvl as i32, true)?;
                                McLightEngine::enqueue_increase(&mut env, engine, pos_long, entry)?;
                            }
                            Ok(())
                        })
                    })
                })?;
            }

            let _ = total_updates;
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

/// Whole-column entrypoint used by the MC 26.3 Mixin.
///
/// The per-section implementation above is retained only as a reference fallback;
/// production propagation goes through [`super::chunk::propagate_block_light_chunk`],
/// which solves all sections and hands only the outer chunk boundary to vanilla.
#[mocha_native(class = ENGINE_LIGHTING)]
pub fn propagate_block_light_sources_object(
    ctx: &mut NativeContext,
    engine_obj: JvmObject,
    chunk_pos_obj: JvmObject,
) -> Result<bool, NativeError> {
    super::chunk::propagate_block_light_chunk(ctx, engine_obj, chunk_pos_obj)
}

/// MC 26.3 `SkyLightEngine#propagateLightSources(ChunkPos)` entrypoint.
#[mocha_native(class = ENGINE_LIGHTING)]
pub fn propagate_sky_light_sources_object(
    ctx: &mut NativeContext,
    engine_obj: JvmObject,
    chunk_pos_obj: JvmObject,
) -> Result<bool, NativeError> {
    super::sky::propagate_sky_light_chunk(ctx, engine_obj, chunk_pos_obj)
}
