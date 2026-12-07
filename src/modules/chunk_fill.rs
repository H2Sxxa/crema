//! Fused native MC 26.3 `NoiseBasedChunkGenerator#doFill(NoiseChunk, ChunkAccess)` pipeline.
//!
//! Combines:
//! 1. Whole-DAG `DensitySampler$Bound#sampleVolume` (evaluated by our 33x `DensityDAG` VM),
//! 2. Per-section Rust density classification (`all > 0` solid underground / `all <= 0` sky),
//! 3. Zero-allocation `SingleValuePalette` direct fill for 100%-solid underground sections
//!    (filling 4,096 blocks in 2 JNI calls without allocating a `SimpleBitStorage`),
//! 4. Aquifer bypass for all `density > 0.0` voxels and sky voxels above `max(skipSamplingAboveY, seaLevel)`,
//! 5. L1-hot Rust computation + single-pass `with_array_critical_mut` bit-packing of both
//!    `OCEAN_FLOOR_WG` and `WORLD_SURFACE_WG` heightmaps (eliminating 120,000+ `Heightmap.update` calls/chunk).

use std::cell::RefCell;

use mocha_jvm::jni::objects::{JObject, JObjectArray, JValue};
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, mocha_native, with_array_critical,
    with_array_critical_mut,
};

use crate::bindings::jdk::JavaPredicate;
use crate::bindings::mc::{
    McAquifer, McBlockPos, McBlockState, McChunkAccess, McDensityBuffer, McDensitySamplerBound,
    McDensitySamplerSet, McDensityVolume, McFluidState, McHeightmap, McHeightmapTypes, McHolder,
    McLevelChunkSection, McNoiseBasedAquifer, McNoiseBasedChunkGenerator, McNoiseChunk,
    McNoiseGeneratorSettings, McNoiseRouter, McPalette, McPaletteResize, McPalettedContainer,
    McPalettedContainerData, McScopedDensityBuffer, McSimpleBitStorage, McSingleValuePalette,
};
use crate::config::CremaModule;
use crate::stats;

thread_local! {
    static DOFILL_DENSITIES: RefCell<Vec<f32>> = RefCell::new(Vec::with_capacity(16 * 384 * 16));
}

/// Packs 256 heightmap values (`raw_y - min_y + 1`, clamped to `[0, mask]`) into a
/// `SimpleBitStorage` backing `long[]` in a single pass.
fn pack_heightmap_256(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    hm_obj: &mocha_jvm::jni::objects::JObject<'_>,
    heights: &[i32; 256],
    min_y: i32,
) -> Result<(), NativeError> {
    let storage = McHeightmap::data(env, hm_obj)?;
    if storage.is_null() || !McSimpleBitStorage::is_instance(env, &storage)? {
        return Ok(());
    }
    let bits = McSimpleBitStorage::bits(env, &storage)? as usize;
    let size = McSimpleBitStorage::size(env, &storage)? as usize;
    let raw_arr = McSimpleBitStorage::data(env, &storage)?;
    if bits == 0 || bits > 32 || size < 256 || raw_arr.is_null() {
        return Ok(());
    }
    let per_word = 64 / bits;
    let mask = (1u64 << bits) - 1;
    with_array_critical_mut::<u64, _>(env, &raw_arr, |words| {
        for (i, &h) in heights.iter().enumerate() {
            let encoded = ((h - min_y).max(0) as u64) & mask;
            let w_idx = i / per_word;
            let bit_off = (i % per_word) * bits;
            if w_idx < words.len() {
                words[w_idx] = (words[w_idx] & !(mask << bit_off)) | (encoded << bit_off);
            }
        }
    })?;
    Ok(())
}

/// Real MC 26.3 Mixin entrypoint for `NoiseBasedChunkGenerator#doFill(NoiseChunk, ChunkAccess)`.
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn fused_chunk_do_fill_object(
    ctx: &mut NativeContext,
    gen_obj: JvmObject,
    noise_chunk_obj: JvmObject,
    chunk_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }

    let mut env = ctx.env()?;
    let handled = gen_obj.with_jobject(|chunk_gen| {
        noise_chunk_obj.with_jobject(|nchunk| {
            chunk_obj.with_jobject(|chunk| {
                if chunk_gen.is_null() || nchunk.is_null() || chunk.is_null() {
                    return Ok::<_, NativeError>(false);
                }

                let vol = McNoiseChunk::volume(&mut env, nchunk)?;
                let aquifer = McNoiseChunk::aquifer(&mut env, nchunk)?;
                let samplers = McNoiseChunk::caching_samplers(&mut env, nchunk)?;
                if vol.is_null() || aquifer.is_null() || samplers.is_null() {
                    return Ok(false);
                }

                let size_x = McDensityVolume::size_x(&mut env, &vol)? as usize;
                let size_y = McDensityVolume::size_y(&mut env, &vol)? as usize;
                let size_z = McDensityVolume::size_z(&mut env, &vol)? as usize;
                let min_x = McDensityVolume::min_x(&mut env, &vol)?;
                let min_y = McDensityVolume::min_y(&mut env, &vol)?;
                let min_z = McDensityVolume::min_z(&mut env, &vol)?;
                let step_x = McDensityVolume::step_x(&mut env, &vol)?;
                let step_y = McDensityVolume::step_y(&mut env, &vol)?;
                let step_z = McDensityVolume::step_z(&mut env, &vol)?;

                // Fast path assumes standard 16×(16*N)×16 block-stepped chunk volume.
                if size_x != 16
                    || size_z != 16
                    || size_y == 0
                    || (size_y & 15) != 0
                    || step_x != 1
                    || step_y != 1
                    || step_z != 1
                {
                    return Ok(false);
                }

                let settings_holder = McNoiseBasedChunkGenerator::settings(&mut env, chunk_gen)?;
                let settings = McHolder::value(&mut env, &settings_holder)?;
                let router = McNoiseGeneratorSettings::noise_router(&mut env, &settings)?;
                let final_fn = McNoiseRouter::final_density(&mut env, &router)?;
                let default_block = McNoiseGeneratorSettings::default_block(&mut env, &settings)?;
                let sea_level = McNoiseGeneratorSettings::sea_level(&mut env, &settings)?;
                let bound = McDensitySamplerSet::get(&mut env, &samplers, &final_fn)?;
                if bound.is_null() || default_block.is_null() {
                    return Ok(false);
                }

                let chunk_min_y = McChunkAccess::get_min_y(&mut env, chunk)?;
                let chunk_min_sec_y = McChunkAccess::get_min_section_y(&mut env, chunk)?;
                let sections_obj = McChunkAccess::sections(&mut env, chunk)?;
                if sections_obj.is_null() {
                    return Ok(false);
                }
                let sections_arr = JObjectArray::from(sections_obj);
                let num_sections = env.get_array_length(&sections_arr)?;

                // Sample full volume (automatically routed through our 33x DensityDAG VM!).
                let scoped_buf = McDensitySamplerBound::sample_volume_scoped(&mut env, &bound, &vol)?;
                if scoped_buf.is_null() {
                    return Ok(false);
                }

                let total = size_x * size_y * size_z;
                let copy_ok: Result<bool, NativeError> = (|| {
                    let vals_obj = McDensityBuffer::values(&mut env, &scoped_buf)?;
                    if vals_obj.is_null() {
                        return Ok(false);
                    }
                    DOFILL_DENSITIES.with(|d_cell| -> Result<bool, NativeError> {
                        let mut dens = d_cell.borrow_mut();
                        dens.resize(total, 0.0);
                        with_array_critical::<f32, _>(&mut env, &vals_obj, |slice| {
                            if slice.len() >= total {
                                dens[..total].copy_from_slice(&slice[..total]);
                            }
                        })?;
                        Ok(true)
                    })
                })();
                let _ = McScopedDensityBuffer::close(&mut env, &scoped_buf);
                if !copy_ok? {
                    return Ok(false);
                }

                // Determine safe sky-skip threshold from NoiseBasedAquifer (or DisabledAquifer).
                let skip_above_y = if McNoiseBasedAquifer::is_instance(&mut env, &aquifer)? {
                    McNoiseBasedAquifer::skip_sampling_above_y(&mut env, &aquifer)?.max(sea_level)
                } else {
                    sea_level
                };

                let ocean_type = McHeightmapTypes::ocean_floor_wg(&mut env)?;
                let surface_type = McHeightmapTypes::world_surface_wg(&mut env)?;
                let ocean_hm =
                    McChunkAccess::get_or_create_heightmap_unprimed(&mut env, chunk, &ocean_type)?;
                let surface_hm =
                    McChunkAccess::get_or_create_heightmap_unprimed(&mut env, chunk, &surface_type)?;
                let ocean_pred = McHeightmap::is_opaque(&mut env, &ocean_hm)?;
                let surface_pred = McHeightmap::is_opaque(&mut env, &surface_hm)?;

                let default_is_air = McBlockState::is_air(&mut env, &default_block)?;
                let default_hits_ocean =
                    !ocean_pred.is_null() && JavaPredicate::test(&mut env, &ocean_pred, &default_block)?;
                let default_hits_surface = !surface_pred.is_null()
                    && JavaPredicate::test(&mut env, &surface_pred, &default_block)?;

                let mut ocean_heights = [chunk_min_y; 256];
                let mut surface_heights = [chunk_min_y; 256];

                let num_vol_sections = size_y >> 4;

                DOFILL_DENSITIES.with(|d_cell| -> Result<(), NativeError> {
                    let dens = d_cell.borrow();

                    // Process sections top-down (matches vanilla Y-descending fill order).
                    for vs in (0..num_vol_sections).rev() {
                        let sec_y_off = vs << 4;
                        let sec_world_min_y = min_y + sec_y_off as i32;
                        let sec_idx = (sec_world_min_y >> 4) - chunk_min_sec_y;
                        if sec_idx < 0 || sec_idx >= num_sections {
                            continue;
                        }

                        // Classify all 4,096 densities in this section in pure Rust (~1-2 µs).
                        let mut all_pos = true;
                        let mut all_non_pos = true;
                        'classify: for iz in 0..16usize {
                            for ix in 0..16usize {
                                let col_base = (iz * 16 + ix) * size_y + sec_y_off;
                                for &d in &dens[col_base..col_base + 16] {
                                    if d > 0.0 {
                                        all_non_pos = false;
                                    } else {
                                        all_pos = false;
                                    }
                                    if !all_pos && !all_non_pos {
                                        break 'classify;
                                    }
                                }
                            }
                        }

                        // Fast-Path 1: Entire sky section guaranteed AIR => 0 JNI calls!
                        if all_non_pos && sec_world_min_y > skip_above_y {
                            continue;
                        }

                        let section = env.get_object_array_element(&sections_arr, sec_idx)?;
                        if section.is_null() {
                            continue;
                        }

                        // Fast-Path 2: Entire underground section guaranteed `defaultBlock`!
                        if all_pos {
                            if !default_is_air {
                                let mut fast_filled = false;
                                if McLevelChunkSection::has_only_air(&mut env, &section)? {
                                    let states = McLevelChunkSection::states(&mut env, &section)?;
                                    let data = McPalettedContainer::data(&mut env, &states)?;
                                    let pal = McPalettedContainerData::palette(&mut env, &data)?;
                                    if !pal.is_null()
                                        && McSingleValuePalette::is_instance(&mut env, &pal)?
                                    {
                                        env.set_field(
                                            &pal,
                                            "value",
                                            "Ljava/lang/Object;",
                                            JValue::Object(&default_block),
                                        )?;
                                        McLevelChunkSection::recalc_block_counts(&mut env, &section)?;
                                        fast_filled = true;
                                    }
                                }
                                if !fast_filled {
                                    for ly in 0..16i32 {
                                        for lz in 0..16i32 {
                                            for lx in 0..16i32 {
                                                let _ = McLevelChunkSection::set_block_state(
                                                    &mut env,
                                                    &section,
                                                    lx,
                                                    ly,
                                                    lz,
                                                    &default_block,
                                                    false,
                                                )?;
                                            }
                                        }
                                    }
                                }

                                let top_y_plus_1 = sec_world_min_y + 16;
                                if default_hits_ocean {
                                    for h in ocean_heights.iter_mut() {
                                        if top_y_plus_1 > *h {
                                            *h = top_y_plus_1;
                                        }
                                    }
                                }
                                if default_hits_surface {
                                    for h in surface_heights.iter_mut() {
                                        if top_y_plus_1 > *h {
                                            *h = top_y_plus_1;
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        // Fast-Path 3: Mixed surface/cave section.
                        // Accumulate all 4,096 blocks into a stack-local `[u8; 4096]` ID grid
                        // (0 = air, 1 = defaultBlock, 2+ = extra aquifer states), then bulk-pack
                        // directly into `SimpleBitStorage.data` in ONE `with_array_critical_mut`
                        // pass instead of 2,000+ per-block `setBlockState` JNI calls!
                        let mut block_ids = [0u8; 4096];
                        let mut extra_states: Vec<JObject<'_>> = Vec::with_capacity(4);
                        let mut extra_hits_ocean: Vec<bool> = Vec::with_capacity(4);
                        let mut extra_hits_surface: Vec<bool> = Vec::with_capacity(4);
                        let mut fluid_postprocess: Vec<(i32, i32, i32)> = Vec::new();
                        let mut has_default = false;
                        let mut has_any_non_air = false;
                        let mut air_sample: Option<JObject<'_>> = None;

                        for iz in 0..16usize {
                            let bz = min_z + iz as i32;
                            for ix in 0..16usize {
                                let bx = min_x + ix as i32;
                                let col_idx = (iz << 4) | ix;
                                let col_base = (iz * 16 + ix) * size_y + sec_y_off;

                                for ly in (0..16usize).rev() {
                                    let d = dens[col_base + ly];
                                    let by = sec_world_min_y + ly as i32;
                                    let cell_idx = (ly << 8) | (iz << 4) | ix;

                                    if d > 0.0 {
                                        if !default_is_air {
                                            block_ids[cell_idx] = 1;
                                            has_default = true;
                                            has_any_non_air = true;
                                            let y1 = by + 1;
                                            if default_hits_ocean && y1 > ocean_heights[col_idx] {
                                                ocean_heights[col_idx] = y1;
                                            }
                                            if default_hits_surface && y1 > surface_heights[col_idx] {
                                                surface_heights[col_idx] = y1;
                                            }
                                        }
                                        continue;
                                    }

                                    if by > skip_above_y {
                                        continue;
                                    }

                                    let st = McAquifer::compute_substance(
                                        &mut env,
                                        &aquifer,
                                        bx,
                                        by,
                                        bz,
                                        d as f64,
                                    )?;
                                    if st.is_null() {
                                        if !default_is_air {
                                            block_ids[cell_idx] = 1;
                                            has_default = true;
                                            has_any_non_air = true;
                                            let y1 = by + 1;
                                            if default_hits_ocean && y1 > ocean_heights[col_idx] {
                                                ocean_heights[col_idx] = y1;
                                            }
                                            if default_hits_surface && y1 > surface_heights[col_idx] {
                                                surface_heights[col_idx] = y1;
                                            }
                                        }
                                        continue;
                                    }
                                    if McBlockState::is_air(&mut env, &st)? {
                                        if air_sample.is_none() {
                                            air_sample = Some(st);
                                        }
                                        continue;
                                    }

                                    if env.is_same_object(&st, &default_block)? {
                                        block_ids[cell_idx] = 1;
                                        has_default = true;
                                        has_any_non_air = true;
                                        let y1 = by + 1;
                                        if default_hits_ocean && y1 > ocean_heights[col_idx] {
                                            ocean_heights[col_idx] = y1;
                                        }
                                        if default_hits_surface && y1 > surface_heights[col_idx] {
                                            surface_heights[col_idx] = y1;
                                        }
                                        continue;
                                    }

                                    // Deduplicate non-default aquifer states (usually WATER / LAVA).
                                    let mut extra_idx = None;
                                    for (k, existing) in extra_states.iter().enumerate() {
                                        if env.is_same_object(existing, &st)? {
                                            extra_idx = Some(k);
                                            break;
                                        }
                                    }
                                    let k = match extra_idx {
                                        Some(k) => k,
                                        None => {
                                            let hits_o = !ocean_pred.is_null()
                                                && JavaPredicate::test(&mut env, &ocean_pred, &st)?;
                                            let hits_s = !surface_pred.is_null()
                                                && JavaPredicate::test(&mut env, &surface_pred, &st)?;
                                            let k = extra_states.len();
                                            extra_states.push(st);
                                            extra_hits_ocean.push(hits_o);
                                            extra_hits_surface.push(hits_s);
                                            k
                                        }
                                    };
                                    if k + 2 < 255 {
                                        block_ids[cell_idx] = (k + 2) as u8;
                                        has_any_non_air = true;
                                        let y1 = by + 1;
                                        if extra_hits_ocean[k] && y1 > ocean_heights[col_idx] {
                                            ocean_heights[col_idx] = y1;
                                        }
                                        if extra_hits_surface[k] && y1 > surface_heights[col_idx] {
                                            surface_heights[col_idx] = y1;
                                        }
                                    }

                                    if McAquifer::should_schedule_fluid_update(&mut env, &aquifer)? {
                                        let fl = McBlockState::get_fluid_state(&mut env, &extra_states[k])?;
                                        if !fl.is_null() && !McFluidState::is_empty(&mut env, &fl)? {
                                            fluid_postprocess.push((bx, by, bz));
                                        }
                                    }
                                }
                            }
                        }

                        if !has_any_non_air {
                            continue;
                        }

                        // Bulk-pack all 4,096 blocks directly into `SimpleBitStorage.data`!
                        let mut bulk_packed = false;
                        if McLevelChunkSection::has_only_air(&mut env, &section)? {
                            // Capture air BlockState from the fresh empty section's palette[0].
                            let init_states = McLevelChunkSection::states(&mut env, &section)?;
                            let init_data = McPalettedContainer::data(&mut env, &init_states)?;
                            let init_pal = McPalettedContainerData::palette(&mut env, &init_data)?;
                            let air_bs = if !init_pal.is_null() {
                                McPalette::value_for(&mut env, &init_pal, 0)?
                            } else if let Some(ref a) = air_sample {
                                env.new_local_ref(a)?
                            } else {
                                JObject::null()
                            };

                            if !air_bs.is_null() {
                                // Register each unique non-air state once so MC upgrades
                                // `ZeroBitStorage` -> `4-bit SimpleBitStorage` with exact palette.
                                if has_default {
                                    let _ = McLevelChunkSection::set_block_state(
                                        &mut env,
                                        &section,
                                        0,
                                        0,
                                        0,
                                        &default_block,
                                        false,
                                    )?;
                                }
                                for st in &extra_states {
                                    let _ = McLevelChunkSection::set_block_state(
                                        &mut env, &section, 0, 0, 0, st, false,
                                    )?;
                                }

                                let states = McLevelChunkSection::states(&mut env, &section)?;
                                let data = McPalettedContainer::data(&mut env, &states)?;
                                let storage = McPalettedContainerData::storage(&mut env, &data)?;
                                let pal = McPalettedContainerData::palette(&mut env, &data)?;
                                if !storage.is_null()
                                    && !pal.is_null()
                                    && McSimpleBitStorage::is_instance(&mut env, &storage)?
                                {
                                    let bits = McSimpleBitStorage::bits(&mut env, &storage)? as usize;
                                    let size = McSimpleBitStorage::size(&mut env, &storage)? as usize;
                                    let raw_arr = McSimpleBitStorage::data(&mut env, &storage)?;
                                    if bits > 0 && bits <= 16 && size == 4096 && !raw_arr.is_null() {
                                        let no_resize =
                                            McPaletteResize::no_resize_expected(&mut env)?;
                                        let mut lut = [0u64; 256];
                                        lut[0] = McPalette::id_for(&mut env, &pal, &air_bs, &no_resize)? as u64;
                                        if has_default {
                                            lut[1] = McPalette::id_for(
                                                &mut env,
                                                &pal,
                                                &default_block,
                                                &no_resize,
                                            )? as u64;
                                        }
                                        for (k, st) in extra_states.iter().enumerate() {
                                            if k + 2 < 256 {
                                                lut[k + 2] = McPalette::id_for(
                                                    &mut env, &pal, st, &no_resize,
                                                )? as u64;
                                            }
                                        }

                                        let per_word = 64 / bits;
                                        let mask = (1u64 << bits) - 1;
                                        with_array_critical_mut::<u64, _>(
                                            &mut env,
                                            &raw_arr,
                                            |words| {
                                                words.fill(0);
                                                for (idx, &local_id) in block_ids.iter().enumerate() {
                                                    let pid = lut[local_id as usize] & mask;
                                                    let w = idx / per_word;
                                                    let shift = (idx - w * per_word) * bits;
                                                    if w < words.len() {
                                                        words[w] |= pid << shift;
                                                    }
                                                }
                                            },
                                        )?;
                                        McLevelChunkSection::recalc_block_counts(&mut env, &section)?;
                                        bulk_packed = true;
                                    }
                                }
                            }
                        }

                        if !bulk_packed {
                            // Safe fallback if section was non-empty or uses a custom BitStorage.
                            for ly in 0..16usize {
                                for iz in 0..16usize {
                                    for ix in 0..16usize {
                                        let id = block_ids[(ly << 8) | (iz << 4) | ix];
                                        if id == 0 {
                                            continue;
                                        }
                                        let st = if id == 1 {
                                            &default_block
                                        } else {
                                            &extra_states[(id - 2) as usize]
                                        };
                                        let _ = McLevelChunkSection::set_block_state(
                                            &mut env,
                                            &section,
                                            ix as i32,
                                            ly as i32,
                                            iz as i32,
                                            st,
                                            false,
                                        )?;
                                    }
                                }
                            }
                        }

                        for (bx, by, bz) in fluid_postprocess {
                            let bpos = McBlockPos::new(&mut env, bx, by, bz)?;
                            McChunkAccess::mark_pos_for_postprocessing(&mut env, chunk, &bpos)?;
                        }
                    }
                    Ok(())
                })?;

                // Pack both heightmaps in one shot via `with_array_critical_mut`!
                pack_heightmap_256(&mut env, &ocean_hm, &ocean_heights, chunk_min_y)?;
                pack_heightmap_256(&mut env, &surface_hm, &surface_heights, chunk_min_y)?;

                stats::record_noise();
                Ok(true)
            })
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
