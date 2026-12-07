//! Starlight-inspired off-heap zero-GC chunk lighting BFS engine.
//!
//! Vanilla Minecraft lighting allocates millions of boxed `BlockPos` / `Long`
//! queue nodes and performs hash map lookups per block. Crema operates directly
//! on flat contiguous opacity & light arrays with a pre-allocated ring queue
//! (zero heap allocations on steady state, zero GC pressure).

use std::cell::RefCell;

use mocha_jvm::jni::objects::{JObject, JObjectArray};
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, mocha_native, with_array_critical,
    with_array_critical_mut,
};

use crate::bindings::jdk::JavaBiConsumer;
use crate::bindings::mc::{
    McBlockState, McChunkAccess, McChunkPos, McChunkSkyLightSources, McLevelChunkSection,
    McMutableBlockPos, McPalette, McPalettedContainer, McPalettedContainerData, McSimpleBitStorage,
};
use crate::buffer::{with_direct_bytes, with_direct_bytes_mut};
use crate::config::CremaModule;
use crate::modules::bitstorage::unpack_bit_storage;
use crate::stats;

thread_local! {
    /// Reusable per-thread BFS queue so steady-state lighting performs zero heap allocations.
    static LIGHT_QUEUE: RefCell<Vec<u32>> = RefCell::new(Vec::with_capacity(65536));
    static LIGHT_UNPACK_SCRATCH: RefCell<Vec<i32>> = RefCell::new(Vec::with_capacity(4096));
    static LIGHT_HITS_SCRATCH: RefCell<Vec<(u16, u8)>> = RefCell::new(Vec::with_capacity(256));
}

/// Chunk horizontal dimensions (16×16).
pub const CHUNK_X: usize = 16;
pub const CHUNK_Z: usize = 16;
const SLICE_AREA: usize = CHUNK_X * CHUNK_Z; // 256

/// Propagates block light across a `16 × height × 16` chunk column in place.
///
/// - `opacity`: 1 byte per block (`0` = transparent air, `1..=14` = partial
///   attenuation such as water/leaves, `>= 15` = opaque solid block).
/// - `light`: 1 byte per block (`0..=15`), pre-seeded with emitter light levels
///   (e.g. torches = 14, glowstone = 15). Updated in place with final light levels.
///
/// Returns the total number of block light updates performed.
pub fn propagate_block_light(opacity: &[u8], light: &mut [u8], height: usize) -> usize {
    let total = SLICE_AREA * height;
    assert!(opacity.len() >= total && light.len() >= total);

    LIGHT_QUEUE.with(|cell| {
        let mut queue = cell.borrow_mut();
        queue.clear();
        for (idx, &lv) in light[..total].iter().enumerate() {
            if lv > 1 {
                queue.push(idx as u32);
            }
        }

        let mut head = 0usize;
        let mut updates = 0usize;

        while head < queue.len() {
            let idx = queue[head] as usize;
            head += 1;

            let cur_light = light[idx];
            if cur_light <= 1 {
                continue;
            }

            let x = idx & 15;
            let z = (idx >> 4) & 15;
            let y = idx >> 8;

            if x > 0 {
                let n = idx - 1;
                let atten = opacity[n].max(1);
                if cur_light > atten {
                    let next = cur_light - atten;
                    if next > light[n] {
                        light[n] = next;
                        updates += 1;
                        if next > 1 {
                            queue.push(n as u32);
                        }
                    }
                }
            }
            if x < 15 {
                let n = idx + 1;
                let atten = opacity[n].max(1);
                if cur_light > atten {
                    let next = cur_light - atten;
                    if next > light[n] {
                        light[n] = next;
                        updates += 1;
                        if next > 1 {
                            queue.push(n as u32);
                        }
                    }
                }
            }
            if z > 0 {
                let n = idx - CHUNK_X;
                let atten = opacity[n].max(1);
                if cur_light > atten {
                    let next = cur_light - atten;
                    if next > light[n] {
                        light[n] = next;
                        updates += 1;
                        if next > 1 {
                            queue.push(n as u32);
                        }
                    }
                }
            }
            if z < 15 {
                let n = idx + CHUNK_X;
                let atten = opacity[n].max(1);
                if cur_light > atten {
                    let next = cur_light - atten;
                    if next > light[n] {
                        light[n] = next;
                        updates += 1;
                        if next > 1 {
                            queue.push(n as u32);
                        }
                    }
                }
            }
            if y > 0 {
                let n = idx - SLICE_AREA;
                let atten = opacity[n].max(1);
                if cur_light > atten {
                    let next = cur_light - atten;
                    if next > light[n] {
                        light[n] = next;
                        updates += 1;
                        if next > 1 {
                            queue.push(n as u32);
                        }
                    }
                }
            }
            if y + 1 < height {
                let n = idx + SLICE_AREA;
                let atten = opacity[n].max(1);
                if cur_light > atten {
                    let next = cur_light - atten;
                    if next > light[n] {
                        light[n] = next;
                        updates += 1;
                        if next > 1 {
                            queue.push(n as u32);
                        }
                    }
                }
            }
        }

        updates
    })
}

/// Zero-copy JNI entrypoint: propagates block light across a `16 × height × 16`
/// chunk using two `DirectByteBuffer`s (`opacity` and in-place `light`).
///
/// Returns the number of light updates, or `-1` if the lighting module is disabled.
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn propagate_chunk_light(
    ctx: &mut NativeContext,
    opacity_buf: JvmObject,
    light_buf: JvmObject,
    height: i32,
) -> Result<i32, NativeError> {
    if !CremaModule::Lighting.is_enabled() {
        return Ok(-1);
    }
    if height <= 0 {
        return Err(NativeError::java(
            "java/lang/IllegalArgumentException",
            "chunk height must be positive",
        ));
    }
    let total = SLICE_AREA * (height as usize);
    let env = ctx.env()?;
    with_direct_bytes(&env, &opacity_buf, |opacity| {
        with_direct_bytes_mut(&env, &light_buf, |light| {
            if opacity.len() < total || light.len() < total {
                return Err(NativeError::java(
                    "java/lang/IllegalArgumentException",
                    format!(
                        "DirectByteBuffer too small: need {total} bytes, got opacity={} light={}",
                        opacity.len(),
                        light.len()
                    ),
                ));
            }
            let updates = propagate_block_light(opacity, light, height as usize);
            stats::record_lighting();
            Ok(updates as i32)
        })
    })
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) SWAR block-light emitter scanner.
///
/// Unpacks `SimpleBitStorage` `data` (`long[]`) of width `bits` (1..=8), checks each
/// palette ID against the 256-bit `emit_bits` mask (4 × `u64`), and writes matching
/// block indices (`0..4096`) into `out_indices`. Returns hit count, or `-1` if disabled.
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn scan_light_section_raw(
    data: &[u64],
    bits: i32,
    emit_bits: &[u64],
    out_indices: &mut [i32],
) -> i32 {
    if !CremaModule::Lighting.is_enabled() || !(1..=8).contains(&bits) || emit_bits.len() < 4 {
        return -1;
    }
    let mut hits = 0usize;
    let max_out = out_indices.len();
    LIGHT_UNPACK_SCRATCH.with(|u_cell| {
        let mut unpacked = u_cell.borrow_mut();
        unpacked.resize(4096, 0);
        unpack_bit_storage(data, bits as u32, 4096, &mut unpacked);
        for (idx, &pid) in unpacked.iter().enumerate() {
            let p = (pid as usize) & 255;
            if ((emit_bits[p >> 6] >> (p & 63)) & 1) != 0 && hits < max_out {
                out_indices[hits] = idx as i32;
                hits += 1;
            }
        }
    });
    stats::record_lighting();
    hits as i32
}

/// Real MC 26.3 / Mojmap Mixin entrypoint for `ChunkAccess#findBlockLightSources(BiConsumer)`.
///
/// Uses declarative `#[mocha_bind]` cached JNI bindings: checks each section's tiny
/// `Palette` first — skipping all 4,096 blocks in sections with zero light emitters,
/// and running a SWAR `SimpleBitStorage` unpack + filter on sections that have emitters.
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn find_chunk_block_light_sources_object(
    ctx: &mut NativeContext,
    chunk_obj: JvmObject,
    consumer_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Lighting.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = chunk_obj.with_jobject(|chunk| {
        consumer_obj.with_jobject(|consumer| {
            if chunk.is_null() || consumer.is_null() {
                return Ok::<_, NativeError>(false);
            }

            let sections_obj = McChunkAccess::sections(&mut env, chunk)?;
            let cpos_obj = McChunkAccess::chunk_pos(&mut env, chunk)?;
            if sections_obj.is_null() || cpos_obj.is_null() {
                return Ok(false);
            }

            let min_sec_y = McChunkAccess::get_min_section_y(&mut env, chunk)?;
            let base_x = McChunkPos::x(&mut env, &cpos_obj)? << 4;
            let base_z = McChunkPos::z(&mut env, &cpos_obj)? << 4;

            let sections_arr = JObjectArray::from(sections_obj);
            let sec_count = env.get_array_length(&sections_arr)? as usize;
            let mut mpos_opt: Option<JObject<'_>> = None;

            for sec_idx in 0..sec_count {
                let sec_obj = env.get_object_array_element(&sections_arr, sec_idx as i32)?;
                if sec_obj.is_null() {
                    continue;
                }
                let states_obj = McLevelChunkSection::states(&mut env, &sec_obj)?;
                if states_obj.is_null() {
                    continue;
                }
                let data_obj = McPalettedContainer::data(&mut env, &states_obj)?;
                if data_obj.is_null() {
                    continue;
                }
                let pal_obj = McPalettedContainerData::palette(&mut env, &data_obj)?;
                let storage_obj = McPalettedContainerData::storage(&mut env, &data_obj)?;
                if pal_obj.is_null() || storage_obj.is_null() {
                    continue;
                }

                let pal_size = McPalette::get_size(&mut env, &pal_obj)?;
                if pal_size <= 0 || pal_size > 256 {
                    if mpos_opt.is_none() {
                        return Ok(false);
                    }
                    continue;
                }

                let mut emits = [false; 256];
                let mut any_emitter = false;
                for pid in 0..(pal_size as usize) {
                    let st = McPalette::value_for(&mut env, &pal_obj, pid as i32)?;
                    if !st.is_null() && McBlockState::get_light_emission(&mut env, &st)? != 0 {
                        emits[pid] = true;
                        any_emitter = true;
                    }
                }
                if !any_emitter {
                    continue;
                }

                let base_y = (min_sec_y + sec_idx as i32) << 4;
                if mpos_opt.is_none() {
                    mpos_opt = Some(McMutableBlockPos::new(&mut env)?);
                }
                let mpos = mpos_opt.as_ref().unwrap();

                if !McSimpleBitStorage::is_instance(&mut env, &storage_obj)? {
                    if pal_size == 1 && emits[0] {
                        let st = McPalette::value_for(&mut env, &pal_obj, 0)?;
                        for y in 0..16 {
                            for z in 0..16 {
                                for x in 0..16 {
                                    let _ = McMutableBlockPos::set(
                                        &mut env,
                                        mpos,
                                        base_x + x,
                                        base_y + y,
                                        base_z + z,
                                    )?;
                                    JavaBiConsumer::accept(&mut env, consumer, mpos, &st)?;
                                }
                            }
                        }
                    }
                    continue;
                }

                let bits = McSimpleBitStorage::bits(&mut env, &storage_obj)?;
                let size = McSimpleBitStorage::size(&mut env, &storage_obj)?;
                if !(1..=8).contains(&bits) || size != 4096 {
                    continue;
                }
                let raw_data_obj = McSimpleBitStorage::data(&mut env, &storage_obj)?;
                if raw_data_obj.is_null() {
                    continue;
                }

                LIGHT_UNPACK_SCRATCH.with(|u_cell| {
                    LIGHT_HITS_SCRATCH.with(|h_cell| -> Result<(), NativeError> {
                        let mut unpacked = u_cell.borrow_mut();
                        unpacked.resize(4096, 0);
                        let mut hits = h_cell.borrow_mut();
                        hits.clear();

                        with_array_critical::<u64, _>(&mut env, &raw_data_obj, |words| {
                            unpack_bit_storage(words, bits as u32, 4096, &mut unpacked);
                            for (idx, &pid) in unpacked.iter().enumerate() {
                                let p = (pid as usize) & 255;
                                if emits[p] {
                                    hits.push((idx as u16, p as u8));
                                }
                            }
                        })?;

                        let mut emitter_states: [Option<JObject<'_>>; 256] =
                            std::array::from_fn(|_| None);
                        for &(_, pid) in hits.iter() {
                            let p = pid as usize;
                            if emitter_states[p].is_none() {
                                emitter_states[p] =
                                    Some(McPalette::value_for(&mut env, &pal_obj, p as i32)?);
                            }
                        }

                        for &(idx, pid) in hits.iter() {
                            let i = idx as i32;
                            let x = i & 15;
                            let z = (i >> 4) & 15;
                            let y = (i >> 8) & 15;
                            let _ = McMutableBlockPos::set(
                                &mut env,
                                mpos,
                                base_x + x,
                                base_y + y,
                                base_z + z,
                            )?;
                            if let Some(st) = emitter_states[pid as usize].as_ref() {
                                JavaBiConsumer::accept(&mut env, consumer, mpos, st)?;
                            }
                        }
                        Ok(())
                    })
                })?;
            }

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

/// Real MC 26.3 Mixin entrypoint for `ChunkSkyLightSources#fillFrom(ChunkAccess)`.
///
/// Replaces vanilla's 98,304 `chunk.getBlockState` + `isEdgeOccluded` calls with
/// a top-down palette-first SWAR scan that skips empty air sections in $O(|\text{palette}|)$
/// and stops as soon as all 256 `(x, z)` columns hit a solid sky-blocking block,
/// packing the 256 resolved heights directly into `heightmap.data` (`long[]`).
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn fill_sky_light_sources_object(
    ctx: &mut NativeContext,
    sources_obj: JvmObject,
    chunk_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Lighting.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = sources_obj.with_jobject(|sources| {
        chunk_obj.with_jobject(|chunk| {
            if sources.is_null() || chunk.is_null() {
                return Ok::<_, NativeError>(false);
            }

            let min_y = McChunkSkyLightSources::min_y(&mut env, sources)?;
            let hm_obj = McChunkSkyLightSources::heightmap(&mut env, sources)?;
            if hm_obj.is_null() || !McSimpleBitStorage::is_instance(&mut env, &hm_obj)? {
                return Ok(false);
            }
            let hm_bits = McSimpleBitStorage::bits(&mut env, &hm_obj)?;
            let hm_size = McSimpleBitStorage::size(&mut env, &hm_obj)?;
            let hm_data = McSimpleBitStorage::data(&mut env, &hm_obj)?;
            if !(1..=16).contains(&hm_bits) || hm_size != 256 || hm_data.is_null() {
                return Ok(false);
            }

            let sections_obj = McChunkAccess::sections(&mut env, chunk)?;
            if sections_obj.is_null() {
                return Ok(false);
            }
            let min_sec_y = McChunkAccess::get_min_section_y(&mut env, chunk)?;
            let sections_arr = JObjectArray::from(sections_obj);
            let sec_count = env.get_array_length(&sections_arr)? as usize;

            let mut heights = [min_y; 256];
            let mut resolved = [false; 256];
            let mut remaining = 256usize;

            for sec_idx in (0..sec_count).rev() {
                if remaining == 0 {
                    break;
                }
                let sec_obj = env.get_object_array_element(&sections_arr, sec_idx as i32)?;
                if sec_obj.is_null() {
                    continue;
                }
                let states_obj = McLevelChunkSection::states(&mut env, &sec_obj)?;
                if states_obj.is_null() {
                    continue;
                }
                let data_obj = McPalettedContainer::data(&mut env, &states_obj)?;
                if data_obj.is_null() {
                    continue;
                }
                let pal_obj = McPalettedContainerData::palette(&mut env, &data_obj)?;
                let storage_obj = McPalettedContainerData::storage(&mut env, &data_obj)?;
                if pal_obj.is_null() || storage_obj.is_null() {
                    continue;
                }

                let pal_size = McPalette::get_size(&mut env, &pal_obj)?;
                if pal_size <= 0 || pal_size > 256 {
                    return Ok(false);
                }

                let mut blocks_sky = [false; 256];
                let mut any_blocker = false;
                for pid in 0..(pal_size as usize) {
                    let st = McPalette::value_for(&mut env, &pal_obj, pid as i32)?;
                    if st.is_null() {
                        continue;
                    }
                    // Fall back to vanilla if this section contains partial-shape occluders
                    // (slabs, stairs) so edge occlusion remains 100% vanilla-exact.
                    if McBlockState::use_shape_for_light_occlusion(&mut env, &st)? {
                        return Ok(false);
                    }
                    if !McBlockState::propagates_skylight_down(&mut env, &st)?
                        || McBlockState::get_light_block(&mut env, &st)? > 0
                    {
                        blocks_sky[pid] = true;
                        any_blocker = true;
                    }
                }
                if !any_blocker {
                    continue;
                }

                let base_y = (min_sec_y + sec_idx as i32) << 4;

                if !McSimpleBitStorage::is_instance(&mut env, &storage_obj)? {
                    if pal_size == 1 && blocks_sky[0] {
                        let top_y = base_y + 16;
                        for col in 0..256 {
                            if !resolved[col] {
                                heights[col] = top_y;
                                resolved[col] = true;
                            }
                        }
                        remaining = 0;
                    }
                    continue;
                }

                let bits = McSimpleBitStorage::bits(&mut env, &storage_obj)?;
                let size = McSimpleBitStorage::size(&mut env, &storage_obj)?;
                if !(1..=8).contains(&bits) || size != 4096 {
                    return Ok(false);
                }
                let raw_data_obj = McSimpleBitStorage::data(&mut env, &storage_obj)?;
                if raw_data_obj.is_null() {
                    return Ok(false);
                }

                LIGHT_UNPACK_SCRATCH.with(|u_cell| -> Result<(), NativeError> {
                    let mut unpacked = u_cell.borrow_mut();
                    unpacked.resize(4096, 0);
                    with_array_critical::<u64, _>(&mut env, &raw_data_obj, |words| {
                        unpack_bit_storage(words, bits as u32, 4096, &mut unpacked);
                    })?;

                    for y in (0..16).rev() {
                        let y_off = y << 8;
                        let hit_y = base_y + (y as i32) + 1;
                        for col in 0..256 {
                            if !resolved[col] {
                                let pid = (unpacked[y_off | col] as usize) & 255;
                                if blocks_sky[pid] {
                                    heights[col] = hit_y;
                                    resolved[col] = true;
                                    remaining -= 1;
                                }
                            }
                        }
                        if remaining == 0 {
                            break;
                        }
                    }
                    Ok(())
                })?;
            }

            // Pack the 256 height values directly into `heightmap.data` (`long[]`).
            let per_word = (64 / hm_bits) as usize;
            let mask = (1u64 << hm_bits) - 1;
            with_array_critical_mut::<u64, _>(&mut env, &hm_data, |words| {
                words.fill(0);
                for (col, &h) in heights.iter().enumerate() {
                    let stored = ((h - min_y).max(0) as u64) & mask;
                    let w = col / per_word;
                    let shift = (col % per_word) * (hm_bits as usize);
                    if w < words.len() {
                        words[w] |= stored << shift;
                    }
                }
            })?;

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

struct SkyLightScratch {
    heights: [i32; 256],
    resolved: [bool; 256],
    remaining: usize,
    unpacked: [i32; 4096],
}

impl SkyLightScratch {
    fn new() -> Self {
        Self {
            heights: [0; 256],
            resolved: [false; 256],
            remaining: 256,
            unpacked: [0; 4096],
        }
    }
}

thread_local! {
    static SKY_LIGHT_SCRATCH: RefCell<SkyLightScratch> = RefCell::new(SkyLightScratch::new());
}

/// Resets the thread-local 256-column sky-light scratch before a chunk scan (0-JNI FFM).
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn sky_light_begin_raw(min_y: i32) {
    SKY_LIGHT_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.heights.fill(min_y);
        s.resolved.fill(false);
        s.remaining = 256;
    });
}

/// Marks all remaining unresolved columns at `top_y` for a uniform opaque section (0-JNI FFM).
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn sky_light_fill_solid_raw(top_y: i32) -> i32 {
    SKY_LIGHT_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        for col in 0..256 {
            if !s.resolved[col] {
                s.heights[col] = top_y;
                s.resolved[col] = true;
            }
        }
        s.remaining = 0;
        0
    })
}

/// Unpacks a `SimpleBitStorage` section (`long[]`) and scans top-down against the 256-bit
/// `blocks_sky` bitmask (`m0..m3`) via 0-JNI Panama FFM (`critical(true)`).
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn sky_light_scan_section_raw(
    raw: &[i64],
    bits: i32,
    base_y: i32,
    m0: i64,
    m1: i64,
    m2: i64,
    m3: i64,
) -> i32 {
    if !(1..=8).contains(&bits) {
        return SKY_LIGHT_SCRATCH.with(|c| c.borrow().remaining as i32);
    }
    let words: &[u64] = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u64, raw.len()) };
    let masks = [m0 as u64, m1 as u64, m2 as u64, m3 as u64];
    SKY_LIGHT_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        if s.remaining == 0 {
            return 0;
        }
        let s = &mut *s;
        unpack_bit_storage(words, bits as u32, 4096, &mut s.unpacked);
        for y in (0..16).rev() {
            let y_off = y << 8;
            let hit_y = base_y + (y as i32) + 1;
            for col in 0..256 {
                if !s.resolved[col] {
                    let pid = (s.unpacked[y_off | col] as usize) & 255;
                    if ((masks[pid >> 6] >> (pid & 63)) & 1) != 0 {
                        s.heights[col] = hit_y;
                        s.resolved[col] = true;
                        s.remaining -= 1;
                    }
                }
            }
            if s.remaining == 0 {
                break;
            }
        }
        s.remaining as i32
    })
}

/// Packs the 256 resolved sky-light heights directly into `heightmap.data` (`long[]`) via 0-JNI FFM.
#[mocha_native(class = crate::package::ENGINE_LIGHTING)]
pub fn sky_light_finish_raw(hm_raw: &mut [i64], hm_bits: i32, min_y: i32) -> bool {
    if !(1..=16).contains(&hm_bits) {
        return false;
    }
    let words: &mut [u64] =
        unsafe { std::slice::from_raw_parts_mut(hm_raw.as_mut_ptr() as *mut u64, hm_raw.len()) };
    let per_word = (64 / hm_bits) as usize;
    let mask = (1u64 << hm_bits) - 1;
    SKY_LIGHT_SCRATCH.with(|cell| {
        let s = cell.borrow();
        words.fill(0);
        for (col, &h) in s.heights.iter().enumerate() {
            let stored = ((h - min_y).max(0) as u64) & mask;
            let w = col / per_word;
            let shift = (col % per_word) * (hm_bits as usize);
            if w < words.len() {
                words[w] |= stored << shift;
            }
        }
    });
    stats::record_lighting();
    true
}
