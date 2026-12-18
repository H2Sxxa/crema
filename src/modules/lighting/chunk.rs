//! MC 26.3 chunk-column block-light integration.
//!
//! The Java hook is intentionally thin: palette extraction, layer unpack/pack and
//! the SIMD solver stay in Rust, while only the outer chunk boundary is handed back
//! to the vanilla queue.

use std::cell::RefCell;

use mocha_jvm::jni::objects::{JObject, JObjectArray};
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::{
    with_array_critical, with_array_critical_mut, JvmObject, NativeContext, NativeError,
};

use crate::bindings::mc::{
    McChunkAccess, McChunkPos, McCremaLightBoundaryHelper, McCremaLightLayerHelper,
    McCremaLightPaletteHelper, McLevelChunkSection, McLightEngine, McPalettedContainer,
    McSimpleBitStorage,
};
use crate::config::CremaModule;
use crate::modules::bitstorage::unpack_bit_storage;
use crate::modules::lighting::column::propagate_column_simd;
use crate::modules::lighting::txn::{LightEngineTxn, LightStorageTxn};
use crate::stats;

pub(crate) struct LightScratch {
    pub(crate) opacity: Vec<u8>,
    pub(crate) emission: Vec<u8>,
    pub(crate) empty_shape: Vec<u8>,
    pub(crate) storing: Vec<bool>,
    pub(crate) levels: Vec<u8>,
    pub(crate) initial: Vec<u8>,
    pub(crate) neighbor_levels: Vec<u8>,
    palette_blocks: Vec<i32>,
    unpacked: Vec<i32>,
}

impl LightScratch {
    fn new() -> Self {
        Self {
            opacity: Vec::with_capacity(4096),
            emission: Vec::with_capacity(4096),
            empty_shape: Vec::with_capacity(4096),
            storing: Vec::with_capacity(32),
            levels: Vec::with_capacity(4096),
            initial: Vec::with_capacity(4096),
            neighbor_levels: Vec::new(),
            palette_blocks: Vec::new(),
            unpacked: Vec::with_capacity(4096),
        }
    }
}

thread_local! {
    static LIGHT_SCRATCH: RefCell<LightScratch> = RefCell::new(LightScratch::new());
}

pub(crate) fn with_light_scratch<R>(f: impl FnOnce(&mut LightScratch) -> R) -> R {
    LIGHT_SCRATCH.with(|cell| f(&mut cell.borrow_mut()))
}

pub(crate) fn section_pos_long(x: i32, y: i32, z: i32) -> i64 {
    // Matches SectionPos.asLong in MC 26.3: 22-bit X/Z and 20-bit Y.
    (((x as i64) & 0x3F_FFFF) << 42) | (((z as i64) & 0x3F_FFFF) << 20) | ((y as i64) & 0xF_FFFF)
}

pub(crate) fn block_pos_long(x: i32, y: i32, z: i32) -> i64 {
    // Matches BlockPos.asLong in MC 26.3: 26-bit X/Z and 12-bit Y.
    (((x as i64) & 0x03FF_FFFF) << 38) | (((z as i64) & 0x03FF_FFFF) << 12) | ((y as i64) & 0xFFF)
}

pub(crate) fn queued_directional_entry(
    level: u8,
    from_empty_shape: bool,
    direction_mask: i64,
) -> i64 {
    // Matches LightEngine.QueueEntry for MC 26.3. Only the direction bits and
    // from-empty flag are needed here; this is not an emission entry because the
    // boundary voxel already stores its solved level.
    let empty = if from_empty_shape { 1 << 10 } else { 0 };
    (level as i64 & 0x0F) | direction_mask | empty
}

pub(crate) fn unpack_nibbles(data: &[i8], out: &mut [u8]) {
    for i in 0..2048usize {
        let byte = data[i] as u8;
        out[i << 1] = byte & 0x0F;
        out[(i << 1) | 1] = byte >> 4;
    }
}

pub(crate) fn pack_nibbles(levels: &[u8], out: &mut [i8]) {
    for i in 0..2048usize {
        let lo = levels[i << 1] & 0x0F;
        let hi = levels[(i << 1) | 1] & 0x0F;
        out[i] = ((hi << 4) | lo) as i8;
    }
}

#[derive(Clone, Copy)]
enum Face {
    North,
    South,
    West,
    East,
}

impl Face {
    const ALL: [Self; 4] = [Self::North, Self::South, Self::West, Self::East];

    fn neighbor_xy(self, cx: i32, cz: i32) -> (i32, i32) {
        match self {
            Self::North => (cx, cz - 1),
            Self::South => (cx, cz + 1),
            Self::West => (cx - 1, cz),
            Self::East => (cx + 1, cz),
        }
    }

    fn center_local_xy(self, along: usize) -> (usize, usize) {
        match self {
            Self::North => (along, 0),
            Self::South => (along, 15),
            Self::West => (0, along),
            Self::East => (15, along),
        }
    }

    fn direction_mask(self) -> i64 {
        // Direction ordinals: NORTH=2, SOUTH=3, WEST=4, EAST=5; bits start at 4.
        match self {
            Self::North => 1i64 << (4 + 2),
            Self::South => 1i64 << (4 + 3),
            Self::West => 1i64 << (4 + 4),
            Self::East => 1i64 << (4 + 5),
        }
    }
}

/// Seeds one-block boundary contributions from adjacent loaded chunks.
///
/// Light can cross a chunk seam and later return to this chunk, so a one-chunk
/// fixed point is not complete until its boundary conditions are populated. Only
/// the adjacent voxel levels are needed: the column solver performs all further
/// propagation locally, and vanilla's batched queue remains responsible for
/// changes arriving after this pass.
pub(crate) fn inject_neighbor_light(
    env: &mut JNIEnv<'_>,
    engine: &JObject<'_>,
    storage: &JObject<'_>,
    cx: i32,
    cz: i32,
    min_sec_y: i32,
    solved_sections: usize,
    opacity: &[u8],
    sources: &mut [u8],
    neighbor_levels: &mut Vec<u8>,
) -> Result<u8, NativeError> {
    let boundary_len = solved_sections * 4 * 256;
    neighbor_levels.resize(boundary_len, 0);
    neighbor_levels.fill(0);
    if boundary_len == 0 {
        return Ok(0);
    }
    let boundary = env.new_byte_array(boundary_len as i32)?;
    let mut loaded_faces = 0u8;
    for (face_index, &face) in Face::ALL.iter().enumerate() {
        let (nx, nz) = face.neighbor_xy(cx, cz);
        let chunk_obj = McLightEngine::get_chunk(env, engine, nx, nz)?;
        if chunk_obj.is_null() || !McChunkAccess::is_instance(env, &chunk_obj)? {
            continue;
        }
        loaded_faces |= 1u8 << face_index;
        McCremaLightBoundaryHelper::extract_face(
            env,
            storage,
            &chunk_obj,
            nx,
            nz,
            min_sec_y,
            solved_sections as i32,
            face_index as i32,
            &boundary,
        )?;
    }
    with_array_critical::<i8, _>(env, &boundary, |levels| {
        for (dst, &source) in neighbor_levels.iter_mut().zip(levels) {
            *dst = source as u8;
        }
        merge_neighbor_boundaries(levels, solved_sections, opacity, sources);
    })?;
    Ok(loaded_faces)
}

pub(crate) fn merge_neighbor_boundaries(
    levels: &[i8],
    solved_sections: usize,
    opacity: &[u8],
    sources: &mut [u8],
) {
    for s_idx in 0..solved_sections {
        for (face_index, &face) in Face::ALL.iter().enumerate() {
            let section_base = (face_index * solved_sections + s_idx) << 8;
            for ly in 0..16usize {
                let y = s_idx * 16 + ly;
                let row = y << 8;
                for along in 0..16usize {
                    let level = levels[section_base + (ly << 4) + along] as u8;
                    if level <= 1 {
                        continue;
                    }
                    let (c_x, c_z) = face.center_local_xy(along);
                    let c_idx = row | (c_z << 4) | c_x;
                    let candidate = level.saturating_sub(opacity[c_idx]);
                    if candidate > sources[c_idx] {
                        sources[c_idx] = candidate;
                    }
                }
            }
        }
    }
}

/// Replays solved boundary levels into vanilla's increase queue wherever they can
/// still improve a loaded neighbour. The comparison uses the neighbour boundary
/// captured before the solve: an unchanged local boundary can still be the missing
/// cross-chunk source when the neighbour loaded first.
pub(crate) fn enqueue_boundary_pushes(
    engine_txn: &mut LightEngineTxn,
    levels: &[u8],
    empty_shape: &[u8],
    neighbor_levels: &[u8],
    loaded_faces: u8,
    cx: i32,
    cz: i32,
    min_sec_y: i32,
    solved_sections: usize,
) {
    let base_x = cx << 4;
    let base_z = cz << 4;
    let base_y = min_sec_y << 4;
    for (face_index, &face) in Face::ALL.iter().enumerate() {
        if loaded_faces & (1u8 << face_index) == 0 {
            continue;
        }
        let direction = face.direction_mask();
        let face_base = face_index * solved_sections * 256;
        for s_idx in 0..solved_sections {
            let section_base = face_base + (s_idx << 8);
            for ly in 0..16usize {
                let y = (s_idx << 4) + ly;
                let row = y << 8;
                for along in 0..16usize {
                    let (x, z) = face.center_local_xy(along);
                    let idx = row | (z << 4) | x;
                    let level = levels[idx];
                    if level <= 1 {
                        continue;
                    }
                    let neighbor_level = neighbor_levels[section_base + (ly << 4) + along];
                    if level - 1 <= neighbor_level {
                        continue;
                    }
                    let pos =
                        block_pos_long(base_x + x as i32, base_y + y as i32, base_z + z as i32);
                    let entry = queued_directional_entry(level, empty_shape[idx] != 0, direction);
                    engine_txn.enqueue_increase(pos, entry);
                }
            }
        }
    }
}

/// Fills section storage flags, palette properties, opacity, and emission for one chunk.
///
/// A single JVM helper call reads all section palettes and returns `[storing?][props]`
/// blocks; Rust then unpacks only the non-air, storing sections. Non-storing sections
/// remain opaque barriers, and unsupported shape/storage forms return `Ok(false)`.
pub(crate) fn prepare_sections(
    env: &mut JNIEnv<'_>,
    storage: &JObject<'_>,
    chunk: &JObject<'_>,
    cx: i32,
    cz: i32,
    min_sec_y: i32,
    section_count: usize,
    sections: &JObjectArray<'_>,
    scratch: &mut LightScratch,
) -> Result<bool, NativeError> {
    const PALETTE_BLOCK: i32 = 257;
    let palette_meta = env.new_int_array((section_count * PALETTE_BLOCK as usize) as i32)?;
    let returned = McCremaLightPaletteHelper::fill_sections(
        env,
        storage,
        chunk,
        cx,
        cz,
        min_sec_y,
        section_count as i32,
        &palette_meta,
        PALETTE_BLOCK,
    )?;
    if returned != section_count as i32 {
        return Ok(false);
    }
    scratch
        .palette_blocks
        .resize(section_count * PALETTE_BLOCK as usize, 0);
    env.get_int_array_region(&palette_meta, 0, &mut scratch.palette_blocks)?;

    for section_index in 0..section_count {
        let base = section_index * PALETTE_BLOCK as usize;
        let packed_size = scratch.palette_blocks[base];
        if packed_size == -2 {
            continue;
        }
        if packed_size < 0 || packed_size > 256 {
            return Ok(false);
        }
        scratch.storing[section_index] = true;
        let offset = section_index * 4096;
        if packed_size == 0 {
            scratch.opacity[offset..offset + 4096].fill(1);
            scratch.emission[offset..offset + 4096].fill(0);
            scratch.empty_shape[offset..offset + 4096].fill(1);
            continue;
        }
        let palette_size = packed_size as usize;
        let mut props = [0i32; 256];
        props[..palette_size]
            .copy_from_slice(&scratch.palette_blocks[base + 1..base + 1 + palette_size]);
        let section = env.get_object_array_element(sections, section_index as i32)?;
        if section.is_null() {
            return Ok(false);
        }
        if !fill_section_from_palette(env, &section, offset, &props[..palette_size], scratch)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn fill_section_from_palette(
    env: &mut JNIEnv<'_>,
    sec: &JObject<'_>,
    offset: usize,
    palette_props: &[i32],
    scratch: &mut LightScratch,
) -> Result<bool, NativeError> {
    let palette_size = palette_props.len();
    if palette_size == 1 {
        let props = palette_props[0];
        scratch.opacity[offset..offset + 4096].fill((props & 0x0F) as u8);
        scratch.emission[offset..offset + 4096].fill(((props >> 4) & 0x0F) as u8);
        scratch.empty_shape[offset..offset + 4096].fill(((props >> 8) & 1) as u8);
        return Ok(true);
    }
    let states = McLevelChunkSection::states(env, sec)?;
    if states.is_null() {
        return Ok(false);
    }
    let storage = McPalettedContainer::crema_storage(env, &states)?;
    if storage.is_null() || !McSimpleBitStorage::is_instance(env, &storage)? {
        return Ok(false);
    }
    let bits = McSimpleBitStorage::bits(env, &storage)?;
    let size = McSimpleBitStorage::size(env, &storage)?;
    if bits <= 0 || size != 4096 {
        return Ok(false);
    }
    let raw = McSimpleBitStorage::data(env, &storage)?;
    if raw.is_null() {
        return Ok(false);
    }
    scratch.unpacked.resize(4096, 0);
    with_array_critical::<u64, _>(env, &raw, |words| {
        unpack_bit_storage(words, bits as u32, 4096, &mut scratch.unpacked);
    })?;
    for idx in 0..4096usize {
        let pid = (scratch.unpacked[idx] as usize).min(palette_size - 1);
        let props = palette_props[pid];
        scratch.opacity[offset + idx] = (props & 0x0F) as u8;
        scratch.emission[offset + idx] = ((props >> 4) & 0x0F) as u8;
        scratch.empty_shape[offset + idx] = ((props >> 8) & 1) as u8;
    }
    Ok(true)
}

/// Loads every storing section's packed nibbles in one JVM call and unpacks them
/// into the solver's concatenated column layout.
pub(crate) fn load_section_levels(
    env: &mut JNIEnv<'_>,
    storage: &JObject<'_>,
    cx: i32,
    cz: i32,
    min_sec_y: i32,
    section_count: usize,
    scratch: &mut LightScratch,
) -> Result<bool, NativeError> {
    let raw = env.new_byte_array((section_count * 2048) as i32)?;
    let found = McCremaLightLayerHelper::read_sections(
        env,
        storage,
        cx,
        cz,
        min_sec_y,
        section_count as i32,
        &raw,
    )?;
    let expected = scratch.storing[..section_count]
        .iter()
        .filter(|&&storing| storing)
        .count() as i32;
    if found != expected {
        return Ok(false);
    }
    scratch.levels.resize(section_count * 4096, 0);
    scratch.levels.fill(0);
    with_array_critical::<i8, _>(env, &raw, |flat| {
        for section_index in 0..section_count {
            if !scratch.storing[section_index] {
                continue;
            }
            let source = section_index * 2048;
            let target = section_index * 4096;
            unpack_nibbles(
                &flat[source..source + 2048],
                &mut scratch.levels[target..target + 4096],
            );
        }
    })?;
    Ok(true)
}

/// Writes every changed section back in one JVM call. Dirty flags and packed
/// nibbles share a 2049-byte stride to avoid a second Java array.
pub(crate) fn store_section_levels(
    env: &mut JNIEnv<'_>,
    storage: &JObject<'_>,
    cx: i32,
    cz: i32,
    min_sec_y: i32,
    section_count: usize,
    scratch: &LightScratch,
) -> Result<bool, NativeError> {
    let changed = (0..section_count)
        .filter(|&section_index| {
            let offset = section_index * 4096;
            scratch.levels[offset..offset + 4096] != scratch.initial[offset..offset + 4096]
        })
        .count();
    if changed == 0 {
        return Ok(true);
    }
    const STRIDE: usize = 2049;
    let packed = env.new_byte_array((section_count * STRIDE) as i32)?;
    with_array_critical_mut::<i8, _>(env, &packed, |flat| {
        for section_index in 0..section_count {
            let base = section_index * STRIDE;
            let offset = section_index * 4096;
            if scratch.levels[offset..offset + 4096] == scratch.initial[offset..offset + 4096] {
                flat[base] = 0;
                continue;
            }
            flat[base] = 1;
            pack_nibbles(
                &scratch.levels[offset..offset + 4096],
                &mut flat[base + 1..base + STRIDE],
            );
        }
    })?;
    let written = McCremaLightLayerHelper::write_sections(
        env,
        storage,
        cx,
        cz,
        min_sec_y,
        section_count as i32,
        &packed,
    )?;
    Ok(written == changed as i32)
}

/// Whole-chunk block-light increase pass.
///
/// All sections that store light are solved as one `16 × height × 16` column.
/// Existing levels are preserved as a lower bound; only actual emitters seed the
/// propagation, matching the vanilla increase queue's monotone behavior.
pub(crate) fn propagate_block_light_chunk(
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
            // Match vanilla's first side effect and ensure the light layers exist
            // before we inspect or write them.
            McLightEngine::set_light_enabled(&mut env, engine, chunk_pos, true)?;

            let sections_obj = McChunkAccess::sections(&mut env, &chunk_obj)?;
            if sections_obj.is_null() {
                return Ok(false);
            }
            let min_sec_y = McChunkAccess::get_min_section_y(&mut env, &chunk_obj)?;
            let sections = JObjectArray::from(sections_obj);
            let num_sections = env.get_array_length(&sections)? as usize;
            if num_sections == 0 {
                stats::record_lighting();
                return Ok(true);
            }
            let mut storage_txn = LightStorageTxn::with_capacity(num_sections, 0);
            let mut engine_txn = LightEngineTxn::with_capacity(num_sections * 16, 0);

            let solved = with_light_scratch(|scratch| -> Result<bool, NativeError> {
                let total = num_sections * 4096;
                scratch.opacity.resize(total, 15);
                scratch.opacity.fill(15);
                scratch.emission.resize(total, 0);
                scratch.emission.fill(0);
                scratch.empty_shape.resize(total, 0);
                scratch.empty_shape.fill(0);
                scratch.storing.resize(num_sections, false);
                scratch.storing.fill(false);

                if !prepare_sections(
                    &mut env,
                    &storage,
                    &chunk_obj,
                    cx,
                    cz,
                    min_sec_y,
                    num_sections,
                    &sections,
                    scratch,
                )? {
                    return Ok(false);
                }

                if !load_section_levels(
                    &mut env,
                    &storage,
                    cx,
                    cz,
                    min_sec_y,
                    num_sections,
                    scratch,
                )? {
                    return Ok(false);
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
                    num_sections,
                    &scratch.opacity[..total],
                    &mut scratch.emission[..total],
                    &mut scratch.neighbor_levels,
                )?;
                propagate_column_simd(
                    &scratch.opacity[..total],
                    &scratch.emission[..total],
                    &mut scratch.levels[..total],
                    false,
                );

                if !store_section_levels(
                    &mut env,
                    &storage,
                    cx,
                    cz,
                    min_sec_y,
                    num_sections,
                    scratch,
                )? {
                    return Ok(false);
                }
                for s_idx in 0..num_sections {
                    let offset = s_idx * 4096;
                    if scratch.storing[s_idx]
                        && scratch.levels[offset..offset + 4096]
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
                    num_sections,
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
