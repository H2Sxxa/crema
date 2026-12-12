//! Binary-culled chunk section mesher (Vulkan & OpenGL staging-buffer ready).
//!
//! Operates on a 18×18×18 padded chunk section (16×16×16 interior + 1-block
//! neighbor border) packed as 1 byte per block (`0` = air/transparent,
//! `1..=255` = opaque block material ID).
//!
//! Instead of Java's per-block 6-neighbor virtual `BlockState` lookup and
//! `BlockPos` allocation, Crema packs each 18-block X-row into a `u32` bitmask
//! and computes visible faces for an entire 16-block row in **2 bitwise ops**
//! (`row & !(row >> 1)` / `row & !(row << 1)`), emitting compact 8-byte quads
//! directly into an off-heap `DirectByteBuffer` suitable for direct `vkCmdCopyBuffer`
//! (Vulkan) or `glBufferSubData` (OpenGL) upload with zero GC overhead.

use mocha_jvm::jni::objects::{JLongArray, JObject, JObjectArray};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::bindings::jdk::{JavaBitSet, JavaMap};
use crate::bindings::mc::{
    McBlockState, McPalette, McPalettedContainer, McPalettedContainerData, McRenderSectionRegion,
    McSectionCompilerResults, McSectionCopy, McVisGraph, McVisibilitySet,
};
use crate::buffer::{with_direct_bytes, with_direct_bytes_mut};
use crate::config::CremaModule;
use crate::package::{pkg, root};
use crate::stats;

const ENGINE_MESHING: &str = pkg!("engine/MeshingNative");

/// Padded section dimension: 16 interior + 2 border voxels per axis.
pub const PADDED_DIM: usize = 18;
pub const PADDED_VOLUME: usize = PADDED_DIM * PADDED_DIM * PADDED_DIM; // 5832

/// Compact packed face quad descriptor (8 bytes, Vulkan/OpenGL SSBO/VBO friendly):
/// - `lo`: `[x: 5 bits | y: 5 bits | z: 5 bits | face: 3 bits | material: 8 bits | light: 6 bits]`
/// - `hi`: reserved / UV & AO packing
#[inline(always)]
fn pack_quad(x: u32, y: u32, z: u32, face: u32, material: u32) -> u64 {
    let lo = (x & 0x1F)
        | ((y & 0x1F) << 5)
        | ((z & 0x1F) << 10)
        | ((face & 0x7) << 15)
        | ((material & 0xFF) << 18);
    lo as u64
}

#[inline(always)]
fn padded_idx(x: usize, y: usize, z: usize) -> usize {
    (y * PADDED_DIM + z) * PADDED_DIM + x
}

/// Builds culled face quads for a 16×16×16 chunk section from an 18×18×18
/// padded material array using binary row-mask culling.
///
/// Writes packed `u64` quads into `out_quads` and returns the number of visible
/// faces emitted.
pub fn mesh_chunk_section(padded_blocks: &[u8], out_quads: &mut [u64]) -> usize {
    assert!(padded_blocks.len() >= PADDED_VOLUME);

    // Step 1: Build 18×18 bitmasks of solid occupancy along X (18 bits per row).
    let mut solid_masks = [0u32; PADDED_DIM * PADDED_DIM];
    for y in 0..PADDED_DIM {
        let y_off = y * PADDED_DIM;
        for z in 0..PADDED_DIM {
            let row_start = (y_off + z) * PADDED_DIM;
            let row = &padded_blocks[row_start..row_start + PADDED_DIM];
            let mut mask = 0u32;
            for (x, &b) in row.iter().enumerate() {
                if b != 0 {
                    mask |= 1u32 << x;
                }
            }
            solid_masks[y_off + z] = mask;
        }
    }

    // Interior X bits are bits 1..=16 -> mask 0x0001_FFFE.
    const INTERIOR_X_MASK: u32 = 0x0001_FFFE;

    let max_quads = out_quads.len();
    let mut quad_count = 0usize;

    // Step 2: Binary cull all 6 faces per (y, z) row in 16-voxel bursts.
    for y in 1..=16 {
        let y_off = y * PADDED_DIM;
        let ym_off = (y - 1) * PADDED_DIM;
        let yp_off = (y + 1) * PADDED_DIM;
        let iy = (y - 1) as u32;

        for z in 1..=16 {
            let cur = solid_masks[y_off + z];
            let cur_interior = cur & INTERIOR_X_MASK;
            if cur_interior == 0 {
                continue;
            }
            let iz = (z - 1) as u32;
            let row_base = padded_idx(0, y, z);

            // Face 0: -X, Face 1: +X, Face 2: -Y, Face 3: +Y, Face 4: -Z, Face 5: +Z
            let faces = [
                (0u32, cur_interior & !(cur << 1)),
                (1u32, cur_interior & !(cur >> 1)),
                (2u32, cur_interior & !solid_masks[ym_off + z]),
                (3u32, cur_interior & !solid_masks[yp_off + z]),
                (4u32, cur_interior & !solid_masks[y_off + z - 1]),
                (5u32, cur_interior & !solid_masks[y_off + z + 1]),
            ];

            for (face_id, mut visible) in faces {
                while visible != 0 {
                    let bit = visible.trailing_zeros() as usize;
                    visible &= visible - 1;
                    let mat = padded_blocks[row_base + bit] as u32;
                    if quad_count < max_quads {
                        out_quads[quad_count] = pack_quad((bit - 1) as u32, iy, iz, face_id, mat);
                    }
                    quad_count += 1;
                }
            }
        }
    }

    quad_count
}

/// Zero-copy JNI entrypoint: binary-culls a 18×18×18 padded chunk section and
/// writes compact 8-byte quads directly into a Vulkan/OpenGL-ready `DirectByteBuffer`.
///
/// Returns emitted quad count, or `-1` if the meshing module is disabled.
#[mocha_native(class = ENGINE_MESHING)]
pub fn mesh_section_direct(
    ctx: &mut NativeContext,
    padded_blocks_buf: JvmObject,
    out_quads_buf: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaModule::Meshing.is_enabled() {
        return Ok(-1);
    }
    let env = ctx.env()?;
    with_direct_bytes(&env, &padded_blocks_buf, |in_bytes| {
        if in_bytes.len() < PADDED_VOLUME {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                format!(
                    "padded_blocks DirectByteBuffer too small: got {}, need {PADDED_VOLUME}",
                    in_bytes.len()
                ),
            ));
        }
        with_direct_bytes_mut(&env, &out_quads_buf, |out_bytes| {
            let max_quads = out_bytes.len() / 8;
            let (pre, quads, _) = unsafe { out_bytes[..max_quads * 8].align_to_mut::<u64>() };
            if pre.is_empty() && quads.len() == max_quads {
                let emitted = mesh_chunk_section(in_bytes, quads);
                stats::record_meshing();
                Ok(emitted as i32)
            } else {
                let mut tmp = vec![0u64; max_quads];
                let emitted = mesh_chunk_section(in_bytes, &mut tmp);
                let to_copy = emitted.min(max_quads);
                for (i, &q) in tmp[..to_copy].iter().enumerate() {
                    out_bytes[i * 8..(i + 1) * 8].copy_from_slice(&q.to_ne_bytes());
                }
                stats::record_meshing();
                Ok(emitted as i32)
            }
        })
    })
}

/// 36-bit mask for all 6×6 face-to-face visibility pairs (`VisibilitySet.data`).
const ALL_VIS_BITS: u64 = (1u64 << 36) - 1;

/// Pure-Rust 64-bit bitwise flood-fill solver for Minecraft `VisGraph#resolve()`.
///
/// Takes the 64-word (`4,096`-bit) opaque block mask in Minecraft's exact
/// `index = x | (z << 4) | (y << 8)` layout and returns the 36-bit
/// `VisibilitySet` bitmask (`bit = from.ordinal() + to.ordinal() * 6`).
///
/// Zero heap allocations (stack `[u16; 4096]` queue + `[u64; 64]` visited mask),
/// with early exit as soon as all 36 face pairs are connected.
/// 64-bit bit-parallel flood-fill solver for `VisGraph#resolve()`.
///
/// Layout: `idx = (y << 8) | (z << 4) | x` (`y, z, x in 0..16`), so each `u64` word
/// `w = (y << 2) | (z >> 2)` packs 4 consecutive 16-voxel X-rows.
///
/// Mathematical equivalence: faces `d1` and `d2` are mutually visible iff flooding
/// simultaneously from all open voxels on face `d1` reaches at least one open voxel on
/// face `d2`. Therefore at most 5 bit-parallel floods (`d1 = 0..5`) are ever needed,
/// regardless of how many disconnected cave pockets exist.
pub fn solve_vis_graph_bits(opaque_words: &[u64; 64], empty_count: i32) -> u64 {
    const X_LEFT_MASK: u64 = 0xFFFE_FFFE_FFFE_FFFE;
    const X_RIGHT_MASK: u64 = 0x7FFF_7FFF_7FFF_7FFF;
    const WEST_MASK: u64 = 0x0001_0001_0001_0001;
    const EAST_MASK: u64 = 0x8000_8000_8000_8000;
    const NORTH_MASK: u64 = 0x0000_0000_0000_FFFF;
    const SOUTH_MASK: u64 = 0xFFFF_0000_0000_0000;

    if 4096 - empty_count < 256 {
        return ALL_VIS_BITS;
    }
    if empty_count <= 0 {
        return 0;
    }

    let mut open = [0u64; 64];
    for i in 0..64 {
        open[i] = !opaque_words[i];
    }

    let mut face_has_open = [false; 6];
    face_has_open[0] = (open[0] | open[1] | open[2] | open[3]) != 0;
    face_has_open[1] = (open[60] | open[61] | open[62] | open[63]) != 0;
    let mut north_or = 0u64;
    let mut south_or = 0u64;
    let mut all_or = 0u64;
    for y in 0..16usize {
        let base = y << 2;
        north_or |= open[base] & NORTH_MASK;
        south_or |= open[base + 3] & SOUTH_MASK;
        all_or |= open[base] | open[base + 1] | open[base + 2] | open[base + 3];
    }
    face_has_open[2] = north_or != 0;
    face_has_open[3] = south_or != 0;
    face_has_open[4] = (all_or & WEST_MASK) != 0;
    face_has_open[5] = (all_or & EAST_MASK) != 0;

    let mut vis_bits = 0u64;
    for d in 0..6usize {
        if face_has_open[d] {
            vis_bits |= 1u64 << (d + d * 6);
        }
    }

    #[inline(always)]
    fn flood_x_in_word(mut w: u64, open_w: u64) -> u64 {
        loop {
            let next = (w | ((w << 1) & X_LEFT_MASK) | ((w >> 1) & X_RIGHT_MASK)) & open_w;
            if next == w {
                return w;
            }
            w = next;
        }
    }

    for d1 in 0..5usize {
        if !face_has_open[d1] {
            continue;
        }
        let mut needed_mask = 0u8;
        for d2 in (d1 + 1)..6usize {
            if face_has_open[d2] && ((vis_bits >> (d1 + d2 * 6)) & 1) == 0 {
                needed_mask |= 1u8 << d2;
            }
        }
        if needed_mask == 0 {
            continue;
        }

        let mut wave = [0u64; 64];
        match d1 {
            0 => {
                wave[0] = open[0];
                wave[1] = open[1];
                wave[2] = open[2];
                wave[3] = open[3];
            }
            1 => {
                wave[60] = open[60];
                wave[61] = open[61];
                wave[62] = open[62];
                wave[63] = open[63];
            }
            2 => {
                for y in 0..16usize {
                    let i = y << 2;
                    wave[i] = open[i] & NORTH_MASK;
                }
            }
            3 => {
                for y in 0..16usize {
                    let i = (y << 2) + 3;
                    wave[i] = open[i] & SOUTH_MASK;
                }
            }
            4 => {
                for i in 0..64usize {
                    wave[i] = open[i] & WEST_MASK;
                }
            }
            _ => unreachable!(),
        }

        loop {
            let mut changed = 0u64;

            for y in 0..16usize {
                let yb = y << 2;
                for q in 0..4usize {
                    let i = yb + q;
                    let ow = open[i];
                    if ow == 0 {
                        continue;
                    }
                    let prev = wave[i];
                    let mut w = prev;
                    if y > 0 {
                        w |= wave[i - 4];
                    }
                    if y < 15 {
                        w |= wave[i + 4];
                    }
                    w |= (w << 16) | (w >> 16);
                    if q > 0 {
                        w |= wave[i - 1] >> 48;
                    }
                    if q < 3 {
                        w |= wave[i + 1] << 48;
                    }
                    w = flood_x_in_word(w & ow, ow);
                    w = (w | (w << 16) | (w >> 16)) & ow;
                    changed |= w ^ prev;
                    wave[i] = w;
                }
            }
            if changed == 0 {
                break;
            }

            changed = 0;
            for y in (0..16usize).rev() {
                let yb = y << 2;
                for q in (0..4usize).rev() {
                    let i = yb + q;
                    let ow = open[i];
                    if ow == 0 {
                        continue;
                    }
                    let prev = wave[i];
                    let mut w = prev;
                    if y < 15 {
                        w |= wave[i + 4];
                    }
                    if y > 0 {
                        w |= wave[i - 4];
                    }
                    w |= (w << 16) | (w >> 16);
                    if q < 3 {
                        w |= wave[i + 1] << 48;
                    }
                    if q > 0 {
                        w |= wave[i - 1] >> 48;
                    }
                    w = flood_x_in_word(w & ow, ow);
                    w = (w | (w << 16) | (w >> 16)) & ow;
                    changed |= w ^ prev;
                    wave[i] = w;
                }
            }
            if changed == 0 {
                break;
            }
        }

        let mut reached = 0u8;
        if (needed_mask & (1 << 1)) != 0 && (wave[60] | wave[61] | wave[62] | wave[63]) != 0 {
            reached |= 1 << 1;
        }
        if (needed_mask & ((1 << 2) | (1 << 3) | (1 << 4) | (1 << 5))) != 0 {
            let mut n_hit = 0u64;
            let mut s_hit = 0u64;
            let mut we_hit = 0u64;
            for y in 0..16usize {
                let yb = y << 2;
                n_hit |= wave[yb] & NORTH_MASK;
                s_hit |= wave[yb + 3] & SOUTH_MASK;
                we_hit |= wave[yb] | wave[yb + 1] | wave[yb + 2] | wave[yb + 3];
            }
            if n_hit != 0 {
                reached |= 1 << 2;
            }
            if s_hit != 0 {
                reached |= 1 << 3;
            }
            if (we_hit & WEST_MASK) != 0 {
                reached |= 1 << 4;
            }
            if (we_hit & EAST_MASK) != 0 {
                reached |= 1 << 5;
            }
        }

        let mut hit = reached & needed_mask;
        while hit != 0 {
            let d2 = hit.trailing_zeros() as usize;
            hit &= hit - 1;
            vis_bits |= (1u64 << (d1 + d2 * 6)) | (1u64 << (d2 + d1 * 6));
        }
        if vis_bits == ALL_VIS_BITS {
            return ALL_VIS_BITS;
        }
    }

    vis_bits
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) entrypoint for
/// `VisGraph#resolve()` given raw 64-bit `BitSet` words.
///
/// Returns the 36-bit `VisibilitySet` bitmask (`d1 + d2 * 6`), or `-1` if disabled.
#[mocha_native(class = ENGINE_MESHING)]
pub fn resolve_vis_graph_raw(words: &[u64], empty_count: i32) -> i64 {
    if !CremaModule::Meshing.is_enabled() {
        return -1;
    }
    if 4096 - empty_count < 256 {
        stats::record_meshing();
        return ALL_VIS_BITS as i64;
    }
    if empty_count <= 0 {
        stats::record_meshing();
        return 0;
    }
    let mut opaque_words = [0u64; 64];
    let len = words.len().min(64);
    opaque_words[..len].copy_from_slice(&words[..len]);
    let vis_bits = solve_vis_graph_bits(&opaque_words, empty_count);
    stats::record_meshing();
    vis_bits as i64
}

/// Real MC 26.3 / Mojmap Mixin entrypoint for `VisGraph#resolve()`.
///
/// Replaces Java's `IntArrayFIFOQueue` + `EnumSet<Direction>` + 4,096 `BitSet`
/// calls per chunk section mesh rebuild with a stack-allocated 64-bit bitwise
/// flood-fill BFS in native Rust (powered by declarative `#[mocha_bind]` bindings).
#[mocha_native(class = ENGINE_MESHING)]
pub fn resolve_vis_graph_object(
    ctx: &mut NativeContext,
    vis_graph_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Meshing.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = vis_graph_obj.with_jobject(|vg| {
        if vg.is_null() {
            return Ok::<_, NativeError>(JObject::null());
        }
        let empty = McVisGraph::empty(&mut env, vg)?;
        let vis_set = McVisibilitySet::new(&mut env)?;

        if 4096 - empty < 256 {
            McVisibilitySet::set_all(&mut env, &vis_set, true)?;
            stats::record_meshing();
            return Ok(vis_set);
        }
        if empty <= 0 {
            stats::record_meshing();
            return Ok(vis_set);
        }

        let bs_obj = McVisGraph::bit_set(&mut env, vg)?;
        if bs_obj.is_null() {
            return Ok(JObject::null());
        }

        let words_obj = JavaBitSet::to_long_array(&mut env, &bs_obj)?;
        let mut opaque_words = [0u64; 64];
        if !words_obj.is_null() {
            let j_words = JLongArray::from(words_obj);
            let len = (env.get_array_length(&j_words)? as usize).min(64);
            if len > 0 {
                let mut tmp = [0i64; 64];
                env.get_long_array_region(&j_words, 0, &mut tmp[..len])?;
                for i in 0..len {
                    opaque_words[i] = tmp[i] as u64;
                }
            }
        }

        let vis_bits = solve_vis_graph_bits(&opaque_words, empty);
        if vis_bits == ALL_VIS_BITS {
            McVisibilitySet::set_all(&mut env, &vis_set, true)?;
        } else if vis_bits != 0 {
            let out_bs = McVisibilitySet::data(&mut env, &vis_set)?;
            let arr = env.new_long_array(1)?;
            env.set_long_array_region(&arr, 0, &[vis_bits as i64])?;
            let tmp_bs = JavaBitSet::value_of(&mut env, &arr)?;
            JavaBitSet::or(&mut env, &out_bs, &tmp_bs)?;
        }

        stats::record_meshing();
        Ok(vis_set)
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
        Ok(_) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) binary row-mask face culler.
///
/// - `padded_opaque`: 18×18×18 (`5832`) bytes where non-zero means opaque solid cube.
/// - `out_face_masks`: 16×16×16 (`4096`) bytes receiving a 6-bit visible-face mask per block:
///   bit 0 = `-X`, bit 1 = `+X`, bit 2 = `-Z`, bit 3 = `+Z`, bit 4 = `-Y`, bit 5 = `+Y`.
///
/// Returns the total number of visible faces, or `-1` if disabled/invalid.
#[mocha_native(class = ENGINE_MESHING)]
pub fn cull_section_faces_raw(padded_opaque: &[i8], out_face_masks: &mut [i8]) -> i32 {
    if !CremaModule::Meshing.is_enabled()
        || padded_opaque.len() < PADDED_VOLUME
        || out_face_masks.len() < 4096
    {
        return -1;
    }

    let mut solid_masks = [0u32; PADDED_DIM * PADDED_DIM];
    for y in 0..PADDED_DIM {
        let y_off = y * PADDED_DIM;
        for z in 0..PADDED_DIM {
            let row_start = (y_off + z) * PADDED_DIM;
            let row = &padded_opaque[row_start..row_start + PADDED_DIM];
            let mut mask = 0u32;
            for (x, &b) in row.iter().enumerate() {
                if b != 0 {
                    mask |= 1u32 << x;
                }
            }
            solid_masks[y_off + z] = mask;
        }
    }

    let mut visible_faces = 0i32;
    const INTERIOR_MASK: u32 = 0x0001_FFFE; // bits 1..=16
    for y in 1..17usize {
        let y_off = y * PADDED_DIM;
        for z in 1..17usize {
            let cur = solid_masks[y_off + z] & INTERIOR_MASK;
            let dst_base = ((y - 1) << 8) | ((z - 1) << 4);
            if cur == 0 {
                out_face_masks[dst_base..dst_base + 16].fill(0);
                continue;
            }
            let raw = solid_masks[y_off + z];
            let vis_neg_x = cur & !(raw << 1);
            let vis_pos_x = cur & !(raw >> 1);
            let vis_neg_z = cur & !solid_masks[y_off + z - 1];
            let vis_pos_z = cur & !solid_masks[y_off + z + 1];
            let vis_neg_y = cur & !solid_masks[(y - 1) * PADDED_DIM + z];
            let vis_pos_y = cur & !solid_masks[(y + 1) * PADDED_DIM + z];

            for lx in 0..16usize {
                let bit = 1u32 << (lx + 1);
                let mut m = 0u8;
                if (vis_neg_x & bit) != 0 {
                    m |= 1 << 0;
                }
                if (vis_pos_x & bit) != 0 {
                    m |= 1 << 1;
                }
                if (vis_neg_z & bit) != 0 {
                    m |= 1 << 2;
                }
                if (vis_pos_z & bit) != 0 {
                    m |= 1 << 3;
                }
                if (vis_neg_y & bit) != 0 {
                    m |= 1 << 4;
                }
                if (vis_pos_y & bit) != 0 {
                    m |= 1 << 5;
                }
                out_face_masks[dst_base + lx] = m as i8;
                visible_faces += m.count_ones() as i32;
            }
        }
    }

    stats::record_meshing();
    visible_faces
}

/// Checks palette homogeneity of a `SectionCopy`: returns `(all_air, all_solid_render)`.
fn inspect_section_copy_palette(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    sec_copy: &JObject<'_>,
) -> Result<(bool, bool), NativeError> {
    let states = McSectionCopy::section(env, sec_copy)?;
    if states.is_null() {
        return Ok((true, false));
    }
    let data = McPalettedContainer::data(env, &states)?;
    if data.is_null() {
        return Ok((false, false));
    }
    let palette = McPalettedContainerData::palette(env, &data)?;
    if palette.is_null() {
        return Ok((false, false));
    }
    let pal_size = McPalette::get_size(env, &palette)?;
    if pal_size <= 0 {
        return Ok((true, false));
    }

    let mut all_air = true;
    let mut all_solid = true;
    for pid in 0..pal_size {
        let bs = McPalette::value_for(env, &palette, pid)?;
        if bs.is_null() {
            all_solid = false;
            continue;
        }
        if all_air && !McBlockState::is_air(env, &bs)? {
            all_air = false;
        }
        if all_solid && !McBlockState::is_solid_render(env, &bs)? {
            all_solid = false;
        }
        if !all_air && !all_solid {
            return Ok((false, false));
        }
    }
    Ok((all_air, all_solid))
}

/// Real MC 26.3 Mixin fast-path for `SectionCompiler#compile(SectionPos, RenderSectionRegion, ...)`.
///
/// Performs O(palette_size) inspection of the center `SectionCopy` (index 13 in the
/// 3×3×3 `RenderSectionRegion.sections` array):
/// - **All-Air Section** (no block entities): immediately returns an empty `Results`
///   with `visibilitySet.setAll(true)` (< 2 µs, skipping 4,096 block iterations).
/// - **Completely Buried Opaque Section** (center + all 6 face-neighbor sections are
///   100% `isSolidRender()` with no block entities): immediately returns an empty `Results`
///   with `visibilitySet.setAll(false)` (< 10 µs, skipping 4,096 model lookups & 24,576 face checks).
///
/// Returns `null` for mixed/surface sections so vanilla `SectionCompiler#compile` runs normally.
#[mocha_native(class = ENGINE_MESHING)]
pub fn try_fast_compile_section_object(
    ctx: &mut NativeContext,
    region_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Meshing.is_enabled() {
        return Ok(JvmObject::null());
    }

    let mut env = ctx.env()?;
    let result = region_obj.with_jobject(|region| {
        if region.is_null() {
            return Ok::<_, NativeError>(JObject::null());
        }

        let sections_obj = McRenderSectionRegion::sections(&mut env, region)?;
        if sections_obj.is_null() {
            return Ok(JObject::null());
        }
        let sections_arr = JObjectArray::from(sections_obj);
        if env.get_array_length(&sections_arr)? != 27 {
            return Ok(JObject::null());
        }

        // Center of 3×3×3 `RenderSectionRegion` is index (1 * 3 + 1) * 3 + 1 = 13.
        let center = env.get_object_array_element(&sections_arr, 13)?;
        if center.is_null() {
            return Ok(JObject::null());
        }

        // Never fast-skip sections that contain BlockEntities (chests, signs, beacons, etc.).
        let be_map = McSectionCopy::block_entities(&mut env, &center)?;
        if !be_map.is_null() && !JavaMap::is_empty(&mut env, &be_map)? {
            return Ok(JObject::null());
        }

        let (center_air, center_solid) = inspect_section_copy_palette(&mut env, &center)?;
        if center_air {
            let results = McSectionCompilerResults::new(&mut env)?;
            let vis = McSectionCompilerResults::visibility_set(&mut env, &results)?;
            if !vis.is_null() {
                McVisibilitySet::set_all(&mut env, &vis, true)?;
            }
            stats::record_meshing();
            return Ok(results);
        }

        if center_solid {
            // Check the 6 face-adjacent neighbor sections in the 3×3×3 array (stride 1, 3, 9):
            // 13 ± 1, 13 ± 3, 13 ± 9 => [4, 10, 12, 14, 16, 22].
            for &n_idx in &[4i32, 10, 12, 14, 16, 22] {
                let neighbor = env.get_object_array_element(&sections_arr, n_idx)?;
                if neighbor.is_null() {
                    return Ok(JObject::null());
                }
                let (_, n_solid) = inspect_section_copy_palette(&mut env, &neighbor)?;
                if !n_solid {
                    return Ok(JObject::null());
                }
            }

            let results = McSectionCompilerResults::new(&mut env)?;
            let vis = McSectionCompilerResults::visibility_set(&mut env, &results)?;
            if !vis.is_null() {
                McVisibilitySet::set_all(&mut env, &vis, false)?;
            }
            stats::record_meshing();
            return Ok(results);
        }

        Ok(JObject::null())
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
        Ok(_) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}
