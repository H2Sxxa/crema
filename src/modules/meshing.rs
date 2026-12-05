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

use std::sync::OnceLock;

use mocha_jvm::jni::objects::{
    GlobalRef, JClass, JFieldID, JLongArray, JMethodID, JObject, JStaticMethodID, JValue,
};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::{jfieldID, jmethodID};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::buffer::{with_direct_bytes, with_direct_bytes_mut};
use crate::config::CremaModule;
use crate::stats;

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
#[mocha_native(class = crate::package::ENGINE_MESHING)]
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
pub fn solve_vis_graph_bits(opaque_words: &[u64; 64], empty_count: i32) -> u64 {
    if 4096 - empty_count < 256 {
        return ALL_VIS_BITS;
    }
    if empty_count <= 0 {
        return 0;
    }

    let mut visited = *opaque_words;
    let mut queue = [0u16; 4096];
    let mut vis_bits: u64 = 0;

    #[inline(always)]
    fn is_set(bits: &[u64; 64], idx: usize) -> bool {
        ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
    }
    #[inline(always)]
    fn set_bit(bits: &mut [u64; 64], idx: usize) {
        bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    // Iterate over all 1,352 boundary voxels of the 16×16×16 chunk section.
    for y in 0..16usize {
        let y_edge = y == 0 || y == 15;
        let y_base = y << 8;
        for z in 0..16usize {
            let yz_edge = y_edge || z == 0 || z == 15;
            let yz_base = y_base | (z << 4);
            let x_step = if yz_edge { 1 } else { 15 };
            let mut x = 0usize;
            while x < 16 {
                let start_idx = yz_base | x;
                x += x_step;

                if is_set(&visited, start_idx) {
                    continue;
                }

                // Flood-fill this connected transparent component.
                set_bit(&mut visited, start_idx);
                queue[0] = start_idx as u16;
                let mut head = 0usize;
                let mut tail = 1usize;
                let mut faces_mask: u8 = 0;

                while head < tail {
                    let cur = queue[head] as usize;
                    head += 1;

                    let cx = cur & 15;
                    let cz = (cur >> 4) & 15;
                    let cy = cur >> 8;

                    // Direction ordinals: DOWN=0, UP=1, NORTH=2, SOUTH=3, WEST=4, EAST=5.
                    if cy == 0 {
                        faces_mask |= 1 << 0;
                    } else {
                        let n = cur - 256;
                        if !is_set(&visited, n) {
                            set_bit(&mut visited, n);
                            queue[tail] = n as u16;
                            tail += 1;
                        }
                    }
                    if cy == 15 {
                        faces_mask |= 1 << 1;
                    } else {
                        let n = cur + 256;
                        if !is_set(&visited, n) {
                            set_bit(&mut visited, n);
                            queue[tail] = n as u16;
                            tail += 1;
                        }
                    }
                    if cz == 0 {
                        faces_mask |= 1 << 2;
                    } else {
                        let n = cur - 16;
                        if !is_set(&visited, n) {
                            set_bit(&mut visited, n);
                            queue[tail] = n as u16;
                            tail += 1;
                        }
                    }
                    if cz == 15 {
                        faces_mask |= 1 << 3;
                    } else {
                        let n = cur + 16;
                        if !is_set(&visited, n) {
                            set_bit(&mut visited, n);
                            queue[tail] = n as u16;
                            tail += 1;
                        }
                    }
                    if cx == 0 {
                        faces_mask |= 1 << 4;
                    } else {
                        let n = cur - 1;
                        if !is_set(&visited, n) {
                            set_bit(&mut visited, n);
                            queue[tail] = n as u16;
                            tail += 1;
                        }
                    }
                    if cx == 15 {
                        faces_mask |= 1 << 5;
                    } else {
                        let n = cur + 1;
                        if !is_set(&visited, n) {
                            set_bit(&mut visited, n);
                            queue[tail] = n as u16;
                            tail += 1;
                        }
                    }
                }

                // Mark all pairs (d1, d2) in `faces_mask` mutually visible.
                if faces_mask != 0 {
                    let mut m1 = faces_mask;
                    while m1 != 0 {
                        let d1 = m1.trailing_zeros() as usize;
                        m1 &= m1 - 1;
                        let mut m2 = faces_mask;
                        while m2 != 0 {
                            let d2 = m2.trailing_zeros() as usize;
                            m2 &= m2 - 1;
                            vis_bits |= 1u64 << (d1 + d2 * 6);
                        }
                    }
                    if vis_bits == ALL_VIS_BITS {
                        return ALL_VIS_BITS;
                    }
                }
            }
        }
    }

    vis_bits
}

struct VisGraphIds {
    vis_bit_set: jfieldID,
    vis_empty: jfieldID,
    vis_set_cls: GlobalRef,
    vis_set_ctor: jmethodID,
    vis_set_all: jmethodID,
    vis_set_data: jfieldID,
    bitset_cls: GlobalRef,
    bitset_to_long_array: jmethodID,
    bitset_value_of: jmethodID,
    bitset_or: jmethodID,
}

unsafe impl Send for VisGraphIds {}
unsafe impl Sync for VisGraphIds {}

static VIS_GRAPH_IDS: OnceLock<Option<VisGraphIds>> = OnceLock::new();

fn resolve_vis_graph_ids(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    vis_graph: &JObject<'_>,
) -> Option<&'static VisGraphIds> {
    VIS_GRAPH_IDS
        .get_or_init(|| {
            let vg_cls = env.get_object_class(vis_graph).ok()?;
            let vis_bit_set = env
                .get_field_id(&vg_cls, "bitSet", "Ljava/util/BitSet;")
                .ok()?
                .into_raw();
            let vis_empty = env.get_field_id(&vg_cls, "empty", "I").ok()?.into_raw();

            let vs_local = env
                .find_class("net/minecraft/client/renderer/chunk/VisibilitySet")
                .ok()?;
            let vis_set_ctor = env.get_method_id(&vs_local, "<init>", "()V").ok()?.into_raw();
            let vis_set_all = env
                .get_method_id(&vs_local, "setAll", "(Z)V")
                .ok()?
                .into_raw();
            let vis_set_data = env
                .get_field_id(&vs_local, "data", "Ljava/util/BitSet;")
                .ok()?
                .into_raw();
            let vis_set_cls = env.new_global_ref(&vs_local).ok()?;

            let bs_local = env.find_class("java/util/BitSet").ok()?;
            let bitset_to_long_array = env
                .get_method_id(&bs_local, "toLongArray", "()[J")
                .ok()?
                .into_raw();
            let bitset_value_of = env
                .get_static_method_id(&bs_local, "valueOf", "([J)Ljava/util/BitSet;")
                .ok()?
                .into_raw();
            let bitset_or = env
                .get_method_id(&bs_local, "or", "(Ljava/util/BitSet;)V")
                .ok()?
                .into_raw();
            let bitset_cls = env.new_global_ref(&bs_local).ok()?;

            Some(VisGraphIds {
                vis_bit_set,
                vis_empty,
                vis_set_cls,
                vis_set_ctor,
                vis_set_all,
                vis_set_data,
                bitset_cls,
                bitset_to_long_array,
                bitset_value_of,
                bitset_or,
            })
        })
        .as_ref()
}

/// Real MC 26.3 / Mojmap Mixin entrypoint for `VisGraph#resolve()`.
///
/// Replaces Java's `IntArrayFIFOQueue` + `EnumSet<Direction>` + 4,096 `BitSet`
/// calls per chunk section mesh rebuild with a stack-allocated 64-bit bitwise
/// flood-fill BFS in native Rust (100% Java-25 module-safe via public `BitSet` APIs).
#[mocha_native(class = crate::package::ENGINE_MESHING)]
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
        let Some(ids) = resolve_vis_graph_ids(&mut env, vg) else {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            return Ok(JObject::null());
        };

        let empty = unsafe {
            env.get_field_unchecked(
                vg,
                JFieldID::from_raw(ids.vis_empty),
                ReturnType::Primitive(Primitive::Int),
            )?
            .i()?
        };

        let vs_cls: &JClass<'_> = ids.vis_set_cls.as_obj().into();
        let vis_set = unsafe {
            env.new_object_unchecked(vs_cls, JMethodID::from_raw(ids.vis_set_ctor), &[])?
        };

        // Fast paths matching vanilla `VisGraph#resolve()`
        if 4096 - empty < 256 {
            unsafe {
                env.call_method_unchecked(
                    &vis_set,
                    JMethodID::from_raw(ids.vis_set_all),
                    ReturnType::Primitive(Primitive::Void),
                    &[JValue::Bool(1).as_jni()],
                )?;
            }
            stats::record_meshing();
            return Ok(vis_set);
        }
        if empty <= 0 {
            stats::record_meshing();
            return Ok(vis_set);
        }

        let bs_obj = unsafe {
            env.get_field_unchecked(vg, JFieldID::from_raw(ids.vis_bit_set), ReturnType::Object)?
                .l()?
        };
        if bs_obj.is_null() {
            return Ok(JObject::null());
        }

        let words_obj = unsafe {
            env.call_method_unchecked(
                &bs_obj,
                JMethodID::from_raw(ids.bitset_to_long_array),
                ReturnType::Array,
                &[],
            )?
            .l()?
        };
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
            unsafe {
                env.call_method_unchecked(
                    &vis_set,
                    JMethodID::from_raw(ids.vis_set_all),
                    ReturnType::Primitive(Primitive::Void),
                    &[JValue::Bool(1).as_jni()],
                )?;
            }
        } else if vis_bits != 0 {
            let out_bs = unsafe {
                env.get_field_unchecked(
                    &vis_set,
                    JFieldID::from_raw(ids.vis_set_data),
                    ReturnType::Object,
                )?
                .l()?
            };
            let arr = env.new_long_array(1)?;
            env.set_long_array_region(&arr, 0, &[vis_bits as i64])?;
            let bs_cls: &JClass<'_> = ids.bitset_cls.as_obj().into();
            let tmp_bs = unsafe {
                env.call_static_method_unchecked(
                    bs_cls,
                    JStaticMethodID::from_raw(ids.bitset_value_of),
                    ReturnType::Object,
                    &[JValue::Object(&arr).as_jni()],
                )?
                .l()?
            };
            unsafe {
                env.call_method_unchecked(
                    &out_bs,
                    JMethodID::from_raw(ids.bitset_or),
                    ReturnType::Primitive(Primitive::Void),
                    &[JValue::Object(&tmp_bs).as_jni()],
                )?;
            }
        }

        stats::record_meshing();
        Ok(vis_set)
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(unsafe { JvmObject::from_raw(obj.into_raw()) }),
        Ok(_) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}
