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

use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::buffer::{with_direct_bytes, with_direct_bytes_mut};
use crate::config::CremaModule;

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
#[mocha_native(class = "dev/crema/engine/MeshingNative")]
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
                Ok(emitted as i32)
            } else {
                let mut tmp = vec![0u64; max_quads];
                let emitted = mesh_chunk_section(in_bytes, &mut tmp);
                let to_copy = emitted.min(max_quads);
                for (i, &q) in tmp[..to_copy].iter().enumerate() {
                    out_bytes[i * 8..(i + 1) * 8].copy_from_slice(&q.to_ne_bytes());
                }
                Ok(emitted as i32)
            }
        })
    })
}
