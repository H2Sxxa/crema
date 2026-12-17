//! Compile-time opaque-brick capture and cache for the client Hi-Z culler.
//!
//! A `3×3×3` `SectionCopy` region is passed to `SectionCompiler#compile`; the center
//! section (index 13) is classified into `4×4×4` bricks of `4³` blocks. A brick bit is set
//! only when all 64 blocks satisfy `BlockState#isSolidRender`, matching vanilla's opaque
//! predicate, so the mask is always a sound (conservative) description of occluders.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{LazyLock, RwLock};

use mocha_jvm::jni::objects::JObjectArray;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical};

use crate::bindings::mc::{
    McBlockState, McPalette, McPalettedContainer, McPalettedContainerData, McRenderSectionRegion,
    McSectionCopy, McSimpleBitStorage,
};
use crate::config::CremaModule;
use crate::modules::bitstorage::unpack_bit_storage;
use crate::package::*;

const ENGINE_MESHING: &str = pkg!("engine/MeshingNative");

/// Bit `(by << 4) | (bz << 2) | bx` is set when the `4³` brick at `(bx, by, bz)` is 100% opaque.
pub type BrickMask = u64;

/// Maximum number of section positions tracked before the mask table is reset.
const MAX_TRACKED_SECTIONS: usize = 1 << 20;

/// Fast multiplicative hasher for packed `SectionPos` keys (no SipHash overhead on the render thread).
#[derive(Default)]
struct NodeHasher(u64);

impl Hasher for NodeHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        let mut h = (value as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 32;
        self.0 = h;
    }
}

type NodeMaskMap = HashMap<i64, BrickMask, BuildHasherDefault<NodeHasher>>;

/// Latest opaque-brick mask per compiled section node (`SectionPos#asLong`).
static SECTION_BRICKS: LazyLock<RwLock<NodeMaskMap>> =
    LazyLock::new(|| RwLock::new(HashMap::default()));

fn store_section_bricks(section_node: i64, mask: BrickMask) {
    let mut map = SECTION_BRICKS.write().unwrap_or_else(|e| e.into_inner());
    if map.len() >= MAX_TRACKED_SECTIONS {
        map.clear();
    }
    map.insert(section_node, mask);
}

/// Copies the cached brick masks for `nodes` into `out` (missing sections map to `0`).
pub fn copy_section_bricks(nodes: &[i64], out: &mut Vec<BrickMask>) {
    out.clear();
    out.reserve(nodes.len());
    let map = SECTION_BRICKS.read().unwrap_or_else(|e| e.into_inner());
    for &node in nodes {
        out.push(map.get(&node).copied().unwrap_or(0));
    }
}

/// Builds the `4×4×4` opaque-brick mask from an unpacked `SimpleBitStorage`.
///
/// `solid_ids` is a 256-bit set of palette ids whose `BlockState#isSolidRender` is true.
/// Brick layout matches `BrickMask`: `bit = (by << 4) | (bz << 2) | bx`.
pub fn brick_mask_from_solid_ids(bits: u32, solid_ids: &[u64; 4], words: &[u64]) -> BrickMask {
    let mut ids = [0i32; 4096];
    unpack_bit_storage(words, bits, 4096, &mut ids);
    let mut mask = 0u64;
    for by in 0..4usize {
        for bz in 0..4usize {
            for bx in 0..4usize {
                let mut solid = true;
                'brick: for y in 0..4usize {
                    let y_off = (by * 4 + y) << 8;
                    for z in 0..4usize {
                        let yz_off = y_off | ((bz * 4 + z) << 4);
                        for x in 0..4usize {
                            let id = ids[yz_off | (bx * 4 + x)] as usize;
                            if ((solid_ids[id >> 6] >> (id & 63)) & 1) == 0 {
                                solid = false;
                                break 'brick;
                            }
                        }
                    }
                }
                if solid {
                    mask |= 1u64 << ((by << 4) | (bz << 2) | bx);
                }
            }
        }
    }
    mask
}

/// Captures the `4×4×4` opaque-brick mask of the section currently being compiled.
///
/// Invoked at `SectionCompiler#compile` HEAD with the center `SectionCopy` (index 13 of the
/// 3×3×3 `RenderSectionRegion.sections` array). A brick is marked only when all 64 of its
/// blocks satisfy `BlockState#isSolidRender`, the same predicate vanilla uses for
/// `VisGraph#setOpaque`, so the mask is a sound description of opaque geometry. Unclassifiable
/// palettes (or all-air sections) clear the entry instead of keeping a stale mask.
#[mocha_native(class = ENGINE_MESHING)]
pub fn capture_section_bricks_object(
    ctx: &mut NativeContext,
    section_node: i64,
    region_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Occlusion.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = region_obj.with_jobject(|region| {
        if region.is_null() {
            return Ok::<_, NativeError>(false);
        }
        let sections_obj = McRenderSectionRegion::sections(&mut env, region)?;
        if sections_obj.is_null() {
            store_section_bricks(section_node, 0);
            return Ok(true);
        }
        let sections_arr = JObjectArray::from(sections_obj);
        if env.get_array_length(&sections_arr)? != 27 {
            store_section_bricks(section_node, 0);
            return Ok(true);
        }
        let center = env.get_object_array_element(&sections_arr, 13)?;
        if center.is_null() {
            store_section_bricks(section_node, 0);
            return Ok(true);
        }
        let container = McSectionCopy::section(&mut env, &center)?;
        if container.is_null() {
            store_section_bricks(section_node, 0);
            return Ok(true);
        }
        let data = McPalettedContainer::data(&mut env, &container)?;
        if data.is_null() {
            store_section_bricks(section_node, 0);
            return Ok(true);
        }
        let palette = McPalettedContainerData::palette(&mut env, &data)?;
        let storage = McPalettedContainerData::storage(&mut env, &data)?;
        if palette.is_null() || storage.is_null() {
            store_section_bricks(section_node, 0);
            return Ok(true);
        }
        let palette_size = McPalette::get_size(&mut env, &palette)?;
        if palette_size <= 0 || palette_size > 256 {
            store_section_bricks(section_node, 0);
            return Ok(true);
        }

        let mut solid_ids = [0u64; 4];
        for pid in 0..palette_size {
            let state = McPalette::value_for(&mut env, &palette, pid)?;
            if !state.is_null() && McBlockState::is_solid_render(&mut env, &state)? {
                solid_ids[(pid >> 6) as usize] |= 1u64 << (pid & 63);
            }
        }

        let mask = if McSimpleBitStorage::is_instance(&mut env, &storage)? {
            let bits = McSimpleBitStorage::bits(&mut env, &storage)?;
            let size = McSimpleBitStorage::size(&mut env, &storage)?;
            if bits == 0 {
                if palette_size == 1 && (solid_ids[0] & 1) != 0 {
                    u64::MAX
                } else {
                    0
                }
            } else if !(1..=8).contains(&bits) || size != 4096 {
                0
            } else {
                let raw = McSimpleBitStorage::data(&mut env, &storage)?;
                if raw.is_null() {
                    0
                } else {
                    let mut mask = 0u64;
                    with_array_critical::<u64, _>(&mut env, &raw, |words| {
                        mask = brick_mask_from_solid_ids(bits as u32, &solid_ids, words);
                    })?;
                    mask
                }
            }
        } else if palette_size == 1 && (solid_ids[0] & 1) != 0 {
            u64::MAX
        } else {
            0
        };

        store_section_bricks(section_node, mask);
        Ok(true)
    });

    match handled {
        Ok(handled) => Ok(handled),
        Err(_) => {
            store_section_bricks(section_node, 0);
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(false)
        }
    }
}
