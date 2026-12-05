//! Starlight-inspired off-heap zero-GC chunk lighting BFS engine.
//!
//! Vanilla Minecraft lighting allocates millions of boxed `BlockPos` / `Long`
//! queue nodes and performs hash map lookups per block. Crema operates directly
//! on flat contiguous opacity & light arrays with a pre-allocated ring queue
//! (zero heap allocations on steady state, zero GC pressure).

use std::cell::RefCell;

use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::buffer::{with_direct_bytes, with_direct_bytes_mut};
use crate::config::CremaModule;

thread_local! {
    /// Reusable per-thread BFS queue so steady-state lighting performs zero heap allocations.
    static LIGHT_QUEUE: RefCell<Vec<u32>> = RefCell::new(Vec::with_capacity(65536));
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
#[mocha_native(class = "dev/crema/engine/LightingNative")]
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
            Ok(updates as i32)
        })
    })
}
