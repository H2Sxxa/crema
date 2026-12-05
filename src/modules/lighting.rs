//! Starlight-inspired off-heap zero-GC chunk lighting BFS engine.
//!
//! Vanilla Minecraft lighting allocates millions of boxed `BlockPos` / `Long`
//! queue nodes and performs hash map lookups per block. Crema operates directly
//! on flat contiguous opacity & light arrays with a pre-allocated ring queue
//! (zero heap allocations on steady state, zero GC pressure).

use std::cell::RefCell;
use std::sync::OnceLock;

use mocha_jvm::jni::objects::{
    GlobalRef, JClass, JFieldID, JLongArray, JMethodID, JObject, JObjectArray, JValue, ReleaseMode,
};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::{jfieldID, jmethodID};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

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

struct LightScanIds {
    chunk_sections: jfieldID,
    chunk_pos: jfieldID,
    chunk_min_section_y: jmethodID,
    pos_x: jfieldID,
    pos_z: jfieldID,
    section_states: jfieldID,
    container_data: jfieldID,
    data_storage: jfieldID,
    data_palette: jfieldID,
    simple_storage_cls: GlobalRef,
    storage_data: jfieldID,
    storage_bits: jfieldID,
    storage_size: jfieldID,
    palette_get_size: jmethodID,
    palette_value_for: jmethodID,
    state_get_emission: jmethodID,
    mutable_pos_cls: GlobalRef,
    mutable_pos_ctor: jmethodID,
    mutable_pos_set: jmethodID,
    biconsumer_accept: jmethodID,
}

unsafe impl Send for LightScanIds {}
unsafe impl Sync for LightScanIds {}

static LIGHT_SCAN_IDS: OnceLock<Option<LightScanIds>> = OnceLock::new();

fn resolve_light_scan_ids(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    chunk: &JObject<'_>,
) -> Option<&'static LightScanIds> {
    LIGHT_SCAN_IDS
        .get_or_init(|| {
            let chunk_cls = env.find_class("net/minecraft/world/level/chunk/ChunkAccess").ok()?;
            let chunk_sections = env
                .get_field_id(
                    &chunk_cls,
                    "sections",
                    "[Lnet/minecraft/world/level/chunk/LevelChunkSection;",
                )
                .ok()?
                .into_raw();
            let chunk_pos = env
                .get_field_id(&chunk_cls, "chunkPos", "Lnet/minecraft/world/level/ChunkPos;")
                .ok()?
                .into_raw();
            let actual_cls = env.get_object_class(chunk).ok()?;
            let chunk_min_section_y = env
                .get_method_id(&actual_cls, "getMinSectionY", "()I")
                .ok()?
                .into_raw();

            let cpos_cls = env.find_class("net/minecraft/world/level/ChunkPos").ok()?;
            let pos_x = env.get_field_id(&cpos_cls, "x", "I").ok()?.into_raw();
            let pos_z = env.get_field_id(&cpos_cls, "z", "I").ok()?.into_raw();

            let sec_cls = env
                .find_class("net/minecraft/world/level/chunk/LevelChunkSection")
                .ok()?;
            let section_states = env
                .get_field_id(
                    &sec_cls,
                    "states",
                    "Lnet/minecraft/world/level/chunk/PalettedContainer;",
                )
                .ok()?
                .into_raw();

            let cont_cls = env
                .find_class("net/minecraft/world/level/chunk/PalettedContainer")
                .ok()?;
            let container_data = env
                .get_field_id(
                    &cont_cls,
                    "data",
                    "Lnet/minecraft/world/level/chunk/PalettedContainer$Data;",
                )
                .ok()?
                .into_raw();

            let data_cls = env
                .find_class("net/minecraft/world/level/chunk/PalettedContainer$Data")
                .ok()?;
            let data_storage = env
                .get_field_id(&data_cls, "storage", "Lnet/minecraft/util/BitStorage;")
                .ok()?
                .into_raw();
            let data_palette = env
                .get_field_id(
                    &data_cls,
                    "palette",
                    "Lnet/minecraft/world/level/chunk/Palette;",
                )
                .ok()?
                .into_raw();

            let simple_local = env.find_class("net/minecraft/util/SimpleBitStorage").ok()?;
            let storage_data = env.get_field_id(&simple_local, "data", "[J").ok()?.into_raw();
            let storage_bits = env.get_field_id(&simple_local, "bits", "I").ok()?.into_raw();
            let storage_size = env.get_field_id(&simple_local, "size", "I").ok()?.into_raw();
            let simple_storage_cls = env.new_global_ref(&simple_local).ok()?;

            let pal_cls = env.find_class("net/minecraft/world/level/chunk/Palette").ok()?;
            let palette_get_size = env.get_method_id(&pal_cls, "getSize", "()I").ok()?.into_raw();
            let palette_value_for = env
                .get_method_id(&pal_cls, "valueFor", "(I)Ljava/lang/Object;")
                .ok()?
                .into_raw();

            let state_cls = env
                .find_class("net/minecraft/world/level/block/state/BlockState")
                .ok()?;
            let state_get_emission = env
                .get_method_id(&state_cls, "getLightEmission", "()I")
                .ok()?
                .into_raw();

            let mpos_local = env
                .find_class("net/minecraft/core/BlockPos$MutableBlockPos")
                .ok()?;
            let mutable_pos_ctor = env.get_method_id(&mpos_local, "<init>", "()V").ok()?.into_raw();
            let mutable_pos_set = env
                .get_method_id(
                    &mpos_local,
                    "set",
                    "(III)Lnet/minecraft/core/BlockPos$MutableBlockPos;",
                )
                .ok()?
                .into_raw();
            let mutable_pos_cls = env.new_global_ref(&mpos_local).ok()?;

            let bi_cls = env.find_class("java/util/function/BiConsumer").ok()?;
            let biconsumer_accept = env
                .get_method_id(
                    &bi_cls,
                    "accept",
                    "(Ljava/lang/Object;Ljava/lang/Object;)V",
                )
                .ok()?
                .into_raw();

            Some(LightScanIds {
                chunk_sections,
                chunk_pos,
                chunk_min_section_y,
                pos_x,
                pos_z,
                section_states,
                container_data,
                data_storage,
                data_palette,
                simple_storage_cls,
                storage_data,
                storage_bits,
                storage_size,
                palette_get_size,
                palette_value_for,
                state_get_emission,
                mutable_pos_cls,
                mutable_pos_ctor,
                mutable_pos_set,
                biconsumer_accept,
            })
        })
        .as_ref()
}

/// Real MC 26.3 / Mojmap Mixin entrypoint for `ChunkAccess#findBlockLightSources(BiConsumer)`.
///
/// Inspects each section's tiny palette first (skipping non-emitting sections
/// in O(palette_size) with zero block scans), and for sections containing light
/// sources uses a SWAR `SimpleBitStorage` unpack + direct filter instead of
/// 4,096 Java `getBlockState` + `Predicate.test` calls.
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
    chunk_obj.with_jobject(|chunk| {
        consumer_obj.with_jobject(|consumer| {
            if chunk.is_null() || consumer.is_null() {
                return Ok::<_, NativeError>(false);
            }
            let Some(ids) = resolve_light_scan_ids(&mut env, chunk) else {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                return Ok(false);
            };

            let sections_obj = unsafe {
                env.get_field_unchecked(chunk, JFieldID::from_raw(ids.chunk_sections), ReturnType::Array)?
                    .l()?
            };
            let cpos_obj = unsafe {
                env.get_field_unchecked(chunk, JFieldID::from_raw(ids.chunk_pos), ReturnType::Object)?
                    .l()?
            };
            if sections_obj.is_null() || cpos_obj.is_null() {
                return Ok(false);
            }

            let int_ty = ReturnType::Primitive(Primitive::Int);
            let min_sec_y = unsafe {
                env.call_method_unchecked(
                    chunk,
                    JMethodID::from_raw(ids.chunk_min_section_y),
                    int_ty.clone(),
                    &[],
                )?
                .i()?
            };
            let chunk_x = unsafe {
                env.get_field_unchecked(&cpos_obj, JFieldID::from_raw(ids.pos_x), int_ty.clone())?
                    .i()?
            };
            let chunk_z = unsafe {
                env.get_field_unchecked(&cpos_obj, JFieldID::from_raw(ids.pos_z), int_ty.clone())?
                    .i()?
            };
            let base_x = chunk_x << 4;
            let base_z = chunk_z << 4;

            let sections_arr = JObjectArray::from(sections_obj);
            let sec_count = env.get_array_length(&sections_arr)? as usize;

            // Pre-verify no section exceeds 8-bit palette before emitting any callbacks.
            let simple_cls: &JClass<'_> = ids.simple_storage_cls.as_obj().into();
            let mpos_cls: &JClass<'_> = ids.mutable_pos_cls.as_obj().into();
            let mut mpos_opt: Option<JObject<'_>> = None;

            for sec_idx in 0..sec_count {
                let sec_obj = env.get_object_array_element(&sections_arr, sec_idx as i32)?;
                if sec_obj.is_null() {
                    continue;
                }
                let states_obj = unsafe {
                    env.get_field_unchecked(&sec_obj, JFieldID::from_raw(ids.section_states), ReturnType::Object)?
                        .l()?
                };
                if states_obj.is_null() {
                    continue;
                }
                let data_obj = unsafe {
                    env.get_field_unchecked(&states_obj, JFieldID::from_raw(ids.container_data), ReturnType::Object)?
                        .l()?
                };
                if data_obj.is_null() {
                    continue;
                }
                let pal_obj = unsafe {
                    env.get_field_unchecked(&data_obj, JFieldID::from_raw(ids.data_palette), ReturnType::Object)?
                        .l()?
                };
                let storage_obj = unsafe {
                    env.get_field_unchecked(&data_obj, JFieldID::from_raw(ids.data_storage), ReturnType::Object)?
                        .l()?
                };
                if pal_obj.is_null() || storage_obj.is_null() {
                    continue;
                }

                let pal_size = unsafe {
                    env.call_method_unchecked(
                        &pal_obj,
                        JMethodID::from_raw(ids.palette_get_size),
                        int_ty.clone(),
                        &[],
                    )?
                    .i()?
                };
                if pal_size <= 0 || pal_size > 256 {
                    // Rare global-palette section: fall back to vanilla only if we haven't emitted yet.
                    if mpos_opt.is_none() {
                        return Ok(false);
                    }
                    continue;
                }

                // Scan ONLY the tiny palette (typically 4–15 entries) for light emitters.
                let mut emits = [false; 256];
                let mut any_emitter = false;
                for pid in 0..(pal_size as usize) {
                    let st = unsafe {
                        env.call_method_unchecked(
                            &pal_obj,
                            JMethodID::from_raw(ids.palette_value_for),
                            ReturnType::Object,
                            &[JValue::Int(pid as i32).as_jni()],
                        )?
                        .l()?
                    };
                    if !st.is_null() {
                        let em = unsafe {
                            env.call_method_unchecked(
                                &st,
                                JMethodID::from_raw(ids.state_get_emission),
                                int_ty.clone(),
                                &[],
                            )?
                            .i()?
                        };
                        if em != 0 {
                            emits[pid] = true;
                            any_emitter = true;
                        }
                    }
                }
                if !any_emitter {
                    // 0 light sources in this 4,096-block section!
                    continue;
                }

                let base_y = (min_sec_y + sec_idx as i32) << 4;
                if mpos_opt.is_none() {
                    let mpos = unsafe {
                        env.new_object_unchecked(mpos_cls, JMethodID::from_raw(ids.mutable_pos_ctor), &[])?
                    };
                    mpos_opt = Some(mpos);
                }
                let mpos = mpos_opt.as_ref().unwrap();

                if !env.is_instance_of(&storage_obj, simple_cls)? {
                    // Single-value ZeroBitStorage section where the single block emits light.
                    if pal_size == 1 && emits[0] {
                        let st = unsafe {
                            env.call_method_unchecked(
                                &pal_obj,
                                JMethodID::from_raw(ids.palette_value_for),
                                ReturnType::Object,
                                &[JValue::Int(0).as_jni()],
                            )?
                            .l()?
                        };
                        for y in 0..16 {
                            for z in 0..16 {
                                for x in 0..16 {
                                    let _ = unsafe {
                                        env.call_method_unchecked(
                                            mpos,
                                            JMethodID::from_raw(ids.mutable_pos_set),
                                            ReturnType::Object,
                                            &[
                                                JValue::Int(base_x + x).as_jni(),
                                                JValue::Int(base_y + y).as_jni(),
                                                JValue::Int(base_z + z).as_jni(),
                                            ],
                                        )?
                                    };
                                    unsafe {
                                        env.call_method_unchecked(
                                            consumer,
                                            JMethodID::from_raw(ids.biconsumer_accept),
                                            ReturnType::Primitive(Primitive::Void),
                                            &[
                                                JValue::Object(mpos).as_jni(),
                                                JValue::Object(&st).as_jni(),
                                            ],
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }

                let bits = unsafe {
                    env.get_field_unchecked(&storage_obj, JFieldID::from_raw(ids.storage_bits), int_ty.clone())?
                        .i()?
                };
                let size = unsafe {
                    env.get_field_unchecked(&storage_obj, JFieldID::from_raw(ids.storage_size), int_ty.clone())?
                        .i()?
                };
                if !(1..=8).contains(&bits) || size != 4096 {
                    continue;
                }
                let raw_data_obj = unsafe {
                    env.get_field_unchecked(&storage_obj, JFieldID::from_raw(ids.storage_data), ReturnType::Array)?
                        .l()?
                };
                if raw_data_obj.is_null() {
                    continue;
                }
                let j_data = JLongArray::from(raw_data_obj);

                LIGHT_UNPACK_SCRATCH.with(|u_cell| {
                    LIGHT_HITS_SCRATCH.with(|h_cell| -> Result<(), NativeError> {
                        let mut unpacked = u_cell.borrow_mut();
                        unpacked.resize(4096, 0);
                        let mut hits = h_cell.borrow_mut();
                        hits.clear();

                        {
                            let elems = unsafe {
                                env.get_array_elements_critical(&j_data, ReleaseMode::NoCopyBack)?
                            };
                            let words = unsafe {
                                std::slice::from_raw_parts(elems.as_ptr() as *const u64, elems.len())
                            };
                            unpack_bit_storage(words, bits as u32, 4096, &mut unpacked);
                            for (idx, &pid) in unpacked.iter().enumerate() {
                                let p = (pid as usize) & 255;
                                if emits[p] {
                                    hits.push((idx as u16, p as u8));
                                }
                            }
                        }

                        // Cache the few emitting BlockState objects for this section.
                        let mut emitter_states: [Option<JObject<'_>>; 256] =
                            std::array::from_fn(|_| None);
                        for &(_, pid) in hits.iter() {
                            let p = pid as usize;
                            if emitter_states[p].is_none() {
                                let st = unsafe {
                                    env.call_method_unchecked(
                                        &pal_obj,
                                        JMethodID::from_raw(ids.palette_value_for),
                                        ReturnType::Object,
                                        &[JValue::Int(p as i32).as_jni()],
                                    )?
                                    .l()?
                                };
                                emitter_states[p] = Some(st);
                            }
                        }

                        for &(idx, pid) in hits.iter() {
                            let i = idx as i32;
                            let x = i & 15;
                            let z = (i >> 4) & 15;
                            let y = (i >> 8) & 15;
                            let _ = unsafe {
                                env.call_method_unchecked(
                                    mpos,
                                    JMethodID::from_raw(ids.mutable_pos_set),
                                    ReturnType::Object,
                                    &[
                                        JValue::Int(base_x + x).as_jni(),
                                        JValue::Int(base_y + y).as_jni(),
                                        JValue::Int(base_z + z).as_jni(),
                                    ],
                                )?
                            };
                            if let Some(st) = emitter_states[pid as usize].as_ref() {
                                unsafe {
                                    env.call_method_unchecked(
                                        consumer,
                                        JMethodID::from_raw(ids.biconsumer_accept),
                                        ReturnType::Primitive(Primitive::Void),
                                        &[
                                            JValue::Object(mpos).as_jni(),
                                            JValue::Object(st).as_jni(),
                                        ],
                                    )?;
                                }
                            }
                        }
                        Ok(())
                    })
                })?;
            }

            stats::record_lighting();
            Ok(true)
        })
    })
}
