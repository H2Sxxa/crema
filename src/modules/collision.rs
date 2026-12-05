//! Spatial-hash + branchless AABB batch entity collision engine.
//!
//! Vanilla Minecraft entity cramming / push checks iterate over entity lists
//! with boxed `AABB` objects and repeated virtual dispatch, approaching $O(N^2)$
//! in dense mob farms. Crema packs entity bounds into flat off-heap arrays and
//! uses a zero-allocation counting-sort spatial grid to find all colliding
//! pairs in near-$O(N)$ time.

use std::cell::RefCell;
use std::sync::OnceLock;

use mocha_jvm::jni::objects::{GlobalRef, JClass, JFieldID, JMethodID, JObject, JValue};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::{jfieldID, jmethodID};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::buffer::{read_f64_ne, with_direct_bytes, with_direct_bytes_mut, write_i32_ne};
use crate::config::CremaModule;
use crate::stats;

struct CollisionScratch {
    boxes: Vec<Aabb>,
    entries: Vec<u32>,
    seen_gen: Vec<u32>,
    gen_counter: u32,
}

impl CollisionScratch {
    fn new() -> Self {
        Self {
            boxes: Vec::with_capacity(4096),
            entries: Vec::with_capacity(16384),
            seen_gen: Vec::with_capacity(4096),
            gen_counter: 0,
        }
    }
}

thread_local! {
    static COLLISION_SCRATCH: RefCell<CollisionScratch> = RefCell::new(CollisionScratch::new());
}

/// Number of hash buckets (power of two for fast bitmasking).
const GRID_BUCKETS: usize = 4096;
const GRID_MASK: usize = GRID_BUCKETS - 1;

#[inline(always)]
fn hash_cell(cx: i32, cy: i32, cz: i32) -> usize {
    let h = (cx.wrapping_mul(73856093))
        ^ (cy.wrapping_mul(19349663))
        ^ (cz.wrapping_mul(83492791));
    (h as usize) & GRID_MASK
}

#[derive(Clone, Copy)]
struct Aabb {
    min_x: f64,
    min_y: f64,
    min_z: f64,
    max_x: f64,
    max_y: f64,
    max_z: f64,
}

impl Aabb {
    #[inline(always)]
    fn intersects(&self, other: &Self) -> bool {
        self.min_x < other.max_x
            && self.max_x > other.min_x
            && self.min_y < other.max_y
            && self.max_y > other.min_y
            && self.min_z < other.max_z
            && self.max_z > other.min_z
    }
}

/// Finds all intersecting AABB pairs `(i, j)` with `i < j` using a spatial hash
/// grid with cell size `cell_size`.
///
/// - `aabbs_raw`: flat array of `count * 6` `f64` values `[minX, minY, minZ, maxX, maxY, maxZ]`.
/// - `out_pairs`: output buffer receiving `(i, j)` `i32` pairs (2 `i32`s per pair).
///
/// Returns the total number of colliding pairs found (writes up to `out_pairs.len() / 2`).
pub fn find_colliding_pairs(
    aabbs: &[f64],
    count: usize,
    cell_size: f64,
    out_pairs: &mut [i32],
) -> usize {
    assert!(aabbs.len() >= count * 6);
    if count < 2 {
        return 0;
    }
    let inv_cell = 1.0 / cell_size.max(0.25);

    COLLISION_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.boxes.clear();
        for i in 0..count {
            let base = i * 6;
            scratch.boxes.push(Aabb {
                min_x: aabbs[base],
                min_y: aabbs[base + 1],
                min_z: aabbs[base + 2],
                max_x: aabbs[base + 3],
                max_y: aabbs[base + 4],
                max_z: aabbs[base + 5],
            });
        }

        // Pass 1: count entries per spatial hash bucket.
        let mut bucket_counts = [0u32; GRID_BUCKETS];
        let mut total_entries = 0usize;
        for b in &scratch.boxes {
            let x0 = (b.min_x * inv_cell).floor() as i32;
            let x1 = ((b.max_x * inv_cell).floor() as i32).min(x0 + 3);
            let y0 = (b.min_y * inv_cell).floor() as i32;
            let y1 = ((b.max_y * inv_cell).floor() as i32).min(y0 + 3);
            let z0 = (b.min_z * inv_cell).floor() as i32;
            let z1 = ((b.max_z * inv_cell).floor() as i32).min(z0 + 3);

            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    for cz in z0..=z1 {
                        let h = hash_cell(cx, cy, cz);
                        bucket_counts[h] += 1;
                        total_entries += 1;
                    }
                }
            }
        }

        let mut offsets = [0u32; GRID_BUCKETS + 1];
        let mut acc = 0u32;
        for i in 0..GRID_BUCKETS {
            offsets[i] = acc;
            acc += bucket_counts[i];
        }
        offsets[GRID_BUCKETS] = acc;

        // Pass 2: scatter entity indices into reusable contiguous storage.
        let mut cursor = [0u32; GRID_BUCKETS];
        cursor.copy_from_slice(&offsets[..GRID_BUCKETS]);
        scratch.entries.resize(total_entries, 0);

        let CollisionScratch {
            boxes,
            entries,
            seen_gen,
            gen_counter,
        } = &mut *scratch;

        for (idx, b) in boxes.iter().enumerate() {
            let x0 = (b.min_x * inv_cell).floor() as i32;
            let x1 = ((b.max_x * inv_cell).floor() as i32).min(x0 + 3);
            let y0 = (b.min_y * inv_cell).floor() as i32;
            let y1 = ((b.max_y * inv_cell).floor() as i32).min(y0 + 3);
            let z0 = (b.min_z * inv_cell).floor() as i32;
            let z1 = ((b.max_z * inv_cell).floor() as i32).min(z0 + 3);

            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    for cz in z0..=z1 {
                        let h = hash_cell(cx, cy, cz);
                        let pos = cursor[h] as usize;
                        entries[pos] = idx as u32;
                        cursor[h] += 1;
                    }
                }
            }
        }

        // Pass 3: test pairs inside each non-empty bucket with zero-alloc generation stamp.
        let max_pairs = out_pairs.len() / 2;
        let mut pair_count = 0usize;
        if seen_gen.len() < count {
            seen_gen.resize(count, 0);
        }

        for i in 0..count {
            let bi = &boxes[i];
            let x0 = (bi.min_x * inv_cell).floor() as i32;
            let x1 = ((bi.max_x * inv_cell).floor() as i32).min(x0 + 3);
            let y0 = (bi.min_y * inv_cell).floor() as i32;
            let y1 = ((bi.max_y * inv_cell).floor() as i32).min(y0 + 3);
            let z0 = (bi.min_z * inv_cell).floor() as i32;
            let z1 = ((bi.max_z * inv_cell).floor() as i32).min(z0 + 3);

            *gen_counter = gen_counter.wrapping_add(1);
            if *gen_counter == 0 {
                seen_gen.fill(0);
                *gen_counter = 1;
            }
            let current_gen = *gen_counter;

            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    for cz in z0..=z1 {
                        let h = hash_cell(cx, cy, cz);
                        let start = offsets[h] as usize;
                        let end = offsets[h + 1] as usize;
                        for &raw_j in &entries[start..end] {
                            let j = raw_j as usize;
                            if j <= i || seen_gen[j] == current_gen {
                                continue;
                            }
                            if bi.intersects(&boxes[j]) {
                                seen_gen[j] = current_gen;
                                if pair_count < max_pairs {
                                    out_pairs[pair_count * 2] = i as i32;
                                    out_pairs[pair_count * 2 + 1] = j as i32;
                                }
                                pair_count += 1;
                            }
                        }
                    }
                }
            }
        }

        pair_count
    })
}

/// Zero-copy JNI entrypoint: broadphase + narrowphase AABB collision detection.
///
/// - `aabbs_buf`: DirectByteBuffer of `count * 6` native-endian `f64` values.
/// - `pairs_buf`: DirectByteBuffer receiving colliding `(i, j)` native-endian `i32` pairs.
///
/// Returns total colliding pair count, or `-1` if the collision module is disabled.
#[mocha_native(class = crate::package::ENGINE_COLLISION)]
pub fn batch_aabb_collisions(
    ctx: &mut NativeContext,
    aabbs_buf: JvmObject,
    count: i32,
    cell_size: f64,
    pairs_buf: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaModule::Collision.is_enabled() {
        return Ok(-1);
    }
    if count < 0 {
        return Err(NativeError::java(
            "java/lang/IllegalArgumentException",
            "entity count must be non-negative",
        ));
    }
    let count_usize = count as usize;
    let need_in_bytes = count_usize * 6 * 8;

    let env = ctx.env()?;
    with_direct_bytes(&env, &aabbs_buf, |in_bytes| {
        if in_bytes.len() < need_in_bytes {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                format!(
                    "aabbs DirectByteBuffer too small: got {}, need {need_in_bytes}",
                    in_bytes.len()
                ),
            ));
        }
        with_direct_bytes_mut(&env, &pairs_buf, |out_bytes| {
            let max_i32 = out_bytes.len() / 4;
            let (in_pre, in_f64, _) = unsafe { in_bytes[..need_in_bytes].align_to::<f64>() };
            let (out_pre, out_i32, _) = unsafe { out_bytes[..max_i32 * 4].align_to_mut::<i32>() };

            if in_pre.is_empty()
                && in_f64.len() == count_usize * 6
                && out_pre.is_empty()
                && out_i32.len() == max_i32
            {
                let pairs = find_colliding_pairs(in_f64, count_usize, cell_size, out_i32);
                stats::record_collision();
                Ok(pairs as i32)
            } else {
                let mut aabbs = Vec::with_capacity(count_usize * 6);
                for i in 0..count_usize * 6 {
                    aabbs.push(read_f64_ne(in_bytes, i));
                }
                let mut tmp_pairs = vec![0i32; max_i32];
                let pairs = find_colliding_pairs(&aabbs, count_usize, cell_size, &mut tmp_pairs);
                let write_ints = (pairs * 2).min(max_i32);
                for (i, &v) in tmp_pairs[..write_ints].iter().enumerate() {
                    write_i32_ne(out_bytes, i, v);
                }
                stats::record_collision();
                Ok(pairs as i32)
            }
        })
    })
}

struct EntitySectionIds {
    section_storage: jfieldID,
    storage_all_instances: jfieldID,
    list_size: jmethodID,
    list_get: jmethodID,
    entity_cls: GlobalRef,
    entity_bb: jfieldID,
    entity_access_get_bb: jmethodID,
    aabb_min_x: jfieldID,
    aabb_min_y: jfieldID,
    aabb_min_z: jfieldID,
    aabb_max_x: jfieldID,
    aabb_max_y: jfieldID,
    aabb_max_z: jfieldID,
    consumer_accept: jmethodID,
    cont_should_abort: jmethodID,
    cont_continue: GlobalRef,
    cont_abort: GlobalRef,
}

unsafe impl Send for EntitySectionIds {}
unsafe impl Sync for EntitySectionIds {}

static ENTITY_SECTION_IDS: OnceLock<Option<EntitySectionIds>> = OnceLock::new();

fn resolve_entity_section_ids(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    section: &JObject<'_>,
    aabb: &JObject<'_>,
) -> Option<&'static EntitySectionIds> {
    ENTITY_SECTION_IDS
        .get_or_init(|| {
            let sec_cls = env.get_object_class(section).ok()?;
            let section_storage = env
                .get_field_id(
                    &sec_cls,
                    "storage",
                    "Lnet/minecraft/util/ClassInstanceMultiMap;",
                )
                .ok()?
                .into_raw();

            let map_cls = env.find_class("net/minecraft/util/ClassInstanceMultiMap").ok()?;
            let storage_all_instances = env
                .get_field_id(&map_cls, "allInstances", "Ljava/util/List;")
                .ok()?
                .into_raw();

            let list_cls = env.find_class("java/util/List").ok()?;
            let list_size = env.get_method_id(&list_cls, "size", "()I").ok()?.into_raw();
            let list_get = env
                .get_method_id(&list_cls, "get", "(I)Ljava/lang/Object;")
                .ok()?
                .into_raw();

            let ent_local = env.find_class("net/minecraft/world/entity/Entity").ok()?;
            let entity_bb = env
                .get_field_id(&ent_local, "bb", "Lnet/minecraft/world/phys/AABB;")
                .ok()?
                .into_raw();
            let entity_cls = env.new_global_ref(&ent_local).ok()?;

            let ea_cls = env
                .find_class("net/minecraft/world/level/entity/EntityAccess")
                .ok()?;
            let entity_access_get_bb = env
                .get_method_id(&ea_cls, "getBoundingBox", "()Lnet/minecraft/world/phys/AABB;")
                .ok()?
                .into_raw();

            let aabb_cls = env.get_object_class(aabb).ok()?;
            let aabb_min_x = env.get_field_id(&aabb_cls, "minX", "D").ok()?.into_raw();
            let aabb_min_y = env.get_field_id(&aabb_cls, "minY", "D").ok()?.into_raw();
            let aabb_min_z = env.get_field_id(&aabb_cls, "minZ", "D").ok()?.into_raw();
            let aabb_max_x = env.get_field_id(&aabb_cls, "maxX", "D").ok()?.into_raw();
            let aabb_max_y = env.get_field_id(&aabb_cls, "maxY", "D").ok()?.into_raw();
            let aabb_max_z = env.get_field_id(&aabb_cls, "maxZ", "D").ok()?.into_raw();

            // MC 26.x uses `net/minecraft/util/Continuation` (MC 1.21.x uses `AbortableIterationConsumer$Continuation`).
            let (cont_cls, cont_desc) = if let Ok(c) = env.find_class("net/minecraft/util/Continuation") {
                (c, "Lnet/minecraft/util/Continuation;")
            } else {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                let c = env
                    .find_class("net/minecraft/util/AbortableIterationConsumer$Continuation")
                    .ok()?;
                (c, "Lnet/minecraft/util/AbortableIterationConsumer$Continuation;")
            };

            let cons_cls = env
                .find_class("net/minecraft/util/AbortableIterationConsumer")
                .ok()?;
            let accept_sig = format!("(Ljava/lang/Object;){cont_desc}");
            let consumer_accept = env
                .get_method_id(&cons_cls, "accept", &accept_sig)
                .ok()?
                .into_raw();
            let cont_should_abort = env
                .get_method_id(&cont_cls, "shouldAbort", "()Z")
                .ok()?
                .into_raw();

            let cont_continue_local = env.get_static_field(&cont_cls, "CONTINUE", cont_desc).ok()?.l().ok()?;
            let cont_abort_local = env.get_static_field(&cont_cls, "ABORT", cont_desc).ok()?.l().ok()?;
            let cont_continue = env.new_global_ref(&cont_continue_local).ok()?;
            let cont_abort = env.new_global_ref(&cont_abort_local).ok()?;

            Some(EntitySectionIds {
                section_storage,
                storage_all_instances,
                list_size,
                list_get,
                entity_cls,
                entity_bb,
                entity_access_get_bb,
                aabb_min_x,
                aabb_min_y,
                aabb_min_z,
                aabb_max_x,
                aabb_max_y,
                aabb_max_z,
                consumer_accept,
                cont_should_abort,
                cont_continue,
                cont_abort,
            })
        })
        .as_ref()
}

/// Real MC 26.3 / Mojmap Mixin entrypoint for `EntitySection#getEntities(AABB, AbortableIterationConsumer)`.
///
/// Eliminates `Iterator` allocation and `AABB#intersects` virtual dispatch by
/// reading `Entity.bb` directly with cached `jfieldID`s and performing
/// branchless `f64` AABB overlap filtering in native Rust.
#[mocha_native(class = crate::package::ENGINE_COLLISION)]
pub fn filter_entity_section_aabb_object(
    ctx: &mut NativeContext,
    section_obj: JvmObject,
    aabb_obj: JvmObject,
    consumer_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Collision.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = section_obj.with_jobject(|section| {
        aabb_obj.with_jobject(|aabb| {
            consumer_obj.with_jobject(|consumer| {
                if section.is_null() || aabb.is_null() || consumer.is_null() {
                    return Ok::<_, NativeError>(JObject::null());
                }
                let Some(ids) = resolve_entity_section_ids(&mut env, section, aabb) else {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    return Ok(JObject::null());
                };

                let storage_obj = unsafe {
                    env.get_field_unchecked(
                        section,
                        JFieldID::from_raw(ids.section_storage),
                        ReturnType::Object,
                    )?
                    .l()?
                };
                if storage_obj.is_null() {
                    return Ok(JObject::null());
                }
                let list_obj = unsafe {
                    env.get_field_unchecked(
                        &storage_obj,
                        JFieldID::from_raw(ids.storage_all_instances),
                        ReturnType::Object,
                    )?
                    .l()?
                };
                if list_obj.is_null() {
                    return Ok(JObject::null());
                }

                let len = unsafe {
                    env.call_method_unchecked(
                        &list_obj,
                        JMethodID::from_raw(ids.list_size),
                        ReturnType::Primitive(Primitive::Int),
                        &[],
                    )?
                    .i()?
                };
                if len <= 0 {
                    stats::record_collision();
                    return Ok(env.new_local_ref(ids.cont_continue.as_obj())?);
                }

                let dbl_ty = ReturnType::Primitive(Primitive::Double);
                let q_min_x = unsafe { env.get_field_unchecked(aabb, JFieldID::from_raw(ids.aabb_min_x), dbl_ty.clone())?.d()? };
                let q_min_y = unsafe { env.get_field_unchecked(aabb, JFieldID::from_raw(ids.aabb_min_y), dbl_ty.clone())?.d()? };
                let q_min_z = unsafe { env.get_field_unchecked(aabb, JFieldID::from_raw(ids.aabb_min_z), dbl_ty.clone())?.d()? };
                let q_max_x = unsafe { env.get_field_unchecked(aabb, JFieldID::from_raw(ids.aabb_max_x), dbl_ty.clone())?.d()? };
                let q_max_y = unsafe { env.get_field_unchecked(aabb, JFieldID::from_raw(ids.aabb_max_y), dbl_ty.clone())?.d()? };
                let q_max_z = unsafe { env.get_field_unchecked(aabb, JFieldID::from_raw(ids.aabb_max_z), dbl_ty.clone())?.d()? };

                let ent_cls: &JClass<'_> = ids.entity_cls.as_obj().into();

                for i in 0..len {
                    let ent = unsafe {
                        env.call_method_unchecked(
                            &list_obj,
                            JMethodID::from_raw(ids.list_get),
                            ReturnType::Object,
                            &[JValue::Int(i).as_jni()],
                        )?
                        .l()?
                    };
                    if ent.is_null() {
                        continue;
                    }
                    let ebb = if env.is_instance_of(&ent, ent_cls)? {
                        unsafe {
                            env.get_field_unchecked(
                                &ent,
                                JFieldID::from_raw(ids.entity_bb),
                                ReturnType::Object,
                            )?
                            .l()?
                        }
                    } else {
                        unsafe {
                            env.call_method_unchecked(
                                &ent,
                                JMethodID::from_raw(ids.entity_access_get_bb),
                                ReturnType::Object,
                                &[],
                            )?
                            .l()?
                        }
                    };
                    if ebb.is_null() {
                        continue;
                    }

                    // Short-circuiting 6-axis AABB overlap check (matches `AABB#intersects`).
                    let e_min_x = unsafe { env.get_field_unchecked(&ebb, JFieldID::from_raw(ids.aabb_min_x), dbl_ty.clone())?.d()? };
                    if e_min_x >= q_max_x { continue; }
                    let e_max_x = unsafe { env.get_field_unchecked(&ebb, JFieldID::from_raw(ids.aabb_max_x), dbl_ty.clone())?.d()? };
                    if e_max_x <= q_min_x { continue; }
                    let e_min_z = unsafe { env.get_field_unchecked(&ebb, JFieldID::from_raw(ids.aabb_min_z), dbl_ty.clone())?.d()? };
                    if e_min_z >= q_max_z { continue; }
                    let e_max_z = unsafe { env.get_field_unchecked(&ebb, JFieldID::from_raw(ids.aabb_max_z), dbl_ty.clone())?.d()? };
                    if e_max_z <= q_min_z { continue; }
                    let e_min_y = unsafe { env.get_field_unchecked(&ebb, JFieldID::from_raw(ids.aabb_min_y), dbl_ty.clone())?.d()? };
                    if e_min_y >= q_max_y { continue; }
                    let e_max_y = unsafe { env.get_field_unchecked(&ebb, JFieldID::from_raw(ids.aabb_max_y), dbl_ty.clone())?.d()? };
                    if e_max_y <= q_min_y { continue; }

                    let cont = unsafe {
                        env.call_method_unchecked(
                            consumer,
                            JMethodID::from_raw(ids.consumer_accept),
                            ReturnType::Object,
                            &[JValue::Object(&ent).as_jni()],
                        )?
                        .l()?
                    };
                    if !cont.is_null() {
                        let abort = unsafe {
                            env.call_method_unchecked(
                                &cont,
                                JMethodID::from_raw(ids.cont_should_abort),
                                ReturnType::Primitive(Primitive::Boolean),
                                &[],
                            )?
                            .z()?
                        };
                        if abort {
                            stats::record_collision();
                            return Ok(env.new_local_ref(ids.cont_abort.as_obj())?);
                        }
                    }
                }

                stats::record_collision();
                Ok(env.new_local_ref(ids.cont_continue.as_obj())?)
            })
        })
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
