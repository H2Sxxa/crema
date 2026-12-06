//! Spatial-hash + branchless AABB batch entity collision engine.
//!
//! Vanilla Minecraft entity cramming / push checks iterate over entity lists
//! with boxed `AABB` objects and repeated virtual dispatch, approaching $O(N^2)$
//! in dense mob farms. Crema packs entity bounds into flat off-heap arrays and
//! uses a zero-allocation counting-sort spatial grid to find all colliding
//! pairs in near-$O(N)$ time.

use std::cell::RefCell;

use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::bindings::jdk::JavaUtilList;
use crate::bindings::mc::{
    McAabb, McAbortableIterationConsumer, McClassInstanceMultiMap, McContinuation, McEntity,
    McEntityAccess, McEntitySection,
};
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

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) branchless AABB batch filter.
///
/// `aabbs` contains `count * 6` contiguous `f64` values (`minX, minY, minZ, maxX, maxY, maxZ`).
/// Writes intersecting indices into `out_indices` and returns the hit count (or `-1` if disabled).
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_COLLISION)]
pub fn filter_aabb_batch_raw(
    aabbs: &[f64],
    count: i32,
    q_min_x: f64,
    q_min_y: f64,
    q_min_z: f64,
    q_max_x: f64,
    q_max_y: f64,
    q_max_z: f64,
    out_indices: &mut [i32],
) -> i32 {
    if !CremaModule::Collision.is_enabled() || count <= 0 {
        return -1;
    }
    let n = (count as usize).min(aabbs.len() / 6);
    let max_out = out_indices.len();
    let mut hits = 0usize;
    for i in 0..n {
        let b = i * 6;
        if aabbs[b] < q_max_x
            && aabbs[b + 3] > q_min_x
            && aabbs[b + 2] < q_max_z
            && aabbs[b + 5] > q_min_z
            && aabbs[b + 1] < q_max_y
            && aabbs[b + 4] > q_min_y
            && hits < max_out
        {
            out_indices[hits] = i as i32;
            hits += 1;
        }
    }
    stats::record_collision();
    hits as i32
}

/// Pure-Rust $O(N)$ spatial-hash batch entity push solver matching vanilla `Entity#push`.
///
/// - `positions`: `count * 3` contiguous `f64` (`x, y, z`)
/// - `radii`: `count` half-widths (entities intersect horizontally if `|dx| < ri + rj` and `|dz| < ri + rj` and `|dy| < 2.0`)
/// - `out_deltas`: `count * 2` contiguous `f64` (`push_x, push_z`), overwritten with accumulated impulses.
///
/// Returns the number of interacting entity pairs resolved.
pub fn resolve_entity_pushes_spatial(
    positions: &[f64],
    radii: &[f64],
    out_deltas: &mut [f64],
) -> usize {
    let n = radii.len().min(positions.len() / 3).min(out_deltas.len() / 2);
    if n == 0 {
        return 0;
    }
    out_deltas[..n * 2].fill(0.0);
    if n == 1 {
        return 0;
    }

    // Spatial hash with 2-block cells (covers standard mob collision radii <= 1.0).
    let mut cells: std::collections::HashMap<(i32, i32), Vec<usize>> =
        std::collections::HashMap::with_capacity(n);
    for i in 0..n {
        let cx = (positions[i * 3] * 0.5).floor() as i32;
        let cz = (positions[i * 3 + 2] * 0.5).floor() as i32;
        cells.entry((cx, cz)).or_default().push(i);
    }

    let mut pairs = 0usize;
    for i in 0..n {
        let xi = positions[i * 3];
        let yi = positions[i * 3 + 1];
        let zi = positions[i * 3 + 2];
        let ri = radii[i];
        let cx = (xi * 0.5).floor() as i32;
        let cz = (zi * 0.5).floor() as i32;

        for ox in -1..=1 {
            for oz in -1..=1 {
                let Some(bucket) = cells.get(&(cx + ox, cz + oz)) else {
                    continue;
                };
                for &j in bucket {
                    if j <= i {
                        continue;
                    }
                    let dy = (positions[j * 3 + 1] - yi).abs();
                    if dy >= 2.0 {
                        continue;
                    }
                    let dx = positions[j * 3] - xi;
                    let dz = positions[j * 3 + 2] - zi;
                    let max_r = ri + radii[j];
                    if dx.abs() >= max_r || dz.abs() >= max_r {
                        continue;
                    }
                    let max_axis = dx.abs().max(dz.abs());
                    if max_axis < 0.01 {
                        continue;
                    }
                    let inv = 1.0 / max_axis.sqrt();
                    let mut px = dx * inv;
                    let mut pz = dz * inv;
                    let scale = (1.0 / max_axis).min(1.0);
                    px = px * scale * 0.05;
                    pz = pz * scale * 0.05;

                    out_deltas[i * 2] -= px;
                    out_deltas[i * 2 + 1] -= pz;
                    out_deltas[j * 2] += px;
                    out_deltas[j * 2 + 1] += pz;
                    pairs += 1;
                }
            }
        }
    }
    pairs
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) $O(N)$ spatial-hash entity push solver.
///
/// Returns the number of interacting entity pairs resolved, or `-1` if disabled.
#[mocha_native(class = crate::package::ENGINE_COLLISION)]
pub fn resolve_entity_pushes_raw(
    positions: &[f64],
    radii: &[f64],
    out_deltas: &mut [f64],
) -> i32 {
    if !CremaModule::Collision.is_enabled() {
        return -1;
    }
    let pairs = resolve_entity_pushes_spatial(positions, radii, out_deltas);
    stats::record_collision();
    pairs as i32
}

/// Real MC 26.3 Mixin entrypoint for `EntitySection#getEntities(AABB, AbortableIterationConsumer)`.
///
/// Uses declarative `#[mocha_bind]` cached JNI bindings (`McEntitySection`,
/// `McEntity`, `McAabb`, `McAbortableIterationConsumer`, `McContinuation`,
/// `JavaUtilList`) with zero manual `jfieldID`/`jmethodID` boilerplate.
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

                let storage_obj = McEntitySection::storage(&mut env, section)?;
                if storage_obj.is_null() {
                    return Ok(JObject::null());
                }
                let list_obj = McClassInstanceMultiMap::all_instances(&mut env, &storage_obj)?;
                if list_obj.is_null() {
                    return Ok(JObject::null());
                }

                let len = JavaUtilList::size(&mut env, &list_obj)?;
                if len <= 0 {
                    stats::record_collision();
                    return McContinuation::continue_val(&mut env);
                }

                let q_min_x = McAabb::min_x(&mut env, aabb)?;
                let q_min_y = McAabb::min_y(&mut env, aabb)?;
                let q_min_z = McAabb::min_z(&mut env, aabb)?;
                let q_max_x = McAabb::max_x(&mut env, aabb)?;
                let q_max_y = McAabb::max_y(&mut env, aabb)?;
                let q_max_z = McAabb::max_z(&mut env, aabb)?;

                for i in 0..len {
                    let ent = JavaUtilList::get(&mut env, &list_obj, i)?;
                    if ent.is_null() {
                        continue;
                    }
                    let ebb = if McEntity::is_instance(&mut env, &ent)? {
                        McEntity::bb(&mut env, &ent)?
                    } else {
                        McEntityAccess::get_bounding_box(&mut env, &ent)?
                    };
                    if ebb.is_null() {
                        continue;
                    }

                    if McAabb::min_x(&mut env, &ebb)? >= q_max_x { continue; }
                    if McAabb::max_x(&mut env, &ebb)? <= q_min_x { continue; }
                    if McAabb::min_z(&mut env, &ebb)? >= q_max_z { continue; }
                    if McAabb::max_z(&mut env, &ebb)? <= q_min_z { continue; }
                    if McAabb::min_y(&mut env, &ebb)? >= q_max_y { continue; }
                    if McAabb::max_y(&mut env, &ebb)? <= q_min_y { continue; }

                    let cont = McAbortableIterationConsumer::accept_mc26(&mut env, consumer, &ent)?;
                    if !cont.is_null() && McContinuation::should_abort(&mut env, &cont)? {
                        stats::record_collision();
                        return McContinuation::abort_val(&mut env);
                    }
                }

                stats::record_collision();
                McContinuation::continue_val(&mut env)
            })
        })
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
