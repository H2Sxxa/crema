//! Spatial-hash + branchless AABB batch entity collision engine.
//!
//! Vanilla Minecraft entity cramming / push checks iterate over entity lists
//! with boxed `AABB` objects and repeated virtual dispatch, approaching $O(N^2)$
//! in dense mob farms. Crema packs entity bounds into flat off-heap arrays and
//! uses a zero-allocation counting-sort spatial grid to find all colliding
//! pairs in near-$O(N)$ time.

use std::cell::RefCell;

use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::buffer::{read_f64_ne, with_direct_bytes, with_direct_bytes_mut, write_i32_ne};
use crate::config::CremaModule;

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
#[mocha_native(class = "dev/crema/engine/CollisionNative")]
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
                Ok(pairs as i32)
            }
        })
    })
}
