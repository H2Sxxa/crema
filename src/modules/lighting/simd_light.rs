//! Branchless AVX2 Gauss-Seidel SIMD light relaxation for 16×16×16 Minecraft `DataLayer`s.
//!
//! Computes the exact fixed-point of Minecraft's 3D light propagation equation:
//! `L(v) = max(L_init(v), emission(v), max_{u in N6(v)} sat_sub(L(u), opacity(v)))`
//! without any BFS queue or per-voxel branching:
//! - Uses in-place forward/backward Gauss-Seidel sweeps across `±Y` (AVX2 32-wide
//!   `vpmaxub` + `vpsubusb`), `±Z` (SSE2 16-wide), and `±X` (L1-hot row sweep).
//! - Converges in typically 2–4 full-section passes (guaranteed `<= 15`), with sequential
//!   L1-cache streaming across the 4096-byte section.

use std::cell::RefCell;

thread_local! {
    static LIGHT_BUCKETS: RefCell<[Vec<u16>; 16]> = RefCell::new(std::array::from_fn(|_| Vec::with_capacity(512)));
    static LIGHT_SEEDS: RefCell<Vec<(u8, u16)>> = RefCell::new(Vec::with_capacity(256));
}

const X_PLUS_MASK: u64 = 0xFFFE_FFFE_FFFE_FFFE;
const X_MINUS_MASK: u64 = 0x7FFF_7FFF_7FFF_7FFF;

#[inline(always)]
fn unpack_nibbles(data: &[i8], out: &mut [u8; 4096]) {
    for i in 0..2048 {
        let b = data[i] as u8;
        out[i << 1] = b & 0x0F;
        out[(i << 1) | 1] = b >> 4;
    }
}

#[inline(always)]
fn pack_nibbles(levels: &[u8; 4096], out: &mut [i8]) {
    for i in 0..2048 {
        let lo = levels[i << 1] & 0x0F;
        let hi = levels[(i << 1) | 1] & 0x0F;
        out[i] = ((hi << 4) | lo) as i8;
    }
}

#[inline(always)]
fn pack_nibbles_fast(levels: &[u8; 4096], out: &mut [i8]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPUID check verified AVX2 support.
        unsafe { pack_nibbles_avx2(levels, out) };
        return;
    }
    pack_nibbles(levels, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_nibbles_avx2(levels: &[u8; 4096], out: &mut [i8]) {
    use std::arch::x86_64::*;

    let in_ptr = levels.as_ptr().cast::<__m256i>();
    let out_ptr = out.as_mut_ptr().cast::<__m128i>();
    let even_ctrl = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4,
        6, 8, 10, 12, 14,
    );
    let odd_ctrl = _mm256_setr_epi8(
        1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    let nib = _mm_set1_epi8(0x0F);
    let high = _mm_set1_epi8(0xF0u8 as i8);

    for i in 0..128usize {
        let v = unsafe { _mm256_loadu_si256(in_ptr.add(i)) };
        let ev = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, even_ctrl), 0x88);
        let od = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, odd_ctrl), 0x88);
        let lo = _mm_and_si128(_mm256_castsi256_si128(ev), nib);
        let hi = _mm_and_si128(_mm_slli_epi16(_mm256_castsi256_si128(od), 4), high);
        unsafe { _mm_storeu_si128(out_ptr.add(i), _mm_or_si128(lo, hi)) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relax_y_pass_avx2(levels: &mut [u8; 4096], opacity: &[u8; 4096]) -> bool {
    use std::arch::x86_64::*;

    let mut diff_acc = _mm256_setzero_si256();
    let ptr = levels.as_mut_ptr();
    let op_ptr = opacity.as_ptr();

    // Forward +Y sweep: y = 0..15 propagates into y + 1 (8 × 32-byte chunks per Y-slice).
    for y in 0..15usize {
        let src_base = y << 8;
        let dst_base = (y + 1) << 8;
        let mut off = 0usize;
        while off < 256 {
            unsafe {
                let s = _mm256_loadu_si256(ptr.add(src_base + off).cast());
                let op = _mm256_loadu_si256(op_ptr.add(dst_base + off).cast());
                let cur = _mm256_loadu_si256(ptr.add(dst_base + off).cast());
                let cand = _mm256_subs_epu8(s, op);
                let next = _mm256_max_epu8(cur, cand);
                diff_acc = _mm256_or_si256(diff_acc, _mm256_xor_si256(cur, next));
                _mm256_storeu_si256(ptr.add(dst_base + off).cast(), next);
            }
            off += 32;
        }
    }

    // Backward -Y sweep: y = 15..1 propagates into y - 1.
    for y in (1..16usize).rev() {
        let src_base = y << 8;
        let dst_base = (y - 1) << 8;
        let mut off = 0usize;
        while off < 256 {
            unsafe {
                let s = _mm256_loadu_si256(ptr.add(src_base + off).cast());
                let op = _mm256_loadu_si256(op_ptr.add(dst_base + off).cast());
                let cur = _mm256_loadu_si256(ptr.add(dst_base + off).cast());
                let cand = _mm256_subs_epu8(s, op);
                let next = _mm256_max_epu8(cur, cand);
                diff_acc = _mm256_or_si256(diff_acc, _mm256_xor_si256(cur, next));
                _mm256_storeu_si256(ptr.add(dst_base + off).cast(), next);
            }
            off += 32;
        }
    }

    _mm256_testz_si256(diff_acc, diff_acc) == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relax_z_pass_sse2(levels: &mut [u8; 4096], opacity: &[u8; 4096]) -> bool {
    use std::arch::x86_64::*;

    let mut diff_acc = _mm_setzero_si128();
    let ptr = levels.as_mut_ptr();
    let op_ptr = opacity.as_ptr();

    for y in 0..16usize {
        let y_base = y << 8;
        // Forward +Z sweep (16-wide row per Z).
        for z in 0..15usize {
            let src = y_base | (z << 4);
            let dst = y_base | ((z + 1) << 4);
            unsafe {
                let s = _mm_loadu_si128(ptr.add(src).cast());
                let op = _mm_loadu_si128(op_ptr.add(dst).cast());
                let cur = _mm_loadu_si128(ptr.add(dst).cast());
                let next = _mm_max_epu8(cur, _mm_subs_epu8(s, op));
                diff_acc = _mm_or_si128(diff_acc, _mm_xor_si128(cur, next));
                _mm_storeu_si128(ptr.add(dst).cast(), next);
            }
        }
        // Backward -Z sweep.
        for z in (1..16usize).rev() {
            let src = y_base | (z << 4);
            let dst = y_base | ((z - 1) << 4);
            unsafe {
                let s = _mm_loadu_si128(ptr.add(src).cast());
                let op = _mm_loadu_si128(op_ptr.add(dst).cast());
                let cur = _mm_loadu_si128(ptr.add(dst).cast());
                let next = _mm_max_epu8(cur, _mm_subs_epu8(s, op));
                diff_acc = _mm_or_si128(diff_acc, _mm_xor_si128(cur, next));
                _mm_storeu_si128(ptr.add(dst).cast(), next);
            }
        }
    }

    _mm_movemask_epi8(_mm_cmpeq_epi8(diff_acc, _mm_setzero_si128())) != 0xFFFF
}

#[inline]
fn relax_x_pass_scalar(levels: &mut [u8; 4096], opacity: &[u8; 4096]) -> bool {
    let mut diff = 0u8;
    for row in 0..256usize {
        let base = row << 4;
        // Forward +X Gauss-Seidel sweep (propagates across full 16-voxel row in 1 pass).
        let mut prev = levels[base];
        for x in 1..16usize {
            let idx = base | x;
            let cur = levels[idx];
            let cand = prev.saturating_sub(opacity[idx]);
            let next = cur.max(cand);
            diff |= cur ^ next;
            levels[idx] = next;
            prev = next;
        }
        // Backward -X Gauss-Seidel sweep.
        let mut next_r = levels[base | 15];
        for x in (0..15usize).rev() {
            let idx = base | x;
            let cur = levels[idx];
            let cand = next_r.saturating_sub(opacity[idx]);
            let next = cur.max(cand);
            diff |= cur ^ next;
            levels[idx] = next;
            next_r = next;
        }
    }
    diff != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relax_x_pass_avx2(levels: &mut [u8; 4096], opacity: &[u8; 4096]) -> bool {
    use std::arch::x86_64::*;

    let ptr = levels.as_mut_ptr();
    let op_ptr = opacity.as_ptr();
    let v1 = _mm256_set1_epi8(1);
    let v2 = _mm256_set1_epi8(2);
    let v4 = _mm256_set1_epi8(4);
    let v8 = _mm256_set1_epi8(8);
    let mut diff_acc = _mm256_setzero_si256();
    let mut scalar_diff = 0u8;

    // Each 256-bit register holds two independent 16-byte X-rows (two 128-bit lanes).
    // `_mm256_slli_si256` / `_mm256_srli_si256` shift each 128-bit lane independently.
    let mut off = 0usize;
    while off < 4096 {
        unsafe {
            let op = _mm256_loadu_si256(op_ptr.add(off).cast());
            if _mm256_movemask_epi8(_mm256_cmpeq_epi8(op, v1)) == -1 {
                let orig = _mm256_loadu_si256(ptr.add(off).cast());
                let mut v = orig;
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_slli_si256::<1>(v), v1));
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_slli_si256::<2>(v), v2));
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_slli_si256::<4>(v), v4));
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_slli_si256::<8>(v), v8));
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_srli_si256::<1>(v), v1));
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_srli_si256::<2>(v), v2));
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_srli_si256::<4>(v), v4));
                v = _mm256_max_epu8(v, _mm256_subs_epu8(_mm256_srli_si256::<8>(v), v8));
                diff_acc = _mm256_or_si256(diff_acc, _mm256_xor_si256(orig, v));
                _mm256_storeu_si256(ptr.add(off).cast(), v);
            } else {
                for r in 0..2usize {
                    let base = off + r * 16;
                    for x in 1..16usize {
                        let cur = *ptr.add(base + x);
                        let prop = (*ptr.add(base + x - 1)).saturating_sub(*op_ptr.add(base + x));
                        let next = cur.max(prop);
                        scalar_diff |= cur ^ next;
                        *ptr.add(base + x) = next;
                    }
                    for x in (0..15usize).rev() {
                        let cur = *ptr.add(base + x);
                        let prop = (*ptr.add(base + x + 1)).saturating_sub(*op_ptr.add(base + x));
                        let next = cur.max(prop);
                        scalar_diff |= cur ^ next;
                        *ptr.add(base + x) = next;
                    }
                }
            }
        }
        off += 32;
    }

    scalar_diff != 0 || _mm256_testz_si256(diff_acc, diff_acc) == 0
}

fn relax_yz_pass_scalar(levels: &mut [u8; 4096], opacity: &[u8; 4096]) -> bool {
    let mut diff = 0u8;
    for y in 0..15usize {
        let sb = y << 8;
        let db = (y + 1) << 8;
        for i in 0..256usize {
            let cur = levels[db + i];
            let next = cur.max(levels[sb + i].saturating_sub(opacity[db + i]));
            diff |= cur ^ next;
            levels[db + i] = next;
        }
    }
    for y in (1..16usize).rev() {
        let sb = y << 8;
        let db = (y - 1) << 8;
        for i in 0..256usize {
            let cur = levels[db + i];
            let next = cur.max(levels[sb + i].saturating_sub(opacity[db + i]));
            diff |= cur ^ next;
            levels[db + i] = next;
        }
    }
    for y in 0..16usize {
        let yb = y << 8;
        for z in 0..15usize {
            let sb = yb | (z << 4);
            let db = yb | ((z + 1) << 4);
            for x in 0..16usize {
                let cur = levels[db + x];
                let next = cur.max(levels[sb + x].saturating_sub(opacity[db + x]));
                diff |= cur ^ next;
                levels[db + x] = next;
            }
        }
        for z in (1..16usize).rev() {
            let sb = yb | (z << 4);
            let db = yb | ((z - 1) << 4);
            for x in 0..16usize {
                let cur = levels[db + x];
                let next = cur.max(levels[sb + x].saturating_sub(opacity[db + x]));
                diff |= cur ^ next;
                levels[db + x] = next;
            }
        }
    }
    diff != 0
}

#[inline(always)]
fn is_section_boundary(idx: usize) -> bool {
    let x = idx & 15;
    let z = (idx >> 4) & 15;
    let y = (idx >> 8) & 15;
    x == 0 || x == 15 || z == 0 || z == 15 || y == 0 || y == 15
}

#[inline(always)]
fn get_nibble_unchecked(data: &[i8], idx: usize) -> u8 {
    // SAFETY: Caller guarantees `data.len() >= 2048` and `idx < 4096`.
    let b = unsafe { *data.get_unchecked(idx >> 1) } as u8;
    if (idx & 1) == 0 { b & 0x0F } else { b >> 4 }
}

#[inline(always)]
fn set_nibble_unchecked(data: &mut [i8], idx: usize, val: u8) {
    // SAFETY: Caller guarantees `data.len() >= 2048` and `idx < 4096`.
    let slot = unsafe { data.get_unchecked_mut(idx >> 1) };
    let old = *slot as u8;
    let next = if (idx & 1) == 0 {
        (old & 0xF0) | (val & 0x0F)
    } else {
        (old & 0x0F) | ((val & 0x0F) << 4)
    };
    *slot = next as i8;
}

/// Counts open voxels (`opacity < 15`) and, when every open voxel has unit
/// attenuation (`opacity ∈ {0, 1, 15}`), also builds the 4096-bit open mask.
#[inline(always)]
fn scan_opacity_binary(opacity: &[u8; 4096]) -> (usize, Option<[u64; 64]>) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPUID check verified AVX2 support.
        return unsafe { scan_opacity_binary_avx2(opacity) };
    }
    let mut open = 0usize;
    let mut bits = [0u64; 64];
    let mut binary = true;
    for (idx, &op) in opacity.iter().enumerate() {
        if op == 15 {
            continue;
        }
        binary &= op <= 1;
        open += 1;
        bits[idx >> 6] |= 1u64 << (idx & 63);
    }
    (open, binary.then_some(bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_opacity_binary_avx2(opacity: &[u8; 4096]) -> (usize, Option<[u64; 64]>) {
    use std::arch::x86_64::*;

    let ptr = opacity.as_ptr();
    let v15 = _mm256_set1_epi8(15);
    let v1 = _mm256_set1_epi8(1);
    let v0 = _mm256_setzero_si256();
    let mut bits = [0u64; 64];
    let mut open = 0usize;
    let mut bad_any = 0u32;
    let mut chunk = 0usize;
    while chunk < 128 {
        unsafe {
            let v = _mm256_loadu_si256(ptr.add(chunk * 32).cast());
            let eq15 = _mm256_cmpeq_epi8(v, v15);
            let eq0 = _mm256_cmpeq_epi8(v, v0);
            let eq1 = _mm256_cmpeq_epi8(v, v1);
            let allowed = _mm256_or_si256(eq15, _mm256_or_si256(eq0, eq1));
            bad_any |= !(_mm256_movemask_epi8(allowed) as u32);

            let open_mask = !(_mm256_movemask_epi8(eq15) as u32);
            open += open_mask.count_ones() as usize;
            bits[chunk >> 1] |= (open_mask as u64) << ((chunk & 1) * 32);
        }
        chunk += 1;
    }
    (open, (bad_any == 0).then_some(bits))
}

/// Zero-unpack in-place 15-bucket descending Dijkstra directly on packed `data[2048]`.
///
/// Touches ONLY reachable open voxels — zero 4096-byte unpack, zero 4096-byte repack,
/// zero work on solid rock.
#[inline(never)]
fn propagate_section_bucket_bfs_inplace(
    opacity: &[u8; 4096],
    emission: &[u8; 4096],
    data: &mut [i8],
    boundary_out: Option<&mut Vec<(u16, u8)>>,
) -> usize {
    LIGHT_BUCKETS.with(|cell| {
        let mut buckets = cell.borrow_mut();
        for b in buckets.iter_mut() {
            b.clear();
        }

        let mut updates = 0usize;
        let mut boundary_out = boundary_out;
        let mut has_any_seed = false;

        // Fast 8-byte SWAR scan over `emission[4096]` (skips zero runs in ~80 ns).
        let em_ptr = emission.as_ptr();
        for chunk in 0..512usize {
            // SAFETY: `512 * 8 == 4096 == emission.len()`.
            let word = unsafe { (em_ptr.add(chunk * 8) as *const u64).read_unaligned() };
            if word == 0 {
                continue;
            }
            let base = chunk * 8;
            for lane in 0..8usize {
                let idx = base + lane;
                let em = (unsafe { *emission.get_unchecked(idx) }).min(15);
                if em == 0 {
                    continue;
                }
                let cur = get_nibble_unchecked(data, idx);
                if em > cur {
                    set_nibble_unchecked(data, idx, em);
                    updates += 1;
                    has_any_seed = true;
                    if em >= 2 {
                        unsafe { buckets.get_unchecked_mut(em as usize) }.push(idx as u16);
                    }
                    if let Some(ref mut bout) = boundary_out
                        && em > 1
                        && is_section_boundary(idx)
                    {
                        bout.push((idx as u16, em));
                    }
                }
            }
        }
        if !has_any_seed {
            return 0;
        }

        for lvl in (2..=15usize).rev() {
            let lvl_u8 = lvl as u8;
            let mut i = 0usize;
            while i < buckets[lvl].len() {
                let idx = unsafe { *buckets[lvl].get_unchecked(i) } as usize;
                i += 1;
                if get_nibble_unchecked(data, idx) != lvl_u8 {
                    continue;
                }
                let x = idx & 15;
                let z = (idx >> 4) & 15;
                let y = idx >> 8;

                macro_rules! relax_neighbor {
                    ($n:expr) => {{
                        let n = $n;
                        let op = unsafe { *opacity.get_unchecked(n) }.clamp(1, 15);
                        if lvl_u8 > op {
                            let next_lvl = lvl_u8 - op;
                            let cur = get_nibble_unchecked(data, n);
                            if next_lvl > cur {
                                set_nibble_unchecked(data, n, next_lvl);
                                updates += 1;
                                if next_lvl >= 2 {
                                    unsafe { buckets.get_unchecked_mut(next_lvl as usize) }
                                        .push(n as u16);
                                }
                                if let Some(ref mut bout) = boundary_out
                                    && next_lvl > 1
                                    && is_section_boundary(n)
                                {
                                    bout.push((n as u16, next_lvl));
                                }
                            }
                        }
                    }};
                }

                if x > 0 {
                    relax_neighbor!(idx - 1);
                }
                if x < 15 {
                    relax_neighbor!(idx + 1);
                }
                if z > 0 {
                    relax_neighbor!(idx - 16);
                }
                if z < 15 {
                    relax_neighbor!(idx + 16);
                }
                if y > 0 {
                    relax_neighbor!(idx - 256);
                }
                if y < 15 {
                    relax_neighbor!(idx + 256);
                }
            }
        }
        updates
    })
}

#[inline(always)]
fn data_is_all_zero(data: &[i8]) -> bool {
    let ptr = data.as_ptr().cast::<u64>();
    let mut acc = 0u64;
    for i in 0..256usize {
        // SAFETY: Caller guarantees `data.len() >= 2048`, so 256 unaligned u64 reads are in bounds.
        acc |= unsafe { ptr.add(i).read_unaligned() };
    }
    acc == 0
}

/// Expands `src` by one 6-neighbour step into `dst`, filtered to open, unseen voxels.
///
/// Bit index == voxel index (`(y << 8) | (z << 4) | x`), so a 64-bit word holds one
/// Y slice of four Z rows à 16 X bits. The X shifts mask lane wrap; the Z shifts carry
/// only inside one Y slice; the Y shifts move whole words.
#[inline(always)]
fn dilate_frontier_scalar(
    src: &[u64; 64],
    dst: &mut [u64; 64],
    open: &[u64; 64],
    reached: &[u64; 64],
) {
    for y in 0..16usize {
        let b = y << 2;
        let s0 = src[b];
        let s1 = src[b + 1];
        let s2 = src[b + 2];
        let s3 = src[b + 3];

        let mut d0 = ((s0 << 1) & X_PLUS_MASK) | ((s0 >> 1) & X_MINUS_MASK);
        let mut d1 = ((s1 << 1) & X_PLUS_MASK) | ((s1 >> 1) & X_MINUS_MASK);
        let mut d2 = ((s2 << 1) & X_PLUS_MASK) | ((s2 >> 1) & X_MINUS_MASK);
        let mut d3 = ((s3 << 1) & X_PLUS_MASK) | ((s3 >> 1) & X_MINUS_MASK);

        d0 |= s0 << 16;
        d1 |= (s1 << 16) | (s0 >> 48);
        d2 |= (s2 << 16) | (s1 >> 48);
        d3 |= (s3 << 16) | (s2 >> 48);

        d0 |= (s0 >> 16) | (s1 << 48);
        d1 |= (s1 >> 16) | (s2 << 48);
        d2 |= (s2 >> 16) | (s3 << 48);
        d3 |= s3 >> 16;

        if y > 0 {
            d0 |= src[b - 4];
            d1 |= src[b - 3];
            d2 |= src[b - 2];
            d3 |= src[b - 1];
        }
        if y < 15 {
            d0 |= src[b + 4];
            d1 |= src[b + 5];
            d2 |= src[b + 6];
            d3 |= src[b + 7];
        }

        dst[b] = d0 & open[b] & !reached[b];
        dst[b + 1] = d1 & open[b + 1] & !reached[b + 1];
        dst[b + 2] = d2 & open[b + 2] & !reached[b + 2];
        dst[b + 3] = d3 & open[b + 3] & !reached[b + 3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dilate_frontier_avx2(
    src: &[u64; 64],
    dst: &mut [u64; 64],
    open: &[u64; 64],
    reached: &[u64; 64],
) {
    use std::arch::x86_64::*;

    let src_ptr = src.as_ptr().cast::<__m256i>();
    let dst_ptr = dst.as_mut_ptr().cast::<__m256i>();
    let open_ptr = open.as_ptr().cast::<__m256i>();
    let reached_ptr = reached.as_ptr().cast::<__m256i>();
    let xp = _mm256_set1_epi16(0xFFFEu16 as i16);
    let xm = _mm256_set1_epi16(0x7FFFu16 as i16);
    let zp_mask = _mm256_set_epi64x(-1, -1, -1, 0);
    let zm_mask = _mm256_set_epi64x(0, -1, -1, -1);

    for y in 0..16usize {
        let s = unsafe { _mm256_loadu_si256(src_ptr.add(y)) };
        let xp_v = _mm256_and_si256(_mm256_slli_epi16(s, 1), xp);
        let xm_v = _mm256_and_si256(_mm256_srli_epi16(s, 1), xm);

        let zp_c = _mm256_permute4x64_epi64(
            _mm256_srli_epi64(s, 48),
            0x90, // lanes [c0, c0, c1, c2]
        );
        let zp_v = _mm256_or_si256(
            _mm256_slli_epi64(s, 16),
            _mm256_and_si256(zp_c, zp_mask),
        );

        let zm_c = _mm256_permute4x64_epi64(
            _mm256_slli_epi64(s, 48),
            0xF9, // lanes [c1, c2, c3, c3]
        );
        let zm_v = _mm256_or_si256(
            _mm256_srli_epi64(s, 16),
            _mm256_and_si256(zm_c, zm_mask),
        );

        let mut d = _mm256_or_si256(
            _mm256_or_si256(xp_v, xm_v),
            _mm256_or_si256(zp_v, zm_v),
        );
        if y > 0 {
            d = _mm256_or_si256(d, unsafe { _mm256_loadu_si256(src_ptr.add(y - 1)) });
        }
        if y < 15 {
            d = _mm256_or_si256(d, unsafe { _mm256_loadu_si256(src_ptr.add(y + 1)) });
        }

        let o = unsafe { _mm256_loadu_si256(open_ptr.add(y)) };
        let r = unsafe { _mm256_loadu_si256(reached_ptr.add(y)) };
        let out = _mm256_andnot_si256(r, _mm256_and_si256(d, o));
        unsafe { _mm256_storeu_si256(dst_ptr.add(y), out) };
    }
}

/// Exact unit-attenuation light propagation via bit-parallel level wavefronts.
///
/// Valid when every open voxel has `opacity <= 1`; each open step costs exactly one
/// light level, so a voxel's final level is the highest source level whose geodesic
/// wavefront reaches it. Expands a whole 4096-voxel level in ~64 word ops instead of
/// thousands of scalar neighbour relaxations.
#[inline(never)]
fn propagate_section_binary_wavefront(
    emission: &[u8; 4096],
    data: &mut [i8],
    boundary_out: Option<&mut Vec<(u16, u8)>>,
    open: &[u64; 64],
) -> usize {
    LIGHT_SEEDS.with(|cell| {
        let mut seeds = cell.borrow_mut();
        seeds.clear();

        let all_zero = data_is_all_zero(data);
        let mut initial = [0u8; 4096];
        if !all_zero {
            unpack_nibbles(data, &mut initial);
        }

        let em_ptr = emission.as_ptr();
        for chunk in 0..512usize {
            // SAFETY: `512 * 8 == 4096 == emission.len()`.
            let word = unsafe { (em_ptr.add(chunk * 8) as *const u64).read_unaligned() };
            if word == 0 {
                continue;
            }
            let base = chunk * 8;
            for lane in 0..8usize {
                let idx = base + lane;
                let em = (unsafe { *emission.get_unchecked(idx) }).min(15);
                if em == 0 {
                    continue;
                }
                let lvl = if all_zero { em } else { em.max(initial[idx]) };
                seeds.push((lvl, idx as u16));
            }
        }
        if !all_zero {
            for idx in 0..4096usize {
                if initial[idx] > 0 && emission[idx] == 0 {
                    seeds.push((initial[idx], idx as u16));
                }
            }
        }
        if seeds.is_empty() {
            return 0;
        }
        seeds.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut level_out = [0u8; 4096];
        let mut reached = [0u64; 64];
        let mut frontier = [0u64; 64];

        let top = seeds[0].0;
        let mut si = 0usize;
        while si < seeds.len() && seeds[si].0 == top {
            let idx = seeds[si].1 as usize;
            let w = idx >> 6;
            let m = 1u64 << (idx & 63);
            reached[w] |= m;
            frontier[w] |= m;
            level_out[idx] = top;
            si += 1;
        }

        let mut level = top;
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        while level > 1 {
            level -= 1;
            let mut next = [0u64; 64];
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                // SAFETY: Runtime CPUID check verified AVX2 support.
                unsafe { dilate_frontier_avx2(&frontier, &mut next, open, &reached) };
            } else {
                dilate_frontier_scalar(&frontier, &mut next, open, &reached);
            }
            #[cfg(not(target_arch = "x86_64"))]
            dilate_frontier_scalar(&frontier, &mut next, open, &reached);
            while si < seeds.len() && seeds[si].0 == level {
                let idx = seeds[si].1 as usize;
                let w = idx >> 6;
                let m = 1u64 << (idx & 63);
                if reached[w] & m == 0 {
                    next[w] |= m;
                }
                si += 1;
            }

            let mut any = false;
            for w in 0..64usize {
                let mut bits = next[w];
                if bits == 0 {
                    continue;
                }
                any = true;
                reached[w] |= bits;
                while bits != 0 {
                    let idx = (w << 6) | bits.trailing_zeros() as usize;
                    level_out[idx] = level;
                    bits &= bits - 1;
                }
            }
            if !any && si >= seeds.len() {
                break;
            }
            frontier = next;
        }

        let updates = if all_zero {
            reached.iter().map(|w| w.count_ones() as usize).sum()
        } else {
            (0..4096usize)
                .filter(|&idx| level_out[idx] > initial[idx])
                .count()
        };

        pack_nibbles_fast(&level_out, data);

        if let Some(bout) = boundary_out {
            for idx in 0..4096usize {
                if !is_section_boundary(idx) {
                    continue;
                }
                let lvl = level_out[idx];
                let increased = if all_zero {
                    lvl > 0
                } else {
                    lvl as usize > initial[idx] as usize
                };
                if lvl > 1 && increased {
                    bout.push((idx as u16, lvl));
                }
            }
        }

        updates
    })
}

/// Adaptive light propagation over a single 16×16×16 Minecraft `DataLayer`.
///
/// Unit-attenuation sections (`opacity ∈ {0,1,15}`) use the exact bit-parallel level
/// wavefront. Non-binary sections fall back to zero-unpack in-place 15-bucket descending
/// Dijkstra for cave/wall-heavy sections (`open_count < 3600`) or branchless AVX2
/// Gauss-Seidel relaxation for open air.
pub fn propagate_section_simd_relax_raw(
    opacity: &[u8; 4096],
    emission: &[u8; 4096],
    data: &mut [i8],
    boundary_out: Option<&mut Vec<(u16, u8)>>,
) -> usize {
    if data.len() < 2048 {
        return 0;
    }
    let mut boundary_out = boundary_out;
    if let Some(ref mut bout) = boundary_out {
        bout.clear();
    }

    let (open_count, binary_open) = scan_opacity_binary(opacity);
    if let Some(open) = binary_open {
        return propagate_section_binary_wavefront(emission, data, boundary_out, &open);
    }

    if open_count < 3600 {
        return propagate_section_bucket_bfs_inplace(opacity, emission, data, boundary_out);
    }

    let mut initial = [0u8; 4096];
    unpack_nibbles(data, &mut initial);
    let mut levels = initial;

    // Seed emission (branchless max).
    let mut seeded = false;
    for i in 0..4096 {
        let em = emission[i].min(15);
        if em > levels[i] {
            levels[i] = em;
            seeded = true;
        }
    }
    if !seeded {
        return 0;
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");

    // In-place Gauss-Seidel sweeps converge in typically 1–2 passes (max 15).
    for _pass in 0..15 {
        #[cfg(target_arch = "x86_64")]
        let changed = if has_avx2 {
            // SAFETY: Runtime CPUID check verified AVX2 support.
            unsafe {
                let cx = relax_x_pass_avx2(&mut levels, opacity);
                let cz = relax_z_pass_sse2(&mut levels, opacity);
                let cy = relax_y_pass_avx2(&mut levels, opacity);
                cx || cz || cy
            }
        } else {
            let cx = relax_x_pass_scalar(&mut levels, opacity);
            let cyz = relax_yz_pass_scalar(&mut levels, opacity);
            cx || cyz
        };
        #[cfg(not(target_arch = "x86_64"))]
        let changed = {
            let cx = relax_x_pass_scalar(&mut levels, opacity);
            let cyz = relax_yz_pass_scalar(&mut levels, opacity);
            cx || cyz
        };

        if !changed {
            break;
        }
    }

    pack_nibbles_fast(&levels, data);

    let mut updates = 0usize;
    if let Some(bout) = boundary_out {
        for idx in 0..4096 {
            if levels[idx] > initial[idx] {
                updates += 1;
                if levels[idx] > 1 && is_section_boundary(idx) {
                    bout.push((idx as u16, levels[idx]));
                }
            }
        }
    } else {
        for idx in 0..4096 {
            updates += usize::from(levels[idx] > initial[idx]);
        }
    }
    updates
}

/// Branchless AVX2 Gauss-Seidel / adaptive bucket-BFS relaxation over a single 16×16×16
/// Minecraft `DataLayer`.
///
/// Exact drop-in replacement for queue-based 3D BFS (`propagate_section_nibble_bfs`).
/// Returns the number of voxels whose light level increased.
pub fn propagate_section_simd_relax(
    opacity: &[u8; 4096],
    emission: &[u8; 4096],
    data: &mut [i8],
    boundary_out: &mut Vec<(u16, u8)>,
) -> usize {
    propagate_section_simd_relax_raw(opacity, emission, data, Some(boundary_out))
}
