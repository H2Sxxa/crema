//! SIMD-friendly light propagation over a whole heightmap column.
//!
//! Minecraft stores light in 16³ `DataLayer`s, but a light wave routinely crosses
//! section boundaries. Solving each section independently either misses that wave or
//! has to bounce every boundary voxel through the Java queue. This module solves the
//! complete `16 × height × 16` column in one fixed-point pass and leaves only the
//! outer chunk boundary for the vanilla queue.
//!
//! Layout is the vanilla section layout concatenated along Y:
//! `index = (y << 8) | (z << 4) | x`.

use std::cell::RefCell;

const COLUMN_AREA: usize = 256;
const MAX_LEVEL: u8 = 15;
const MAX_LEVEL_USIZE: usize = 15;
const X_PLUS_MASK: u64 = 0xFFFE_FFFE_FFFE_FFFE;
const X_MINUS_MASK: u64 = 0x7FFF_7FFF_7FFF_7FFF;

struct ColumnScratch {
    initial: Vec<u8>,
    work: Vec<u8>,
    open: Vec<u64>,
    reached: Vec<u64>,
    frontier: Vec<u64>,
    next: Vec<u64>,
    seed_top: Vec<u64>,
    sky_starts: Vec<u64>,
    seeds: [Vec<u32>; 16],
    buckets: [Vec<u32>; 16],
}

impl ColumnScratch {
    fn new() -> Self {
        Self {
            initial: Vec::new(),
            work: Vec::new(),
            open: Vec::new(),
            reached: Vec::new(),
            frontier: Vec::new(),
            next: Vec::new(),
            seed_top: Vec::new(),
            sky_starts: Vec::new(),
            seeds: std::array::from_fn(|_| Vec::with_capacity(256)),
            buckets: std::array::from_fn(|_| Vec::with_capacity(256)),
        }
    }
}

thread_local! {
    static COLUMN_SCRATCH: RefCell<ColumnScratch> = RefCell::new(ColumnScratch::new());
}

/// Propagates light through a complete `16 × height × 16` column.
///
/// `seed_existing` controls vanilla's increase-queue semantics:
/// - `false`: existing levels are a lower bound only; only emissions are new sources.
///   This is what `propagateLightSources` needs, because treating every existing level
///   as a source would make stale light survive the pending decrease pass.
/// - `true`: existing levels are fixed-point sources too, useful for direct callers and
///   differential tests.
///
/// Returns the number of voxels whose final level is greater than the input level.
pub fn propagate_column_simd(
    opacity: &[u8],
    emission: &[u8],
    levels: &mut [u8],
    seed_existing: bool,
) -> usize {
    propagate_column_impl(opacity, emission, levels, seed_existing, None)
}

/// Propagates sky light from a per-column `lowest_source_y` heightmap.
///
/// `extra_sources` carries only the non-heightmap seeds (normally cross-chunk
/// boundary light). Cells at or above `lowest_source_y` are promoted directly to
/// the level-15 frontier without materializing a full sky-source byte array.
pub fn propagate_sky_column_simd(
    opacity: &[u8],
    extra_sources: &[u8],
    levels: &mut [u8],
    lowest_sources: &[i32; 256],
    base_y: i32,
) -> usize {
    propagate_column_impl(
        opacity,
        extra_sources,
        levels,
        false,
        Some((lowest_sources, base_y)),
    )
}

fn propagate_column_impl(
    opacity: &[u8],
    emission: &[u8],
    levels: &mut [u8],
    seed_existing: bool,
    sky_sources: Option<(&[i32; 256], i32)>,
) -> usize {
    let total = levels.len();
    if total == 0 || total % COLUMN_AREA != 0 || opacity.len() < total || emission.len() < total {
        return 0;
    }
    let height = total / COLUMN_AREA;
    let words = (total + 63) >> 6;

    COLUMN_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.initial.resize(total, 0);
        scratch.work.resize(total, 0);
        scratch.open.resize(words, 0);
        scratch.reached.resize(words, 0);
        scratch.frontier.resize(words, 0);
        scratch.next.resize(words, 0);
        scratch.seed_top.resize(words, 0);
        scratch.sky_starts.resize(words, 0);
        scratch.initial[..total].copy_from_slice(levels);
        scratch.work[..total].fill(0);
        scratch.open[..words].fill(0);
        scratch.reached[..words].fill(0);
        scratch.frontier[..words].fill(0);
        scratch.next[..words].fill(0);
        scratch.seed_top[..words].fill(0);
        scratch.sky_starts[..words].fill(0);

        let binary = scan_binary_open(opacity, total, words, &mut scratch.open[..words]);
        let updates = if binary {
            solve_binary(
                emission,
                total,
                height,
                words,
                seed_existing,
                sky_sources,
                &mut scratch,
            )
        } else {
            solve_mixed(
                opacity,
                emission,
                total,
                height,
                seed_existing,
                sky_sources,
                &mut scratch,
            )
        };

        for idx in 0..total {
            let initial = scratch.initial[idx];
            let propagated = scratch.work[idx];
            let final_level = if seed_existing {
                propagated
            } else {
                propagated.max(initial)
            };
            levels[idx] = final_level;
        }
        updates
    })
}

/// Returns true when every non-opaque voxel has unit attenuation (`opacity <= 1`).
fn scan_binary_open(opacity: &[u8], total: usize, words: usize, open: &mut [u64]) -> bool {
    let mut binary = true;
    for idx in 0..total {
        let op = opacity[idx].min(MAX_LEVEL);
        if op >= MAX_LEVEL {
            continue;
        }
        if op > 1 {
            binary = false;
        }
        open[idx >> 6] |= 1u64 << (idx & 63);
    }
    binary && open.len() == words
}

fn solve_binary(
    emission: &[u8],
    total: usize,
    height: usize,
    words: usize,
    seed_existing: bool,
    sky_sources: Option<(&[i32; 256], i32)>,
    scratch: &mut ColumnScratch,
) -> usize {
    for bucket in scratch.seeds.iter_mut() {
        bucket.clear();
    }
    let mut seeded = false;
    if seed_existing {
        for idx in 0..total {
            let level = scratch.initial[idx];
            if level == MAX_LEVEL {
                set_bit(&mut scratch.seed_top, idx);
                seeded = true;
            } else if level > 0 {
                scratch.seeds[level as usize].push(idx as u32);
                seeded = true;
            }
        }
    }
    for idx in 0..total {
        let level = emission[idx].min(MAX_LEVEL);
        if level == MAX_LEVEL {
            set_bit(&mut scratch.seed_top, idx);
            seeded = true;
        } else if level > 0 {
            scratch.seeds[level as usize].push(idx as u32);
            seeded = true;
        }
    }
    if let Some((lowest_sources, base_y)) = sky_sources {
        fill_sky_start_bits(scratch, lowest_sources, base_y, height);
        let mut active = [0u64; 4];
        for y in 0..height {
            let row = y << 2;
            for word in 0..4 {
                active[word] |= scratch.sky_starts[row + word];
                scratch.seed_top[row + word] |= active[word];
                if active[word] != 0 {
                    seeded = true;
                }
            }
        }
    }
    if !seeded {
        return 0;
    }

    for level in (1..=MAX_LEVEL_USIZE).rev() {
        if level == MAX_LEVEL_USIZE {
            scratch.next[..words].copy_from_slice(&scratch.seed_top[..words]);
        } else {
            dilate(scratch, height, words);
            for &raw_idx in &scratch.seeds[level] {
                let idx = raw_idx as usize;
                if test_bit(&scratch.reached, idx) {
                    continue;
                }
                set_bit(&mut scratch.next, idx);
            }
        }

        scratch.reached[..words]
            .iter_mut()
            .zip(scratch.next[..words].iter())
            .for_each(|(r, &n)| *r |= n);
        assign_levels(
            &scratch.next[..words],
            total,
            level as u8,
            &mut scratch.work,
        );

        std::mem::swap(&mut scratch.frontier, &mut scratch.next);
    }

    let mut updates = 0usize;
    for idx in 0..total {
        let initial = scratch.initial[idx];
        let final_level = if seed_existing {
            scratch.work[idx]
        } else {
            scratch.work[idx].max(initial)
        };
        scratch.work[idx] = final_level;
        updates += usize::from(final_level > initial);
    }
    updates
}

fn solve_mixed(
    opacity: &[u8],
    emission: &[u8],
    total: usize,
    height: usize,
    seed_existing: bool,
    sky_sources: Option<(&[i32; 256], i32)>,
    scratch: &mut ColumnScratch,
) -> usize {
    for bucket in scratch.buckets.iter_mut() {
        bucket.clear();
    }
    let mut seeded = false;
    if seed_existing {
        for idx in 0..total {
            let level = scratch.initial[idx];
            if level > 0 {
                seed_mixed(scratch, idx, level);
                seeded = true;
            }
        }
    }
    for idx in 0..total {
        let level = emission[idx].min(MAX_LEVEL);
        if level > 0 {
            seed_mixed(scratch, idx, level);
            seeded = true;
        }
    }
    if let Some((lowest_sources, base_y)) = sky_sources {
        fill_sky_start_bits(scratch, lowest_sources, base_y, height);
        let mut active = [0u64; 4];
        for y in 0..height {
            let row = y << 2;
            for word in 0..4 {
                active[word] |= scratch.sky_starts[row + word];
                if active[word] == 0 {
                    continue;
                }
                scratch.seed_top[row + word] |= active[word];
                seeded = true;
                let mut bits = active[word];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = (y << 8) | (word << 6) | bit;
                    scratch.work[idx] = MAX_LEVEL;
                }
            }
        }
    }
    if !seeded {
        return 0;
    }

    for level in (2..=MAX_LEVEL_USIZE).rev() {
        if level == MAX_LEVEL_USIZE {
            for word_idx in 0..scratch.seed_top.len() {
                let mut bits = scratch.seed_top[word_idx];
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = (word_idx << 6) | bit;
                    if idx < total {
                        relax_mixed_neighbors(idx, level, opacity, height, scratch);
                    }
                }
            }
        } else {
            let mut cursor = 0usize;
            while cursor < scratch.buckets[level].len() {
                let raw_idx = scratch.buckets[level][cursor];
                cursor += 1;
                let idx = raw_idx as usize;
                if scratch.work[idx] != level as u8 {
                    continue;
                }
                relax_mixed_neighbors(idx, level, opacity, height, scratch);
            }
        }
    }

    let mut updates = 0usize;
    for idx in 0..total {
        let initial = scratch.initial[idx];
        let final_level = if seed_existing {
            scratch.work[idx]
        } else {
            scratch.work[idx].max(initial)
        };
        scratch.work[idx] = final_level;
        updates += usize::from(final_level > initial);
    }
    updates
}

/// Level-15 seeds skip the bucket queue: they are already the maximum level, so a
/// dense bitset is lossless and avoids one `Vec<u32>` push per full-sky voxel.
fn seed_mixed(scratch: &mut ColumnScratch, idx: usize, level: u8) {
    if level <= scratch.work[idx] {
        return;
    }
    scratch.work[idx] = level;
    if level == MAX_LEVEL {
        set_bit(&mut scratch.seed_top, idx);
    } else {
        scratch.buckets[level as usize].push(idx as u32);
    }
}

fn sky_source_start(lowest_source_y: i32, base_y: i32, height: usize) -> usize {
    if lowest_source_y == i32::MIN {
        return 0;
    }
    let delta = lowest_source_y.saturating_sub(base_y);
    if delta <= 0 {
        0
    } else {
        (delta as usize).min(height)
    }
}

fn fill_sky_start_bits(
    scratch: &mut ColumnScratch,
    lowest_sources: &[i32; 256],
    base_y: i32,
    height: usize,
) {
    for col in 0..256usize {
        let start_y = sky_source_start(lowest_sources[col], base_y, height);
        if start_y < height {
            set_bit(&mut scratch.sky_starts, (start_y << 8) | col);
        }
    }
}

fn relax_mixed_neighbors(
    idx: usize,
    level: usize,
    opacity: &[u8],
    height: usize,
    scratch: &mut ColumnScratch,
) {
    let x = idx & 15;
    let z = (idx >> 4) & 15;
    let y = idx >> 8;
    if x > 0 {
        relax_mixed(idx - 1, level, opacity, scratch);
    }
    if x < 15 {
        relax_mixed(idx + 1, level, opacity, scratch);
    }
    if z > 0 {
        relax_mixed(idx - 16, level, opacity, scratch);
    }
    if z < 15 {
        relax_mixed(idx + 16, level, opacity, scratch);
    }
    if y > 0 {
        relax_mixed(idx - 256, level, opacity, scratch);
    }
    if y + 1 < height {
        relax_mixed(idx + 256, level, opacity, scratch);
    }
}

fn relax_mixed(neighbor: usize, from_level: usize, opacity: &[u8], scratch: &mut ColumnScratch) {
    let attenuation = opacity[neighbor].max(1) as usize;
    if from_level <= attenuation {
        return;
    }
    let next_level = from_level - attenuation;
    if next_level > scratch.work[neighbor] as usize {
        scratch.work[neighbor] = next_level as u8;
        if next_level >= 2 {
            scratch.buckets[next_level].push(neighbor as u32);
        }
    }
}

fn dilate(scratch: &mut ColumnScratch, height: usize, words: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPUID check verified AVX2 support, and `words == height * 4`.
        unsafe {
            dilate_frontier_avx2(
                &scratch.frontier[..words],
                &mut scratch.next[..words],
                &scratch.open[..words],
                &scratch.reached[..words],
                height,
            );
        }
        return;
    }
    dilate_frontier_scalar(
        &scratch.frontier[..words],
        &mut scratch.next[..words],
        &scratch.open[..words],
        &scratch.reached[..words],
        height,
    );
}

fn test_bit(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] >> (idx & 63)) & 1 != 0
}

fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

fn assign_levels(words: &[u64], total: usize, level: u8, out: &mut [u8]) {
    for (word_idx, &word) in words.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let idx = (word_idx << 6) | bit;
            if idx < total {
                out[idx] = level;
            }
            bits &= bits - 1;
        }
    }
}

fn dilate_frontier_scalar(
    src: &[u64],
    dst: &mut [u64],
    open: &[u64],
    reached: &[u64],
    height: usize,
) {
    for y in 0..height {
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
            let above = (y - 1) << 2;
            d0 |= src[above];
            d1 |= src[above + 1];
            d2 |= src[above + 2];
            d3 |= src[above + 3];
        }
        if y + 1 < height {
            let below = (y + 1) << 2;
            d0 |= src[below];
            d1 |= src[below + 1];
            d2 |= src[below + 2];
            d3 |= src[below + 3];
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
    src: &[u64],
    dst: &mut [u64],
    open: &[u64],
    reached: &[u64],
    height: usize,
) {
    use std::arch::x86_64::*;

    unsafe {
        let src_ptr = src.as_ptr().cast::<__m256i>();
        let dst_ptr = dst.as_mut_ptr().cast::<__m256i>();
        let open_ptr = open.as_ptr().cast::<__m256i>();
        let reached_ptr = reached.as_ptr().cast::<__m256i>();
        let xp = _mm256_set1_epi16(0xFFFEu16 as i16);
        let xm = _mm256_set1_epi16(0x7FFFu16 as i16);
        let zp_mask = _mm256_set_epi64x(-1, -1, -1, 0);
        let zm_mask = _mm256_set_epi64x(0, -1, -1, -1);

        for y in 0..height {
            let s = _mm256_loadu_si256(src_ptr.add(y));
            let xp_v = _mm256_and_si256(_mm256_slli_epi16(s, 1), xp);
            let xm_v = _mm256_and_si256(_mm256_srli_epi16(s, 1), xm);

            let zp_c = _mm256_permute4x64_epi64(_mm256_srli_epi64(s, 48), 0x90);
            let zp_v = _mm256_or_si256(_mm256_slli_epi64(s, 16), _mm256_and_si256(zp_c, zp_mask));

            let zm_c = _mm256_permute4x64_epi64(_mm256_slli_epi64(s, 48), 0xF9);
            let zm_v = _mm256_or_si256(_mm256_srli_epi64(s, 16), _mm256_and_si256(zm_c, zm_mask));

            let mut d = _mm256_or_si256(_mm256_or_si256(xp_v, xm_v), _mm256_or_si256(zp_v, zm_v));
            if y > 0 {
                d = _mm256_or_si256(d, _mm256_loadu_si256(src_ptr.add(y - 1)));
            }
            if y + 1 < height {
                d = _mm256_or_si256(d, _mm256_loadu_si256(src_ptr.add(y + 1)));
            }

            let o = _mm256_loadu_si256(open_ptr.add(y));
            let r = _mm256_loadu_si256(reached_ptr.add(y));
            let out = _mm256_andnot_si256(r, _mm256_and_si256(d, o));
            _mm256_storeu_si256(dst_ptr.add(y), out);
        }
    }
}
