use crate::modules::lighting::chunk::merge_neighbor_boundaries;
use crate::modules::lighting::column::{propagate_column_simd, propagate_sky_column_simd};
use crate::modules::lighting::simd_light::propagate_section_simd_relax;

fn reference_column(
    opacity: &[u8],
    emission: &[u8],
    initial: &[u8],
    seed_existing: bool,
) -> Vec<u8> {
    let total = initial.len();
    let height = total / 256;
    let mut work = vec![0u8; total];
    let mut buckets: [Vec<usize>; 16] = std::array::from_fn(|_| Vec::new());
    let push = |idx: usize, level: u8, work: &mut [u8], buckets: &mut [Vec<usize>; 16]| {
        if level > work[idx] {
            work[idx] = level;
            buckets[level as usize].push(idx);
        }
    };
    for idx in 0..total {
        if seed_existing {
            let level = initial[idx];
            if level > 0 {
                push(idx, level, &mut work, &mut buckets);
            }
        }
        let level = emission[idx].min(15);
        if level > 0 {
            push(idx, level, &mut work, &mut buckets);
        }
    }
    for level in (2..=15).rev() {
        let mut cursor = 0usize;
        while cursor < buckets[level].len() {
            let idx = buckets[level][cursor];
            cursor += 1;
            if work[idx] != level as u8 {
                continue;
            }
            let x = idx & 15;
            let z = (idx >> 4) & 15;
            let y = idx >> 8;
            let mut relax = |neighbor: usize| {
                let attenuation = opacity[neighbor].max(1) as usize;
                if level <= attenuation {
                    return;
                }
                let next = (level - attenuation) as u8;
                push(neighbor, next, &mut work, &mut buckets);
            };
            if x > 0 {
                relax(idx - 1);
            }
            if x < 15 {
                relax(idx + 1);
            }
            if z > 0 {
                relax(idx - 16);
            }
            if z < 15 {
                relax(idx + 16);
            }
            if y > 0 {
                relax(idx - 256);
            }
            if y + 1 < height {
                relax(idx + 256);
            }
        }
    }
    if !seed_existing {
        for idx in 0..total {
            work[idx] = work[idx].max(initial[idx]);
        }
    }
    work
}
#[test]
fn simd_light_relaxation_matches_manhattan_decay() {
    let opacity = [1u8; 4096];
    let mut emission = [0u8; 4096];
    emission[(8 << 8) | (8 << 4) | 8] = 15;
    let mut data = [0i8; 2048];
    let mut boundary = Vec::new();
    let updates = propagate_section_simd_relax(&opacity, &emission, &mut data, &mut boundary);
    assert!(updates > 1000);
    let get = |x: usize, y: usize, z: usize| -> u8 {
        let idx = (y << 8) | (z << 4) | x;
        let b = data[idx >> 1] as u8;
        if (idx & 1) == 0 {
            b & 0x0F
        } else {
            b >> 4
        }
    };
    assert_eq!(get(8, 8, 8), 15);
    assert_eq!(get(0, 8, 8), 7);
    assert_eq!(get(15, 8, 8), 8);
    assert_eq!(get(8, 0, 8), 7);
    assert_eq!(get(8, 15, 8), 8);
    assert_eq!(get(0, 0, 0), 0);
    assert!(!boundary.is_empty());
}

#[test]
fn column_simd_matches_bfs_across_sections_binary() {
    let height = 48usize;
    let total = height * 256;
    let mut opacity = vec![1u8; total];
    for z in 0..16usize {
        for x in 0..16usize {
            if !(7..=8).contains(&x) {
                opacity[(16 << 8) | (z << 4) | x] = 15;
            }
        }
    }
    let mut emission = vec![0u8; total];
    emission[(4 << 8) | (8 << 4) | 8] = 15;
    emission[(40 << 8) | (3 << 4) | 5] = 13;
    let initial = vec![0u8; total];
    let expected = reference_column(&opacity, &emission, &initial, false);
    let mut actual = initial.clone();
    propagate_column_simd(&opacity, &emission, &mut actual, false);
    assert_eq!(actual, expected);
}

#[test]
fn column_simd_matches_bfs_with_partial_opacity_and_existing_light() {
    let height = 32usize;
    let total = height * 256;
    let mut opacity = vec![1u8; total];
    let mut emission = vec![0u8; total];
    let mut initial = vec![0u8; total];
    let mut random = 0x9E37_79B9_7F4A_7C15u64;
    for idx in 0..total {
        random ^= random << 7;
        random ^= random >> 9;
        if random & 31 == 0 {
            opacity[idx] = (3 + (random % 11)) as u8;
        }
        if random & 511 == 0 {
            emission[idx] = (10 + (random % 6)) as u8;
        }
        if random & 127 == 0 {
            initial[idx] = (1 + (random % 6)) as u8;
        }
    }
    let expected = reference_column(&opacity, &emission, &initial, false);
    let mut actual = initial.clone();
    propagate_column_simd(&opacity, &emission, &mut actual, false);
    assert_eq!(actual, expected);
}

#[test]
fn column_simd_fixed_point_matches_bfs() {
    let height = 32usize;
    let total = height * 256;
    let mut opacity = vec![1u8; total];
    for idx in (0..total).step_by(37) {
        opacity[idx] = 4;
    }
    let mut emission = vec![0u8; total];
    emission[(3 << 8) | (2 << 4) | 2] = 15;
    let mut initial = vec![0u8; total];
    initial[(25 << 8) | (12 << 4) | 9] = 11;
    let expected = reference_column(&opacity, &emission, &initial, true);
    let mut actual = initial.clone();
    propagate_column_simd(&opacity, &emission, &mut actual, true);
    assert_eq!(actual, expected);
}

#[test]
fn column_simd_without_sources_preserves_existing_light() {
    let height = 48usize;
    let total = height * 256;
    let opacity = vec![1u8; total];
    let emission = vec![0u8; total];
    let expected: Vec<u8> = (0..total).map(|idx| ((idx / 257) % 16) as u8).collect();
    let mut actual = expected.clone();
    let updates = propagate_column_simd(&opacity, &emission, &mut actual, false);
    assert_eq!(updates, 0);
    assert_eq!(actual, expected);
}

#[test]
fn sky_heightmap_seeding_matches_materialized_sources() {
    let height = 32usize;
    let total = height * 256;
    let base_y = -64i32;
    for mixed in [false, true] {
        let mut opacity = vec![1u8; total];
        if mixed {
            for idx in (0..total).step_by(53) {
                opacity[idx] = 4;
            }
        }
        let mut lowest = [0i32; 256];
        for col in 0..256usize {
            lowest[col] = if col % 17 == 0 {
                i32::MIN
            } else {
                base_y + ((col * 13 + 7) % height) as i32
            };
        }
        let mut extra = vec![0u8; total];
        extra[(5 << 8) | 23] = 14;
        extra[(5 << 8) | (200 << 4) | 9] = 9;
        extra[(30 << 8) | 17] = 13;

        let mut materialized = vec![0u8; total];
        for y in 0..height {
            let world_y = base_y + y as i32;
            for col in 0..256usize {
                if lowest[col] == i32::MIN || world_y >= lowest[col] {
                    materialized[(y << 8) | col] = 15;
                }
            }
        }
        for idx in 0..total {
            materialized[idx] = materialized[idx].max(extra[idx]);
        }

        let initial = vec![0u8; total];
        let expected = reference_column(&opacity, &materialized, &initial, false);
        let mut actual = initial;
        propagate_sky_column_simd(&opacity, &extra, &mut actual, &lowest, base_y);
        assert_eq!(actual, expected, "mixed={mixed}");
    }
}

#[test]
fn neighbor_boundary_layout_maps_to_target_faces() {
    let sections = 1usize;
    let total = sections * 4096;
    let mut levels = vec![0i8; 4 * sections * 256];
    levels[3 * 16 + 2] = 12;
    levels[sections * 256 + 5 * 16 + 4] = 10;
    levels[sections * 512 + 7 * 16 + 6] = 8;
    levels[sections * 768 + 9 * 16 + 8] = 6;

    let mut opacity = vec![1u8; total];
    opacity[(3 << 8) | 2] = 3;
    opacity[(5 << 8) | (15 << 4) | 4] = 1;
    opacity[(7 << 8) | (6 << 4)] = 2;
    opacity[(9 << 8) | (8 << 4) | 15] = 1;
    let mut sources = vec![0u8; total];
    merge_neighbor_boundaries(&levels, sections, &opacity, &mut sources);

    assert_eq!(sources[(3 << 8) | 2], 9);
    assert_eq!(sources[(5 << 8) | (15 << 4) | 4], 9);
    assert_eq!(sources[(7 << 8) | (6 << 4)], 6);
    assert_eq!(sources[(9 << 8) | (8 << 4) | 15], 5);
    assert_eq!(sources[(4 << 8) | (4 << 4) | 4], 0);
}
