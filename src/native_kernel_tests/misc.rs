use crate::modules::biome::{BiomeLeaf, ClimateBatch, FlatBiomeBvh, FlatBvhNode};
use crate::modules::compression::{
    compress_netty_direct_raw, decompress_netty_direct_raw, peek_varint_direct_raw, read_varint,
    zlib_compress_into, zlib_decompress_exact,
};
use crate::modules::occlusion::{VoxelHiZ, brick_mask_from_solid_ids, pack_section_pos};
#[test]
fn biome_bvh_avx2_matches_brute_force_7d() {
    let mut leaves = Vec::new();
    let mut child_min = [[0i32; 8]; 7];
    let mut child_max = [[0i32; 8]; 7];
    let mut child_ref = [0i32; 8];
    for k in 0..6usize {
        let base = (k as i32 - 3) * 3000;
        let mn = [base, base - 500, -1000, -500, 0, -2000, (k as i32) * 100];
        let mx = [
            base + 2000,
            base + 1500,
            1000,
            500,
            1000,
            2000,
            (k as i32) * 100,
        ];
        leaves.push(BiomeLeaf {
            min: mn,
            max: mx,
            palette_idx: k as i32,
        });
        child_ref[k] = !(k as i32);
        for d in 0..7 {
            child_min[d][k] = mn[d];
            child_max[d][k] = mx[d];
        }
    }
    let bvh = FlatBiomeBvh {
        nodes: vec![FlatBvhNode {
            child_min,
            child_max,
            child_ref,
            count: 6,
        }],
        leaves: leaves.clone(),
        root: 0,
    };

    let n = 128usize;
    let mut t = vec![0.0f32; n];
    let mut h = vec![0.0f32; n];
    let mut c = vec![0.0f32; n];
    let mut e = vec![0.0f32; n];
    let mut d = vec![0.0f32; n];
    let mut w = vec![0.0f32; n];
    for i in 0..n {
        t[i] = (i as f32 / n as f32) * 2.0 - 1.0;
        h[i] = ((i * 7) % n) as f32 / n as f32 * 2.0 - 1.0;
        c[i] = 0.0;
        e[i] = 0.1;
        d[i] = 0.05;
        w[i] = -0.1;
    }
    let mut out = vec![-1i32; n];
    let mut out_leaves = vec![-1i32; n];
    bvh.resolve_batch(
        &ClimateBatch::new(&t, &h, &c, &e, &d, &w),
        &mut out,
        &mut out_leaves,
    );

    for i in 0..n {
        let q = [
            (t[i] * 10000.0) as i64,
            (h[i] * 10000.0) as i64,
            (c[i] * 10000.0) as i64,
            (e[i] * 10000.0) as i64,
            (d[i] * 10000.0) as i64,
            (w[i] * 10000.0) as i64,
            0i64,
        ];
        let mut best_d = i64::MAX;
        let mut best_p = 0i32;
        for leaf in &leaves {
            let mut dist = 0i64;
            for dim in 0..7 {
                let ax = (q[dim] - leaf.max[dim] as i64)
                    .max(leaf.min[dim] as i64 - q[dim])
                    .max(0);
                dist += ax * ax;
            }
            if dist < best_d {
                best_d = dist;
                best_p = leaf.palette_idx;
            }
        }
        assert_eq!(
            out[i], best_p,
            "sample {i}: got={}, expected={best_p}",
            out[i]
        );
    }
}

#[test]
fn netty_varint_and_zlib_roundtrip() {
    let payload: Vec<u8> = (0..4096).map(|i| ((i * 31) ^ (i >> 3)) as u8).collect();
    let mut comp = vec![0u8; 8192];
    let clen = zlib_compress_into(&payload, 1, &mut comp).unwrap();
    let mut decomp = vec![0u8; payload.len()];
    let dlen = zlib_decompress_exact(&comp[..clen], &mut decomp).unwrap();
    assert_eq!(dlen, payload.len());
    assert_eq!(decomp, payload);
    assert_eq!(read_varint(&[0x80, 0x02]), Some((256, 2)));
    assert_eq!(read_varint(&[0x00]), Some((0, 1)));

    // Verify 0-JNI direct-pointer FFM roundtrip (encode -> peek varint -> decode).
    crate::config::apply_defaults();
    let mut framed = vec![0u8; 8192];
    let written = compress_netty_direct_raw(
        payload.as_ptr() as i64,
        payload.len() as i32,
        framed.as_mut_ptr() as i64,
        framed.len() as i32,
    );
    assert!(written > 0);
    let packed = peek_varint_direct_raw(framed.as_ptr() as i64, written);
    let ulen = (packed & 0xFFFF_FFFF) as i32;
    let vlen = (packed >> 32) as i32;
    assert_eq!(ulen, payload.len() as i32);
    let mut restored = vec![0u8; payload.len()];
    let dec = decompress_netty_direct_raw(
        unsafe { framed.as_ptr().add(vlen as usize) } as i64,
        written - vlen,
        restored.as_mut_ptr() as i64,
        ulen,
    );
    assert_eq!(dec, ulen);
    assert_eq!(restored, payload);
}

#[test]
fn voxel_hiz_culls_behind_wall_without_false_positives() {
    // Simple perspective projection looking down -Z (aspect=16/9, fov=90deg, near=0.1, far=500).
    let aspect = 16.0f32 / 9.0;
    let f = 1.0f32; // 1 / tan(45 deg)
    let near = 0.1f32;
    let far = 500.0f32;
    let m: [f32; 16] = [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        -(far + near) / (far - near),
        -1.0,
        0.0,
        0.0,
        -(2.0 * far * near) / (far - near),
        0.0,
    ];
    // Build a 4x4 fully solid wall of sections at sz = -3 (z = -48..-32), sx in -2..2, sy in -2..2.
    let mut nodes = Vec::new();
    let mut bricks = Vec::new();
    for sy in -2..2 {
        for sx in -2..2 {
            nodes.push(pack_section_pos(sx, sy, -3));
            bricks.push(u64::MAX);
        }
    }
    // Hidden section directly behind the center of the wall at sz = -8 (z = -128..-112).
    let hidden_idx = nodes.len();
    nodes.push(pack_section_pos(0, 0, -8));
    bricks.push(0);
    // Visible section in front of the wall at sz = -2 (z = -32..-16).
    let front_idx = nodes.len();
    nodes.push(pack_section_pos(0, 0, -2));
    bricks.push(0);
    // Visible section far above the wall at sy = 4, sz = -6.
    let above_idx = nodes.len();
    nodes.push(pack_section_pos(0, 4, -6));
    bricks.push(0);

    let mut vis = vec![1i8; nodes.len()];
    let mut hiz = VoxelHiZ::new();
    let culled = hiz.cull_sections(&m, (8.0, 8.0, 0.0), &nodes, &bricks, &mut vis);
    assert!(
        culled >= 1,
        "expected hidden section behind solid wall to be culled"
    );
    assert_eq!(
        vis[hidden_idx], 0,
        "section directly behind solid wall must be culled"
    );
    assert_eq!(
        vis[front_idx], 1,
        "section in front of wall must stay visible"
    );
    assert_eq!(vis[above_idx], 1, "section above wall must stay visible");
}

#[test]
fn voxel_hiz_partial_brick_mask_occludes_behind_front_layer() {
    // Same perspective projection looking down -Z as the wall test above.
    let aspect = 16.0f32 / 9.0;
    let f = 1.0f32;
    let near = 0.1f32;
    let far = 500.0f32;
    let m: [f32; 16] = [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        -(far + near) / (far - near),
        -1.0,
        0.0,
        0.0,
        -(2.0 * far * near) / (far - near),
        0.0,
    ];
    // Only the front brick layer (`bz = 3`, local z = 12..16) is opaque in each wall section.
    let mut front_layer = 0u64;
    for by in 0..4u32 {
        for bx in 0..4u32 {
            front_layer |= 1u64 << ((by << 4) | (3 << 2) | bx);
        }
    }
    assert_eq!(front_layer, 0xF000_F000_F000_F000);

    let mut nodes = Vec::new();
    let mut bricks = Vec::new();
    for sy in -2..2 {
        for sx in -2..2 {
            nodes.push(pack_section_pos(sx, sy, -3));
            bricks.push(front_layer);
        }
    }
    let hidden_idx = nodes.len();
    nodes.push(pack_section_pos(0, 0, -8));
    bricks.push(0);
    let front_idx = nodes.len();
    nodes.push(pack_section_pos(0, 0, -2));
    bricks.push(0);

    let mut vis = vec![1i8; nodes.len()];
    let mut hiz = VoxelHiZ::new();
    let culled = hiz.cull_sections(&m, (8.0, 8.0, 0.0), &nodes, &bricks, &mut vis);
    assert!(
        culled >= 1,
        "expected hidden section behind brick layer to be culled"
    );
    assert_eq!(vis[hidden_idx], 0);
    assert_eq!(vis[front_idx], 1);
}

#[test]
fn brick_mask_marks_only_fully_solid_bricks() {
    // 4-bit palette ids: 0 = air, 1 = opaque. Mark every block of bricks with bx == 0 and bz == 0
    // (i.e. local x, z in 0..4) as opaque; all other bricks contain air and must stay unset.
    let mut ids = [0i32; 4096];
    for by in 0..4usize {
        for y in 0..4usize {
            for z in 0..4usize {
                for x in 0..4usize {
                    ids[((by * 4 + y) << 8) | (z << 4) | x] = 1;
                }
            }
        }
    }
    let bits = 4u32;
    let per_word = 64 / bits as usize;
    let mut words = vec![0u64; 4096usize.div_ceil(per_word)];
    for (i, &id) in ids.iter().enumerate() {
        words[i / per_word] |= (id as u64) << ((i % per_word) as u32 * bits);
    }
    // 4-bit words filled with 0xFF unpack to palette id 15, so mark both id 1 and id 15 solid.
    let solid_ids = [(1u64 << 1) | (1u64 << 15), 0, 0, 0];
    let mask = brick_mask_from_solid_ids(bits, &solid_ids, &words);
    let mut expected = 0u64;
    for by in 0..4u32 {
        expected |= 1u64 << (by << 4);
    }
    assert_eq!(mask, expected);

    // All blocks opaque (palette id 1) -> every brick is solid.
    let solid_words = vec![u64::MAX; words.len()];
    assert_eq!(
        brick_mask_from_solid_ids(bits, &solid_ids, &solid_words),
        u64::MAX
    );
    // No palette id is solid -> empty mask.
    assert_eq!(
        brick_mask_from_solid_ids(bits, &[0, 0, 0, 0], &solid_words),
        0
    );
}

#[test]
fn end_island_matches_simplex_reference() {
    use crate::modules::noise::SimplexPerm;

    struct FakeRandom {
        state: u64,
    }

    impl FakeRandom {
        fn next_long(&mut self) -> i64 {
            self.state = self
                .state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.state as i64
        }

        fn next_int(&mut self, bound: i32) -> i32 {
            ((self.next_long() as u64 >> 33) % bound as u64) as i32
        }

        fn next_double(&mut self) -> f64 {
            ((self.next_long() as u64 >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
        }
    }

    let mut rng = FakeRandom { state: 123_456_789 };
    let _offset_x = rng.next_double();
    let _offset_y = rng.next_double();
    let _offset_z = rng.next_double();
    let mut perms = [0u8; 256];
    for (i, slot) in perms.iter_mut().enumerate() {
        *slot = i as u8;
    }
    for i in 0..256 {
        let j = rng.next_int((256 - i) as i32) as usize;
        perms.swap(i, i + j);
    }

    let noise = SimplexPerm::new(perms, 0.0, 0.0);
    let simplex = [
        (0.0, 0.0, 0.0),
        (1.25, -3.5, -0.244_323_54),
        (-17.0, 9.0, 0.176_417_41),
        (1234.5, -987.25, 0.160_943_31),
    ];
    for (x, z, expected) in simplex {
        let got = noise.get(x, z);
        assert!(
            (got - expected).abs() <= 1e-6,
            "simplex({x}, {z}) = {got}, expected {expected}"
        );
    }

    let islands = [
        (0, 0, -0.84375),
        (8, 0, -0.84375),
        (-8, 8, -0.84375),
        (64, -64, -0.84375),
        (1000, -1000, 0.422_286_45),
        (131_072, -131_072, 0.40625),
    ];
    for (x, z, expected) in islands {
        let got = noise.end_island_value(x, z);
        assert!(
            (got - expected).abs() <= 1e-6,
            "end island({x}, {z}) = {got}, expected {expected}"
        );
    }
}
