//! Exact Opaque-Cube 3-Level AVX2 Hi-Z Software Occlusion Culler (`128×72 → 32×18 → 8×5`).
//!
//! Designed specifically for Minecraft's regular 16×16×16 voxel sections without touching
//! OpenGL/Vulkan pipelines (compatible with Vanilla, Sodium, and shaders):
//! - **Exact opaque cube projections**: every occluder is a fully `BlockState#isSolidRender`
//!   axis-aligned cube. Its three camera-facing faces are projected and scanline-filled at the
//!   maximum clip `w` of that face's corners, which is an upper bound on the depth of the first
//!   ray hit. Any pixel whose center lies inside the projected face is therefore guaranteed to be
//!   covered by opaque geometry at depth `<= w_bound`, so culling never leaks or pops in at any
//!   pitch/yaw/FOV or depth convention (OpenGL `[-1,1]`, Vulkan `[0,1]`, or Reverse-Z).
//! - **Opaque brick masks (`4×4×4` bricks of `4³` blocks)**: `SectionCompiler` captures which
//!   bricks are 100% `isSolidRender` at compile time. Fully solid `8³` octants collapse into one
//!   cube and partial octants stamp `4³` bricks, so mixed surface sections still occlude behind
//!   their solid parts while fully solid sections stamp a single `16³` cube.
//! - **Auto-gated for fast flying / open sky**: if fewer than `MIN_OCCLUDERS` (8) cubes lie in
//!   front of the camera, exits with zero culling overhead.
//! - **0-JNI Panama FFM (`critical(true)`)** with `thread_local!` L1-resident Hi-Z buffers.

use std::cell::RefCell;

use mocha_jvm::{NativeContext, NativeError, mocha_bind, mocha_native};

use crate::config::CremaModule;
use crate::package::*;
use crate::stats;

pub mod bricks;

use bricks::copy_section_bricks;
pub use bricks::{BrickMask, brick_mask_from_solid_ids};

const ENGINE_MESHING: &str = pkg!("engine/MeshingNative");

const W0: usize = 128;
const H0: usize = 72;
const W1: usize = W0 / 4; // 32
const H1: usize = H0 / 4; // 18
const W2: usize = W1 / 4; // 8
const H2: usize = H1.div_ceil(4); // 5

const MIN_OCCLUDERS: usize = 8;
const MAX_OCCLUDER_SECTIONS: usize = 96;
const MAX_OCCLUDER_CUBES: usize = 512;
const MIN_TEST_DIST_SQ: f32 = 24.0 * 24.0;
const MAX_OCCLUDER_DIST_SQ: f32 = 384.0 * 384.0;
/// Section centers may lie up to the half-diagonal of a 16³ section away from any brick.
const SECTION_PREFILTER_MAX_SQ: f32 = (384.0 + 14.0) * (384.0 + 14.0);
/// Inward NDC margin so silhouette-edge rays never stamp a pixel that can miss the cube.
const FACE_NDC_INSET: f32 = 1.0e-4;

/// `OCTANT_BRICK_MASKS[o]` selects the 8 bricks of the `2×2×2` brick octant `o`
/// (`o = (oy << 2) | (oz << 1) | ox`).
const fn octant_brick_mask(ox: u32, oy: u32, oz: u32) -> u64 {
    let mut mask = 0u64;
    let mut dy = 0u32;
    while dy < 2 {
        let mut dz = 0u32;
        while dz < 2 {
            let mut dx = 0u32;
            while dx < 2 {
                let bit = ((oy * 2 + dy) << 4) | ((oz * 2 + dz) << 2) | (ox * 2 + dx);
                mask |= 1u64 << bit;
                dx += 1;
            }
            dz += 1;
        }
        dy += 1;
    }
    mask
}

const OCTANT_BRICK_MASKS: [u64; 8] = [
    octant_brick_mask(0, 0, 0),
    octant_brick_mask(1, 0, 0),
    octant_brick_mask(0, 0, 1),
    octant_brick_mask(1, 0, 1),
    octant_brick_mask(0, 1, 0),
    octant_brick_mask(1, 1, 0),
    octant_brick_mask(0, 1, 1),
    octant_brick_mask(1, 1, 1),
];

/// An opaque axis-aligned cube occluder in camera-relative world coordinates.
#[derive(Clone, Copy)]
struct CubeOccluder {
    dist_sq: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    size: f32,
}

/// L1/L2-resident 3-level Hi-Z depth pyramid (stores linear clip `w`, smaller = closer).
///
/// - `l0` (`128×72` = 36 KiB): minimum (closest) occluder depth per pixel (`INFINITY` = uncovered).
/// - `l1` (`32×18` = 2.25 KiB): maximum (farthest) depth of each 4×4 `l0` tile.
/// - `l2` (`8×5` = 160 B): maximum (farthest) depth of each 4×4 `l1` tile.
pub struct VoxelHiZ {
    l0: [f32; W0 * H0],
    l1: [f32; W1 * H1],
    l2: [f32; W2 * H2],
    cube_scratch: Vec<CubeOccluder>,
    sec_scratch: Vec<(f32, u32, BrickMask)>,
}

impl VoxelHiZ {
    pub fn new() -> Self {
        Self {
            l0: [f32::INFINITY; W0 * H0],
            l1: [f32::INFINITY; W1 * H1],
            l2: [f32::INFINITY; W2 * H2],
            cube_scratch: Vec::with_capacity(256),
            sec_scratch: Vec::with_capacity(128),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.l0.fill(f32::INFINITY);
        self.cube_scratch.clear();
        self.sec_scratch.clear();
    }

    /// Stamps a conservative screen-space rectangle `[x0..=x1] × [y0..=y1]` at depth `w_occ`
    /// into `l0` using AVX2 8-wide `_mm256_min_ps` on x86-64.
    #[inline]
    fn stamp_rect(&mut self, x0: usize, x1: usize, y0: usize, y1: usize, w_occ: f32) {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                self.stamp_rect_avx2(x0, x1, y0, y1, w_occ);
            }
        } else {
            for y in y0..=y1 {
                let row = &mut self.l0[y * W0..y * W0 + W0];
                for cell in &mut row[x0..=x1] {
                    if w_occ < *cell {
                        *cell = w_occ;
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn stamp_rect_avx2(&mut self, x0: usize, x1: usize, y0: usize, y1: usize, w_occ: f32) {
        use std::arch::x86_64::*;
        let v_occ = _mm256_set1_ps(w_occ);
        let len = x1 - x0 + 1;
        for y in y0..=y1 {
            let row_ptr = unsafe { self.l0.as_mut_ptr().add(y * W0 + x0) };
            let mut i = 0usize;
            while i + 8 <= len {
                let cur = unsafe { _mm256_loadu_ps(row_ptr.add(i)) };
                let mn = _mm256_min_ps(cur, v_occ);
                unsafe { _mm256_storeu_ps(row_ptr.add(i), mn) };
                i += 8;
            }
            while i < len {
                let p = unsafe { row_ptr.add(i) };
                unsafe {
                    if w_occ < *p {
                        *p = w_occ;
                    }
                }
                i += 1;
            }
        }
    }

    /// Builds `l1` (4×4 max of `l0`) and `l2` (4×4 max of `l1`) conservative Hi-Z mip levels.
    fn build_pyramid(&mut self) {
        for ty in 0..H1 {
            let y_base = ty * 4;
            for tx in 0..W1 {
                let x_base = tx * 4;
                let mut mx = 0.0f32;
                for dy in 0..4 {
                    let row = (y_base + dy) * W0 + x_base;
                    mx = mx.max(self.l0[row]);
                    mx = mx.max(self.l0[row + 1]);
                    mx = mx.max(self.l0[row + 2]);
                    mx = mx.max(self.l0[row + 3]);
                }
                self.l1[ty * W1 + tx] = mx;
            }
        }
        for ty in 0..H2 {
            let y_base = ty * 4;
            let y_end = (y_base + 4).min(H1);
            for tx in 0..W2 {
                let x_base = tx * 4;
                let mut mx = 0.0f32;
                for y in y_base..y_end {
                    let row = y * W1 + x_base;
                    mx = mx.max(self.l1[row]);
                    mx = mx.max(self.l1[row + 1]);
                    mx = mx.max(self.l1[row + 2]);
                    mx = mx.max(self.l1[row + 3]);
                }
                self.l2[ty * W2 + tx] = mx;
            }
        }
    }

    /// Returns `true` if the screen-space box `[x0..=x1] × [y0..=y1]` at nearest depth `w_min`
    /// is 100% occluded by the Hi-Z pyramid.
    #[inline]
    fn is_occluded(&self, x0: usize, x1: usize, y0: usize, y1: usize, w_min: f32) -> bool {
        // Coarse L2 check first (1–4 loads for large boxes)
        let l2x0 = x0 >> 4;
        let l2x1 = x1 >> 4;
        let l2y0 = y0 >> 4;
        let l2y1 = y1 >> 4;
        let mut all_l2 = true;
        'l2: for ty in l2y0..=l2y1 {
            let row = ty * W2;
            for tx in l2x0..=l2x1 {
                if w_min <= self.l2[row + tx] {
                    all_l2 = false;
                    break 'l2;
                }
            }
        }
        if all_l2 {
            return true;
        }

        // Mid L1 check (4×4 tiles)
        let l1x0 = x0 >> 2;
        let l1x1 = x1 >> 2;
        let l1y0 = y0 >> 2;
        let l1y1 = y1 >> 2;
        let mut all_l1 = true;
        'l1: for ty in l1y0..=l1y1 {
            let row = ty * W1;
            for tx in l1x0..=l1x1 {
                if w_min <= self.l1[row + tx] {
                    all_l1 = false;
                    break 'l1;
                }
            }
        }
        if all_l1 {
            return true;
        }

        // Fine L0 check only for small boxes (`<= 64` pixels)
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= 64 {
            for y in y0..=y1 {
                let row = y * W0;
                for x in x0..=x1 {
                    if w_min <= self.l0[row + x] {
                        return false;
                    }
                }
            }
            return true;
        }
        false
    }

    /// Runs conservative Hi-Z culling on `count` sections.
    ///
    /// - `m`: 16-float column-major View-Projection matrix (`Projection * ModelView`).
    /// - `cam`: `(cam_x, cam_y, cam_z)` world camera position.
    /// - `sec_nodes`: packed MC `SectionPos` longs (`22-bit x | 22-bit z | 20-bit y`).
    /// - `sec_bricks`: opaque-brick mask per section (`0` = no known opaque geometry).
    /// - `out_visible`: initialized to `1`, set to `0` for provably occluded sections.
    ///
    /// Returns the number of occluded sections culled.
    pub fn cull_sections(
        &mut self,
        m: &[f32; 16],
        cam: (f64, f64, f64),
        sec_nodes: &[i64],
        sec_bricks: &[BrickMask],
        out_visible: &mut [i8],
    ) -> usize {
        let count = sec_nodes.len().min(out_visible.len());
        out_visible[..count].fill(1);
        if count < 16 {
            return 0;
        }

        self.cube_scratch.clear();
        self.sec_scratch.clear();
        let (cam_x, cam_y, cam_z) = cam;

        // 1. Collect sections that own at least one fully opaque brick, nearest-first.
        for i in 0..count {
            let mask = if i < sec_bricks.len() {
                sec_bricks[i]
            } else {
                0
            };
            if mask == 0 {
                continue;
            }
            let (sx, sy, sz) = unpack_section_pos(sec_nodes[i]);
            let rx = ((sx as f64) * 16.0 + 8.0 - cam_x) as f32;
            let ry = ((sy as f64) * 16.0 + 8.0 - cam_y) as f32;
            let rz = ((sz as f64) * 16.0 + 8.0 - cam_z) as f32;
            let d2 = rx * rx + ry * ry + rz * rz;
            if d2 > SECTION_PREFILTER_MAX_SQ {
                continue;
            }
            self.sec_scratch.push((d2, i as u32, mask));
        }
        if self.sec_scratch.is_empty() {
            return 0;
        }
        if self.sec_scratch.len() > MAX_OCCLUDER_SECTIONS {
            self.sec_scratch
                .select_nth_unstable_by(MAX_OCCLUDER_SECTIONS, |a, b| a.0.total_cmp(&b.0));
            self.sec_scratch.truncate(MAX_OCCLUDER_SECTIONS);
        }

        // 2. Expand each selected section into exact opaque cubes:
        //    full 16³ section -> 1 cube, full 8³ octant -> 1 cube, else one cube per brick.
        for idx in 0..self.sec_scratch.len() {
            let (_, sec_idx, mask) = self.sec_scratch[idx];
            let (sx, sy, sz) = unpack_section_pos(sec_nodes[sec_idx as usize]);
            let ox = ((sx as f64) * 16.0 - cam_x) as f32;
            let oy = ((sy as f64) * 16.0 - cam_y) as f32;
            let oz = ((sz as f64) * 16.0 - cam_z) as f32;

            if mask == u64::MAX {
                self.push_cube(ox + 8.0, oy + 8.0, oz + 8.0, 16.0);
                continue;
            }
            for (oct, &oct_mask) in OCTANT_BRICK_MASKS.iter().enumerate() {
                let present = mask & oct_mask;
                if present == 0 {
                    continue;
                }
                let oct_ox = ox + ((oct & 1) as f32) * 8.0;
                let oct_oz = oz + (((oct >> 1) & 1) as f32) * 8.0;
                let oct_oy = oy + (((oct >> 2) & 1) as f32) * 8.0;
                if present == oct_mask {
                    self.push_cube(oct_ox + 4.0, oct_oy + 4.0, oct_oz + 4.0, 8.0);
                    continue;
                }
                let mut bricks = present;
                while bricks != 0 {
                    let b = bricks.trailing_zeros() as usize;
                    bricks &= bricks - 1;
                    let bx = (b & 3) as f32;
                    let bz = ((b >> 2) & 3) as f32;
                    let by = ((b >> 4) & 3) as f32;
                    self.push_cube(
                        ox + bx * 4.0 + 2.0,
                        oy + by * 4.0 + 2.0,
                        oz + bz * 4.0 + 2.0,
                        4.0,
                    );
                }
            }
        }

        // Auto-gate: in open sky / sparse terrain with too few occluders, skip immediately.
        if self.cube_scratch.len() < MIN_OCCLUDERS {
            return 0;
        }
        if self.cube_scratch.len() > MAX_OCCLUDER_CUBES {
            self.cube_scratch
                .select_nth_unstable_by(MAX_OCCLUDER_CUBES, |a, b| {
                    a.dist_sq.total_cmp(&b.dist_sq)
                });
            self.cube_scratch.truncate(MAX_OCCLUDER_CUBES);
        }

        // Lazy clear: only touch the 36 KiB Hi-Z depth buffer once we have enough occluders.
        self.l0.fill(f32::INFINITY);

        let mut stamped = 0usize;
        for idx in 0..self.cube_scratch.len() {
            let cube = self.cube_scratch[idx];
            if self.stamp_cube(m, &cube) {
                stamped += 1;
            }
        }

        if stamped < MIN_OCCLUDERS {
            return 0;
        }
        self.build_pyramid();

        // 3. Test all candidate sections with conservatively expanded AABB `[-0.5, 16.5]`.
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { self.test_candidates_avx2(m, cam, sec_nodes, out_visible, count) };
        }

        self.test_candidates_scalar(m, cam, sec_nodes, out_visible, count)
    }

    /// Records a cube occluder whose center lies within the occlusion distance window.
    #[inline]
    fn push_cube(&mut self, cx: f32, cy: f32, cz: f32, size: f32) {
        let d2 = cx * cx + cy * cy + cz * cz;
        if d2 < MIN_TEST_DIST_SQ || d2 > MAX_OCCLUDER_DIST_SQ {
            return;
        }
        self.cube_scratch.push(CubeOccluder {
            dist_sq: d2,
            ox: cx - 0.5 * size,
            oy: cy - 0.5 * size,
            oz: cz - 0.5 * size,
            size,
        });
    }

    /// Projects the three camera-facing faces of an opaque cube and stamps them into `l0`.
    ///
    /// Returns `true` when at least one screen pixel was stamped.
    #[inline]
    fn stamp_cube(&mut self, m: &[f32; 16], cube: &CubeOccluder) -> bool {
        let s = cube.size;
        let (ox, oy, oz) = (cube.ox, cube.oy, cube.oz);
        let mut corners = [(0.0f32, 0.0f32, 0.0f32); 8];
        for (i, corner) in corners.iter_mut().enumerate() {
            let x = ox + if (i & 1) != 0 { s } else { 0.0 };
            let y = oy + if (i & 2) != 0 { s } else { 0.0 };
            let z = oz + if (i & 4) != 0 { s } else { 0.0 };
            let cx = m[0] * x + m[4] * y + m[8] * z + m[12];
            let cy = m[1] * x + m[5] * y + m[9] * z + m[13];
            let cw = m[3] * x + m[7] * y + m[11] * z + m[15];
            if cw <= 1.0 {
                return false;
            }
            let inv_w = 1.0 / cw;
            *corner = (cx * inv_w, cy * inv_w, cw);
        }

        // For each axis the visible face is the one facing the camera (outward normal n
        // satisfies n · (center - camera) < 0), i.e. the face on the camera's side.
        let cx_rel = ox + 0.5 * s;
        let cy_rel = oy + 0.5 * s;
        let cz_rel = oz + 0.5 * s;
        let mut stamped = false;

        // Corner index bits: bit 0 = x, bit 1 = y, bit 2 = z.
        let xb = if cx_rel > 0.0 { 0 } else { 1 };
        let x_face = [
            corners[xb],
            corners[xb | 2],
            corners[xb | 2 | 4],
            corners[xb | 4],
        ];
        stamped |= self.stamp_projected_face(x_face);

        let yb = if cy_rel > 0.0 { 0 } else { 2 };
        let y_face = [
            corners[yb],
            corners[yb | 1],
            corners[yb | 1 | 4],
            corners[yb | 4],
        ];
        stamped |= self.stamp_projected_face(y_face);

        let zb = if cz_rel > 0.0 { 0 } else { 4 };
        let z_face = [
            corners[zb],
            corners[zb | 1],
            corners[zb | 1 | 2],
            corners[zb | 2],
        ];
        stamped |= self.stamp_projected_face(z_face);

        stamped
    }

    /// Scanline-fills the projection of one planar face quad at `w_bound = max(corner w)`.
    ///
    /// The first ray hit on a planar face lies in the convex hull of its four corners, so the
    /// affine clip `w` of that hit is `<= max corner w`. Pixels are stamped only when their
    /// center is strictly inside the projected quad (shrunk by `FACE_NDC_INSET`), which keeps the
    /// depth buffer a strict lower bound on occluder depth (upper bound on occlusion strength).
    fn stamp_projected_face(&mut self, face: [(f32, f32, f32); 4]) -> bool {
        let mut w_bound = 0.0f32;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(_, y, w) in &face {
            w_bound = w_bound.max(w);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        // Inflate slightly so f32 rounding never underestimates the face depth.
        let w_bound = w_bound * (1.0 + 1.0e-6) + 1.0e-4;

        let y_lo = min_y + FACE_NDC_INSET;
        let y_hi = max_y - FACE_NDC_INSET;
        if !(y_lo < y_hi) {
            return false;
        }
        let row_lo = (((y_lo * 0.5 + 0.5) * H0 as f32 - 0.5).ceil()).max(0.0);
        let row_hi = (((y_hi * 0.5 + 0.5) * H0 as f32 - 0.5).floor()).min((H0 - 1) as f32);
        if !(row_lo <= row_hi) {
            return false;
        }
        let row_lo = row_lo as usize;
        let row_hi = row_hi as usize;

        let mut stamped = false;
        for py in row_lo..=row_hi {
            let yc = ((py as f32 + 0.5) / H0 as f32) * 2.0 - 1.0;
            let mut x_min = f32::INFINITY;
            let mut x_max = f32::NEG_INFINITY;
            let mut crossings = 0;
            for k in 0..4 {
                let a = face[k];
                let b = face[(k + 1) & 3];
                if (a.1 > yc) != (b.1 > yc) {
                    let t = (yc - a.1) / (b.1 - a.1);
                    let x = a.0 + t * (b.0 - a.0);
                    x_min = x_min.min(x);
                    x_max = x_max.max(x);
                    crossings += 1;
                }
            }
            if crossings < 2 {
                continue;
            }
            let x_lo = x_min + FACE_NDC_INSET;
            let x_hi = x_max - FACE_NDC_INSET;
            if !(x_lo < x_hi) {
                continue;
            }
            let px0 = (((x_lo * 0.5 + 0.5) * W0 as f32 - 0.5).ceil()).max(0.0);
            let px1 = (((x_hi * 0.5 + 0.5) * W0 as f32 - 0.5).floor()).min((W0 - 1) as f32);
            if !(px0 <= px1) {
                continue;
            }
            self.stamp_rect(px0 as usize, px1 as usize, py, py, w_bound);
            stamped = true;
        }
        stamped
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn test_candidates_avx2(
        &self,
        m: &[f32; 16],
        cam: (f64, f64, f64),
        sec_nodes: &[i64],
        out_visible: &mut [i8],
        count: usize,
    ) -> usize {
        use std::arch::x86_64::*;

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn hmin_ps(v: __m256) -> f32 {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let m4 = _mm_min_ps(lo, hi);
            let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 1));
            _mm_cvtss_f32(m1)
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn hmax_ps(v: __m256) -> f32 {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let m4 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
            _mm_cvtss_f32(m1)
        }

        let (cam_x, cam_y, cam_z) = cam;
        let vm0 = _mm256_set1_ps(m[0]);
        let vm4 = _mm256_set1_ps(m[4]);
        let vm8 = _mm256_set1_ps(m[8]);
        let vm12 = _mm256_set1_ps(m[12]);

        let vm1 = _mm256_set1_ps(m[1]);
        let vm5 = _mm256_set1_ps(m[5]);
        let vm9 = _mm256_set1_ps(m[9]);
        let vm13 = _mm256_set1_ps(m[13]);

        let vm3 = _mm256_set1_ps(m[3]);
        let vm7 = _mm256_set1_ps(m[7]);
        let vm11 = _mm256_set1_ps(m[11]);
        let vm15 = _mm256_set1_ps(m[15]);
        let v_one = _mm256_set1_ps(1.0);

        let mut culled = 0usize;
        for i in 0..count {
            let (sx, sy, sz) = unpack_section_pos(sec_nodes[i]);
            let bx0 = ((sx as f64) * 16.0 - 0.5 - cam_x) as f32;
            let by0 = ((sy as f64) * 16.0 - 0.5 - cam_y) as f32;
            let bz0 = ((sz as f64) * 16.0 - 0.5 - cam_z) as f32;
            let cx_c = bx0 + 8.5;
            let cy_c = by0 + 8.5;
            let cz_c = bz0 + 8.5;
            if cx_c * cx_c + cy_c * cy_c + cz_c * cz_c < MIN_TEST_DIST_SQ {
                continue;
            }
            let bx1 = bx0 + 17.0;
            let by1 = by0 + 17.0;
            let bz1 = bz0 + 17.0;

            let vx = _mm256_setr_ps(bx0, bx1, bx0, bx1, bx0, bx1, bx0, bx1);
            let vy = _mm256_setr_ps(by0, by0, by1, by1, by0, by0, by1, by1);
            let vz = _mm256_setr_ps(bz0, bz0, bz0, bz0, bz1, bz1, bz1, bz1);

            let cw = _mm256_fmadd_ps(
                vm3,
                vx,
                _mm256_fmadd_ps(vm7, vy, _mm256_fmadd_ps(vm11, vz, vm15)),
            );
            if _mm256_movemask_ps(_mm256_cmp_ps(cw, v_one, _CMP_LE_OQ)) != 0 {
                continue;
            }
            let inv_w = _mm256_div_ps(v_one, cw);
            let cx = _mm256_fmadd_ps(
                vm0,
                vx,
                _mm256_fmadd_ps(vm4, vy, _mm256_fmadd_ps(vm8, vz, vm12)),
            );
            let cy = _mm256_fmadd_ps(
                vm1,
                vx,
                _mm256_fmadd_ps(vm5, vy, _mm256_fmadd_ps(vm9, vz, vm13)),
            );
            let nx = _mm256_mul_ps(cx, inv_w);
            let ny = _mm256_mul_ps(cy, inv_w);

            let min_nx = unsafe { hmin_ps(nx) };
            let max_nx = unsafe { hmax_ps(nx) };
            let min_ny = unsafe { hmin_ps(ny) };
            let max_ny = unsafe { hmax_ps(ny) };
            if max_nx < -1.0 || min_nx > 1.0 || max_ny < -1.0 || min_ny > 1.0 {
                continue;
            }
            let min_w = unsafe { hmin_ps(cw) };

            let px0 = (((min_nx.max(-1.0) * 0.5 + 0.5) * W0 as f32).floor() as isize)
                .clamp(0, W0 as isize - 1) as usize;
            let px1 = (((max_nx.min(1.0) * 0.5 + 0.5) * W0 as f32).ceil() as isize)
                .clamp(0, W0 as isize - 1) as usize;
            let py0 = (((min_ny.max(-1.0) * 0.5 + 0.5) * H0 as f32).floor() as isize)
                .clamp(0, H0 as isize - 1) as usize;
            let py1 = (((max_ny.min(1.0) * 0.5 + 0.5) * H0 as f32).ceil() as isize)
                .clamp(0, H0 as isize - 1) as usize;

            if self.is_occluded(px0, px1, py0, py1, min_w) {
                out_visible[i] = 0;
                culled += 1;
            }
        }
        culled
    }

    fn test_candidates_scalar(
        &self,
        m: &[f32; 16],
        cam: (f64, f64, f64),
        sec_nodes: &[i64],
        out_visible: &mut [i8],
        count: usize,
    ) -> usize {
        let (cam_x, cam_y, cam_z) = cam;
        let mut culled = 0usize;
        for i in 0..count {
            let (sx, sy, sz) = unpack_section_pos(sec_nodes[i]);
            let bx0 = ((sx as f64) * 16.0 - 0.5 - cam_x) as f32;
            let by0 = ((sy as f64) * 16.0 - 0.5 - cam_y) as f32;
            let bz0 = ((sz as f64) * 16.0 - 0.5 - cam_z) as f32;
            let cx_c = bx0 + 8.5;
            let cy_c = by0 + 8.5;
            let cz_c = bz0 + 8.5;
            if cx_c * cx_c + cy_c * cy_c + cz_c * cz_c < MIN_TEST_DIST_SQ {
                continue;
            }
            let bx1 = bx0 + 17.0;
            let by1 = by0 + 17.0;
            let bz1 = bz0 + 17.0;

            let mut min_nx = f32::INFINITY;
            let mut max_nx = f32::NEG_INFINITY;
            let mut min_ny = f32::INFINITY;
            let mut max_ny = f32::NEG_INFINITY;
            let mut min_w = f32::INFINITY;
            let mut behind_near = false;

            for &x in &[bx0, bx1] {
                for &y in &[by0, by1] {
                    for &z in &[bz0, bz1] {
                        let cw = m[3] * x + m[7] * y + m[11] * z + m[15];
                        if cw <= 1.0 {
                            behind_near = true;
                            break;
                        }
                        let inv_w = 1.0 / cw;
                        let nx = (m[0] * x + m[4] * y + m[8] * z + m[12]) * inv_w;
                        let ny = (m[1] * x + m[5] * y + m[9] * z + m[13]) * inv_w;
                        min_nx = min_nx.min(nx);
                        max_nx = max_nx.max(nx);
                        min_ny = min_ny.min(ny);
                        max_ny = max_ny.max(ny);
                        min_w = min_w.min(cw);
                    }
                    if behind_near {
                        break;
                    }
                }
                if behind_near {
                    break;
                }
            }
            if behind_near || max_nx < -1.0 || min_nx > 1.0 || max_ny < -1.0 || min_ny > 1.0 {
                continue;
            }

            let px0 = (((min_nx.max(-1.0) * 0.5 + 0.5) * W0 as f32).floor() as isize)
                .clamp(0, W0 as isize - 1) as usize;
            let px1 = (((max_nx.min(1.0) * 0.5 + 0.5) * W0 as f32).ceil() as isize)
                .clamp(0, W0 as isize - 1) as usize;
            let py0 = (((min_ny.max(-1.0) * 0.5 + 0.5) * H0 as f32).floor() as isize)
                .clamp(0, H0 as isize - 1) as usize;
            let py1 = (((max_ny.min(1.0) * 0.5 + 0.5) * H0 as f32).ceil() as isize)
                .clamp(0, H0 as isize - 1) as usize;

            if self.is_occluded(px0, px1, py0, py1, min_w) {
                out_visible[i] = 0;
                culled += 1;
            }
        }
        culled
    }
}

#[inline(always)]
pub fn pack_section_pos(sx: i32, sy: i32, sz: i32) -> i64 {
    (((sx as i64) & 0x3F_FFFF) << 42) | (((sz as i64) & 0x3F_FFFF) << 20) | ((sy as i64) & 0xF_FFFF)
}

#[inline(always)]
pub fn unpack_section_pos(node: i64) -> (i32, i32, i32) {
    let sx = (node >> 42) as i32;
    let sz = ((node << 22) >> 42) as i32;
    let sy = ((node << 44) >> 44) as i32;
    (sx, sy, sz)
}

thread_local! {
    static HIZ_STATE: RefCell<HizThreadState> = RefCell::new(HizThreadState {
        hiz: VoxelHiZ::new(),
        bricks: Vec::with_capacity(256),
    });
}

struct HizThreadState {
    hiz: VoxelHiZ,
    bricks: Vec<BrickMask>,
}

/// Zero-JNI Panama FFM (`critical(true)`) conservative opaque-brick Hi-Z culler.
///
/// Returns the number of occluded sections marked `0` in `out_visible`, or `-1` if disabled.
#[mocha_native(class = ENGINE_MESHING)]
pub fn cull_sections_hiz_raw(
    matrix16: &[f32],
    cam_x: f64,
    cam_y: f64,
    cam_z: f64,
    sec_nodes: &[i64],
    count: i32,
    out_visible: &mut [i8],
) -> i32 {
    if !CremaModule::Occlusion.is_enabled() || matrix16.len() < 16 || count <= 0 {
        return -1;
    }
    let n = (count as usize).min(sec_nodes.len()).min(out_visible.len());
    let mut m = [0.0f32; 16];
    m.copy_from_slice(&matrix16[..16]);
    let culled = HIZ_STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        let state = &mut *state;
        copy_section_bricks(&sec_nodes[..n], &mut state.bricks);
        state.hiz.cull_sections(
            &m,
            (cam_x, cam_y, cam_z),
            &sec_nodes[..n],
            &state.bricks[..n],
            &mut out_visible[..n],
        )
    });
    if culled > 0 {
        stats::record_meshing();
    }
    culled as i32
}

// `mocha_bind` only accepts string literals; keep this in sync with
// `ENGINE_OCCLUSION_HELPER` in `src/mixins/mc26/client.rs`.
#[mocha_bind("io/github/h2sxxa/crema/engine/CremaOcclusionHelper")]
trait OcclusionScratchFields {
    #[field("cremaMat16")]
    fn mat16() -> mocha_jvm::Array<f32>;
    #[field("cremaMat16", setter)]
    fn set_mat16(val: mocha_jvm::Array<f32>);
    #[field("cremaNodes", setter)]
    fn set_nodes(val: mocha_jvm::Array<i64>);
    #[field("cremaVis", setter)]
    fn set_vis(val: mocha_jvm::Array<i8>);
    #[field("cremaCap", setter)]
    fn set_cap(val: i32);
}

/// Allocates or geometrically grows (`2048 -> 4096 -> 8192 -> ... -> 262144`) reusable
/// primitive scratch arrays for `SectionOcclusionGraphMixin` so steady-state frames run
/// with 0 JNI and 0 GC across 12 / 32 / 64 / 128+ render distances.
#[mocha_native(class = ENGINE_MESHING)]
pub fn init_occlusion_scratch(ctx: &mut NativeContext, required: i32) -> Result<bool, NativeError> {
    let cap = (required.max(2048) as usize)
        .next_power_of_two()
        .min(262_144) as i32;
    let mut env = ctx.env()?;
    if OcclusionScratchFields::mat16(&mut env)?.is_null() {
        let mat16 = env.new_float_array(16)?;
        OcclusionScratchFields::set_mat16(&mut env, &mat16)?;
    }
    let nodes = env.new_long_array(cap)?;
    let vis = env.new_byte_array(cap)?;
    OcclusionScratchFields::set_nodes(&mut env, &nodes)?;
    OcclusionScratchFields::set_vis(&mut env, &vis)?;
    // Publish `cremaCap` last so JVM never indexes past allocated scratch length.
    OcclusionScratchFields::set_cap(&mut env, cap)?;
    Ok(true)
}
