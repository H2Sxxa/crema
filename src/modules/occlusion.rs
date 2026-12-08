//! Voxel Inscribed-Rect 3-Level AVX2 Hi-Z Software Occlusion Culler (`128×72 → 32×18 → 8×5`).
//!
//! Designed specifically for Minecraft's regular 16×16×16 voxel sections without touching
//! OpenGL/Vulkan pipelines (compatible with Vanilla, Sodium, and shaders):
//! - **Zero triangles / zero edge equations**: each 100%-opaque solid section is conservatively
//!   approximated by its inscribed sphere (`R = 7.5` blocks) projected into a strictly interior
//!   axis-aligned screen rectangle at conservative linear clip depth `w_center`, so it is
//!   mathematically guaranteed never to leak or cause pop-in at any pitch/yaw/FOV or depth range
//!   (OpenGL `[-1,1]`, Vulkan `[0,1]`, or Reverse-Z).
//! - **Auto-gated for fast flying / open sky**: if fewer than `MIN_OCCLUDERS` (8) solid sections
//!   lie in front of the camera, exits in <1 µs with zero culling overhead.
//! - **0-JNI Panama FFM (`critical(true)`)** with `thread_local!` L1-resident Hi-Z buffers.

use std::cell::RefCell;

use mocha_jvm::{NativeContext, NativeError, mocha_bind, mocha_native};

use crate::config::CremaModule;
use crate::package::{pkg, root};
use crate::stats;

const ENGINE_MESHING: &str = pkg!("engine/MeshingNative");

const W0: usize = 128;
const H0: usize = 72;
const W1: usize = W0 / 4; // 32
const H1: usize = H0 / 4; // 18
const W2: usize = W1 / 4; // 8
const H2: usize = H1.div_ceil(4); // 5

const MIN_OCCLUDERS: usize = 8;
const MAX_OCCLUDERS: usize = 160;
const MIN_TEST_DIST_SQ: f32 = 24.0 * 24.0;
const MAX_OCCLUDER_DIST_SQ: f32 = 384.0 * 384.0;
const OCCLUDER_RADIUS: f32 = 7.5;
const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// L1/L2-resident 3-level Hi-Z depth pyramid (stores linear clip `w`, smaller = closer).
///
/// - `l0` (`128×72` = 36 KiB): minimum (closest) occluder depth per pixel (`INFINITY` = uncovered).
/// - `l1` (`32×18` = 2.25 KiB): maximum (farthest) depth of each 4×4 `l0` tile.
/// - `l2` (`8×5` = 160 B): maximum (farthest) depth of each 4×4 `l1` tile.
pub struct VoxelHiZ {
    l0: [f32; W0 * H0],
    l1: [f32; W1 * H1],
    l2: [f32; W2 * H2],
    occ_scratch: Vec<(f32, f32, f32, f32)>, // (dist_sq, rx, ry, rz)
}

impl VoxelHiZ {
    pub fn new() -> Self {
        Self {
            l0: [f32::INFINITY; W0 * H0],
            l1: [f32::INFINITY; W1 * H1],
            l2: [f32::INFINITY; W2 * H2],
            occ_scratch: Vec::with_capacity(256),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.l0.fill(f32::INFINITY);
        self.occ_scratch.clear();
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

    /// Runs conservative Voxel Inscribed-Rect Hi-Z culling on `count` sections.
    ///
    /// - `m`: 16-float column-major View-Projection matrix (`Projection * ModelView`).
    /// - `cam`: `(cam_x, cam_y, cam_z)` world camera position.
    /// - `sec_nodes`: packed MC `SectionPos` longs (`22-bit x | 22-bit z | 20-bit y`).
    /// - `sec_solid`: `1` if the section is 100% opaque / sealed (zero face-to-face visibility).
    /// - `out_visible`: initialized to `1`, set to `0` for provably occluded sections.
    ///
    /// Returns the number of occluded sections culled.
    pub fn cull_sections(
        &mut self,
        m: &[f32; 16],
        cam: (f64, f64, f64),
        sec_nodes: &[i64],
        sec_solid: &[i8],
        out_visible: &mut [i8],
    ) -> usize {
        let count = sec_nodes.len().min(sec_solid.len()).min(out_visible.len());
        out_visible[..count].fill(1);
        if count < 16 {
            return 0;
        }

        self.occ_scratch.clear();
        let (cam_x, cam_y, cam_z) = cam;

        // 1. Collect solid occluders within `[24..256]` blocks in front of the camera.
        for i in 0..count {
            if sec_solid[i] == 0 {
                continue;
            }
            let (sx, sy, sz) = unpack_section_pos(sec_nodes[i]);
            let rx = ((sx as f64) * 16.0 + 8.0 - cam_x) as f32;
            let ry = ((sy as f64) * 16.0 + 8.0 - cam_y) as f32;
            let rz = ((sz as f64) * 16.0 + 8.0 - cam_z) as f32;
            let d2 = rx * rx + ry * ry + rz * rz;
            if d2 < MIN_TEST_DIST_SQ || d2 > MAX_OCCLUDER_DIST_SQ {
                continue;
            }
            let cw = m[3] * rx + m[7] * ry + m[11] * rz + m[15];
            if cw <= OCCLUDER_RADIUS + 1.0 {
                continue;
            }
            self.occ_scratch.push((d2, rx, ry, rz));
        }

        // Auto-gate: in open sky / superflat with too few solid occluders, skip immediately.
        if self.occ_scratch.len() < MIN_OCCLUDERS {
            return 0;
        }

        // Sort nearest-first and rasterize up to `MAX_OCCLUDERS` closest solid sections.
        if self.occ_scratch.len() > MAX_OCCLUDERS {
            self.occ_scratch
                .select_nth_unstable_by(MAX_OCCLUDERS, |a, b| a.0.total_cmp(&b.0));
            self.occ_scratch.truncate(MAX_OCCLUDERS);
        }

        let proj_sx = (m[0] * m[0] + m[4] * m[4] + m[8] * m[8]).sqrt();
        let proj_sy = (m[1] * m[1] + m[5] * m[5] + m[9] * m[9]).sqrt();
        if proj_sx <= 1e-6 || proj_sy <= 1e-6 {
            return 0;
        }

        // Lazy clear: only touch the 36 KiB Hi-Z depth buffer once we have enough occluders.
        self.l0.fill(f32::INFINITY);

        let mut stamped = 0usize;
        let n_occ = self.occ_scratch.len();
        for idx in 0..n_occ {
            let (_, rx, ry, rz) = self.occ_scratch[idx];
            let cx = m[0] * rx + m[4] * ry + m[8] * rz + m[12];
            let cy = m[1] * rx + m[5] * ry + m[9] * rz + m[13];
            let cw = m[3] * rx + m[7] * ry + m[11] * rz + m[15];
            if cw <= OCCLUDER_RADIUS + 1.0 {
                continue;
            }
            let inv_w = 1.0 / cw;
            let nx = cx * inv_w;
            let ny = cy * inv_w;
            // Strictly conservative inscribed square of inscribed sphere (radius 7.5).
            let denom = cw + OCCLUDER_RADIUS;
            let half_nx = (INV_SQRT2 * OCCLUDER_RADIUS * proj_sx) / denom;
            let half_ny = (INV_SQRT2 * OCCLUDER_RADIUS * proj_sy) / denom;

            let min_nx = nx - half_nx;
            let max_nx = nx + half_nx;
            let min_ny = ny - half_ny;
            let max_ny = ny + half_ny;
            if max_nx <= -1.0 || min_nx >= 1.0 || max_ny <= -1.0 || min_ny >= 1.0 {
                continue;
            }

            let px0 = (((min_nx.max(-1.0) * 0.5 + 0.5) * W0 as f32).ceil() as isize)
                .clamp(0, W0 as isize - 1) as usize;
            let px1 = (((max_nx.min(1.0) * 0.5 + 0.5) * W0 as f32).floor() as isize)
                .clamp(0, W0 as isize - 1) as usize;
            let py0 = (((min_ny.max(-1.0) * 0.5 + 0.5) * H0 as f32).ceil() as isize)
                .clamp(0, H0 as isize - 1) as usize;
            let py1 = (((max_ny.min(1.0) * 0.5 + 0.5) * H0 as f32).floor() as isize)
                .clamp(0, H0 as isize - 1) as usize;
            if px0 <= px1 && py0 <= py1 {
                self.stamp_rect(px0, px1, py0, py1, cw);
                stamped += 1;
            }
        }

        if stamped < MIN_OCCLUDERS {
            return 0;
        }
        self.build_pyramid();

        // 2. Test all candidate sections with conservatively expanded AABB `[-0.5, 16.5]`.
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { self.test_candidates_avx2(m, cam, sec_nodes, out_visible, count) };
        }

        self.test_candidates_scalar(m, cam, sec_nodes, out_visible, count)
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
    (((sx as i64) & 0x3F_FFFF) << 42)
        | (((sz as i64) & 0x3F_FFFF) << 20)
        | ((sy as i64) & 0xF_FFFF)
}

#[inline(always)]
pub fn unpack_section_pos(node: i64) -> (i32, i32, i32) {
    let sx = (node >> 42) as i32;
    let sz = ((node << 22) >> 42) as i32;
    let sy = ((node << 44) >> 44) as i32;
    (sx, sy, sz)
}

thread_local! {
    static HIZ_STATE: RefCell<VoxelHiZ> = RefCell::new(VoxelHiZ::new());
}

/// Zero-JNI Panama FFM (`critical(true)`) conservative Voxel Inscribed-Rect Hi-Z culler.
///
/// Returns the number of occluded sections marked `0` in `out_visible`, or `-1` if disabled.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = ENGINE_MESHING)]
pub fn cull_sections_hiz_raw(
    matrix16: &[f32],
    cam_x: f64,
    cam_y: f64,
    cam_z: f64,
    sec_nodes: &[i64],
    sec_solid: &[i8],
    count: i32,
    out_visible: &mut [i8],
) -> i32 {
    if !CremaModule::Occlusion.is_enabled() || matrix16.len() < 16 || count <= 0 {
        return -1;
    }
    let n = (count as usize)
        .min(sec_nodes.len())
        .min(sec_solid.len())
        .min(out_visible.len());
    let mut m = [0.0f32; 16];
    m.copy_from_slice(&matrix16[..16]);
    let culled = HIZ_STATE.with(|cell| {
        cell.borrow_mut().cull_sections(
            &m,
            (cam_x, cam_y, cam_z),
            &sec_nodes[..n],
            &sec_solid[..n],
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
    #[field("cremaSolid", setter)]
    fn set_solid(val: mocha_jvm::Array<i8>);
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
    let solid = env.new_byte_array(cap)?;
    let vis = env.new_byte_array(cap)?;
    OcclusionScratchFields::set_nodes(&mut env, &nodes)?;
    OcclusionScratchFields::set_solid(&mut env, &solid)?;
    OcclusionScratchFields::set_vis(&mut env, &vis)?;
    // Publish `cremaCap` last so JVM never indexes past allocated scratch length.
    OcclusionScratchFields::set_cap(&mut env, cap)?;
    Ok(true)
}
