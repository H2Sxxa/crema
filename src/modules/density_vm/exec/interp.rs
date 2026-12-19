//! Compact on-the-fly trilinear interpolation for `InterpolatedFunction$Sampler`.

use std::cell::RefCell;
use std::sync::Arc;

use crate::modules::noise::{VolumeGrid, lerp_f32};
use crate::versions::DensityLayout;

/// Per-column constants for 8-lane trilinear interpolation.
#[derive(Clone, Copy)]
pub(super) struct InterpColumn {
    base00: u32,
    base10: u32,
    base01: u32,
    base11: u32,
    fx: f32,
    fz: f32,
}

pub(super) struct InterpY {
    cy0: Vec<usize>,
    cy1: Vec<usize>,
    fy: Vec<f32>,
}

/// Geometry shared by every interpolated node that can be evaluated together.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct InterpGeometry {
    dst_min: [i32; 3],
    dst_size: [usize; 3],
    coarse_min: [i32; 3],
    coarse_size: [usize; 3],
    cell_xz: usize,
    cell_y: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct InterpYKey {
    dst_min_y: i32,
    dst_size_y: usize,
    coarse_min_y: i32,
    coarse_size_y: usize,
    cell_y: usize,
}

thread_local! {
    static INTERP_Y_CACHE: RefCell<Vec<(InterpYKey, Arc<InterpY>)>> =
        const { RefCell::new(Vec::new()) };
}

const INTERP_Y_CACHE_CAPACITY: usize = 64;

fn prepare_y(dst_grid: VolumeGrid, coarse_grid: VolumeGrid, cell_y: usize) -> Arc<InterpY> {
    let key = InterpYKey {
        dst_min_y: dst_grid.min.y,
        dst_size_y: dst_grid.size.y,
        coarse_min_y: coarse_grid.min.y,
        coarse_size_y: coarse_grid.size.y,
        cell_y,
    };
    INTERP_Y_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(index) = cache.iter().rposition(|(cached, _)| *cached == key) {
            let entry = cache.remove(index);
            let y = entry.1.clone();
            cache.push(entry);
            return y;
        }

        let d_sy = dst_grid.size.y;
        let max_cy = coarse_grid.size.y.saturating_sub(1);
        let inv_y = 1.0f32 / (cell_y as f32);
        let mut cy0 = Vec::with_capacity(d_sy);
        let mut cy1 = Vec::with_capacity(d_sy);
        let mut fy = Vec::with_capacity(d_sy);
        for iy in 0..d_sy {
            let rel_y = (dst_grid.min.y + iy as i32 - coarse_grid.min.y).max(0) as usize;
            let y0 = (rel_y / cell_y).min(max_cy);
            let y1 = (y0 + 1).min(max_cy);
            cy0.push(y0);
            cy1.push(y1);
            fy.push((rel_y % cell_y) as f32 * inv_y);
        }

        let y = Arc::new(InterpY { cy0, cy1, fy });
        if cache.len() >= INTERP_Y_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push((key, y.clone()));
        y
    })
}

pub(super) struct PreparedInterpolated {
    coarse: Arc<Vec<f32>>,
    columns: Vec<InterpColumn>,
    y: Arc<InterpY>,
    use_avx2: bool,
    geometry: InterpGeometry,
}

impl PreparedInterpolated {
    pub(super) fn prepare(
        coarse: Arc<Vec<f32>>,
        coarse_grid: VolumeGrid,
        dst_grid: VolumeGrid,
        cell_xz: usize,
        cell_y: usize,
        layout: DensityLayout,
    ) -> Self {
        let (c_sx, c_sy, c_sz) = (coarse_grid.size.x, coarse_grid.size.y, coarse_grid.size.z);
        let d_sx = dst_grid.size.x;
        let d_sz = dst_grid.size.z;
        let inv_xz = 1.0f32 / (cell_xz as f32);
        let max_cx = c_sx.saturating_sub(1);
        let max_cz = c_sz.saturating_sub(1);

        let mut columns = Vec::with_capacity(d_sx * d_sz);
        for col in 0..d_sx * d_sz {
            let (ix, iz) = layout.column_coords(col, d_sx, d_sz);
            let rel_x = (dst_grid.min.x + ix as i32 - coarse_grid.min.x).max(0) as usize;
            let rel_z = (dst_grid.min.z + iz as i32 - coarse_grid.min.z).max(0) as usize;
            let cx0 = (rel_x / cell_xz).min(max_cx);
            let cx1 = (cx0 + 1).min(max_cx);
            let cz0 = (rel_z / cell_xz).min(max_cz);
            let cz1 = (cz0 + 1).min(max_cz);
            columns.push(InterpColumn {
                base00: layout.volume_index(cx0, 0, cz0, c_sx, c_sy, c_sz) as u32,
                base10: layout.volume_index(cx1, 0, cz0, c_sx, c_sy, c_sz) as u32,
                base01: layout.volume_index(cx0, 0, cz1, c_sx, c_sy, c_sz) as u32,
                base11: layout.volume_index(cx1, 0, cz1, c_sx, c_sy, c_sz) as u32,
                fx: (rel_x % cell_xz) as f32 * inv_xz,
                fz: (rel_z % cell_xz) as f32 * inv_xz,
            });
        }

        let y = prepare_y(dst_grid, coarse_grid, cell_y);

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        Self {
            coarse,
            columns,
            y,
            use_avx2,
            geometry: InterpGeometry {
                dst_min: [dst_grid.min.x, dst_grid.min.y, dst_grid.min.z],
                dst_size: [dst_grid.size.x, dst_grid.size.y, dst_grid.size.z],
                coarse_min: [coarse_grid.min.x, coarse_grid.min.y, coarse_grid.min.z],
                coarse_size: [coarse_grid.size.x, coarse_grid.size.y, coarse_grid.size.z],
                cell_xz,
                cell_y,
            },
        }
    }

    pub(super) fn geometry(&self) -> InterpGeometry {
        self.geometry
    }

    pub(super) fn coarse(&self) -> &Arc<Vec<f32>> {
        &self.coarse
    }

    pub(super) fn use_avx2(&self) -> bool {
        self.use_avx2
    }

    pub(super) fn columns(&self) -> &[InterpColumn] {
        &self.columns
    }

    pub(super) fn y(&self) -> &Arc<InterpY> {
        &self.y
    }

    #[inline(always)]
    pub(super) fn eval_packet8(&self, col: usize, iy0: usize, size_y: usize) -> [f32; 8] {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
            return unsafe { self.eval_packet8_avx2(col, iy0, size_y) };
        }
        self.eval_packet8_scalar(col, iy0, size_y)
    }

    fn eval_packet8_scalar(&self, col: usize, iy0: usize, size_y: usize) -> [f32; 8] {
        let c = &self.columns[col];
        let y = &*self.y;
        let (base00, base10, base01, base11) = (
            c.base00 as usize,
            c.base10 as usize,
            c.base01 as usize,
            c.base11 as usize,
        );

        let max_y = size_y - 1;
        let mut out = [0.0f32; 8];
        let first_iy = iy0.min(max_y);
        let last_iy = (iy0 + 7).min(max_y);
        let y0 = y.cy0[first_iy];

        if y0 == y.cy0[last_iy] {
            let y1 = y.cy1[first_iy];
            let b0 = lerp_f32(c.fx, self.coarse[base00 + y0], self.coarse[base10 + y0]);
            let b1 = lerp_f32(c.fx, self.coarse[base01 + y0], self.coarse[base11 + y0]);
            let v_bot = lerp_f32(c.fz, b0, b1);
            let t0 = lerp_f32(c.fx, self.coarse[base00 + y1], self.coarse[base10 + y1]);
            let t1 = lerp_f32(c.fx, self.coarse[base01 + y1], self.coarse[base11 + y1]);
            let v_top = lerp_f32(c.fz, t0, t1);
            let delta = v_top - v_bot;
            for lane in 0..8 {
                let iy = (iy0 + lane).min(max_y);
                out[lane] = y.fy[iy].mul_add(delta, v_bot);
            }
            return out;
        }

        let mut cur_cy0 = usize::MAX;
        let mut v_bot = 0.0f32;
        let mut delta = 0.0f32;

        for lane in 0..8 {
            let iy = (iy0 + lane).min(max_y);
            let y0 = y.cy0[iy];
            if y0 != cur_cy0 {
                cur_cy0 = y0;
                let y1 = y.cy1[iy];
                let b0 = lerp_f32(c.fx, self.coarse[base00 + y0], self.coarse[base10 + y0]);
                let b1 = lerp_f32(c.fx, self.coarse[base01 + y0], self.coarse[base11 + y0]);
                v_bot = lerp_f32(c.fz, b0, b1);

                let t0 = lerp_f32(c.fx, self.coarse[base00 + y1], self.coarse[base10 + y1]);
                let t1 = lerp_f32(c.fx, self.coarse[base01 + y1], self.coarse[base11 + y1]);
                let v_top = lerp_f32(c.fz, t0, t1);
                delta = v_top - v_bot;
            }
            out[lane] = y.fy[iy].mul_add(delta, v_bot);
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn eval_packet8_avx2(&self, col: usize, iy0: usize, size_y: usize) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        let y = &*self.y;
        let max_y = size_y - 1;
        let first_iy = iy0.min(max_y);
        let last_iy = (iy0 + 7).min(max_y);
        // Most real chunks use a Y cell of 8, so a packet usually stays inside
        // one cell and only needs the final per-lane interpolation.
        if y.cy0[first_iy] != y.cy0[last_iy] {
            return self.eval_packet8_scalar(col, iy0, size_y);
        }

        let c = &self.columns[col];
        let (base00, base10, base01, base11) = (
            c.base00 as usize,
            c.base10 as usize,
            c.base01 as usize,
            c.base11 as usize,
        );
        let y0 = y.cy0[first_iy];
        let y1 = y.cy1[first_iy];
        let b0 = lerp_f32(c.fx, self.coarse[base00 + y0], self.coarse[base10 + y0]);
        let b1 = lerp_f32(c.fx, self.coarse[base01 + y0], self.coarse[base11 + y0]);
        let v_bot = lerp_f32(c.fz, b0, b1);
        let t0 = lerp_f32(c.fx, self.coarse[base00 + y1], self.coarse[base10 + y1]);
        let t1 = lerp_f32(c.fx, self.coarse[base01 + y1], self.coarse[base11 + y1]);
        let v_top = lerp_f32(c.fz, t0, t1);
        let delta = v_top - v_bot;

        if iy0 + 7 < size_y {
            use std::arch::x86_64::{
                _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps,
            };
            let fy = unsafe { _mm256_loadu_ps(y.fy.as_ptr().add(iy0)) };
            let value = _mm256_fmadd_ps(fy, _mm256_set1_ps(delta), _mm256_set1_ps(v_bot));
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), value) };
        } else {
            for lane in 0..8 {
                let iy = (iy0 + lane).min(max_y);
                out[lane] = y.fy[iy].mul_add(delta, v_bot);
            }
        }
        out
    }

    /// Single sample for Stage 2D hoisted nodes, avoiding the 8-lane padding
    /// work when only one Y value is needed.
    #[inline(always)]
    pub(super) fn eval_at(&self, col: usize, iy: usize, size_y: usize) -> f32 {
        let c = &self.columns[col];
        let y_prep = &*self.y;
        let iy = iy.min(size_y.saturating_sub(1));
        let y0 = y_prep.cy0[iy];
        let y1 = y_prep.cy1[iy];
        let b0 = lerp_f32(
            c.fx,
            self.coarse[c.base00 as usize + y0],
            self.coarse[c.base10 as usize + y0],
        );
        let b1 = lerp_f32(
            c.fx,
            self.coarse[c.base01 as usize + y0],
            self.coarse[c.base11 as usize + y0],
        );
        let v_bot = lerp_f32(c.fz, b0, b1);
        let t0 = lerp_f32(
            c.fx,
            self.coarse[c.base00 as usize + y1],
            self.coarse[c.base10 as usize + y1],
        );
        let t1 = lerp_f32(
            c.fx,
            self.coarse[c.base01 as usize + y1],
            self.coarse[c.base11 as usize + y1],
        );
        let v_top = lerp_f32(c.fz, t0, t1);
        y_prep.fy[iy].mul_add(v_top - v_bot, v_bot)
    }
}

/// Several interpolated nodes with identical geometry share one interleaved
/// coarse lattice. A single 8-lane pass then resolves up to eight nodes.
pub(super) struct PreparedInterpGroup {
    coarse: Arc<Vec<f32>>,
    columns: Vec<InterpColumn>,
    y: Arc<InterpY>,
    members: Vec<usize>,
    use_avx2: bool,
}

impl PreparedInterpGroup {
    pub(super) fn new(
        coarse: Arc<Vec<f32>>,
        columns: Vec<InterpColumn>,
        y: Arc<InterpY>,
        members: Vec<usize>,
        use_avx2: bool,
    ) -> Self {
        Self {
            coarse,
            columns,
            y,
            members,
            use_avx2,
        }
    }

    pub(super) fn members(&self) -> &[usize] {
        &self.members
    }

    #[inline(always)]
    pub(super) fn eval_packet8_into(
        &self,
        col: usize,
        iy0: usize,
        size_y: usize,
        slots: &mut [[f32; 8]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
            unsafe { self.eval_packet8_avx2_into(col, iy0, size_y, slots) };
            return;
        }
        for (member, &reg) in self.members.iter().enumerate() {
            slots[reg] = self.eval_member_scalar(member, col, iy0, size_y);
        }
    }

    fn eval_member_scalar(&self, member: usize, col: usize, iy0: usize, size_y: usize) -> [f32; 8] {
        let c = &self.columns[col];
        let y = &*self.y;
        let (base00, base10, base01, base11) = (
            c.base00 as usize,
            c.base10 as usize,
            c.base01 as usize,
            c.base11 as usize,
        );
        let value = |idx: usize| self.coarse[idx * 8 + member];

        let max_y = size_y - 1;
        let mut out = [0.0f32; 8];
        let first_iy = iy0.min(max_y);
        let last_iy = (iy0 + 7).min(max_y);
        let y0 = y.cy0[first_iy];

        if y0 == y.cy0[last_iy] {
            let y1 = y.cy1[first_iy];
            let b0 = lerp_f32(c.fx, value(base00 + y0), value(base10 + y0));
            let b1 = lerp_f32(c.fx, value(base01 + y0), value(base11 + y0));
            let v_bot = lerp_f32(c.fz, b0, b1);
            let t0 = lerp_f32(c.fx, value(base00 + y1), value(base10 + y1));
            let t1 = lerp_f32(c.fx, value(base01 + y1), value(base11 + y1));
            let v_top = lerp_f32(c.fz, t0, t1);
            let delta = v_top - v_bot;
            for lane in 0..8 {
                let iy = (iy0 + lane).min(max_y);
                out[lane] = y.fy[iy].mul_add(delta, v_bot);
            }
            return out;
        }

        let mut cur_cy0 = usize::MAX;
        let mut v_bot = 0.0f32;
        let mut delta = 0.0f32;
        for lane in 0..8 {
            let iy = (iy0 + lane).min(max_y);
            let y0 = y.cy0[iy];
            if y0 != cur_cy0 {
                cur_cy0 = y0;
                let y1 = y.cy1[iy];
                let b0 = lerp_f32(c.fx, value(base00 + y0), value(base10 + y0));
                let b1 = lerp_f32(c.fx, value(base01 + y0), value(base11 + y0));
                v_bot = lerp_f32(c.fz, b0, b1);
                let t0 = lerp_f32(c.fx, value(base00 + y1), value(base10 + y1));
                let t1 = lerp_f32(c.fx, value(base01 + y1), value(base11 + y1));
                let v_top = lerp_f32(c.fz, t0, t1);
                delta = v_top - v_bot;
            }
            out[lane] = y.fy[iy].mul_add(delta, v_bot);
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn eval_packet8_avx2_into(
        &self,
        col: usize,
        iy0: usize,
        size_y: usize,
        slots: &mut [[f32; 8]],
    ) {
        use std::arch::x86_64::{
            __m256, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_set1_ps,
            _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm256_unpackhi_ps,
            _mm256_unpacklo_ps,
        };

        #[inline(always)]
        unsafe fn lerp8(t: __m256, a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_fmadd_ps(t, _mm256_sub_ps(b, a), a) }
        }

        /// Transposes eight rows (each row = eight members) into eight member
        /// columns (each column = eight Y lanes).
        #[inline(always)]
        unsafe fn transpose8(rows: [__m256; 8]) -> [__m256; 8] {
            unsafe {
                let t0 = _mm256_unpacklo_ps(rows[0], rows[1]);
                let t1 = _mm256_unpackhi_ps(rows[0], rows[1]);
                let t2 = _mm256_unpacklo_ps(rows[2], rows[3]);
                let t3 = _mm256_unpackhi_ps(rows[2], rows[3]);
                let t4 = _mm256_unpacklo_ps(rows[4], rows[5]);
                let t5 = _mm256_unpackhi_ps(rows[4], rows[5]);
                let t6 = _mm256_unpacklo_ps(rows[6], rows[7]);
                let t7 = _mm256_unpackhi_ps(rows[6], rows[7]);

                let tt0 = _mm256_shuffle_ps(t0, t2, 0x44);
                let tt1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                let tt2 = _mm256_shuffle_ps(t1, t3, 0x44);
                let tt3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                let tt4 = _mm256_shuffle_ps(t4, t6, 0x44);
                let tt5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                let tt6 = _mm256_shuffle_ps(t5, t7, 0x44);
                let tt7 = _mm256_shuffle_ps(t5, t7, 0xEE);

                [
                    _mm256_permute2f128_ps(tt0, tt4, 0x20),
                    _mm256_permute2f128_ps(tt1, tt5, 0x20),
                    _mm256_permute2f128_ps(tt2, tt6, 0x20),
                    _mm256_permute2f128_ps(tt3, tt7, 0x20),
                    _mm256_permute2f128_ps(tt0, tt4, 0x31),
                    _mm256_permute2f128_ps(tt1, tt5, 0x31),
                    _mm256_permute2f128_ps(tt2, tt6, 0x31),
                    _mm256_permute2f128_ps(tt3, tt7, 0x31),
                ]
            }
        }

        let max_y = size_y - 1;
        let first_iy = iy0.min(max_y);
        let last_iy = (iy0 + 7).min(max_y);
        if iy0 + 8 > size_y || self.y.cy0[first_iy] != self.y.cy0[last_iy] {
            for (member, &reg) in self.members.iter().enumerate() {
                slots[reg] = self.eval_member_scalar(member, col, iy0, size_y);
            }
            return;
        }

        let c = &self.columns[col];
        let y = &*self.y;
        let (base00, base10, base01, base11) = (
            c.base00 as usize,
            c.base10 as usize,
            c.base01 as usize,
            c.base11 as usize,
        );
        let y0 = y.cy0[iy0];
        let y1 = y.cy1[iy0];
        let fx = _mm256_set1_ps(c.fx);
        let fz = _mm256_set1_ps(c.fz);
        let load = |idx: usize| unsafe { _mm256_loadu_ps(self.coarse.as_ptr().add(idx * 8)) };
        let b0 = unsafe { lerp8(fx, load(base00 + y0), load(base10 + y0)) };
        let b1 = unsafe { lerp8(fx, load(base01 + y0), load(base11 + y0)) };
        let v_bot = unsafe { lerp8(fz, b0, b1) };
        let t0 = unsafe { lerp8(fx, load(base00 + y1), load(base10 + y1)) };
        let t1 = unsafe { lerp8(fx, load(base01 + y1), load(base11 + y1)) };
        let v_top = unsafe { lerp8(fz, t0, t1) };
        let delta = _mm256_sub_ps(v_top, v_bot);
        let mut rows = [_mm256_set1_ps(0.0); 8];
        for (lane, row) in rows.iter_mut().enumerate() {
            let fy = _mm256_set1_ps(y.fy[iy0 + lane]);
            *row = _mm256_fmadd_ps(fy, delta, v_bot);
        }
        let columns = unsafe { transpose8(rows) };
        for (member, &reg) in self.members.iter().enumerate() {
            unsafe { _mm256_storeu_ps(slots[reg].as_mut_ptr(), columns[member]) };
        }
    }
}
