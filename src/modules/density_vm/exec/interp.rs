//! Compact on-the-fly trilinear interpolation for `InterpolatedFunction$Sampler`.

use std::cell::RefCell;
use std::sync::Arc;

use crate::modules::noise::{VolumeGrid, lerp_f32};

/// Per-column constants for 8-lane trilinear interpolation.
#[derive(Clone, Copy)]
struct InterpColumn {
    base00: u32,
    base10: u32,
    base01: u32,
    base11: u32,
    fx: f32,
    fz: f32,
}

struct InterpY {
    cy0: Vec<usize>,
    cy1: Vec<usize>,
    fy: Vec<f32>,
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
}

impl PreparedInterpolated {
    pub(super) fn prepare(
        coarse: Arc<Vec<f32>>,
        coarse_grid: VolumeGrid,
        dst_grid: VolumeGrid,
        cell_xz: usize,
        cell_y: usize,
    ) -> Self {
        let (c_sx, c_sy, c_sz) = (coarse_grid.size.x, coarse_grid.size.y, coarse_grid.size.z);
        let d_sx = dst_grid.size.x;
        let d_sz = dst_grid.size.z;
        let inv_xz = 1.0f32 / (cell_xz as f32);
        let max_cx = c_sx.saturating_sub(1);
        let max_cz = c_sz.saturating_sub(1);

        let mut columns = Vec::with_capacity(d_sx * d_sz);
        for col in 0..d_sx * d_sz {
            let ix = col % d_sx;
            let iz = col / d_sx;
            let rel_x = (dst_grid.min.x + ix as i32 - coarse_grid.min.x).max(0) as usize;
            let rel_z = (dst_grid.min.z + iz as i32 - coarse_grid.min.z).max(0) as usize;
            let cx0 = (rel_x / cell_xz).min(max_cx);
            let cx1 = (cx0 + 1).min(max_cx);
            let cz0 = (rel_z / cell_xz).min(max_cz);
            let cz1 = (cz0 + 1).min(max_cz);
            columns.push(InterpColumn {
                base00: ((cz0 * c_sx + cx0) * c_sy) as u32,
                base10: ((cz0 * c_sx + cx1) * c_sy) as u32,
                base01: ((cz1 * c_sx + cx0) * c_sy) as u32,
                base11: ((cz1 * c_sx + cx1) * c_sy) as u32,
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
        }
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
