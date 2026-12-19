//! Eight-lane Y-packet noise evaluation.

use super::super::{NoiseScale, VolumeGrid};
use super::NoiseLayerSpec;
use super::prepare::{ColumnLayer, FaceCarry, PreparedLayer, cell_faces};

/// Scalar fallback for one layer over 8 (possibly clamped) Y lanes.
#[inline(always)]
fn apply_layer_scalar(
    layer: &PreparedLayer,
    column: &ColumnLayer,
    iz: usize,
    ys: &[usize; 8],
    lanes: usize,
    state: &mut FaceCarry,
    out: &mut [f32; 8],
) {
    let zi = layer.z.get(iz).i;
    let mut cur_yi = usize::MAX;
    let mut coeff = [0.0f32; 4];
    for (lane, &iy) in ys.iter().take(lanes).enumerate() {
        let yi = layer.y.yi[iy];
        if yi != cur_yi {
            cur_yi = yi;
            coeff = cell_faces(
                &layer.p16,
                &column.dot,
                column.u,
                column.w,
                column.px0,
                column.px1,
                yi,
                zi,
                state,
            );
        }

        let [bot_xz, bot_y, top_xz, top_y] = coeff;
        let yf = layer.y.yf[iy];
        let v = layer.y.v[iy];
        let y_bot = bot_y.mul_add(yf, bot_xz);
        let y_top = top_y.mul_add(yf - 1.0, top_xz);
        let sample = v.mul_add(y_top - y_bot, y_bot);
        out[lane] = sample.mul_add(column.amp, out[lane]);
    }
}

pub struct PreparedNoiseStack<'a> {
    layers: Vec<PreparedLayer<'a>>,
    size_y: usize,
    use_avx2: bool,
}

impl<'a> PreparedNoiseStack<'a> {
    pub fn prepare(layers: &'a [NoiseLayerSpec], grid: VolumeGrid, scale: NoiseScale) -> Self {
        let prepared: Vec<PreparedLayer<'_>> = layers
            .iter()
            .map(|l| PreparedLayer::prepare(l, grid, scale))
            .collect();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;
        Self {
            layers: prepared,
            size_y: grid.size.y,
            use_avx2,
        }
    }

    /// Number of layers in this prepared stack.
    #[inline]
    pub(crate) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Fills the per-layer column constants for the given `(iz, ix)`.
    ///
    /// These depend only on `ix`/`iz`, so a column walker builds them once and
    /// reuses them for every 8-lane packet.
    pub(crate) fn fill_column_state(&self, iz: usize, ix: usize, out: &mut [ColumnLayer]) {
        debug_assert!(out.len() >= self.layers.len());
        for (dst, layer) in out.iter_mut().zip(&self.layers) {
            let x = layer.x.get(ix);
            let z = layer.z.get(iz);
            let pair = layer.p16[x.i];
            *dst = ColumnLayer {
                dot: super::prepare::build_dot_tables(x.f, z.f, x.f - 1.0, z.f - 1.0),
                px0: (pair & 0xff) as usize,
                px1: (pair >> 8) as usize,
                u: x.u,
                w: z.u,
                amp: layer.amplitude,
            };
        }
    }

    /// Evaluates the stack over a full volume using the fused column kernel.
    pub(crate) fn eval_volume(&self, dst: &mut [f32], grid: VolumeGrid) {
        let size_x = grid.size.x;
        let size_y = grid.size.y;
        let size_z = grid.size.z;
        let total = grid.total();
        if total == 0 || dst.len() < total || size_y == 0 {
            return;
        }
        let layout = crate::versions::density_layout();
        for (col_idx, col) in dst[..total].chunks_exact_mut(size_y).enumerate() {
            super::column::eval_prepared_column(
                &self.layers,
                self.use_avx2,
                size_x,
                size_z,
                layout,
                col_idx,
                col,
            );
        }
    }

    #[inline(always)]
    fn eval_packet8_inner(
        &self,
        iz: usize,
        iy0: usize,
        carry: &mut [FaceCarry],
        columns: &[ColumnLayer],
    ) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        if self.size_y == 0 {
            return out;
        }
        let lanes = (self.size_y - iy0).min(8);
        let max_y = self.size_y - 1;
        let ys: [usize; 8] = [
            iy0.min(max_y),
            (iy0 + 1).min(max_y),
            (iy0 + 2).min(max_y),
            (iy0 + 3).min(max_y),
            (iy0 + 4).min(max_y),
            (iy0 + 5).min(max_y),
            (iy0 + 6).min(max_y),
            (iy0 + 7).min(max_y),
        ];
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            apply_layer_scalar(
                layer,
                &columns[layer_idx],
                iz,
                &ys,
                lanes,
                &mut carry[layer_idx],
                &mut out,
            );
        }
        out
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn eval_packet8_avx2(
        &self,
        iz: usize,
        iy0: usize,
        carry: &mut [FaceCarry],
        columns: &[ColumnLayer],
    ) -> [f32; 8] {
        use std::arch::x86_64::{
            _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
            _mm256_sub_ps,
        };

        let mut out = [0.0f32; 8];
        if self.size_y == 0 {
            return out;
        }
        let lanes = (self.size_y - iy0).min(8);
        let max_y = self.size_y - 1;
        let ys: [usize; 8] = [
            iy0.min(max_y),
            (iy0 + 1).min(max_y),
            (iy0 + 2).min(max_y),
            (iy0 + 3).min(max_y),
            (iy0 + 4).min(max_y),
            (iy0 + 5).min(max_y),
            (iy0 + 6).min(max_y),
            (iy0 + 7).min(max_y),
        ];

        let mut acc = _mm256_setzero_ps();
        let mut in_vec = true;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let column = &columns[layer_idx];
            let full_packet = iy0 + 8 <= self.size_y;
            let uniform = full_packet && layer.y.uniform_cell[iy0 >> 3];
            if !full_packet {
                if in_vec {
                    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc) };
                    in_vec = false;
                }
                apply_layer_scalar(
                    layer,
                    column,
                    iz,
                    &ys,
                    lanes,
                    &mut carry[layer_idx],
                    &mut out,
                );
                continue;
            }
            if !in_vec {
                acc = unsafe { _mm256_loadu_ps(out.as_ptr()) };
                in_vec = true;
            }
            let zi = layer.z.get(iz).i;
            let (bot_xz, bot_y, top_xz, top_y) = if uniform {
                let coeff = cell_faces(
                    &layer.p16,
                    &column.dot,
                    column.u,
                    column.w,
                    column.px0,
                    column.px1,
                    layer.y.yi[iy0],
                    zi,
                    &mut carry[layer_idx],
                );
                (
                    _mm256_set1_ps(coeff[0]),
                    _mm256_set1_ps(coeff[1]),
                    _mm256_set1_ps(coeff[2]),
                    _mm256_set1_ps(coeff[3]),
                )
            } else {
                let mut bot_xz = [0.0f32; 8];
                let mut bot_y = [0.0f32; 8];
                let mut top_xz = [0.0f32; 8];
                let mut top_y = [0.0f32; 8];
                let mut cur_yi = usize::MAX;
                let mut coeff = [0.0f32; 4];
                for lane in 0..8 {
                    let yi = layer.y.yi[iy0 + lane];
                    if yi != cur_yi {
                        cur_yi = yi;
                        coeff = cell_faces(
                            &layer.p16,
                            &column.dot,
                            column.u,
                            column.w,
                            column.px0,
                            column.px1,
                            yi,
                            zi,
                            &mut carry[layer_idx],
                        );
                    }
                    bot_xz[lane] = coeff[0];
                    bot_y[lane] = coeff[1];
                    top_xz[lane] = coeff[2];
                    top_y[lane] = coeff[3];
                }
                unsafe {
                    (
                        _mm256_loadu_ps(bot_xz.as_ptr()),
                        _mm256_loadu_ps(bot_y.as_ptr()),
                        _mm256_loadu_ps(top_xz.as_ptr()),
                        _mm256_loadu_ps(top_y.as_ptr()),
                    )
                }
            };
            let sample = unsafe {
                let yf = _mm256_loadu_ps(layer.y.yf.as_ptr().add(iy0));
                let v = _mm256_loadu_ps(layer.y.v.as_ptr().add(iy0));
                let y_bot = _mm256_fmadd_ps(bot_y, yf, bot_xz);
                let y_top = _mm256_fmadd_ps(top_y, _mm256_sub_ps(yf, _mm256_set1_ps(1.0)), top_xz);
                _mm256_fmadd_ps(v, _mm256_sub_ps(y_top, y_bot), y_bot)
            };
            acc = _mm256_fmadd_ps(sample, _mm256_set1_ps(column.amp), acc);
        }
        if in_vec {
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc) };
        }
        out
    }

    /// Evaluates 8 contiguous Y voxels starting at `iy0` (clamping tail lanes to
    /// `size_y - 1`) directly into an L1-resident `[f32; 8]` packet, keeping one
    /// face cache per layer across consecutive packets in the same Y column.
    #[inline]
    pub(crate) fn eval_packet8_cached(
        &self,
        iz: usize,
        iy0: usize,
        carry: &mut [FaceCarry],
        columns: &[ColumnLayer],
    ) -> [f32; 8] {
        debug_assert_eq!(iy0 % 8, 0, "uniform_cell is indexed by packet");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.use_avx2 {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA support.
            return unsafe { self.eval_packet8_avx2(iz, iy0, carry, columns) };
        }
        self.eval_packet8_inner(iz, iy0, carry, columns)
    }
}
