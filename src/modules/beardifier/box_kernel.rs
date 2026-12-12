//! AVX2 kernel for `BEARD_BOX` rigid pieces.

use super::get_beard_contribution;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_beard_box_lanes_avx2(
    out: &mut [f32],
    y0: i32,
    ground_y: i32,
    box_max_y: i32,
    dx: i32,
    dz: i32,
    kernel: &[f32],
    kernel_base: usize,
    scale: f32,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_castpd_si256, _mm256_castps128_ps256, _mm256_castps256_ps128,
        _mm256_castsi256_pd, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_div_ps,
        _mm256_extractf128_ps, _mm256_insertf128_ps, _mm256_loadu_ps, _mm256_mul_pd, _mm256_mul_ps,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_ps, _mm256_srli_epi64,
        _mm256_storeu_ps, _mm256_sub_epi64, _mm256_sub_pd, _mm256_xor_ps,
    };

    let x2 = dx as f32 * dx as f32;
    let z2 = dz as f32 * dz as f32;
    let half_offset = _mm256_set1_ps(0.5);
    let sign = _mm256_set1_ps(-0.0);
    let two = _mm256_set1_ps(2.0);
    let magic = _mm256_set1_epi64x(0x5fe6_eb50_c7b5_37aa_u64 as i64);
    let three_halves = _mm256_set1_pd(1.5);
    let half_d = _mm256_set1_pd(0.5);
    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let scale_v = _mm256_set1_ps(scale);

    let quake = |value: std::arch::x86_64::__m256d| {
        let bits = _mm256_castpd_si256(value);
        let estimate = _mm256_castsi256_pd(_mm256_sub_epi64(magic, _mm256_srli_epi64(bits, 1)));
        let half = _mm256_mul_pd(half_d, value);
        let correction = _mm256_mul_pd(_mm256_mul_pd(half, estimate), estimate);
        _mm256_mul_pd(estimate, _mm256_sub_pd(three_halves, correction))
    };

    let mut i = 0usize;
    while i + 8 <= out.len() {
        let block_y = y0 + i as i32;
        let off0 = (ground_y - block_y).max(block_y - box_max_y).max(0);
        let off7 = (ground_y - (block_y + 7))
            .max((block_y + 7) - box_max_y)
            .max(0);
        if (0..8).all(|lane| {
            let by = block_y + lane;
            (ground_y - by).max(by - box_max_y).max(0) > 11
        }) {
            i += 8;
            continue;
        }
        let kernel_v = if off0 == off7 {
            if off0 > 11 {
                i += 8;
                continue;
            }
            _mm256_set1_ps(kernel[kernel_base + off0 as usize + 12])
        } else if off7 == off0 + 7 && off0 + 7 <= 11 {
            unsafe { _mm256_loadu_ps(kernel.as_ptr().add(kernel_base + off0 as usize + 12)) }
        } else {
            for lane in 0..8 {
                let by = block_y + lane;
                let dy = by - ground_y;
                let offset = (ground_y - by).max(by - box_max_y).max(0);
                out[i + lane as usize] +=
                    get_beard_contribution(dx, offset, dz, dy, kernel) * scale;
            }
            i += 8;
            continue;
        };

        let base = _mm256_set1_ps((block_y - ground_y) as f32);
        let dy = _mm256_add_ps(base, lanes);
        let half_y = _mm256_add_ps(dy, half_offset);
        let ds = _mm256_add_ps(
            _mm256_add_ps(_mm256_set1_ps(x2), _mm256_mul_ps(half_y, half_y)),
            _mm256_set1_ps(z2),
        );
        let value = _mm256_div_ps(ds, two);
        let lo = quake(_mm256_cvtps_pd(_mm256_castps256_ps128(value)));
        let hi = quake(_mm256_cvtps_pd(_mm256_extractf128_ps(value, 1)));
        let inv = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm256_cvtpd_ps(lo)),
            _mm256_cvtpd_ps(hi),
            1,
        );
        let factor = _mm256_div_ps(_mm256_mul_ps(_mm256_xor_ps(half_y, sign), inv), two);
        let contrib = _mm256_mul_ps(_mm256_mul_ps(factor, kernel_v), scale_v);
        let current = unsafe { _mm256_loadu_ps(out.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(current, contrib)) };
        i += 8;
    }
    for lane in i..out.len() {
        let by = y0 + lane as i32;
        let dy = by - ground_y;
        let offset = (ground_y - by).max(by - box_max_y).max(0);
        out[lane] += get_beard_contribution(dx, offset, dz, dy, kernel) * scale;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn add_beard_box_range(
    out: &mut [f32],
    y0: i32,
    ground_y: i32,
    box_max_y: i32,
    dx: i32,
    dz: i32,
    kernel: &[f32],
    kernel_base: i32,
    step_y: i32,
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if step_y == 1 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature check confirmed AVX2 support.
        unsafe {
            add_beard_box_lanes_avx2(
                out,
                y0,
                ground_y,
                box_max_y,
                dx,
                dz,
                kernel,
                kernel_base as usize,
                scale,
            );
        }
        return;
    }
    for (lane, value) in out.iter_mut().enumerate() {
        let by = y0 + (lane as i32).wrapping_mul(step_y);
        let dy = by - ground_y;
        let offset = (ground_y - by).max(by - box_max_y).max(0);
        *value += get_beard_contribution(dx, offset, dz, dy, kernel) * scale;
    }
}
