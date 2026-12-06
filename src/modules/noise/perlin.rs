//! Core 3D Perlin permutation tables, gradient tables, and direct-buffer octave evaluator.

use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};
use rayon::prelude::*;

use crate::buffer::with_direct_bytes_mut;
use crate::config::CremaModule;
use crate::stats;


pub(super) const GRAD_XF: [f32; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
pub(super) const GRAD_YF: [f32; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
pub(super) const GRAD_ZF: [f32; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

const WRAP_ROUND_OFF: f64 = 33_554_432.0; // 2^25, matches GradientNoise.ROUND_OFF
const WRAP_HALF: f64 = 16_777_216.0;

#[inline(always)]
pub(super) fn wrap_coord(v: f64) -> f64 {
    if (-WRAP_HALF..WRAP_HALF).contains(&v) {
        v
    } else {
        v - (v / WRAP_ROUND_OFF + 0.5).floor() * WRAP_ROUND_OFF
    }
}

#[inline(always)]
pub(super) fn smoothstep_f32(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
pub(super) fn grad_dot_xz_f32(hash: u8, x: f32, z: f32) -> f32 {
    let idx = (hash & 15) as usize;
    GRAD_XF[idx] * x + GRAD_ZF[idx] * z
}

#[inline(always)]
pub(super) fn grad_y_f32(hash: u8) -> f32 {
    GRAD_YF[(hash & 15) as usize]
}

#[inline(always)]
pub(super) fn lerp_f32(t: f32, a: f32, b: f32) -> f32 {
    t.mul_add(b - a, a)
}

#[inline(always)]
pub(super) fn compute_fudge_y(y: f64, y_frac: f64, fudge_y_scale: f64) -> f64 {
    let clamped = if y >= 0.0 && y < y_frac { y } else { y_frac };
    ((clamped / fudge_y_scale + (1.0e-7_f32 as f64)).floor() as i32 as f64) * fudge_y_scale
}

/// Standard Minecraft 16-vector 3D Perlin gradient table.
const GRAD_X: [f64; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
const GRAD_Y: [f64; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
const GRAD_Z: [f64; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

/// Precomputed 512-entry doubled permutation table (avoids `& 255` in inner loops).
#[derive(Clone)]
pub struct PerlinPerm {
    perm: [u8; 512],
}

impl PerlinPerm {
    /// Deterministic Fisher-Yates permutation seeded via SplitMix64 (matches MC
    /// `ImprovedNoise` permutation structure).
    pub fn from_seed(seed: i64) -> Self {
        let mut p = [0u8; 256];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut state = seed as u64;
        for i in (1..256).rev() {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let j = (z as usize) % (i + 1);
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        perm[..256].copy_from_slice(&p);
        perm[256..].copy_from_slice(&p);
        Self { perm }
    }

    #[inline(always)]
    fn grad(hash: u8, x: f64, y: f64, z: f64) -> f64 {
        let idx = (hash & 15) as usize;
        GRAD_X[idx] * x + GRAD_Y[idx] * y + GRAD_Z[idx] * z
    }

    #[inline(always)]
    fn fade(t: f64) -> f64 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    #[inline(always)]
    fn lerp(t: f64, a: f64, b: f64) -> f64 {
        a + t * (b - a)
    }

    /// Evaluates a single 3D Perlin noise sample.
    #[inline(always)]
    pub fn sample(&self, x: f64, y: f64, z: f64) -> f64 {
        let xf_floor = x.floor();
        let yf_floor = y.floor();
        let zf_floor = z.floor();

        let xi = (xf_floor as i32 & 255) as usize;
        let yi = (yf_floor as i32 & 255) as usize;
        let zi = (zf_floor as i32 & 255) as usize;

        let xf = x - xf_floor;
        let yf = y - yf_floor;
        let zf = z - zf_floor;

        let u = Self::fade(xf);
        let v = Self::fade(yf);
        let w = Self::fade(zf);

        let p = &self.perm;
        let a = p[xi] as usize + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let b = p[xi + 1] as usize + yi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;

        let x1 = Self::lerp(
            u,
            Self::grad(p[aa], xf, yf, zf),
            Self::grad(p[ba], xf - 1.0, yf, zf),
        );
        let x2 = Self::lerp(
            u,
            Self::grad(p[ab], xf, yf - 1.0, zf),
            Self::grad(p[bb], xf - 1.0, yf - 1.0, zf),
        );
        let y1 = Self::lerp(v, x1, x2);

        let x3 = Self::lerp(
            u,
            Self::grad(p[aa + 1], xf, yf, zf - 1.0),
            Self::grad(p[ba + 1], xf - 1.0, yf, zf - 1.0),
        );
        let x4 = Self::lerp(
            u,
            Self::grad(p[ab + 1], xf, yf - 1.0, zf - 1.0),
            Self::grad(p[bb + 1], xf - 1.0, yf - 1.0, zf - 1.0),
        );
        let y2 = Self::lerp(v, x3, x4);

        Self::lerp(w, y1, y2)
    }
}

/// Fills `out` (length `size_x * size_y * size_z`, laid out `[y][z][x]`) with
/// multi-octave 3D Perlin noise in parallel across Y slices.
#[allow(clippy::too_many_arguments)]
pub fn fill_octave_noise_3d(
    out: &mut [f64],
    seed: i64,
    octaves: usize,
    origin_x: f64,
    origin_y: f64,
    origin_z: f64,
    scale_x: f64,
    scale_y: f64,
    scale_z: f64,
    size_x: usize,
    size_y: usize,
    size_z: usize,
) {
    let slice_len = size_x * size_z;
    assert!(out.len() >= slice_len * size_y);

    let perms: Vec<PerlinPerm> = (0..octaves)
        .map(|o| PerlinPerm::from_seed(seed.wrapping_add((o as i64).wrapping_mul(0x517C_C1B7))))
        .collect();

    // Parallelize across Y slices so each worker thread writes a disjoint
    // contiguous memory slice with zero contention.
    out[..slice_len * size_y]
        .par_chunks_mut(slice_len)
        .enumerate()
        .for_each(|(iy, plane)| {
            let wy = origin_y + (iy as f64) * scale_y;
            for iz in 0..size_z {
                let wz = origin_z + (iz as f64) * scale_z;
                let row = &mut plane[iz * size_x..(iz + 1) * size_x];
                for (ix, cell) in row.iter_mut().enumerate() {
                    let wx = origin_x + (ix as f64) * scale_x;
                    let mut sum = 0.0;
                    let mut amp = 1.0;
                    let mut freq = 1.0;
                    for perm in &perms {
                        sum += perm.sample(wx * freq, wy * freq, wz * freq) * amp;
                        amp *= 0.5;
                        freq *= 2.0;
                    }
                    *cell = sum;
                }
            }
        });
}

/// Zero-copy JNI entrypoint: fills a native-endian `DirectByteBuffer` of `f64`
/// values (`size_x * size_y * size_z * 8` bytes) with multi-octave 3D noise.
///
/// Returns the number of samples written, or `-1` if the noise module is disabled.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn fill_chunk_noise(
    ctx: &mut NativeContext,
    out_buf: JvmObject,
    seed: i64,
    octaves: i32,
    origin_x: f64,
    origin_y: f64,
    origin_z: f64,
    scale_x: f64,
    scale_y: f64,
    scale_z: f64,
    size_x: i32,
    size_y: i32,
    size_z: i32,
) -> Result<i32, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(-1);
    }
    if octaves <= 0 || size_x <= 0 || size_y <= 0 || size_z <= 0 {
        return Err(NativeError::java(
            "java/lang/IllegalArgumentException",
            "octaves and grid dimensions must be positive",
        ));
    }

    let total = (size_x as usize)
        .checked_mul(size_y as usize)
        .and_then(|v| v.checked_mul(size_z as usize))
        .ok_or_else(|| {
            NativeError::java("java/lang/IllegalArgumentException", "grid size overflow")
        })?;
    let required_bytes = total * std::mem::size_of::<f64>();

    let env = ctx.env()?;
    with_direct_bytes_mut(&env, &out_buf, |bytes| {
        if bytes.len() < required_bytes {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                format!(
                    "output DirectByteBuffer too small: got {} bytes, need {}",
                    bytes.len(),
                    required_bytes
                ),
            ));
        }
        // Check 8-byte alignment for zero-copy f64 slice cast; DirectByteBuffer
        // allocations from ByteBuffer.allocateDirect are always page/8-byte aligned.
        let (prefix, floats, _suffix) = unsafe { bytes[..required_bytes].align_to_mut::<f64>() };
        if prefix.is_empty() && floats.len() == total {
            fill_octave_noise_3d(
                floats,
                seed,
                octaves as usize,
                origin_x,
                origin_y,
                origin_z,
                scale_x,
                scale_y,
                scale_z,
                size_x as usize,
                size_y as usize,
                size_z as usize,
            );
        } else {
            let mut tmp = vec![0.0f64; total];
            fill_octave_noise_3d(
                &mut tmp,
                seed,
                octaves as usize,
                origin_x,
                origin_y,
                origin_z,
                scale_x,
                scale_y,
                scale_z,
                size_x as usize,
                size_y as usize,
                size_z as usize,
            );
            for (i, val) in tmp.iter().enumerate() {
                bytes[i * 8..(i + 1) * 8].copy_from_slice(&val.to_ne_bytes());
            }
        }
        stats::record_noise();
        Ok(total as i32)
    })
}
