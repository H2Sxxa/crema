//! Native 3D Perlin / multi-octave terrain noise engine.
//!
//! Evaluates full Minecraft chunk noise volumes (e.g. 16×16×384 or 4×4×48
//! density cells) in parallel across CPU cores using cache-friendly SoA loops
//! and LLVM auto-vectorization, writing directly into a zero-copy
//! `DirectByteBuffer`.

use mocha_jvm::jni::objects::{JByteArray, JFloatArray, ReleaseMode};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};
use rayon::prelude::*;

use crate::buffer::with_direct_bytes_mut;
use crate::config::CremaModule;
use crate::stats;

const GRAD_XF: [f32; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];
const GRAD_YF: [f32; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];
const GRAD_ZF: [f32; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

const WRAP_ROUND_OFF: f64 = 33_554_432.0; // 2^25, matches GradientNoise.ROUND_OFF
const WRAP_HALF: f64 = 16_777_216.0;

#[inline(always)]
fn wrap_coord(v: f64) -> f64 {
    if (-WRAP_HALF..WRAP_HALF).contains(&v) {
        v
    } else {
        v - (v / WRAP_ROUND_OFF + 0.5).floor() * WRAP_ROUND_OFF
    }
}

#[inline(always)]
fn smoothstep_f32(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn grad_dot_f32(hash: u8, x: f32, y: f32, z: f32) -> f32 {
    let idx = (hash & 15) as usize;
    GRAD_XF[idx] * x + GRAD_YF[idx] * y + GRAD_ZF[idx] * z
}

#[inline(always)]
fn lerp_f32(t: f32, a: f32, b: f32) -> f32 {
    a + t * (b - a)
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
#[mocha_native(class = "dev/crema/engine/NoiseNative")]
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

/// Evaluates `PerlinNoise#addToVolume` over a `(sizeZ, sizeX, sizeY)` volume
/// (`index = (z * sizeX + x) * sizeY + y`), accumulating `sample * amplitude`
/// into `values`.
#[allow(clippy::too_many_arguments)]
pub fn add_perlin_to_volume_f32(
    perms_256: &[u8; 256],
    offset_x: f64,
    offset_y: f64,
    offset_z: f64,
    values: &mut [f32],
    size_x: usize,
    size_y: usize,
    size_z: usize,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
    xz_scale: f64,
    y_scale: f64,
    amplitude: f32,
) {
    let total = size_x * size_y * size_z;
    if total == 0 || values.len() < total {
        return;
    }

    let mut p = [0u8; 512];
    p[..256].copy_from_slice(perms_256);
    p[256..].copy_from_slice(perms_256);

    // Precompute Y coordinates once (reused across all Z * X columns).
    let mut yi_tab = [0usize; 512];
    let mut yf_tab = [0.0f32; 512];
    let mut v_tab = [0.0f32; 512];
    let y_len = size_y.min(512);
    for iy in 0..y_len {
        let wy = wrap_coord((min_y + (iy as i32) * step_y) as f64 * y_scale) + offset_y;
        let y_floor = wy.floor();
        yi_tab[iy] = (y_floor as i32 & 255) as usize;
        let yf = (wy - y_floor) as f32;
        yf_tab[iy] = yf;
        v_tab[iy] = smoothstep_f32(yf);
    }

    let eval_column = |iz: usize, ix: usize, col: &mut [f32]| {
        let wz = wrap_coord((min_z + (iz as i32) * step_z) as f64 * xz_scale) + offset_z;
        let z_floor = wz.floor();
        let zi = (z_floor as i32 & 255) as usize;
        let zf = (wz - z_floor) as f32;
        let w = smoothstep_f32(zf);

        let wx = wrap_coord((min_x + (ix as i32) * step_x) as f64 * xz_scale) + offset_x;
        let x_floor = wx.floor();
        let xi = (x_floor as i32 & 255) as usize;
        let xf = (wx - x_floor) as f32;
        let u = smoothstep_f32(xf);

        let px0 = p[xi] as usize;
        let px1 = p[xi + 1] as usize;
        let xf1 = xf - 1.0;
        let zf1 = zf - 1.0;

        for (iy, cell) in col.iter_mut().enumerate().take(size_y) {
            let (yi, yf, v) = if iy < y_len {
                (yi_tab[iy], yf_tab[iy], v_tab[iy])
            } else {
                let wy = wrap_coord((min_y + (iy as i32) * step_y) as f64 * y_scale) + offset_y;
                let y_floor = wy.floor();
                let yf = (wy - y_floor) as f32;
                ((y_floor as i32 & 255) as usize, yf, smoothstep_f32(yf))
            };
            let yf1 = yf - 1.0;

            let a = px0 + yi;
            let b = px1 + yi;
            let aa = p[a] as usize + zi;
            let ab = p[a + 1] as usize + zi;
            let ba = p[b] as usize + zi;
            let bb = p[b + 1] as usize + zi;

            let x1 = lerp_f32(
                u,
                grad_dot_f32(p[aa], xf, yf, zf),
                grad_dot_f32(p[ba], xf1, yf, zf),
            );
            let x2 = lerp_f32(
                u,
                grad_dot_f32(p[ab], xf, yf1, zf),
                grad_dot_f32(p[bb], xf1, yf1, zf),
            );
            let y1 = lerp_f32(v, x1, x2);

            let x3 = lerp_f32(
                u,
                grad_dot_f32(p[aa + 1], xf, yf, zf1),
                grad_dot_f32(p[ba + 1], xf1, yf, zf1),
            );
            let x4 = lerp_f32(
                u,
                grad_dot_f32(p[ab + 1], xf, yf1, zf1),
                grad_dot_f32(p[bb + 1], xf1, yf1, zf1),
            );
            let y2 = lerp_f32(v, x3, x4);

            *cell += lerp_f32(w, y1, y2) * amplitude;
        }
    };

    // Parallelize large volumes across `(z, x)` columns; run small volumes inline to avoid thread-pool overhead.
    if total >= 2048 {
        values[..total]
            .par_chunks_mut(size_y)
            .enumerate()
            .for_each(|(col_idx, col)| {
                let iz = col_idx / size_x;
                let ix = col_idx % size_x;
                eval_column(iz, ix, col);
            });
    } else {
        for (col_idx, col) in values[..total].chunks_mut(size_y).enumerate() {
            let iz = col_idx / size_x;
            let ix = col_idx % size_x;
            eval_column(iz, ix, col);
        }
    }
}

/// Real MC 26.3 Mixin entrypoint for `PerlinNoise#addToVolume(DensityBuffer, DensityVolume, double, double, float)`.
///
/// Uses zero-copy `GetPrimitiveArrayCritical` on `DensityBuffer.values` (`float[]`),
/// precomputed Y tables, and Rayon column parallelism for large volumes.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = "dev/crema/engine/NoiseNative")]
pub fn add_perlin_to_volume_object(
    ctx: &mut NativeContext,
    noise_obj: JvmObject,
    buffer_obj: JvmObject,
    volume_obj: JvmObject,
    xz_scale: f64,
    y_scale: f64,
    amplitude: f32,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    noise_obj.with_jobject(|noise| {
        buffer_obj.with_jobject(|buf| {
            volume_obj.with_jobject(|vol| {
                if noise.is_null() || buf.is_null() || vol.is_null() {
                    return Ok::<_, NativeError>(false);
                }
                let perms_obj = env.get_field(noise, "perms", "[B")?.l()?;
                if perms_obj.is_null() {
                    return Ok(false);
                }
                let perms_arr = JByteArray::from(perms_obj);
                if env.get_array_length(&perms_arr)? < 256 {
                    return Ok(false);
                }
                let mut perms_i8 = [0i8; 256];
                env.get_byte_array_region(&perms_arr, 0, &mut perms_i8)?;
                let perms_u8: [u8; 256] = unsafe { std::mem::transmute(perms_i8) };

                let offset_x = env.get_field(noise, "offsetX", "D")?.d()?;
                let offset_y = env.get_field(noise, "offsetY", "D")?.d()?;
                let offset_z = env.get_field(noise, "offsetZ", "D")?.d()?;

                let size_x = env.get_field(vol, "sizeX", "I")?.i()? as usize;
                let size_y = env.get_field(vol, "sizeY", "I")?.i()? as usize;
                let size_z = env.get_field(vol, "sizeZ", "I")?.i()? as usize;
                let min_x = env.get_field(vol, "minBlockX", "I")?.i()?;
                let min_y = env.get_field(vol, "minBlockY", "I")?.i()?;
                let min_z = env.get_field(vol, "minBlockZ", "I")?.i()?;
                let step_x = env.get_field(vol, "stepBlockX", "I")?.i()?;
                let step_y = env.get_field(vol, "stepBlockY", "I")?.i()?;
                let step_z = env.get_field(vol, "stepBlockZ", "I")?.i()?;

                let values_obj = env.get_field(buf, "values", "[F")?.l()?;
                if values_obj.is_null() {
                    return Ok(false);
                }
                let values_arr = JFloatArray::from(values_obj);

                // SAFETY: `values_arr` is a live `float[]`; no JNI calls occur inside the critical section.
                let mut elems = unsafe {
                    env.get_array_elements_critical(&values_arr, ReleaseMode::CopyBack)?
                };
                let slice = unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr(), elems.len()) };

                add_perlin_to_volume_f32(
                    &perms_u8,
                    offset_x,
                    offset_y,
                    offset_z,
                    slice,
                    size_x,
                    size_y,
                    size_z,
                    min_x,
                    min_y,
                    min_z,
                    step_x,
                    step_y,
                    step_z,
                    xz_scale,
                    y_scale,
                    amplitude,
                );
                drop(elems);

                stats::record_noise();
                Ok(true)
            })
        })
    })
}
