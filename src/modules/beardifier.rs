//! Native `Beardifier#sampleVolume` fast path.
//!
//! Vanilla's beardifier walks the piece and junction lists once per output
//! voxel. This module copies the small immutable description once per volume,
//! hoists the piece bounds out of the Y loop, and writes directly into
//! `DensityBuffer.values` through a critical array section.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JFloatArray, JObject};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};

use crate::bindings::jdk::JavaUtilList;
use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::config::CremaConfig;
use crate::modules::noise::VolumeGrid;
use crate::package::{pkg, root};

const ENGINE_WORLDGEN: &str = pkg!("engine/WorldgenNative");
const BEARDIFIER_CLASS: &str = "net/minecraft/world/level/levelgen/Beardifier";
const BOUNDING_BOX_DESC: &str = "Lnet/minecraft/world/level/levelgen/structure/BoundingBox;";
const TERRAIN_ADJUSTMENT_DESC: &str =
    "Lnet/minecraft/world/level/levelgen/structure/TerrainAdjustment;";
const BEARD_KERNEL_LEN: usize = 13_824;

const NONE: i32 = 0;
const BURY: i32 = 1;
const BEARD_THIN: i32 = 2;
const BEARD_BOX: i32 = 3;
const ENCAPSULATE: i32 = 4;

#[derive(Clone, Copy)]
struct Bounds {
    min_x: i32,
    min_y: i32,
    min_z: i32,
    max_x: i32,
    max_y: i32,
    max_z: i32,
}

#[derive(Clone, Copy)]
struct Piece {
    bounds: Bounds,
    terrain_adjustment: i32,
    ground_level_delta: i32,
}

#[derive(Clone, Copy)]
struct Junction {
    source_x: i32,
    source_ground_y: i32,
    source_z: i32,
}

struct Volume {
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
    max_x: i32,
    max_y: i32,
    max_z: i32,
}

impl Volume {
    fn read(env: &mut JNIEnv<'_>, volume: &JObject<'_>) -> Result<Self, NativeError> {
        let size_x = McDensityVolume::size_x(env, volume)?;
        let size_y = McDensityVolume::size_y(env, volume)?;
        let size_z = McDensityVolume::size_z(env, volume)?;
        let min_x = McDensityVolume::min_x(env, volume)?;
        let min_y = McDensityVolume::min_y(env, volume)?;
        let min_z = McDensityVolume::min_z(env, volume)?;
        let step_x = McDensityVolume::step_x(env, volume)?;
        let step_y = McDensityVolume::step_y(env, volume)?;
        let step_z = McDensityVolume::step_z(env, volume)?;
        if size_x <= 0 || size_y <= 0 || size_z <= 0 {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                "DensityVolume has non-positive size",
            ));
        }
        if step_x <= 0 || step_y <= 0 || step_z <= 0 {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                "DensityVolume has non-positive step",
            ));
        }
        Ok(Self {
            size_x,
            size_y,
            size_z,
            min_x,
            min_y,
            min_z,
            step_x,
            step_y,
            step_z,
            max_x: min_x.wrapping_add(size_x.wrapping_sub(1).wrapping_mul(step_x)),
            max_y: min_y.wrapping_add(size_y.wrapping_sub(1).wrapping_mul(step_y)),
            max_z: min_z.wrapping_add(size_z.wrapping_sub(1).wrapping_mul(step_z)),
        })
    }

    fn intersects(&self, bounds: &Bounds) -> bool {
        bounds.max_x >= self.min_x
            && bounds.min_x <= self.max_x
            && bounds.max_y >= self.min_y
            && bounds.min_y <= self.max_y
            && bounds.max_z >= self.min_z
            && bounds.min_z <= self.max_z
    }

    fn from_grid(grid: VolumeGrid) -> Option<Self> {
        let size_x = i32::try_from(grid.size.x).ok()?;
        let size_y = i32::try_from(grid.size.y).ok()?;
        let size_z = i32::try_from(grid.size.z).ok()?;
        if size_x <= 0 || size_y <= 0 || size_z <= 0 {
            return None;
        }
        if grid.step.x <= 0 || grid.step.y <= 0 || grid.step.z <= 0 {
            return None;
        }
        Some(Self {
            size_x,
            size_y,
            size_z,
            min_x: grid.min.x,
            min_y: grid.min.y,
            min_z: grid.min.z,
            step_x: grid.step.x,
            step_y: grid.step.y,
            step_z: grid.step.z,
            max_x: grid
                .min
                .x
                .wrapping_add((size_x - 1).wrapping_mul(grid.step.x)),
            max_y: grid
                .min
                .y
                .wrapping_add((size_y - 1).wrapping_mul(grid.step.y)),
            max_z: grid
                .min
                .z
                .wrapping_add((size_z - 1).wrapping_mul(grid.step.z)),
        })
    }

    fn total(&self) -> usize {
        self.size_x as usize * self.size_y as usize * self.size_z as usize
    }
}

/// Immutable per-chunk beardifier description shared by the volume entrypoint
/// and native density-DAG nodes.
pub(crate) struct BeardifierData {
    pub(crate) id: u64,
    affected: Option<Bounds>,
    pieces: Vec<Piece>,
    junctions: Vec<Junction>,
    kernel: &'static [f32],
}

impl BeardifierData {
    fn next_id() -> u64 {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn read(
        env: &mut JNIEnv<'_>,
        beardifier: &JObject<'_>,
    ) -> Result<Self, NativeError> {
        let affected_object = env
            .get_field(beardifier, "affectedBox", BOUNDING_BOX_DESC)?
            .l()?;
        let affected = if affected_object.is_null() {
            None
        } else {
            Some(read_bounds(env, &affected_object)?)
        };
        if affected.is_none() {
            return Ok(Self {
                id: Self::next_id(),
                affected,
                pieces: Vec::new(),
                junctions: Vec::new(),
                kernel: &[],
            });
        }
        let pieces = read_pieces(env, beardifier)?;
        let junctions = read_junctions(env, beardifier)?;
        let kernel = if pieces.is_empty() && junctions.is_empty() {
            &[][..]
        } else {
            beard_kernel(env)?
        };
        Ok(Self {
            id: Self::next_id(),
            affected,
            pieces,
            junctions,
            kernel,
        })
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.affected.is_none() || (self.pieces.is_empty() && self.junctions.is_empty())
    }

    pub(crate) fn fill_grid(&self, dst: &mut [f32], grid: VolumeGrid) -> bool {
        let Some(volume) = Volume::from_grid(grid) else {
            return false;
        };
        self.fill_volume(dst, &volume)
    }

    fn fill_volume(&self, dst: &mut [f32], volume: &Volume) -> bool {
        let total = volume.total();
        if dst.len() < total {
            return false;
        }
        dst[..total].fill(0.0);
        if self.is_zero() {
            return true;
        }
        let Some(affected) = self.affected.as_ref() else {
            return true;
        };
        if !volume.intersects(affected) {
            return true;
        }
        write_volume(
            dst,
            volume,
            affected,
            &self.pieces,
            &self.junctions,
            self.kernel,
        )
    }
}

fn read_bounds(env: &mut JNIEnv<'_>, object: &JObject<'_>) -> Result<Bounds, NativeError> {
    if object.is_null() {
        return Err(NativeError::java(
            "java/lang/IllegalStateException",
            "null BoundingBox",
        ));
    }
    Ok(Bounds {
        min_x: env.get_field(object, "minX", "I")?.i()?,
        min_y: env.get_field(object, "minY", "I")?.i()?,
        min_z: env.get_field(object, "minZ", "I")?.i()?,
        max_x: env.get_field(object, "maxX", "I")?.i()?,
        max_y: env.get_field(object, "maxY", "I")?.i()?,
        max_z: env.get_field(object, "maxZ", "I")?.i()?,
    })
}

fn read_pieces(env: &mut JNIEnv<'_>, beardifier: &JObject<'_>) -> Result<Vec<Piece>, NativeError> {
    let list = env
        .get_field(beardifier, "pieces", "Ljava/util/List;")?
        .l()?;
    if list.is_null() {
        return Ok(Vec::new());
    }
    let len = JavaUtilList::size(env, &list)?;
    if !(0..=4096).contains(&len) {
        return Err(NativeError::java(
            "java/lang/IllegalStateException",
            "Beardifier piece list is out of range",
        ));
    }
    let mut pieces = Vec::with_capacity(len as usize);
    for index in 0..len {
        let rigid = JavaUtilList::get(env, &list, index)?;
        if rigid.is_null() {
            return Err(NativeError::java(
                "java/lang/IllegalStateException",
                "null Beardifier$Rigid",
            ));
        }
        let rigid_box = env.get_field(&rigid, "box", BOUNDING_BOX_DESC)?.l()?;
        let adjustment = env
            .get_field(&rigid, "terrainAdjustment", TERRAIN_ADJUSTMENT_DESC)?
            .l()?;
        if adjustment.is_null() {
            return Err(NativeError::java(
                "java/lang/IllegalStateException",
                "null TerrainAdjustment",
            ));
        }
        let terrain_adjustment = env.call_method(&adjustment, "ordinal", "()I", &[])?.i()?;
        if !(NONE..=ENCAPSULATE).contains(&terrain_adjustment) {
            return Err(NativeError::java(
                "java/lang/IllegalStateException",
                "unsupported TerrainAdjustment",
            ));
        }
        pieces.push(Piece {
            bounds: read_bounds(env, &rigid_box)?,
            terrain_adjustment,
            ground_level_delta: env.get_field(&rigid, "groundLevelDelta", "I")?.i()?,
        });
    }
    Ok(pieces)
}

fn read_junctions(
    env: &mut JNIEnv<'_>,
    beardifier: &JObject<'_>,
) -> Result<Vec<Junction>, NativeError> {
    let list = env
        .get_field(beardifier, "junctions", "Ljava/util/List;")?
        .l()?;
    if list.is_null() {
        return Ok(Vec::new());
    }
    let len = JavaUtilList::size(env, &list)?;
    if !(0..=4096).contains(&len) {
        return Err(NativeError::java(
            "java/lang/IllegalStateException",
            "Beardifier junction list is out of range",
        ));
    }
    let mut junctions = Vec::with_capacity(len as usize);
    for index in 0..len {
        let junction = JavaUtilList::get(env, &list, index)?;
        if junction.is_null() {
            return Err(NativeError::java(
                "java/lang/IllegalStateException",
                "null JigsawJunction",
            ));
        }
        junctions.push(Junction {
            source_x: env.call_method(&junction, "getSourceX", "()I", &[])?.i()?,
            source_ground_y: env
                .call_method(&junction, "getSourceGroundY", "()I", &[])?
                .i()?,
            source_z: env.call_method(&junction, "getSourceZ", "()I", &[])?.i()?,
        });
    }
    Ok(junctions)
}

fn beard_kernel(env: &mut JNIEnv<'_>) -> Result<&'static [f32], NativeError> {
    static KERNEL: OnceLock<Vec<f32>> = OnceLock::new();
    if let Some(kernel) = KERNEL.get() {
        return Ok(kernel.as_slice());
    }
    let class = env.find_class(BEARDIFIER_CLASS)?;
    let object = env.get_static_field(&class, "BEARD_KERNEL", "[F")?.l()?;
    if object.is_null() {
        return Err(NativeError::java(
            "java/lang/IllegalStateException",
            "null Beardifier.BEARD_KERNEL",
        ));
    }
    let array = JFloatArray::from(object);
    let len = env.get_array_length(&array)? as usize;
    if len != BEARD_KERNEL_LEN {
        return Err(NativeError::java(
            "java/lang/IllegalStateException",
            "unexpected Beardifier.BEARD_KERNEL length",
        ));
    }
    let mut kernel = vec![0.0f32; len];
    env.get_float_array_region(&array, 0, &mut kernel)?;
    let _ = KERNEL.set(kernel);
    Ok(KERNEL
        .get()
        .expect("BEARD_KERNEL initialized above")
        .as_slice())
}

#[inline]
fn length_squared_f32(x: f32, y: f32, z: f32) -> f32 {
    x * x + y * y + z * z
}

#[inline]
fn fast_inv_sqrt(value: f64) -> f64 {
    let half = 0.5 * value;
    let bits = value.to_bits();
    let estimate = f64::from_bits(0x5fe6_eb50_c7b5_37aa_u64.wrapping_sub(bits >> 1));
    estimate * (1.5 - half * estimate * estimate)
}

#[inline]
fn get_bury_contribution(dx: f32, dy: f32, dz: f32) -> f32 {
    let distance_squared = length_squared_f32(dx, dy, dz);
    if distance_squared >= 36.0 {
        0.0
    } else {
        1.0 - distance_squared.sqrt() / 6.0
    }
}

#[inline]
fn get_beard_contribution(dx: i32, dy: i32, dz: i32, dy_arg: i32, kernel: &[f32]) -> f32 {
    let kernel_x = dx + 12;
    let kernel_y = dy + 12;
    let kernel_z = dz + 12;
    if !(0..24).contains(&kernel_x) || !(0..24).contains(&kernel_y) || !(0..24).contains(&kernel_z)
    {
        return 0.0;
    }
    let half_y = dy_arg as f32 + 0.5;
    let distance_squared = length_squared_f32(dx as f32, half_y, dz as f32);
    let inv_sqrt = fast_inv_sqrt((distance_squared / 2.0) as f64) as f32;
    let factor = (-half_y) * inv_sqrt / 2.0;
    factor * kernel[((kernel_z * 24 + kernel_x) * 24 + kernel_y) as usize]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_bury_lanes_avx2(out: &mut [f32], y0: i32, ground_y: i32, dx: f32, dz: f32) {
    use std::arch::x86_64::{
        _CMP_LT_OQ, _mm256_add_ps, _mm256_and_ps, _mm256_cmp_ps, _mm256_div_ps, _mm256_loadu_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setr_ps, _mm256_sqrt_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    let x2 = _mm256_set1_ps(dx * dx);
    let z2 = _mm256_set1_ps(dz * dz);
    let half = _mm256_set1_ps(0.5);
    let limit = _mm256_set1_ps(36.0);
    let one = _mm256_set1_ps(1.0);
    let six = _mm256_set1_ps(6.0);
    let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
    let mut i = 0usize;
    while i + 8 <= out.len() {
        let base = _mm256_set1_ps((y0 + i as i32 - ground_y) as f32);
        let dy = _mm256_add_ps(base, lanes);
        let dy2 = _mm256_mul_ps(_mm256_mul_ps(dy, half), _mm256_mul_ps(dy, half));
        let ds = _mm256_add_ps(_mm256_add_ps(x2, dy2), z2);
        let inside = _mm256_cmp_ps(ds, limit, _CMP_LT_OQ);
        let value = _mm256_sub_ps(one, _mm256_div_ps(_mm256_sqrt_ps(ds), six));
        let contrib = _mm256_and_ps(value, inside);
        let current = unsafe { _mm256_loadu_ps(out.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(current, contrib)) };
        i += 8;
    }
    for lane in i..out.len() {
        let dy = y0 + lane as i32 - ground_y;
        out[lane] += get_bury_contribution(dx, dy as f32 / 2.0, dz);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_beard_lanes_avx2(
    out: &mut [f32],
    y0: i32,
    ground_y: i32,
    dx: i32,
    dz: i32,
    kernel: &[f32],
    kernel_y0: usize,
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
        let base = _mm256_set1_ps((y0 + i as i32 - ground_y) as f32);
        let half_y = _mm256_add_ps(_mm256_add_ps(base, lanes), half_offset);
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
        let kernel_v = unsafe { _mm256_loadu_ps(kernel.as_ptr().add(kernel_y0 + i)) };
        let contrib = _mm256_mul_ps(_mm256_mul_ps(factor, kernel_v), scale_v);
        let current = unsafe { _mm256_loadu_ps(out.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(current, contrib)) };
        i += 8;
    }
    for lane in i..out.len() {
        let dy = y0 + lane as i32 - ground_y;
        out[lane] += get_beard_contribution(dx, dy, dz, dy, kernel) * scale;
    }
}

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

#[inline]
fn add_bury_range(out: &mut [f32], y0: i32, ground_y: i32, dx: f32, dz: f32, step_y: i32) {
    #[cfg(target_arch = "x86_64")]
    if step_y == 1 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature check confirmed AVX2 support.
        unsafe { add_bury_lanes_avx2(out, y0, ground_y, dx, dz) };
        return;
    }
    for (lane, value) in out.iter_mut().enumerate() {
        let dy = y0 + (lane as i32).wrapping_mul(step_y) - ground_y;
        *value += get_bury_contribution(dx, dy as f32 / 2.0, dz);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn add_beard_box_range(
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn add_beard_range(
    out: &mut [f32],
    y0: i32,
    ground_y: i32,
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
            add_beard_lanes_avx2(
                out,
                y0,
                ground_y,
                dx,
                dz,
                kernel,
                (kernel_base + (y0 - ground_y) + 12) as usize,
                scale,
            );
        }
        return;
    }
    for (lane, value) in out.iter_mut().enumerate() {
        let by = y0 + (lane as i32).wrapping_mul(step_y);
        let dy = by - ground_y;
        *value += get_beard_contribution(dx, dy, dz, dy, kernel) * scale;
    }
}

#[inline]
fn floor_div(value: i32, divisor: i32) -> i32 {
    let quotient = value / divisor;
    if value % divisor != 0 && value < 0 {
        quotient - 1
    } else {
        quotient
    }
}

/// Intersects `[lo_block, hi_block]` (block coordinates) with the sampled Y
/// lattice and the caller's current column window.
///
/// Both contribution kernels return exactly `0.0` outside their compact
/// support, so skipping those samples leaves the accumulated f32 value
/// bit-identical.
#[allow(clippy::too_many_arguments)]
fn y_window(
    min_y: i32,
    step_y: i32,
    lo_block: i64,
    hi_block: i64,
    cur_lo: usize,
    cur_hi: usize,
) -> Option<(usize, usize)> {
    let base = i64::from(min_y);
    let step = i64::from(step_y);
    let offset_lo = lo_block - base;
    let offset_hi = hi_block - base;
    let lo = offset_lo.div_euclid(step) + i64::from(offset_lo.rem_euclid(step) != 0);
    let hi = offset_hi.div_euclid(step);
    let lo = lo.max(cur_lo as i64);
    let hi = hi.min(cur_hi as i64);
    if lo > hi {
        return None;
    }
    Some((lo as usize, hi as usize))
}

#[allow(clippy::too_many_arguments)]
fn write_volume(
    dst: &mut [f32],
    volume: &Volume,
    affected: &Bounds,
    pieces: &[Piece],
    junctions: &[Junction],
    kernel: &[f32],
) -> bool {
    let min_xi = floor_div(
        affected.min_x.wrapping_sub(volume.min_x).max(0),
        volume.step_x,
    );
    let min_yi = floor_div(
        affected.min_y.wrapping_sub(volume.min_y).max(0),
        volume.step_y,
    );
    let min_zi = floor_div(
        affected.min_z.wrapping_sub(volume.min_z).max(0),
        volume.step_z,
    );
    let max_xi = (volume.size_x - 1).min(floor_div(
        affected.max_x.wrapping_sub(volume.min_x),
        volume.step_x,
    ));
    let max_yi = (volume.size_y - 1).min(floor_div(
        affected.max_y.wrapping_sub(volume.min_y),
        volume.step_y,
    ));
    let max_zi = (volume.size_z - 1).min(floor_div(
        affected.max_z.wrapping_sub(volume.min_z),
        volume.step_z,
    ));
    if min_xi > max_xi || min_yi > max_yi || min_zi > max_zi {
        return true;
    }

    let size_x = volume.size_x as usize;
    let size_y = volume.size_y as usize;
    let min_y = volume.min_y;
    let step_y = volume.step_y;
    let max_yi = max_yi as usize;
    let min_yi = min_yi as usize;

    for zi in min_zi..=max_zi {
        let block_z = volume.min_z.wrapping_add(zi.wrapping_mul(volume.step_z));
        for xi in min_xi..=max_xi {
            let block_x = volume.min_x.wrapping_add(xi.wrapping_mul(volume.step_x));
            let column = (zi as usize * size_x + xi as usize) * size_y;

            for piece in pieces {
                if piece.terrain_adjustment == NONE {
                    continue;
                }
                let dx = piece
                    .bounds
                    .min_x
                    .wrapping_sub(block_x)
                    .max(block_x.wrapping_sub(piece.bounds.max_x))
                    .max(0);
                let dz = piece
                    .bounds
                    .min_z
                    .wrapping_sub(block_z)
                    .max(block_z.wrapping_sub(piece.bounds.max_z))
                    .max(0);
                let ground_y = piece.bounds.min_y.wrapping_add(piece.ground_level_delta);

                match piece.terrain_adjustment {
                    BURY => {
                        let planar_sq =
                            i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz);
                        if planar_sq >= 36 {
                            continue;
                        }
                        // distance^2 = (dy / 2)^2 + planar_sq < 36
                        let limit = 2.0 * (36.0 - planar_sq as f64).sqrt() + 2.0;
                        let Some((y_lo, y_hi)) = y_window(
                            min_y,
                            step_y,
                            (f64::from(ground_y) - limit).floor() as i64,
                            (f64::from(ground_y) + limit).ceil() as i64,
                            min_yi,
                            max_yi,
                        ) else {
                            continue;
                        };
                        let start = column + y_lo;
                        let end = column + y_hi + 1;
                        add_bury_range(
                            &mut dst[start..end],
                            min_y + (y_lo as i32).wrapping_mul(step_y),
                            ground_y,
                            dx as f32,
                            dz as f32,
                            step_y,
                        );
                    }
                    BEARD_THIN => {
                        if !(0..24).contains(&(dx + 12)) || !(0..24).contains(&(dz + 12)) {
                            continue;
                        }
                        let Some((y_lo, y_hi)) = y_window(
                            min_y,
                            step_y,
                            i64::from(ground_y) - 12,
                            i64::from(ground_y) + 11,
                            min_yi,
                            max_yi,
                        ) else {
                            continue;
                        };
                        let kernel_base = ((dz + 12) * 24 + (dx + 12)) * 24;
                        let start = column + y_lo;
                        let end = column + y_hi + 1;
                        add_beard_range(
                            &mut dst[start..end],
                            min_y + (y_lo as i32).wrapping_mul(step_y),
                            ground_y,
                            dx,
                            dz,
                            kernel,
                            kernel_base,
                            step_y,
                            0.8,
                        );
                    }
                    BEARD_BOX => {
                        if !(0..24).contains(&(dx + 12)) || !(0..24).contains(&(dz + 12)) {
                            continue;
                        }
                        let Some((y_lo, y_hi)) = y_window(
                            min_y,
                            step_y,
                            i64::from(ground_y) - 11,
                            i64::from(piece.bounds.max_y) + 11,
                            min_yi,
                            max_yi,
                        ) else {
                            continue;
                        };
                        let start = column + y_lo;
                        let end = column + y_hi + 1;
                        let kernel_base = ((dz + 12) * 24 + (dx + 12)) * 24;
                        add_beard_box_range(
                            &mut dst[start..end],
                            min_y + (y_lo as i32).wrapping_mul(step_y),
                            ground_y,
                            piece.bounds.max_y,
                            dx,
                            dz,
                            kernel,
                            kernel_base,
                            step_y,
                            0.8,
                        );
                    }
                    ENCAPSULATE => {
                        let planar_sq =
                            i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz);
                        if planar_sq >= 144 {
                            continue;
                        }
                        // distance^2 = (dx^2 + dz^2 + offset^2) / 4 < 36
                        let limit = (144.0 - planar_sq as f64).sqrt() + 2.0;
                        let Some((y_lo, y_hi)) = y_window(
                            min_y,
                            step_y,
                            (f64::from(piece.bounds.min_y) - limit).floor() as i64,
                            (f64::from(piece.bounds.max_y) + limit).ceil() as i64,
                            min_yi,
                            max_yi,
                        ) else {
                            continue;
                        };
                        let dx = dx as f32 / 2.0;
                        let dz = dz as f32 / 2.0;
                        for yi in y_lo..=y_hi {
                            let block_y = min_y.wrapping_add((yi as i32).wrapping_mul(step_y));
                            let offset = piece
                                .bounds
                                .min_y
                                .wrapping_sub(block_y)
                                .max(block_y.wrapping_sub(piece.bounds.max_y))
                                .max(0);
                            dst[column + yi] +=
                                get_bury_contribution(dx, offset as f32 / 2.0, dz) * 0.8;
                        }
                    }
                    _ => return false,
                }
            }

            for junction in junctions {
                let dx = block_x.wrapping_sub(junction.source_x);
                let dz = block_z.wrapping_sub(junction.source_z);
                if !(0..24).contains(&(dx + 12)) || !(0..24).contains(&(dz + 12)) {
                    continue;
                }
                let Some((y_lo, y_hi)) = y_window(
                    min_y,
                    step_y,
                    i64::from(junction.source_ground_y) - 12,
                    i64::from(junction.source_ground_y) + 11,
                    min_yi,
                    max_yi,
                ) else {
                    continue;
                };
                let kernel_base = ((dz + 12) * 24 + (dx + 12)) * 24;
                let start = column + y_lo;
                let end = column + y_hi + 1;
                add_beard_range(
                    &mut dst[start..end],
                    min_y + (y_lo as i32).wrapping_mul(step_y),
                    junction.source_ground_y,
                    dx,
                    dz,
                    kernel,
                    kernel_base,
                    step_y,
                    0.4,
                );
            }
        }
    }
    true
}

fn sample_volume(
    env: &mut JNIEnv<'_>,
    beardifier: &JObject<'_>,
    buffer: &JObject<'_>,
    volume_object: &JObject<'_>,
) -> Result<bool, NativeError> {
    let volume = Volume::read(env, volume_object)?;
    let buffer_size = McDensityBuffer::size(env, buffer)?;
    if buffer_size < 0 {
        return Ok(false);
    }
    let total = (volume.size_x as usize)
        .checked_mul(volume.size_y as usize)
        .and_then(|value| value.checked_mul(volume.size_z as usize));
    let Some(total) = total else {
        return Ok(false);
    };
    if total > buffer_size as usize {
        return Ok(false);
    }

    let data = BeardifierData::read(env, beardifier)?;

    let values = McDensityBuffer::values(env, buffer)?;
    let applied = with_array_critical_mut::<f32, _>(env, &values, |dst| {
        if buffer_size as usize > dst.len() {
            return false;
        }
        data.fill_volume(dst, &volume)
    })?;
    Ok(applied)
}

fn clear_pending_exception(env: &mut JNIEnv<'_>) {
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
}

static TRACE_ONCE: AtomicBool = AtomicBool::new(false);

/// Native entrypoint for `Beardifier#sampleVolume(SamplerContext, DensityBuffer,
/// DensityVolume)`.
///
/// Returns `false` for any unsupported shape or JNI error so the Java body runs
/// unchanged. A non-null, intersecting volume is fully evaluated here.
#[mocha_native(class = ENGINE_WORLDGEN)]
pub fn sample_beardifier_volume_object(
    ctx: &mut NativeContext,
    beardifier_obj: JvmObject,
    buffer_obj: JvmObject,
    volume_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaConfig::master_enabled() || !CremaConfig::noise_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let result = beardifier_obj.with_jobject(|beardifier| {
        buffer_obj.with_jobject(|buffer| {
            volume_obj.with_jobject(|volume| {
                if beardifier.is_null() || buffer.is_null() || volume.is_null() {
                    return Ok::<_, NativeError>(false);
                }
                sample_volume(&mut env, beardifier, buffer, volume)
            })
        })
    });
    match result {
        Ok(handled) => {
            if handled && crate::trace::enabled() && !TRACE_ONCE.swap(true, Ordering::Relaxed) {
                eprintln!("[crema] Beardifier native volume path active");
            }
            Ok(handled)
        }
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] Beardifier native fallback: {error}");
            }
            Ok(false)
        }
    }
}
