//! Native fast paths for `Aquifer$NoiseBasedAquifer`.
//!
//! Two entry points share one pure-native mirror of the aquifer state:
//! `maxSurfaceLevel` probing (one point DAG pass over the quart grid) and the
//! whole-chunk substance batch used by `NoiseBasedChunkGenerator#doFill`.
//!
//! The batch is the important one: it evaluates every final-density sample
//! through the compiled point DAG, replays `computeSubstance` exactly, and
//! stores the result codes back into the density buffer. The Java fill helper
//! then walks that buffer once with zero JNI per block. Any unsupported state
//! returns a fallback code so the untouched vanilla loop runs instead.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JObject, JObjectArray};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};

use crate::bindings::jdk::{JavaClass, JavaObject};
use crate::bindings::mc::{McBlockState, McDensitySamplerBound};
use crate::bindings::mc_worldgen::{
    McBlocks, McDimensionType, McFluidPicker, McFluidStatus, McNoiseBasedAquifer,
    McSharedConstants, McXoroshiroPositionalRandomFactory,
};
use crate::config::CremaConfig;
use crate::modules::density_vm;
use crate::modules::density_vm::CompiledDag;
use crate::package::{pkg, root};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Once, OnceLock};

const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");

/// Sentinel for "not handled"; the Java body runs unchanged.
const FALLBACK: i32 = i32::MIN;
const BATCH_FALLBACK: i32 = -1;
const BATCH_OK: i32 = 0;

/// Code layout shared with `engine/NativeAquiferFill`: low two bits select the
/// block state, bit 2 is `shouldScheduleFluidUpdate`.
const CODE_NULL: i32 = 0;
const CODE_AIR: i32 = 1;
const CODE_WATER: i32 = 2;
const CODE_LAVA: i32 = 3;
const SCHEDULE_BIT: i32 = 4;

const FLOWING_UPDATE_SIMILARITY: f64 = -0.76;
const SURFACE_SAMPLING_OFFSETS_IN_CHUNKS: [(i32, i32); 13] = [
    (0, 0),
    (-2, -1),
    (-1, -1),
    (0, -1),
    (1, -1),
    (-3, 0),
    (-2, 0),
    (-1, 0),
    (1, 0),
    (-2, 1),
    (-1, 1),
    (0, 1),
    (1, 1),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FluidKind {
    Air,
    Water,
    Lava,
}

impl FluidKind {
    #[inline]
    fn code(self) -> i32 {
        match self {
            FluidKind::Air => CODE_AIR,
            FluidKind::Water => CODE_WATER,
            FluidKind::Lava => CODE_LAVA,
        }
    }
}

#[inline]
fn encode(kind: FluidKind, schedule: bool) -> i32 {
    let bit = if schedule && kind != FluidKind::Air {
        SCHEDULE_BIT
    } else {
        0
    };
    kind.code() | bit
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FluidStatus {
    level: i32,
    kind: FluidKind,
}

impl FluidStatus {
    #[inline]
    fn at(self, y: i32) -> FluidKind {
        if y < self.level {
            self.kind
        } else {
            FluidKind::Air
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CellPos {
    x: i32,
    y: i32,
    z: i32,
}

#[derive(Debug, Clone, Copy)]
struct XoroshiroFactory {
    seed_lo: i64,
    seed_hi: i64,
}

#[derive(Debug, Clone, Copy)]
struct Xoroshiro {
    lo: i64,
    hi: i64,
}

impl Xoroshiro {
    #[inline]
    fn new(lo: i64, hi: i64) -> Self {
        if (lo | hi) == 0 {
            Self {
                lo: -7046029254386353131,
                hi: 7640891576956012809,
            }
        } else {
            Self { lo, hi }
        }
    }

    #[inline]
    fn next_long(&mut self) -> i64 {
        let s0 = self.lo;
        let s1 = self.hi;
        let result = s0.wrapping_add(s1).rotate_left(17).wrapping_add(s0);
        self.hi = s1 ^ s0;
        self.lo = s0.rotate_left(49) ^ self.hi ^ (self.hi << 21);
        self.hi = self.hi.rotate_left(28);
        result
    }

    #[inline]
    fn next_int(&mut self) -> i32 {
        self.next_long() as i32
    }

    #[inline]
    fn next_int_bound(&mut self, bound: i32) -> i32 {
        let bound_u = bound as u32;
        let threshold = (-(bound as i32) as u32) % bound_u;
        loop {
            let m = self.next_int() as u32 as u64;
            let product = m * bound as u64;
            let low = product & 0xFFFF_FFFF;
            if low >= threshold as u64 {
                return (product >> 32) as i32;
            }
        }
    }
}

#[inline]
fn mth_get_seed(x: i32, y: i32, z: i32) -> i64 {
    let mixed = (x.wrapping_mul(3129871) as i64) ^ (z as i64).wrapping_mul(116129781) ^ (y as i64);
    mixed
        .wrapping_mul(mixed)
        .wrapping_mul(42317861)
        .wrapping_add(mixed.wrapping_mul(11))
        >> 16
}

#[inline]
fn similarity(a: i32, b: i32) -> f64 {
    1.0 - (b - a) as f64 / 25.0
}

#[inline]
fn grid_x(value: i32) -> i32 {
    value >> 4
}

#[inline]
fn grid_y(value: i32) -> i32 {
    value.div_euclid(12)
}

#[inline]
fn grid_z(value: i32) -> i32 {
    value >> 4
}

#[inline]
fn from_grid_x(grid: i32, offset: i32) -> i32 {
    (grid << 4) + offset
}

#[inline]
fn from_grid_y(grid: i32, offset: i32) -> i32 {
    grid * 12 + offset
}

#[inline]
fn from_grid_z(grid: i32, offset: i32) -> i32 {
    (grid << 4) + offset
}

#[inline]
fn inverse_lerp(value: f64, min: f64, max: f64) -> f64 {
    (value - min) / (max - min)
}

#[inline]
fn lerp(delta: f64, start: f64, end: f64) -> f64 {
    start + delta * (end - start)
}

#[inline]
fn clamped_lerp(delta: f64, start: f64, end: f64) -> f64 {
    if delta < 0.0 {
        start
    } else if delta > 1.0 {
        end
    } else {
        lerp(delta, start, end)
    }
}

#[inline]
fn map(value: f64, min0: f64, max0: f64, min1: f64, max1: f64) -> f64 {
    lerp(inverse_lerp(value, min0, max0), min1, max1)
}

#[inline]
fn clamped_map(value: f64, min0: f64, max0: f64, min1: f64, max1: f64) -> f64 {
    clamped_lerp(inverse_lerp(value, min0, max0), min1, max1)
}

#[inline]
fn clamp(value: f64, min: f64, max: f64) -> f64 {
    if value < min { min } else { value.min(max) }
}

#[inline]
fn quantize(value: f64, factor: i32) -> i32 {
    (value / factor as f64).floor() as i32 * factor
}

fn trace_fallback(reason: &'static str) {
    if !crate::trace::enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if seen.insert(reason) {
        eprintln!("[crema] aquifer fallback: {reason}");
    }
}

fn trace_active() {
    if !crate::trace::enabled() {
        return;
    }
    static ACTIVE: Once = Once::new();
    ACTIVE.call_once(|| {
        eprintln!("[crema] native aquifer substance batch active");
    });
}

fn clear_pending_exception(env: &mut JNIEnv<'_>) {
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
}

fn class_name(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<Option<String>, NativeError> {
    if obj.is_null() {
        return Ok(None);
    }
    let class = JavaObject::get_class(env, obj)?;
    if class.is_null() {
        return Ok(None);
    }
    let name = JavaClass::get_name(env, &class)?;
    Ok(Some(name))
}

type SamplerResult<T> = Result<T, ()>;

/// Pure-native mirror of `Aquifer$NoiseBasedAquifer` state.
struct AquiferSampler {
    barrier: Arc<CompiledDag>,
    floodedness: Arc<CompiledDag>,
    spread: Arc<CompiledDag>,
    lava: Arc<CompiledDag>,
    exclusion: Arc<CompiledDag>,
    surface: Arc<CompiledDag>,
    min_grid_x: i32,
    min_grid_y: i32,
    min_grid_z: i32,
    grid_size_x: i32,
    grid_size_y: i32,
    grid_size_z: i32,
    skip_sampling_above_y: i32,
    sea_level: i32,
    lava_level: i32,
    water_kind: FluidKind,
    way_below_min_y: i32,
    random: XoroshiroFactory,
    locations: Vec<Option<CellPos>>,
    statuses: Vec<Option<FluidStatus>>,
    surface_cache: HashMap<(i32, i32), i32>,
}

impl AquiferSampler {
    fn new(env: &mut JNIEnv<'_>, aquifer: &JObject<'_>) -> Result<Option<Self>, NativeError> {
        if McSharedConstants::debug_aquifers(env)?
            || McSharedConstants::debug_disable_fluid_generation(env)?
        {
            trace_fallback("debug aquifer flags");
            return Ok(None);
        }
        match class_name(env, aquifer)? {
            Some(name)
                if name == "net.minecraft.world.level.levelgen.Aquifer$NoiseBasedAquifer" => {}
            _ => {
                trace_fallback("non-standard aquifer");
                return Ok(None);
            }
        }

        let factory = McNoiseBasedAquifer::positional_random_factory(env, aquifer)?;
        let Some(factory_name) = class_name(env, &factory)? else {
            return Ok(None);
        };
        if factory_name
            != "net.minecraft.world.level.levelgen.XoroshiroRandomSource$XoroshiroPositionalRandomFactory"
        {
            trace_fallback("non-xoroshiro positional factory");
            return Ok(None);
        }
        let random = XoroshiroFactory {
            seed_lo: McXoroshiroPositionalRandomFactory::seed_lo(env, &factory)?,
            seed_hi: McXoroshiroPositionalRandomFactory::seed_hi(env, &factory)?,
        };

        let picker = McNoiseBasedAquifer::global_fluid_picker(env, aquifer)?;
        let Some(picker_name) = class_name(env, &picker)? else {
            return Ok(None);
        };
        if !picker_name
            .starts_with("net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator$$Lambda")
        {
            trace_fallback("non-standard fluid picker");
            return Ok(None);
        }

        let water_status = McFluidPicker::compute_fluid(env, &picker, 0, 0, 0)?;
        let sea_level = McFluidStatus::fluid_level(env, &water_status)?;
        let water_state = McFluidStatus::fluid_type(env, &water_status)?;
        let water_block = McBlockState::get_block(env, &water_state)?;
        let water_id = McBlocks::water(env)?;
        let lava_id = McBlocks::lava(env)?;
        let water_kind = if env.is_same_object(&water_block, &water_id)? {
            FluidKind::Water
        } else if env.is_same_object(&water_block, &lava_id)? {
            FluidKind::Lava
        } else {
            trace_fallback("unsupported default fluid");
            return Ok(None);
        };

        let lava_status = McFluidPicker::compute_fluid(env, &picker, 0, -55, 0)?;
        let lava_level = McFluidStatus::fluid_level(env, &lava_status)?;
        let lava_state = McFluidStatus::fluid_type(env, &lava_status)?;
        let lava_block = McBlockState::get_block(env, &lava_state)?;
        if lava_level != -54 || !env.is_same_object(&lava_block, &lava_id)? {
            trace_fallback("unexpected lava fluid status");
            return Ok(None);
        }

        let threshold = sea_level.min(-54);
        let expected_lava = McFluidPicker::compute_fluid(env, &picker, 0, threshold - 1, 0)?;
        let expected_water = McFluidPicker::compute_fluid(env, &picker, 0, threshold, 0)?;
        if McFluidStatus::fluid_level(env, &expected_lava)? != lava_level
            || McFluidStatus::fluid_level(env, &expected_water)? != sea_level
        {
            trace_fallback("non-standard fluid picker thresholds");
            return Ok(None);
        }

        let surface_bound = McNoiseBasedAquifer::surface_level(env, aquifer)?;
        let Some(surface) = compile_bound(env, &surface_bound)? else {
            trace_fallback("surface-level DAG unavailable");
            return Ok(None);
        };
        let exclusion_bound = McNoiseBasedAquifer::exclusion(env, aquifer)?;
        let Some(exclusion) = compile_bound(env, &exclusion_bound)? else {
            trace_fallback("exclusion DAG unavailable");
            return Ok(None);
        };
        let floodedness_bound = McNoiseBasedAquifer::fluid_level_floodedness_noise(env, aquifer)?;
        let Some(floodedness) = compile_bound(env, &floodedness_bound)? else {
            trace_fallback("floodedness DAG unavailable");
            return Ok(None);
        };
        let spread_bound = McNoiseBasedAquifer::fluid_level_spread_noise(env, aquifer)?;
        let Some(spread) = compile_bound(env, &spread_bound)? else {
            trace_fallback("spread DAG unavailable");
            return Ok(None);
        };
        let lava_bound = McNoiseBasedAquifer::lava_noise(env, aquifer)?;
        let Some(lava) = compile_bound(env, &lava_bound)? else {
            trace_fallback("lava DAG unavailable");
            return Ok(None);
        };
        let barrier_bound = McNoiseBasedAquifer::barrier_noise(env, aquifer)?;
        let Some(barrier) = compile_bound(env, &barrier_bound)? else {
            trace_fallback("barrier DAG unavailable");
            return Ok(None);
        };

        let cache_array = McNoiseBasedAquifer::aquifer_cache(env, aquifer)?;
        if cache_array.is_null() {
            return Ok(None);
        }
        let cache_array = JObjectArray::from(cache_array);
        let total_cells = env.get_array_length(&cache_array)? as usize;
        let grid_size_x = McNoiseBasedAquifer::grid_size_x(env, aquifer)?;
        let grid_size_z = McNoiseBasedAquifer::grid_size_z(env, aquifer)?;
        if total_cells == 0 || grid_size_x <= 0 || grid_size_z <= 0 {
            return Ok(None);
        }
        let cells_per_layer = (grid_size_x as usize) * (grid_size_z as usize);
        if total_cells % cells_per_layer != 0 {
            trace_fallback("unexpected aquifer cache shape");
            return Ok(None);
        }
        let grid_size_y = (total_cells / cells_per_layer) as i32;

        Ok(Some(Self {
            barrier,
            floodedness,
            spread,
            lava,
            exclusion,
            surface,
            min_grid_x: McNoiseBasedAquifer::min_grid_x(env, aquifer)?,
            min_grid_y: McNoiseBasedAquifer::min_grid_y(env, aquifer)?,
            min_grid_z: McNoiseBasedAquifer::min_grid_z(env, aquifer)?,
            grid_size_x,
            grid_size_y,
            grid_size_z,
            skip_sampling_above_y: McNoiseBasedAquifer::skip_sampling_above_y(env, aquifer)?,
            sea_level,
            lava_level,
            water_kind,
            way_below_min_y: McDimensionType::way_below_min_y(env)?,
            random,
            locations: vec![None; total_cells],
            statuses: vec![None; total_cells],
            surface_cache: HashMap::new(),
        }))
    }

    #[inline]
    fn picker_status(&self, y: i32) -> FluidStatus {
        if y < self.lava_level.min(self.sea_level) {
            FluidStatus {
                level: self.lava_level,
                kind: FluidKind::Lava,
            }
        } else {
            FluidStatus {
                level: self.sea_level,
                kind: self.water_kind,
            }
        }
    }

    #[inline]
    fn index(&self, gx: i32, gy: i32, gz: i32) -> Option<usize> {
        let dx = gx - self.min_grid_x;
        let dy = gy - self.min_grid_y;
        let dz = gz - self.min_grid_z;
        if dx < 0 || dy < 0 || dz < 0 {
            return None;
        }
        if dx >= self.grid_size_x || dy >= self.grid_size_y || dz >= self.grid_size_z {
            return None;
        }
        let index = ((dy * self.grid_size_z + dz) * self.grid_size_x + dx) as usize;
        (index < self.locations.len()).then_some(index)
    }

    fn location(&mut self, index: usize, gx: i32, gy: i32, gz: i32) -> CellPos {
        if let Some(location) = self.locations[index] {
            return location;
        }
        let mut rng = Xoroshiro::new(
            mth_get_seed(gx, gy, gz) ^ self.random.seed_lo,
            self.random.seed_hi,
        );
        let location = CellPos {
            x: from_grid_x(gx, rng.next_int_bound(10)),
            y: from_grid_y(gy, rng.next_int_bound(9)),
            z: from_grid_z(gz, rng.next_int_bound(10)),
        };
        self.locations[index] = Some(location);
        location
    }

    fn surface_level(&mut self, x: i32, z: i32) -> SamplerResult<i32> {
        let qx = (x >> 2) << 2;
        let qz = (z >> 2) << 2;
        if let Some(value) = self.surface_cache.get(&(qx, qz)) {
            return Ok(*value);
        }
        let Some(sampled) = density_vm::eval_compiled_point(&self.surface, qx, 0, qz) else {
            return Err(());
        };
        let value = sampled.floor() as i32;
        self.surface_cache.insert((qx, qz), value);
        Ok(value)
    }

    fn compute_fluid(&mut self, x: i32, y: i32, z: i32) -> SamplerResult<FluidStatus> {
        let status = self.picker_status(y);
        let y_up = y + 12;
        let y_down = y - 12;
        let mut flooded = false;
        let mut min_surface = i32::MAX;

        for (dx, dz) in SURFACE_SAMPLING_OFFSETS_IN_CHUNKS {
            let sx = x + (dx << 4);
            let sz = z + (dz << 4);
            let surface = self.surface_level(sx, sz)?;
            let adjusted = surface + 8;
            let center = dx == 0 && dz == 0;
            if center && y_down > adjusted {
                return Ok(status);
            }
            let above = y_up > adjusted;
            if above || center {
                let local = self.picker_status(adjusted);
                if local.at(adjusted) != FluidKind::Air {
                    if center {
                        flooded = true;
                    }
                    if above {
                        return Ok(local);
                    }
                }
            }
            min_surface = min_surface.min(surface);
        }

        let level = self.compute_surface_level(x, y, z, status, min_surface, flooded)?;
        let kind = self.compute_fluid_type(x, y, z, status, level)?;
        Ok(FluidStatus { level, kind })
    }

    fn compute_surface_level(
        &self,
        x: i32,
        y: i32,
        z: i32,
        status: FluidStatus,
        min_surface: i32,
        flooded: bool,
    ) -> SamplerResult<i32> {
        let (spread_value, floodedness_value) = {
            let Some(exclusion) = density_vm::eval_compiled_point(&self.exclusion, x, y, z) else {
                return Err(());
            };
            if exclusion as f64 > 0.0 {
                (-1.0, -1.0)
            } else {
                let delta = (min_surface + 8 - y) as f64;
                let floodedness = if flooded {
                    clamped_map(delta, 0.0, 64.0, 1.0, 0.0)
                } else {
                    0.0
                };
                let Some(noise) = density_vm::eval_compiled_point(&self.floodedness, x, y, z)
                else {
                    return Err(());
                };
                let noise = clamp(noise as f64, -1.0, 1.0);
                let spread_a = map(floodedness, 1.0, 0.0, -0.3, 0.8);
                let spread_b = map(floodedness, 1.0, 0.0, -0.8, 0.4);
                (noise - spread_b, noise - spread_a)
            }
        };

        if floodedness_value > 0.0 {
            Ok(status.level)
        } else if spread_value > 0.0 {
            self.compute_randomized_fluid_surface_level(x, y, z, min_surface)
        } else {
            Ok(self.way_below_min_y)
        }
    }

    fn compute_randomized_fluid_surface_level(
        &self,
        x: i32,
        y: i32,
        z: i32,
        min_surface: i32,
    ) -> SamplerResult<i32> {
        let qx = x.div_euclid(16);
        let qy = y.div_euclid(40);
        let qz = z.div_euclid(16);
        let base = qy * 40 + 20;
        let Some(sampled) = density_vm::eval_compiled_point(&self.spread, qx, qy, qz) else {
            return Err(());
        };
        let noise = (sampled * 10.0f32) as f64;
        let quantized = quantize(noise, 3);
        Ok(min_surface.min(base + quantized))
    }

    fn compute_fluid_type(
        &self,
        x: i32,
        y: i32,
        z: i32,
        status: FluidStatus,
        level: i32,
    ) -> SamplerResult<FluidKind> {
        let mut kind = status.kind;
        if level <= -10 && level != self.way_below_min_y && status.kind != FluidKind::Lava {
            let Some(noise) = density_vm::eval_compiled_point(
                &self.lava,
                x.div_euclid(64),
                y.div_euclid(40),
                z.div_euclid(64),
            ) else {
                return Err(());
            };
            if (noise as f64).abs() > 0.3 {
                kind = FluidKind::Lava;
            }
        }
        Ok(kind)
    }

    fn get_aquifer_status(&mut self, index: usize) -> SamplerResult<FluidStatus> {
        if let Some(status) = self.statuses[index] {
            return Ok(status);
        }
        let Some(location) = self.locations[index] else {
            return Err(());
        };
        let status = self.compute_fluid(location.x, location.y, location.z)?;
        self.statuses[index] = Some(status);
        Ok(status)
    }

    fn calculate_pressure(
        &self,
        x: i32,
        y: i32,
        z: i32,
        barrier: &mut Option<f64>,
        first: FluidStatus,
        second: FluidStatus,
    ) -> SamplerResult<f64> {
        let first_kind = first.at(y);
        let second_kind = second.at(y);
        if (first_kind == FluidKind::Lava && second_kind == FluidKind::Water)
            || (first_kind == FluidKind::Water && second_kind == FluidKind::Lava)
        {
            return Ok(2.0);
        }
        let delta = (first.level - second.level).abs();
        if delta == 0 {
            return Ok(0.0);
        }
        let mid = 0.5 * (first.level + second.level) as f64;
        let distance = (y as f64 + 0.5) - mid;
        let half = delta as f64 / 2.0;
        let inner = half - distance.abs();
        let scaled = if distance > 0.0 {
            if inner > 0.0 {
                inner / 1.5
            } else {
                inner / 2.5
            }
        } else {
            let shifted = 3.0 + inner;
            if shifted > 0.0 {
                shifted / 3.0
            } else {
                shifted / 10.0
            }
        };
        let barrier_value = if scaled < -2.0 || scaled > 2.0 {
            0.0
        } else {
            match *barrier {
                Some(value) => value,
                None => {
                    let Some(sampled) = density_vm::eval_compiled_point(&self.barrier, x, y, z)
                    else {
                        return Err(());
                    };
                    let value = sampled as f64;
                    *barrier = Some(value);
                    value
                }
            }
        };
        Ok(2.0 * (barrier_value + scaled))
    }

    fn compute_substance(&mut self, x: i32, y: i32, z: i32, density: f64) -> SamplerResult<i32> {
        if density > 0.0 {
            return Ok(CODE_NULL);
        }
        let status = self.picker_status(y);
        if y > self.skip_sampling_above_y {
            return Ok(status.at(y).code());
        }
        if status.at(y) == FluidKind::Lava {
            return Ok(CODE_LAVA);
        }

        let gx = grid_x(x - 5);
        let gy = grid_y(y + 1);
        let gz = grid_z(z - 5);
        let mut distances = [i32::MAX; 4];
        let mut slots = [usize::MAX; 4];
        for i in 0..=1 {
            for j in -1..=1 {
                for k in 0..=1 {
                    let cell_x = gx + i;
                    let cell_y = gy + j;
                    let cell_z = gz + k;
                    let Some(index) = self.index(cell_x, cell_y, cell_z) else {
                        return Err(());
                    };
                    let location = self.location(index, cell_x, cell_y, cell_z);
                    let dx = location.x - x;
                    let dy = location.y - y;
                    let dz = location.z - z;
                    let distance = dx * dx + dy * dy + dz * dz;
                    if distance <= distances[0] {
                        slots[3] = slots[2];
                        slots[2] = slots[1];
                        slots[1] = slots[0];
                        slots[0] = index;
                        distances[3] = distances[2];
                        distances[2] = distances[1];
                        distances[1] = distances[0];
                        distances[0] = distance;
                    } else if distance <= distances[1] {
                        slots[3] = slots[2];
                        slots[2] = slots[1];
                        slots[1] = index;
                        distances[3] = distances[2];
                        distances[2] = distances[1];
                        distances[1] = distance;
                    } else if distance <= distances[2] {
                        slots[3] = slots[2];
                        slots[2] = index;
                        distances[3] = distances[2];
                        distances[2] = distance;
                    } else if distance <= distances[3] {
                        slots[3] = index;
                        distances[3] = distance;
                    }
                }
            }
        }

        let status1 = self.get_aquifer_status(slots[0])?;
        let sim1 = similarity(distances[0], distances[1]);
        let kind1 = status1.at(y);
        if sim1 <= 0.0 {
            let schedule = if sim1 >= FLOWING_UPDATE_SIMILARITY {
                status1 != self.get_aquifer_status(slots[1])?
            } else {
                false
            };
            return Ok(encode(kind1, schedule));
        }
        if kind1 == FluidKind::Water && self.picker_status(y - 1).at(y - 1) == FluidKind::Lava {
            return Ok(encode(kind1, true));
        }

        let status2 = self.get_aquifer_status(slots[1])?;
        let mut barrier = None;
        let mut pressure =
            sim1 * self.calculate_pressure(x, y, z, &mut barrier, status1, status2)?;
        if density + pressure > 0.0 {
            return Ok(CODE_NULL);
        }

        let status3 = self.get_aquifer_status(slots[2])?;
        let sim2 = similarity(distances[0], distances[2]);
        if sim2 > 0.0 {
            pressure =
                sim1 * sim2 * self.calculate_pressure(x, y, z, &mut barrier, status1, status3)?;
            if density + pressure > 0.0 {
                return Ok(CODE_NULL);
            }
        }

        let sim3 = similarity(distances[1], distances[2]);
        if sim3 > 0.0 {
            pressure =
                sim1 * sim3 * self.calculate_pressure(x, y, z, &mut barrier, status2, status3)?;
            if density + pressure > 0.0 {
                return Ok(CODE_NULL);
            }
        }

        let changed1 = status1 != status2;
        let changed2 = sim3 >= FLOWING_UPDATE_SIMILARITY && status2 != status3;
        let changed3 = sim2 >= FLOWING_UPDATE_SIMILARITY && status1 != status3;
        let schedule = changed1
            || changed2
            || changed3
            || (sim2 >= FLOWING_UPDATE_SIMILARITY
                && similarity(distances[0], distances[3]) >= FLOWING_UPDATE_SIMILARITY
                && status1 != self.get_aquifer_status(slots[3])?);
        Ok(encode(kind1, schedule))
    }
}

fn compile_bound(
    env: &mut JNIEnv<'_>,
    bound: &JObject<'_>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    if bound.is_null() {
        return Ok(None);
    }
    let sampler = McDensitySamplerBound::sampler(env, bound)?;
    let context = McDensitySamplerBound::context(env, bound)?;
    if sampler.is_null() || context.is_null() {
        return Ok(None);
    }
    density_vm::compile_point_kernel(env, &sampler, &context)
}

fn max_surface_level(
    env: &mut JNIEnv<'_>,
    aquifer: &JObject<'_>,
    x0: i32,
    z0: i32,
    x1: i32,
    z1: i32,
) -> Result<Option<i32>, NativeError> {
    let bound = McNoiseBasedAquifer::surface_level(env, aquifer)?;
    let Some(dag) = compile_bound(env, &bound)? else {
        trace_fallback("maxSurfaceLevel point DAG unavailable");
        return Ok(None);
    };
    if !density_vm::ir::insts_point_evaluable(&dag.insts) {
        trace_fallback("maxSurfaceLevel DAG is not point-evaluable");
        return Ok(None);
    }

    let q0x = x0 >> 2;
    let q0z = z0 >> 2;
    let q1x = x1 >> 2;
    let q1z = z1 >> 2;
    let mut max = FALLBACK;
    for qz in q0z..=q1z {
        let block_z = qz << 2;
        for qx in q0x..=q1x {
            let block_x = qx << 2;
            let Some(value) = density_vm::eval_compiled_point(&dag, block_x, 0, block_z) else {
                return Ok(None);
            };
            let value = value.floor() as i32;
            if value > max {
                max = value;
            }
        }
    }
    Ok(Some(max))
}

/// Replaces `Aquifer$NoiseBasedAquifer#maxSurfaceLevel(IIII)I`.
///
/// Returns `i32::MIN` when the bound is unsupported or JNI fails, in which
/// case the mixin leaves the vanilla body in place.
#[mocha_native(class = ENGINE_NOISE)]
pub fn aquifer_max_surface_level(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    x0: i32,
    z0: i32,
    x1: i32,
    z1: i32,
) -> Result<i32, NativeError> {
    if !CremaConfig::master_enabled() || !CremaConfig::noise_enabled() {
        return Ok(FALLBACK);
    }
    let mut env = ctx.env()?;
    let result = aquifer_obj.with_jobject(|aquifer| {
        if aquifer.is_null() {
            return Ok::<_, NativeError>(None);
        }
        max_surface_level(&mut env, aquifer, x0, z0, x1, z1)
    });
    match result {
        Ok(Some(value)) => Ok(value),
        Ok(None) => Ok(FALLBACK),
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] aquifer maxSurfaceLevel fallback: {error}");
            }
            Ok(FALLBACK)
        }
    }
}

/// Evaluates `computeSubstance` for every sample of one chunk volume.
///
/// `values` is the scoped final-density buffer. Each `f32` is read once and
/// replaced in place with the substance code consumed by
/// `engine/NativeAquiferFill`; the buffer is released right afterwards, so no
/// extra `int[]` is allocated per chunk.
///
/// Returns `0` on success and `-1` when the caller must run the vanilla loop.
#[mocha_native(class = ENGINE_NOISE)]
pub fn aquifer_compute_substance_batch(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    values_obj: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaConfig::master_enabled() || !CremaConfig::noise_enabled() {
        return Ok(BATCH_FALLBACK);
    }
    if size_x <= 0 || size_y <= 0 || size_z <= 0 {
        return Ok(BATCH_FALLBACK);
    }
    let count = (size_x as i64) * (size_y as i64) * (size_z as i64);
    if count > 4_194_304 {
        trace_fallback("volume too large for the substance batch");
        return Ok(BATCH_FALLBACK);
    }

    let mut env = ctx.env()?;
    let built = aquifer_obj.with_jobject(|aquifer| {
        if aquifer.is_null() {
            return Ok::<_, NativeError>(None);
        }
        AquiferSampler::new(&mut env, aquifer)
    });
    let mut sampler = match built {
        Ok(Some(sampler)) => sampler,
        Ok(None) => return Ok(BATCH_FALLBACK),
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] aquifer batch setup fallback: {error}");
            }
            return Ok(BATCH_FALLBACK);
        }
    };

    let written = values_obj.with_jobject(|values| {
        if values.is_null() {
            return Ok::<_, NativeError>(false);
        }
        with_array_critical_mut::<f32, _>(&mut env, values, |slice| {
            if slice.len() < count as usize {
                return false;
            }
            for iz in 0..size_z {
                let z = min_z + iz;
                for ix in 0..size_x {
                    let x = min_x + ix;
                    let base = (iz * size_x + ix) * size_y;
                    for iy in 0..size_y {
                        let index = (base + iy) as usize;
                        let y = min_y + iy;
                        let density = slice[index] as f64;
                        match sampler.compute_substance(x, y, z, density) {
                            Ok(code) => slice[index] = code as f32,
                            Err(()) => return false,
                        }
                    }
                }
            }
            true
        })
    });

    match written {
        Ok(true) => {
            trace_active();
            Ok(BATCH_OK)
        }
        Ok(false) => Ok(BATCH_FALLBACK),
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] aquifer batch fallback: {error}");
            }
            Ok(BATCH_FALLBACK)
        }
    }
}
