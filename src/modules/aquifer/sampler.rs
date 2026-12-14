//! Exact Rust replay of `Aquifer$NoiseBasedAquifer`.
//!
//! The mirror resolves cell locations, caches fluid statuses, and reproduces
//! `computeSubstance` bit-for-bit. Bound samples come from the shared point
//! DAG compiler, so the only state kept here is the per-batch grid cache.

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JObject, JObjectArray};

use super::random::{CellPos, Xoroshiro, XoroshiroFactory, mth_get_seed};
use super::{compile_bound, trace_fallback};
use crate::bindings::jdk::{JavaClass, JavaObject};
use crate::bindings::mc::McBlockState;
use crate::bindings::mc_worldgen::{
    McBlocks, McDimensionType, McFluidPicker, McFluidStatus, McNoiseBasedAquifer,
    McSharedConstants, McXoroshiroPositionalRandomFactory,
};
use crate::modules::density_vm;
use crate::modules::density_vm::CompiledDag;
use std::collections::HashMap;
use std::sync::Arc;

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
pub(super) struct AquiferSampler {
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
    pub(super) fn new(
        env: &mut JNIEnv<'_>,
        aquifer: &JObject<'_>,
    ) -> Result<Option<Self>, NativeError> {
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

    pub(super) fn compute_substance(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        density: f64,
    ) -> SamplerResult<i32> {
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
