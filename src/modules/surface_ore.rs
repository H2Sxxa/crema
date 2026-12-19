//! Ore-vein material-rule evaluator.
//!
//! Vanilla samples both the density and richness volumes eagerly through a
//! getter closure. The compiled evaluator snapshots the density volume (which
//! every block queries) during compile, and samples the rarely used richness
//! and filler-gap volumes on demand. It also reproduces the vanilla positional
//! RNG without per-call closures or JNI lookups.
//!
//! The density snapshot also records the inclusive Y range where any sampled
//! block has `density > 0`. Blocks inside the volume but outside that range
//! cannot enter a vein, so `tryApply` returns null before doing index math.
//! Blocks outside the sampled volume keep the on-demand sampler fallback.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::{McBlockState, McRuleEvaluator};
use crate::bindings::mc_worldgen::McDensitySamplerBound;
use crate::package::*;

#[mocha_class(pkg!("engine/CremaOreVeinEvaluator"), implements = [McRuleEvaluator])]
#[derive(Clone, Copy)]
pub struct OreVeinEvaluator {
    ore_block: McBlockState,
    raw_ore_block: McBlockState,
    filler_block: McBlockState,
    raw_ore_chance: f32,
    density_sampler: McDensitySamplerBound,
    richness_sampler: McDensitySamplerBound,
    filler_gap_sampler: McDensitySamplerBound,
    density_values: Array<f32>,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    x_stride: i32,
    z_stride: i32,
    positive_min_y: i32,
    positive_max_y: i32,
    seed_lo: i64,
    seed_hi: i64,
    rng_lo: i64,
    rng_hi: i64,
}

#[mocha_class_impl]
impl OreVeinEvaluator {
    pub fn new(
        ore_block: McBlockState,
        raw_ore_block: McBlockState,
        filler_block: McBlockState,
        raw_ore_chance: f32,
        density_sampler: McDensitySamplerBound,
        richness_sampler: McDensitySamplerBound,
        filler_gap_sampler: McDensitySamplerBound,
        density_values: Array<f32>,
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
        x_stride: i32,
        z_stride: i32,
        positive_min_y: i32,
        positive_max_y: i32,
        seed_lo: i64,
        seed_hi: i64,
    ) -> Self {
        Self {
            ore_block,
            raw_ore_block,
            filler_block,
            raw_ore_chance,
            density_sampler,
            richness_sampler,
            filler_gap_sampler,
            density_values,
            min_x,
            min_y,
            min_z,
            size_x,
            size_y,
            size_z,
            x_stride,
            z_stride,
            positive_min_y,
            positive_max_y,
            seed_lo,
            seed_hi,
            rng_lo: 0,
            rng_hi: 0,
        }
    }

    fn next_float(&self) -> f32 {
        let s0: i64 = self.rng_lo;
        let s1: i64 = self.rng_hi;
        let sum: i64 = s0 + s1;
        let rot17: i64 = (sum << 17) | ((sum >> 47) & 131071);
        let result: i64 = rot17 + s0;
        let next_hi: i64 = s1 ^ s0;
        let rot49: i64 = (s0 << 49) | ((s0 >> 15) & 562949953421311);
        self.rng_lo = rot49 ^ next_hi ^ (next_hi << 21);
        let rot28: i64 = (next_hi << 28) | ((next_hi >> 36) & 268435455);
        self.rng_hi = rot28;
        let bits: i64 = (result >> 40) & 16777215;
        (bits as f32) * 5.9604645e-8f32
    }

    #[rename("tryApply")]
    pub fn try_apply(&self, x: i32, y: i32, z: i32) -> McBlockState {
        let null_state: McBlockState = JvmObject::null().cast::<McBlockState>();
        if y < self.positive_min_y || y > self.positive_max_y {
            if y >= self.min_y
                && y < self.min_y + self.size_y
                && x >= self.min_x
                && x < self.min_x + self.size_x
                && z >= self.min_z
                && z < self.min_z + self.size_z
            {
                return null_state;
            }
        }
        let relative_x: i32 = x - self.min_x;
        let relative_y: i32 = y - self.min_y;
        let relative_z: i32 = z - self.min_z;
        let index: i32 = if relative_x >= 0
            && relative_y >= 0
            && relative_z >= 0
            && relative_x < self.size_x
            && relative_y < self.size_y
            && relative_z < self.size_z
        {
            (relative_x * self.x_stride + relative_z * self.z_stride) * self.size_y + relative_y
        } else {
            -1
        };
        // Mirrors MaterialRuleContext#getDensitiesInChunk(true): read the cached
        // chunk volume when the block is inside it, otherwise sample on demand.
        let density: f32 = if index >= 0 {
            self.density_values[index]
        } else {
            McDensitySamplerBound::sample_value(self.density_sampler, x, y, z)
        };
        if density > 0.0f32 {
            return self.apply_vein(density, x, y, z);
        }
        null_state
    }

    fn apply_vein(&self, density: f32, x: i32, y: i32, z: i32) -> McBlockState {
        let null_state: McBlockState = JvmObject::null().cast::<McBlockState>();
        let mut result: McBlockState = self.filler_block;
        let mixed: i64 = ((x * 3129871) as i64) ^ ((z as i64) * 116129781) ^ (y as i64);
        let seed: i64 = mixed * mixed * 42317861 + mixed * 11 >> 16;
        self.rng_lo = seed ^ self.seed_lo;
        self.rng_hi = self.seed_hi;
        if (self.rng_lo | self.rng_hi) == 0 {
            self.rng_lo = -7046029254386353131i64;
            self.rng_hi = 7640891576956012809i64;
        }

        let first: f32 = self.next_float();
        if first > density {
            return null_state;
        }
        let richness_value: f32 =
            McDensitySamplerBound::sample_value(self.richness_sampler, x, y, z);
        let second: f32 = self.next_float();
        if second < richness_value {
            let gap: f32 = McDensitySamplerBound::sample_value(self.filler_gap_sampler, x, y, z);
            if gap < 0.0f32 {
                let third: f32 = self.next_float();
                if third < self.raw_ore_chance {
                    result = self.raw_ore_block;
                } else {
                    result = self.ore_block;
                }
            }
        }
        result
    }
}
