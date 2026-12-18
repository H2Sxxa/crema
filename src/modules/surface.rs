//! Flat material-rule and condition evaluator for the surface stage.
//!
//! Vanilla compiles nested `SequenceRule`/`ConditionRule` trees into nested
//! lambdas and allocates a `ConditionEvaluator` per condition. This module
//! flattens the built-in tree into a packed opcode stream and directly
//! evaluates the common material conditions against `MaterialRuleContext`.
//! Unknown rules and conditions still go through their vanilla `compile`
//! methods, so modded behavior and fallback remain intact.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::{
    McBlockState, McConditionEvaluator, McDoubleSupplier, McHolderSet, McMaterialRuleContext,
    McMth, McProtoChunk, McRandomSource, McRuleEvaluator, McSurfaceRandomFactory,
};
use crate::bindings::mc_worldgen::McHolder;
use crate::package::*;

const ENGINE_SURFACE_RUNTIME: &str = pkg!("engine/CremaSurfaceRuntime");

use super::surface_compile::ENGINE_SURFACE_RULE_EVALUATOR;

#[mocha_class(ENGINE_SURFACE_RUNTIME)]
pub struct SurfaceRuntime;

#[mocha_class_impl]
impl SurfaceRuntime {
    pub fn new() -> Self {
        Self
    }

    pub fn is_proto_chunk(chunk: JvmObject) -> bool {
        chunk.is_instance::<McProtoChunk>()
    }
}

#[mocha_class(ENGINE_SURFACE_RULE_EVALUATOR, implements = [McRuleEvaluator])]
#[derive(Clone, Copy)]
pub struct SurfaceRuleEvaluator {
    context: McMaterialRuleContext,
    code: Array<i32>,
    states: Array<McBlockState>,
    conditions: Array<JvmObject>,
    condition_data: Array<i32>,
    condition_kinds: Array<i32>,
    condition_doubles: Array<f64>,
    condition_longs: Array<i64>,
    leaves: Array<McRuleEvaluator>,
    length: i32,
    cache_epochs: Array<i32>,
    cache_ints: Array<i32>,
    biome_cache: Array<McHolder>,
    cached_column_x: i32,
    cached_column_z: i32,
    column_initialized: bool,
    column_epoch: i32,
    cached_min_surface_level: i32,
    min_surface_loaded: bool,
    cached_steep: bool,
    steep_loaded: bool,
    cached_hole: bool,
    hole_loaded: bool,
}

#[mocha_class_impl]
impl SurfaceRuleEvaluator {
    pub fn new(
        context: McMaterialRuleContext,
        code: Array<i32>,
        states: Array<McBlockState>,
        conditions: Array<JvmObject>,
        condition_data: Array<i32>,
        condition_kinds: Array<i32>,
        condition_doubles: Array<f64>,
        condition_longs: Array<i64>,
        leaves: Array<McRuleEvaluator>,
        length: i32,
        cache_epochs: Array<i32>,
        cache_ints: Array<i32>,
        biome_cache: Array<McHolder>,
    ) -> Self {
        Self {
            context,
            code,
            states,
            conditions,
            condition_data,
            condition_kinds,
            condition_doubles,
            condition_longs,
            leaves,
            length,
            cache_epochs,
            cache_ints,
            biome_cache,
            cached_column_x: 0,
            cached_column_z: 0,
            column_initialized: false,
            column_epoch: 0,
            cached_min_surface_level: 0,
            min_surface_loaded: false,
            cached_steep: false,
            steep_loaded: false,
            cached_hole: false,
            hole_loaded: false,
        }
    }

    fn eval_biome(&self, index: i32) -> bool {
        let holder: McHolder = McMaterialRuleContext::get_biome(self.context);
        let cached: McHolder = self.biome_cache[index];
        let mut result: bool = false;
        if cached == holder {
            result = self.cache_ints[index] != 0;
        } else {
            let set: McHolderSet = self.conditions[index].cast::<McHolderSet>();
            result = McHolderSet::contains(set, holder);
            self.biome_cache[index] = holder;
            self.cache_ints[index] = if result { 1 } else { 0 };
        }
        result
    }

    fn eval_y(&self, index: i32, base: i32, y: i32) -> bool {
        if self.cache_epochs[index] != self.column_epoch {
            self.compute_y_threshold(index, base);
        }
        let mut value: i32 = y;
        if self.condition_data[base + 2] != 0 {
            value = value + McMaterialRuleContext::stone_depth_above(self.context);
        }
        value >= self.cache_ints[index]
    }

    fn compute_y_threshold(&self, index: i32, base: i32) {
        let data: Array<i32> = self.condition_data;
        let threshold: i32 =
            data[base] + McMaterialRuleContext::surface_depth(self.context) * data[base + 1];
        self.cache_ints[index] = threshold;
        self.cache_epochs[index] = self.column_epoch;
    }

    fn eval_stone_depth(&self, index: i32, base: i32) -> bool {
        if self.cache_epochs[index] != self.column_epoch {
            self.compute_stone_depth_limit(index, base);
        }
        let depth: i32 = if self.condition_data[base + 3] != 0 {
            McMaterialRuleContext::stone_depth_below(self.context)
        } else {
            McMaterialRuleContext::stone_depth_above(self.context)
        };
        depth <= self.cache_ints[index]
    }

    fn compute_stone_depth_limit(&self, index: i32, base: i32) {
        let data: Array<i32> = self.condition_data;
        let offset: i32 = data[base];
        let add_surface_depth: bool = data[base + 1] != 0;
        let secondary_range: i32 = data[base + 2];
        let surface: i32 = if add_surface_depth {
            McMaterialRuleContext::surface_depth(self.context)
        } else {
            0
        };
        let mut secondary: i32 = 0;
        if secondary_range != 0 {
            let mapped: f64 = McMth::map(
                McMaterialRuleContext::get_surface_secondary(self.context),
                -1.0,
                1.0,
                0.0,
                secondary_range as f64,
            );
            secondary = mapped as i32;
        }
        self.cache_ints[index] = 1 + offset + surface + secondary;
        self.cache_epochs[index] = self.column_epoch;
    }

    fn eval_noise_2d(&self, index: i32) -> bool {
        if self.cache_epochs[index] == self.column_epoch {
            return self.cache_ints[index] != 0;
        }
        self.compute_noise_2d(index)
    }

    fn compute_noise_2d(&self, index: i32) -> bool {
        let doubles: Array<f64> = self.condition_doubles;
        let supplier: McDoubleSupplier = self.conditions[index].cast::<McDoubleSupplier>();
        let value: f64 = McDoubleSupplier::get_as_double(supplier);
        let result: bool = value >= doubles[index * 2] && value <= doubles[index * 2 + 1];
        self.cache_ints[index] = if result { 1 } else { 0 };
        self.cache_epochs[index] = self.column_epoch;
        result
    }

    fn eval_noise_3d(&self, index: i32) -> bool {
        let doubles: Array<f64> = self.condition_doubles;
        let min_threshold: f64 = doubles[index * 2];
        let max_threshold: f64 = doubles[index * 2 + 1];
        let supplier: McDoubleSupplier = self.conditions[index].cast::<McDoubleSupplier>();
        let value: f64 = McDoubleSupplier::get_as_double(supplier);
        value >= min_threshold && value <= max_threshold
    }

    fn eval_water(&self, index: i32, base: i32, y: i32) -> bool {
        let water_height: i32 = McMaterialRuleContext::water_height(self.context);
        if water_height == -2147483648 {
            return true;
        }
        if self.cache_epochs[index] != self.column_epoch {
            self.compute_water_threshold(index, base);
        }
        let mut value: i32 = y;
        if self.condition_data[base + 2] != 0 {
            value = value + McMaterialRuleContext::stone_depth_above(self.context);
        }
        value >= water_height + self.cache_ints[index]
    }

    fn compute_water_threshold(&self, index: i32, base: i32) {
        let data: Array<i32> = self.condition_data;
        let base_threshold: i32 =
            data[base] + McMaterialRuleContext::surface_depth(self.context) * data[base + 1];
        self.cache_ints[index] = base_threshold;
        self.cache_epochs[index] = self.column_epoch;
    }

    fn eval_vertical_gradient(&self, index: i32, base: i32, y: i32) -> bool {
        let data: Array<i32> = self.condition_data;
        let true_at_and_below: i32 = data[base];
        let false_at_and_above: i32 = data[base + 1];
        if y <= true_at_and_below {
            return true;
        }
        if y >= false_at_and_above {
            return false;
        }
        let threshold: f64 = McMth::map(
            y as f64,
            true_at_and_below as f64,
            false_at_and_above as f64,
            1.0,
            0.0,
        );
        if data[base + 2] != 0 {
            // XoroshiroPositionalRandomFactory.at(x, y, z).nextFloat() only
            // consumes one Xoroshiro128++ nextLong. Keep the arithmetic inline
            // so C2 can fold it into the evaluator instead of adding a call.
            let longs: Array<i64> = self.condition_longs;
            let seed_lo: i64 = longs[index * 2];
            let seed_hi: i64 = longs[index * 2 + 1];
            let x: i32 = McMaterialRuleContext::block_x(self.context);
            let z: i32 = McMaterialRuleContext::block_z(self.context);
            let mixed: i64 = ((x * 3129871) as i64) ^ ((z as i64) * 116129781) ^ (y as i64);
            let seed: i64 = mixed * mixed * 42317861 + mixed * 11 >> 16;
            let mut s0: i64 = seed ^ seed_lo;
            let mut s1: i64 = seed_hi;
            if (s0 | s1) == 0 {
                s0 = -7046029254386353131i64;
                s1 = 7640891576956012809i64;
            }
            let sum: i64 = s0 + s1;
            let rot17: i64 = (sum << 17) | ((sum >> 47) & 131071);
            let result: i64 = rot17 + s0;
            let bits: i64 = (result >> 40) & 16777215;
            let random: f32 = (bits as f32) * 5.9604645e-8f32;
            return (random as f64) < threshold;
        }
        let factory: McSurfaceRandomFactory =
            self.conditions[index].cast::<McSurfaceRandomFactory>();
        let random: McRandomSource = McSurfaceRandomFactory::at(
            factory,
            McMaterialRuleContext::block_x(self.context),
            y,
            McMaterialRuleContext::block_z(self.context),
        );
        (McRandomSource::next_float(random) as f64) < threshold
    }

    fn eval_hole(&self) -> bool {
        if self.hole_loaded {
            return self.cached_hole;
        }
        let result: bool = McMaterialRuleContext::surface_depth(self.context) <= 0;
        self.cached_hole = result;
        self.hole_loaded = true;
        result
    }

    fn eval_above_preliminary_surface(&self, y: i32) -> bool {
        if !self.min_surface_loaded {
            self.cached_min_surface_level =
                McMaterialRuleContext::get_min_surface_level(self.context);
            self.min_surface_loaded = true;
        }
        y >= self.cached_min_surface_level
    }

    fn eval_steep(&self) -> bool {
        if self.steep_loaded {
            return self.cached_steep;
        }
        let steep: bool = McMaterialRuleContext::surface_gradient_x(self.context) > -4
            || McMaterialRuleContext::surface_gradient_z(self.context) >= 4;
        self.cached_steep = steep;
        self.steep_loaded = true;
        steep
    }

    fn eval_condition(&self, index: i32, y: i32) -> bool {
        let raw_kind: i32 = self.condition_kinds[index];
        let kind: i32 = raw_kind & 255;
        let mut value: bool = false;
        if kind == 1 {
            value = self.eval_biome(index);
        } else if kind == 3 {
            value = self.eval_stone_depth(index, index * 4);
        } else if kind == 2 {
            value = self.eval_y(index, index * 4, y);
        } else if kind == 5 {
            value = self.eval_water(index, index * 4, y);
        } else {
            value = self.eval_condition_rare(index, kind, y);
        }
        if (raw_kind & 256) != 0 {
            value = !value;
        }
        value
    }

    fn eval_condition_rare(&self, index: i32, kind: i32, y: i32) -> bool {
        if kind == 8 {
            return self.eval_above_preliminary_surface(y);
        }
        if kind == 4 {
            return self.eval_noise_2d(index);
        }
        if kind == 10 {
            return self.eval_noise_3d(index);
        }
        if kind == 6 {
            return self.eval_vertical_gradient(index, index * 4, y);
        }
        if kind == 9 {
            return self.eval_steep();
        }
        if kind == 7 {
            return self.eval_hole();
        }
        let evaluator: McConditionEvaluator = self.conditions[index].cast::<McConditionEvaluator>();
        McConditionEvaluator::test(evaluator)
    }

    #[rename("tryApply")]
    pub fn try_apply(&self, x: i32, y: i32, z: i32) -> McBlockState {
        if !self.column_initialized || x != self.cached_column_x || z != self.cached_column_z {
            self.column_initialized = true;
            self.cached_column_x = x;
            self.cached_column_z = z;
            self.column_epoch = self.column_epoch + 1;
            self.min_surface_loaded = false;
            self.steep_loaded = false;
            self.hole_loaded = false;
        }

        let code: Array<i32> = self.code;
        let states: Array<McBlockState> = self.states;
        let leaves: Array<McRuleEvaluator> = self.leaves;
        let length: i32 = self.length;
        let null_state: McBlockState = JvmObject::null().cast::<McBlockState>();
        let mut pc: i32 = 0;
        while pc < length {
            let op: i32 = code[pc];
            if op == 0 {
                let state_index: i32 = code[pc + 1];
                return states[state_index];
            }
            if op == 1 {
                let condition_index: i32 = code[pc + 1];
                if self.eval_condition(condition_index, y) {
                    pc = pc + 3;
                } else {
                    pc = code[pc + 2];
                }
            } else if op == 2 {
                let leaf_index: i32 = code[pc + 1];
                let leaf: McRuleEvaluator = leaves[leaf_index];
                let state: McBlockState = McRuleEvaluator::try_apply(leaf, x, y, z);
                if state != null_state {
                    return state;
                }
                pc = pc + 3;
            } else {
                return null_state;
            }
        }
        null_state
    }
}
