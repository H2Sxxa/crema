//! Flat material-rule and condition evaluator for the surface stage.
//!
//! Vanilla compiles nested `SequenceRule`/`ConditionRule` trees into nested
//! lambdas and allocates a `ConditionEvaluator` per condition. This module
//! flattens the built-in tree into a packed opcode stream and directly
//! evaluates the common material conditions against `MaterialRuleContext`.
//! Unknown rules and conditions still go through their vanilla `compile`
//! methods, so modded behavior and fallback remain intact.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject, JValue};
use mocha_jvm::{
    Array, CachedClass, JvmObject, NativeContext, NativeError, mocha_class, mocha_class_impl,
    mocha_native,
};

use crate::bindings::mc::{
    McAbovePreliminarySurfaceCondition, McBiomeCondition, McBlockRule, McBlockState, McCaveSurface,
    McConditionEvaluator, McConditionRule, McDoubleSupplier, McHolderSet, McHoleCondition,
    McMaterialCondition, McMaterialConditionHolder, McMaterialRule, McMaterialRuleContext,
    McMaterialRuleHolder, McMth, McNoiseThresholdCondition, McNotCondition, McProtoChunk,
    McRandomSource, McRuleEvaluator, McSequenceRule, McSteepCondition, McStoneDepthCondition,
    McSurfaceRandomFactory, McVerticalGradientCondition, McWaterCondition, McYCondition,
};
use crate::bindings::mc_worldgen::McHolder;
use crate::bindings::mixin::JavaList;
use crate::config::CremaModule;
use crate::package::*;

const ENGINE_SURFACE_RULE_EVALUATOR: &str = pkg!("engine/CremaSurfaceRuleEvaluator");
static ENGINE_SURFACE_RULE_EVALUATOR_CLASS: CachedClass = CachedClass::new();
const ENGINE_SURFACE_RUNTIME: &str = pkg!("engine/CremaSurfaceRuntime");

const OP_BLOCK: i32 = 0;
const OP_CONDITION: i32 = 1;
const OP_LEAF: i32 = 2;

const K_GENERIC: i32 = 0;
const K_BIOME: i32 = 1;
const K_Y: i32 = 2;
const K_STONE_DEPTH: i32 = 3;
const K_NOISE: i32 = 4;
const K_WATER: i32 = 5;
const K_VERTICAL_GRADIENT: i32 = 6;
const K_HOLE: i32 = 7;
const K_ABOVE_PRELIMINARY_SURFACE: i32 = 8;
const K_STEEP: i32 = 9;
const INVERT_BIT: i32 = 0x100;

const MAX_INSTRUCTIONS: usize = 8192;
const MAX_DEPTH: usize = 256;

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
    condition_doubles: Array<f64>,
    leaves: Array<McRuleEvaluator>,
    length: i32,
    cache_epochs: Array<i32>,
    cache_ints: Array<i32>,
    cache_doubles: Array<f64>,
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
        condition_doubles: Array<f64>,
        leaves: Array<McRuleEvaluator>,
        length: i32,
        cache_epochs: Array<i32>,
        cache_ints: Array<i32>,
        cache_doubles: Array<f64>,
    ) -> Self {
        Self {
            context,
            code,
            states,
            conditions,
            condition_data,
            condition_doubles,
            leaves,
            length,
            cache_epochs,
            cache_ints,
            cache_doubles,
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
        let set: McHolderSet = self.conditions[index].cast::<McHolderSet>();
        let holder: McHolder = McMaterialRuleContext::get_biome(self.context);
        McHolderSet::contains(set, holder)
    }

    fn eval_y(&self, index: i32, base: i32, y: i32) -> bool {
        let data: Array<i32> = self.condition_data;
        let epochs: Array<i32> = self.cache_epochs;
        let ints: Array<i32> = self.cache_ints;
        let anchor_y: i32 = data[base + 1];
        let multiplier: i32 = data[base + 2];
        let add_stone: bool = data[base + 3] != 0;
        let mut threshold: i32 = 0;
        if epochs[index] == self.column_epoch {
            threshold = ints[index];
        } else {
            threshold = anchor_y + McMaterialRuleContext::surface_depth(self.context) * multiplier;
            ints[index] = threshold;
            epochs[index] = self.column_epoch;
        }
        let mut value: i32 = y;
        if add_stone {
            value = value + McMaterialRuleContext::stone_depth_above(self.context);
        }
        value >= threshold
    }

    fn eval_stone_depth(&self, index: i32, base: i32) -> bool {
        let data: Array<i32> = self.condition_data;
        let epochs: Array<i32> = self.cache_epochs;
        let ints: Array<i32> = self.cache_ints;
        let offset: i32 = data[base + 1];
        let add_surface_depth: bool = data[base + 2] != 0;
        let secondary_range: i32 = data[base + 3];
        let ceiling: bool = data[base + 4] != 0;
        let mut limit: i32 = 0;
        if epochs[index] == self.column_epoch {
            limit = ints[index];
        } else {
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
            limit = 1 + offset + surface + secondary;
            ints[index] = limit;
            epochs[index] = self.column_epoch;
        }
        let depth: i32 = if ceiling {
            McMaterialRuleContext::stone_depth_below(self.context)
        } else {
            McMaterialRuleContext::stone_depth_above(self.context)
        };
        depth <= limit
    }

    fn eval_noise_2d(&self, index: i32) -> bool {
        let doubles: Array<f64> = self.condition_doubles;
        let epochs: Array<i32> = self.cache_epochs;
        let values: Array<f64> = self.cache_doubles;
        let min_threshold: f64 = doubles[index * 2];
        let max_threshold: f64 = doubles[index * 2 + 1];
        if epochs[index] != self.column_epoch {
            let supplier: McDoubleSupplier = self.conditions[index].cast::<McDoubleSupplier>();
            values[index] = McDoubleSupplier::get_as_double(supplier);
            epochs[index] = self.column_epoch;
        }
        let value: f64 = values[index];
        value >= min_threshold && value <= max_threshold
    }

    fn eval_noise_3d(&self, index: i32) -> bool {
        let doubles: Array<f64> = self.condition_doubles;
        let min_threshold: f64 = doubles[index * 2];
        let max_threshold: f64 = doubles[index * 2 + 1];
        let supplier: McDoubleSupplier = self.conditions[index].cast::<McDoubleSupplier>();
        let value: f64 = McDoubleSupplier::get_as_double(supplier);
        value >= min_threshold && value <= max_threshold
    }

    fn eval_noise(&self, index: i32, base: i32) -> bool {
        let data: Array<i32> = self.condition_data;
        if data[base + 1] == 0 {
            self.eval_noise_2d(index)
        } else {
            self.eval_noise_3d(index)
        }
    }

    fn eval_water(&self, index: i32, base: i32, y: i32) -> bool {
        let data: Array<i32> = self.condition_data;
        let epochs: Array<i32> = self.cache_epochs;
        let ints: Array<i32> = self.cache_ints;
        let offset: i32 = data[base + 1];
        let multiplier: i32 = data[base + 2];
        let add_stone: bool = data[base + 3] != 0;
        let mut base_threshold: i32 = 0;
        if epochs[index] == self.column_epoch {
            base_threshold = ints[index];
        } else {
            base_threshold =
                offset + McMaterialRuleContext::surface_depth(self.context) * multiplier;
            ints[index] = base_threshold;
            epochs[index] = self.column_epoch;
        }
        let water_height: i32 = McMaterialRuleContext::water_height(self.context);
        if water_height == -2147483648 {
            return true;
        }
        let mut value: i32 = y;
        if add_stone {
            value = value + McMaterialRuleContext::stone_depth_above(self.context);
        }
        let threshold: i32 = water_height + base_threshold;
        value >= threshold
    }

    fn eval_vertical_gradient(&self, index: i32, base: i32, y: i32) -> bool {
        let data: Array<i32> = self.condition_data;
        let true_at_and_below: i32 = data[base + 1];
        let false_at_and_above: i32 = data[base + 2];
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
        let base: i32 = index * 5;
        let data: Array<i32> = self.condition_data;
        let raw_kind: i32 = data[base];
        let invert: bool = (raw_kind & 256) != 0;
        let kind: i32 = raw_kind & 255;
        let mut value: bool = false;
        if kind == 8 {
            value = self.eval_above_preliminary_surface(y);
        } else if kind == 6 {
            value = self.eval_vertical_gradient(index, base, y);
        } else if kind == 3 {
            value = self.eval_stone_depth(index, base);
        } else if kind == 1 {
            value = self.eval_biome(index);
        } else if kind == 2 {
            value = self.eval_y(index, base, y);
        } else if kind == 4 {
            value = self.eval_noise(index, base);
        } else if kind == 5 {
            value = self.eval_water(index, base, y);
        } else if kind == 7 {
            value = self.eval_hole();
        } else if kind == 9 {
            value = self.eval_steep();
        } else {
            let evaluator: McConditionEvaluator =
                self.conditions[index].cast::<McConditionEvaluator>();
            value = McConditionEvaluator::test(evaluator);
        }
        if invert {
            return !value;
        }
        value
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
        let op_block: i32 = 0;
        let op_condition: i32 = 1;
        let op_leaf: i32 = 2;
        let mut pc: i32 = 0;
        while pc < length {
            let op: i32 = code[pc];
            if op == op_block {
                let state_index: i32 = code[pc + 1];
                return states[state_index];
            }
            if op == op_condition {
                let condition_index: i32 = code[pc + 1];
                if self.eval_condition(condition_index, y) {
                    pc = pc + 3;
                } else {
                    pc = code[pc + 2];
                }
            } else if op == op_leaf {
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

struct RuleBuilder {
    code: Vec<i32>,
    states: Vec<GlobalRef>,
    conditions: Vec<Option<GlobalRef>>,
    condition_data: Vec<i32>,
    condition_doubles: Vec<f64>,
    leaves: Vec<GlobalRef>,
}

impl RuleBuilder {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(384),
            states: Vec::with_capacity(32),
            conditions: Vec::with_capacity(64),
            condition_data: Vec::with_capacity(320),
            condition_doubles: Vec::with_capacity(128),
            leaves: Vec::with_capacity(16),
        }
    }

    fn emit(&mut self, op: i32, arg0: i32, arg1: i32) -> i32 {
        let pc = self.code.len() as i32;
        self.code.push(op);
        self.code.push(arg0);
        self.code.push(arg1);
        pc
    }

    fn patch_jump(&mut self, pc: i32, target: i32) {
        self.code[(pc as usize) + 2] = target;
    }

    fn add_condition(
        &mut self,
        kind: i32,
        i0: i32,
        i1: i32,
        i2: i32,
        i3: i32,
        object: Option<GlobalRef>,
        d0: f64,
        d1: f64,
    ) -> i32 {
        let index = self.conditions.len() as i32;
        self.conditions.push(object);
        self.condition_data.push(kind);
        self.condition_data.push(i0);
        self.condition_data.push(i1);
        self.condition_data.push(i2);
        self.condition_data.push(i3);
        self.condition_doubles.push(d0);
        self.condition_doubles.push(d1);
        index
    }
}

fn to_global_ref(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<GlobalRef, NativeError> {
    Ok(env.new_global_ref(obj)?)
}

fn count_rule(
    env: &mut JNIEnv<'_>,
    rule: &JObject<'_>,
    depth: usize,
    total: &mut usize,
) -> Result<bool, NativeError> {
    if depth > MAX_DEPTH || *total > MAX_INSTRUCTIONS {
        return Ok(false);
    }

    if McSequenceRule::is_instance(env, rule)? {
        let sequence = McSequenceRule::sequence(env, rule)?;
        let len = JavaList::size(env, &sequence)?;
        let mut index: i32 = 0;
        while index < len {
            let item = JavaList::get(env, &sequence, index)?;
            let ok = count_rule(env, &item, depth + 1, total)?;
            if !ok {
                return Ok(false);
            }
            index = index + 1;
        }
        return Ok(true);
    }

    if McConditionRule::is_instance(env, rule)? {
        *total = *total + 1;
        if *total > MAX_INSTRUCTIONS {
            return Ok(false);
        }
        let then_run = McConditionRule::then_run(env, rule)?;
        return count_rule(env, &then_run, depth + 1, total);
    }

    if McMaterialRuleHolder::is_instance(env, rule)? {
        let holder = McMaterialRuleHolder::holder(env, rule)?;
        let inner = McHolder::value(env, &holder)?;
        if inner.is_null() {
            return Ok(false);
        }
        return count_rule(env, &inner, depth + 1, total);
    }

    *total = *total + 1;
    Ok(*total <= MAX_INSTRUCTIONS)
}

fn compile_condition(
    env: &mut JNIEnv<'_>,
    condition: &JObject<'_>,
    context: &JObject<'_>,
    builder: &mut RuleBuilder,
    depth: usize,
    invert: bool,
) -> Result<i32, NativeError> {
    if depth > MAX_DEPTH {
        return Ok(-1);
    }
    if McMaterialConditionHolder::is_instance(env, condition)? {
        let holder = McMaterialConditionHolder::holder(env, condition)?;
        let inner = McHolder::value(env, &holder)?;
        if inner.is_null() {
            return Ok(-1);
        }
        return compile_condition(env, &inner, context, builder, depth + 1, invert);
    }
    if McNotCondition::is_instance(env, condition)? {
        let target = McNotCondition::target(env, condition)?;
        return compile_condition(env, &target, context, builder, depth + 1, !invert);
    }

    let invert_bit = if invert { INVERT_BIT } else { 0 };
    if McBiomeCondition::is_instance(env, condition)? {
        let biomes = McBiomeCondition::biomes(env, condition)?;
        let object = to_global_ref(env, &biomes)?;
        return Ok(builder.add_condition(K_BIOME | invert_bit, 0, 0, 0, 0, Some(object), 0.0, 0.0));
    }
    if McYCondition::is_instance(env, condition)? {
        let anchor = McYCondition::anchor(env, condition)?;
        let anchor_y = McMaterialRuleContext::resolve_anchor_y(env, context, &anchor)?;
        let multiplier = McYCondition::surface_depth_multiplier(env, condition)?;
        let add_stone = if McYCondition::add_stone_depth(env, condition)? {
            1
        } else {
            0
        };
        return Ok(builder.add_condition(
            K_Y | invert_bit,
            anchor_y,
            multiplier,
            add_stone,
            0,
            None,
            0.0,
            0.0,
        ));
    }
    if McStoneDepthCondition::is_instance(env, condition)? {
        let offset = McStoneDepthCondition::offset(env, condition)?;
        let add_surface_depth = if McStoneDepthCondition::add_surface_depth(env, condition)? {
            1
        } else {
            0
        };
        let secondary_range = McStoneDepthCondition::secondary_depth_range(env, condition)?;
        let surface_type = McStoneDepthCondition::surface_type(env, condition)?;
        let ceiling = McCaveSurface::ceiling(env)?;
        let ceiling_flag = if env.is_same_object(&surface_type, &ceiling)? {
            1
        } else {
            0
        };
        return Ok(builder.add_condition(
            K_STONE_DEPTH | invert_bit,
            offset,
            add_surface_depth,
            secondary_range,
            ceiling_flag,
            None,
            0.0,
            0.0,
        ));
    }
    if McNoiseThresholdCondition::is_instance(env, condition)? {
        let noise = McNoiseThresholdCondition::noise(env, condition)?;
        let min_threshold = McNoiseThresholdCondition::min_threshold(env, condition)?;
        let max_threshold = McNoiseThresholdCondition::max_threshold(env, condition)?;
        let is_3d = McNoiseThresholdCondition::is_3d(env, condition)?;
        let supplier = McMaterialRuleContext::get_noise_sampler(env, context, &noise, is_3d)?;
        let object = to_global_ref(env, &supplier)?;
        let is_3d_flag = if is_3d { 1 } else { 0 };
        return Ok(builder.add_condition(
            K_NOISE | invert_bit,
            is_3d_flag,
            0,
            0,
            0,
            Some(object),
            min_threshold,
            max_threshold,
        ));
    }
    if McWaterCondition::is_instance(env, condition)? {
        let offset = McWaterCondition::offset(env, condition)?;
        let multiplier = McWaterCondition::surface_depth_multiplier(env, condition)?;
        let add_stone = if McWaterCondition::add_stone_depth(env, condition)? {
            1
        } else {
            0
        };
        return Ok(builder.add_condition(
            K_WATER | invert_bit,
            offset,
            multiplier,
            add_stone,
            0,
            None,
            0.0,
            0.0,
        ));
    }
    if McVerticalGradientCondition::is_instance(env, condition)? {
        let random_name = McVerticalGradientCondition::random_name(env, condition)?;
        let true_anchor = McVerticalGradientCondition::true_at_and_below(env, condition)?;
        let false_anchor = McVerticalGradientCondition::false_at_and_above(env, condition)?;
        let true_y = McMaterialRuleContext::resolve_anchor_y(env, context, &true_anchor)?;
        let false_y = McMaterialRuleContext::resolve_anchor_y(env, context, &false_anchor)?;
        let factory =
            McMaterialRuleContext::get_or_create_random_factory(env, context, &random_name)?;
        let object = to_global_ref(env, &factory)?;
        return Ok(builder.add_condition(
            K_VERTICAL_GRADIENT | invert_bit,
            true_y,
            false_y,
            0,
            0,
            Some(object),
            0.0,
            0.0,
        ));
    }
    if McHoleCondition::is_instance(env, condition)? {
        return Ok(builder.add_condition(K_HOLE | invert_bit, 0, 0, 0, 0, None, 0.0, 0.0));
    }
    if McAbovePreliminarySurfaceCondition::is_instance(env, condition)? {
        return Ok(builder.add_condition(
            K_ABOVE_PRELIMINARY_SURFACE | invert_bit,
            0,
            0,
            0,
            0,
            None,
            0.0,
            0.0,
        ));
    }
    if McSteepCondition::is_instance(env, condition)? {
        return Ok(builder.add_condition(K_STEEP | invert_bit, 0, 0, 0, 0, None, 0.0, 0.0));
    }

    Ok(-1)
}

fn compile_rule(
    env: &mut JNIEnv<'_>,
    rule: &JObject<'_>,
    context: &JObject<'_>,
    builder: &mut RuleBuilder,
) -> Result<(), NativeError> {
    if McSequenceRule::is_instance(env, rule)? {
        let sequence = McSequenceRule::sequence(env, rule)?;
        let len = JavaList::size(env, &sequence)?;
        let mut index: i32 = 0;
        while index < len {
            let item = JavaList::get(env, &sequence, index)?;
            compile_rule(env, &item, context, builder)?;
            index = index + 1;
        }
        return Ok(());
    }

    if McConditionRule::is_instance(env, rule)? {
        let condition = McConditionRule::if_true(env, rule)?;
        let compiled = compile_condition(env, &condition, context, builder, 0, false)?;
        let condition_index = if compiled >= 0 {
            compiled
        } else {
            let evaluator = McMaterialCondition::compile(env, &condition, context)?;
            let object = to_global_ref(env, &evaluator)?;
            builder.add_condition(K_GENERIC, 0, 0, 0, 0, Some(object), 0.0, 0.0)
        };
        let pc = builder.emit(OP_CONDITION, condition_index, 0);

        let then_run = McConditionRule::then_run(env, rule)?;
        compile_rule(env, &then_run, context, builder)?;
        builder.patch_jump(pc, builder.code.len() as i32);
        return Ok(());
    }

    if McMaterialRuleHolder::is_instance(env, rule)? {
        let holder = McMaterialRuleHolder::holder(env, rule)?;
        let inner = McHolder::value(env, &holder)?;
        if inner.is_null() {
            return Ok(());
        }
        return compile_rule(env, &inner, context, builder);
    }

    if McBlockRule::is_instance(env, rule)? {
        let state = McBlockRule::result_state(env, rule)?;
        let state_index = builder.states.len() as i32;
        builder.states.push(to_global_ref(env, &state)?);
        builder.emit(OP_BLOCK, state_index, 0);
        return Ok(());
    }

    let evaluator = McMaterialRule::compile(env, rule, context)?;
    let leaf_index = builder.leaves.len() as i32;
    builder.leaves.push(to_global_ref(env, &evaluator)?);
    builder.emit(OP_LEAF, leaf_index, 0);
    Ok(())
}

#[mocha_native(class = pkg!("engine/SurfaceRuleNative"))]
pub fn compile_surface_rule_object(
    ctx: &mut NativeContext,
    rule: JvmObject,
    context: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(JvmObject::null());
    }

    let mut env = ctx.env()?;
    let mut total: usize = 0;
    let counted = rule.with_jobject(|jrule| count_rule(&mut env, jrule, 0, &mut total));
    match counted {
        Ok(true) if total + 1 <= MAX_INSTRUCTIONS => {}
        Ok(_) => return Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            return Ok(JvmObject::null());
        }
    }

    let mut builder = RuleBuilder::new();
    let compiled = rule.with_jobject(|jrule| {
        context.with_jobject(|jcontext| compile_rule(&mut env, jrule, jcontext, &mut builder))
    });
    if compiled.is_err() {
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        return Ok(JvmObject::null());
    }
    let code = env.new_int_array(builder.code.len() as i32)?;
    env.set_int_array_region(&code, 0, &builder.code)?;
    let condition_data = env.new_int_array(builder.condition_data.len() as i32)?;
    env.set_int_array_region(&condition_data, 0, &builder.condition_data)?;
    let condition_doubles = env.new_double_array(builder.condition_doubles.len() as i32)?;
    env.set_double_array_region(&condition_doubles, 0, &builder.condition_doubles)?;
    let cache_epochs = env.new_int_array(builder.conditions.len() as i32)?;
    let cache_ints = env.new_int_array(builder.conditions.len() as i32)?;
    let cache_doubles = env.new_double_array(builder.conditions.len() as i32)?;

    let state_class = McBlockState::jclass(&mut env)?;
    let states = env.new_object_array(builder.states.len() as i32, state_class, JObject::null())?;
    let object_class = env.find_class("java/lang/Object")?;
    let conditions = env.new_object_array(
        builder.conditions.len() as i32,
        &object_class,
        JObject::null(),
    )?;
    let leaf_class = McRuleEvaluator::jclass(&mut env)?;
    let leaves = env.new_object_array(builder.leaves.len() as i32, leaf_class, JObject::null())?;
    for (index, state) in builder.states.iter().enumerate() {
        env.set_object_array_element(&states, index as i32, state.as_obj())?;
    }
    for (index, condition) in builder.conditions.iter().enumerate() {
        if let Some(object) = condition {
            env.set_object_array_element(&conditions, index as i32, object.as_obj())?;
        }
    }
    for (index, leaf) in builder.leaves.iter().enumerate() {
        env.set_object_array_element(&leaves, index as i32, leaf.as_obj())?;
    }

    let evaluator_class =
        ENGINE_SURFACE_RULE_EVALUATOR_CLASS.get(&mut env, ENGINE_SURFACE_RULE_EVALUATOR)?;
    let evaluator = context.with_jobject(|jcontext| {
        env.new_object(
            evaluator_class,
            "(Lnet/minecraft/world/level/levelgen/material/MaterialRuleContext;[I[Lnet/minecraft/world/level/block/state/BlockState;[Ljava/lang/Object;[I[D[Lnet/minecraft/world/level/levelgen/material/rule/RuleEvaluator;I[I[I[D)V",
            &[
                JValue::Object(jcontext),
                JValue::Object(&code),
                JValue::Object(&states),
                JValue::Object(&conditions),
                JValue::Object(&condition_data),
                JValue::Object(&condition_doubles),
                JValue::Object(&leaves),
                JValue::Int(builder.code.len() as i32),
                JValue::Object(&cache_epochs),
                JValue::Object(&cache_ints),
                JValue::Object(&cache_doubles),
            ],
        )
    })?;
    Ok(JvmObject::from_local(evaluator))
}
