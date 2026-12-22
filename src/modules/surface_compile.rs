//! Native compiler for the flat surface material-rule evaluator.
//!
//! The compiler walks the rule tree once per chunk, enforcing depth and
//! instruction limits during the walk, and emits a packed opcode stream plus
//! condition, state, and leaf tables consumed by `CremaSurfaceRuleEvaluator`.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject, JValue};
use mocha_jvm::{
    CachedClass, JvmObject, NativeContext, NativeError, mocha_native, with_array_critical,
};

use crate::bindings::mc::{
    McAbovePreliminarySurfaceCondition, McBiomeCondition, McBlockRule, McBlockState, McCaveSurface,
    McConditionRule, McDensityBuffer, McDensityVolume, McHoleCondition, McIdentifier,
    McMaterialCondition, McMaterialConditionHolder, McMaterialRule, McMaterialRuleContext,
    McMaterialRuleHolder, McNoiseThresholdCondition, McNotCondition, McOreVeinRule,
    McRuleEvaluator, McSequenceRule, McSteepCondition, McStoneDepthCondition,
    McVerticalGradientCondition, McWaterCondition, McYCondition,
};
use crate::bindings::mc_worldgen::{
    McDensitySamplerBound, McDensitySamplerSet, McHolder, McSharedConstants,
    McXoroshiroPositionalRandomFactory,
};
use crate::bindings::mixin::JavaList;
use crate::config::CremaModule;
use crate::package::*;

pub(super) const ENGINE_SURFACE_RULE_EVALUATOR: &str = pkg!("engine/CremaSurfaceRuleEvaluator");
static ENGINE_SURFACE_RULE_EVALUATOR_CLASS: CachedClass = CachedClass::new();
const ENGINE_ORE_VEIN_EVALUATOR: &str = pkg!("engine/CremaOreVeinEvaluator");
static ENGINE_ORE_VEIN_EVALUATOR_CLASS: CachedClass = CachedClass::new();

const OP_BLOCK: i32 = 0;
const OP_CONDITION: i32 = 1;
const OP_LEAF: i32 = 2;

const K_GENERIC: i32 = 0;
const K_BIOME: i32 = 1;
const K_Y: i32 = 2;
const K_STONE_DEPTH: i32 = 3;
const K_NOISE_2D: i32 = 4;
const K_WATER: i32 = 5;
const K_VERTICAL_GRADIENT: i32 = 6;
const K_HOLE: i32 = 7;
const K_ABOVE_PRELIMINARY_SURFACE: i32 = 8;
const K_STEEP: i32 = 9;
const K_NOISE_3D: i32 = 10;
const INVERT_BIT: i32 = 0x100;

const MAX_INSTRUCTIONS: usize = 8192;
const MAX_DEPTH: usize = 256;

struct RuleBuilder {
    code: Vec<i32>,
    states: Vec<GlobalRef>,
    conditions: Vec<Option<GlobalRef>>,
    condition_data: Vec<i32>,
    condition_kinds: Vec<i32>,
    condition_doubles: Vec<f64>,
    condition_longs: Vec<i64>,
    leaves: Vec<GlobalRef>,
}

impl RuleBuilder {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(384),
            states: Vec::with_capacity(32),
            conditions: Vec::with_capacity(64),
            condition_data: Vec::with_capacity(256),
            condition_kinds: Vec::with_capacity(64),
            condition_doubles: Vec::with_capacity(128),
            condition_longs: Vec::with_capacity(128),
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
        env: &mut JNIEnv<'_>,
        kind: i32,
        i0: i32,
        i1: i32,
        i2: i32,
        i3: i32,
        object: Option<GlobalRef>,
        d0: f64,
        d1: f64,
    ) -> Result<i32, NativeError> {
        let mut index: usize = 0;
        while index < self.conditions.len() {
            let base = index * 4;
            if self.condition_kinds[index] == kind
                && (kind & 255) != K_GENERIC
                && self.condition_data[base] == i0
                && self.condition_data[base + 1] == i1
                && self.condition_data[base + 2] == i2
                && self.condition_data[base + 3] == i3
                && self.condition_doubles[index * 2] == d0
                && self.condition_doubles[index * 2 + 1] == d1
            {
                let same_object = if object.is_none() {
                    self.conditions[index].is_none()
                } else {
                    match (&object, &self.conditions[index]) {
                        (Some(new), Some(old)) => env.is_same_object(new.as_obj(), old.as_obj())?,
                        _ => false,
                    }
                };
                if same_object {
                    return Ok(index as i32);
                }
            }
            index += 1;
        }

        let index = self.conditions.len() as i32;
        self.conditions.push(object);
        self.condition_kinds.push(kind);
        self.condition_data.push(i0);
        self.condition_data.push(i1);
        self.condition_data.push(i2);
        self.condition_data.push(i3);
        self.condition_doubles.push(d0);
        self.condition_doubles.push(d1);
        self.condition_longs.push(0);
        self.condition_longs.push(0);
        Ok(index)
    }

    fn set_condition_longs(&mut self, index: i32, lo: i64, hi: i64) {
        let base = (index as usize) * 2;
        self.condition_longs[base] = lo;
        self.condition_longs[base + 1] = hi;
    }
}

fn to_global_ref(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<GlobalRef, NativeError> {
    Ok(env.new_global_ref(obj)?)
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
        return builder.add_condition(
            env,
            K_BIOME | invert_bit,
            0,
            0,
            0,
            0,
            Some(object),
            0.0,
            0.0,
        );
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
        return builder.add_condition(
            env,
            K_Y | invert_bit,
            anchor_y,
            multiplier,
            add_stone,
            0,
            None,
            0.0,
            0.0,
        );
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
        return builder.add_condition(
            env,
            K_STONE_DEPTH | invert_bit,
            offset,
            add_surface_depth,
            secondary_range,
            ceiling_flag,
            None,
            0.0,
            0.0,
        );
    }
    if McNoiseThresholdCondition::is_instance(env, condition)? {
        let noise = McNoiseThresholdCondition::noise(env, condition)?;
        let min_threshold = McNoiseThresholdCondition::min_threshold(env, condition)?;
        let max_threshold = McNoiseThresholdCondition::max_threshold(env, condition)?;
        let is_3d = McNoiseThresholdCondition::is_3d(env, condition)?;
        let supplier = McMaterialRuleContext::get_noise_sampler(env, context, &noise, is_3d)?;
        let object = to_global_ref(env, &supplier)?;
        let kind = if is_3d {
            K_NOISE_3D | invert_bit
        } else {
            K_NOISE_2D | invert_bit
        };
        return builder.add_condition(
            env,
            kind,
            0,
            0,
            0,
            0,
            Some(object),
            min_threshold,
            max_threshold,
        );
    }
    if McWaterCondition::is_instance(env, condition)? {
        let offset = McWaterCondition::offset(env, condition)?;
        let multiplier = McWaterCondition::surface_depth_multiplier(env, condition)?;
        let add_stone = if McWaterCondition::add_stone_depth(env, condition)? {
            1
        } else {
            0
        };
        return builder.add_condition(
            env,
            K_WATER | invert_bit,
            offset,
            multiplier,
            add_stone,
            0,
            None,
            0.0,
            0.0,
        );
    }
    if McVerticalGradientCondition::is_instance(env, condition)? {
        let random_name = McVerticalGradientCondition::random_name(env, condition)?;
        let true_anchor = McVerticalGradientCondition::true_at_and_below(env, condition)?;
        let false_anchor = McVerticalGradientCondition::false_at_and_above(env, condition)?;
        let true_y = McMaterialRuleContext::resolve_anchor_y(env, context, &true_anchor)?;
        let false_y = McMaterialRuleContext::resolve_anchor_y(env, context, &false_anchor)?;
        let factory =
            McMaterialRuleContext::get_or_create_random_factory(env, context, &random_name)?;
        let is_xoroshiro = McXoroshiroPositionalRandomFactory::is_instance(env, &factory)?;
        // condition_data[base + 2] selects the allocation-free Xoroshiro path;
        // unknown factories keep the original JNI fallback.
        let mut seed_lo: i64 = 0;
        let mut seed_hi: i64 = 0;
        if is_xoroshiro {
            seed_lo = McXoroshiroPositionalRandomFactory::seed_lo(env, &factory)?;
            seed_hi = McXoroshiroPositionalRandomFactory::seed_hi(env, &factory)?;
        }
        let object = to_global_ref(env, &factory)?;
        let index = builder.add_condition(
            env,
            K_VERTICAL_GRADIENT | invert_bit,
            true_y,
            false_y,
            if is_xoroshiro { 1 } else { 0 },
            0,
            Some(object),
            0.0,
            0.0,
        )?;
        builder.set_condition_longs(index, seed_lo, seed_hi);
        return Ok(index);
    }
    if McHoleCondition::is_instance(env, condition)? {
        return builder.add_condition(env, K_HOLE | invert_bit, 0, 0, 0, 0, None, 0.0, 0.0);
    }
    if McAbovePreliminarySurfaceCondition::is_instance(env, condition)? {
        return builder.add_condition(
            env,
            K_ABOVE_PRELIMINARY_SURFACE | invert_bit,
            0,
            0,
            0,
            0,
            None,
            0.0,
            0.0,
        );
    }
    if McSteepCondition::is_instance(env, condition)? {
        return builder.add_condition(env, K_STEEP | invert_bit, 0, 0, 0, 0, None, 0.0, 0.0);
    }

    Ok(-1)
}

/// Scans the sampled density volume and returns the inclusive block-Y range
/// that contains at least one `density > 0` sample. An empty `(1, 0)` range
/// means no sample in the volume can enter a vein; `(i32::MIN, i32::MAX)`
/// disables the early-out if the array is unexpectedly short.
fn scan_positive_y_range(
    env: &mut JNIEnv<'_>,
    values_obj: &JObject<'_>,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_y: i32,
) -> Result<(i32, i32), NativeError> {
    let sy = size_y as usize;
    let total = (size_x as usize)
        .saturating_mul(sy)
        .saturating_mul(size_z as usize);
    let range = with_array_critical::<f32, _>(env, values_obj, |values| {
        if values.len() < total {
            return (i32::MIN, i32::MAX);
        }
        let mut min_iy: i32 = i32::MAX;
        let mut max_iy: i32 = i32::MIN;
        for column in values[..total].chunks_exact(sy) {
            for (iy, value) in column.iter().enumerate() {
                if *value > 0.0f32 {
                    let iy = iy as i32;
                    if iy < min_iy {
                        min_iy = iy;
                    }
                    if iy > max_iy {
                        max_iy = iy;
                    }
                }
            }
        }
        if min_iy > max_iy {
            (1, 0)
        } else {
            (min_y.saturating_add(min_iy), min_y.saturating_add(max_iy))
        }
    })?;
    Ok(range)
}

fn compile_ore_vein(
    env: &mut JNIEnv<'_>,
    rule: &JObject<'_>,
    context: &JObject<'_>,
) -> Result<Option<GlobalRef>, NativeError> {
    // 26.4 removed both ore-vein debug fields; `DEBUG_DISABLE_SURFACE`
    // substitutes a plain stone rule before compilation, so no native skip is
    // needed there.
    if crate::versions::worldgen_abi() == crate::versions::WorldgenAbi::Mc263
        && (McSharedConstants::debug_disable_ore_veins(env)?
            || McSharedConstants::debug_ore_veins(env)?)
    {
        return Ok(None);
    }
    let expected_volume = McMaterialRuleContext::expected_volume(env, context)?;
    if McDensityVolume::step_x(env, &expected_volume)? != 1
        || McDensityVolume::step_y(env, &expected_volume)? != 1
        || McDensityVolume::step_z(env, &expected_volume)? != 1
    {
        return Ok(None);
    }
    let identifier = McIdentifier::with_default_namespace(env, "ore")?;
    let factory = McMaterialRuleContext::get_or_create_random_factory(env, context, &identifier)?;
    if !McXoroshiroPositionalRandomFactory::is_instance(env, &factory)? {
        return Ok(None);
    }
    let seed_lo = McXoroshiroPositionalRandomFactory::seed_lo(env, &factory)?;
    let seed_hi = McXoroshiroPositionalRandomFactory::seed_hi(env, &factory)?;

    let density_function = McOreVeinRule::density(env, rule)?;
    let richness_function = McOreVeinRule::richness(env, rule)?;
    let filler_gap_function = McOreVeinRule::filler_gap(env, rule)?;
    let samplers = McMaterialRuleContext::density_samplers(env, context)?;
    // Density is queried for every block, so keep the batched volume snapshot.
    // Richness and filler-gap only run inside a rare vein hit and are sampled
    // on demand instead of eagerly filling two full 3D volumes per chunk.
    let density_sampler = McDensitySamplerSet::get(env, &samplers, &density_function)?;
    let size = McDensityVolume::size(env, &expected_volume)?;
    let buffer = McDensityBuffer::create_unpooled(env, size)?;
    McDensitySamplerBound::sample_volume(env, &density_sampler, &buffer, &expected_volume)?;
    let density_values = McDensityBuffer::values(env, &buffer)?;
    let richness_sampler = McDensitySamplerSet::get(env, &samplers, &richness_function)?;
    let filler_gap_sampler = McDensitySamplerSet::get(env, &samplers, &filler_gap_function)?;
    let min_x = McDensityVolume::min_x(env, &expected_volume)?;
    let min_y = McDensityVolume::min_y(env, &expected_volume)?;
    let min_z = McDensityVolume::min_z(env, &expected_volume)?;
    let size_x = McDensityVolume::size_x(env, &expected_volume)?;
    let size_y = McDensityVolume::size_y(env, &expected_volume)?;
    let size_z = McDensityVolume::size_z(env, &expected_volume)?;
    let (positive_min_y, positive_max_y) =
        scan_positive_y_range(env, &density_values, size_x, size_y, size_z, min_y)?;
    let layout = crate::versions::density_layout();
    let x_stride = layout.column_stride_x(size_z as usize) as i32;
    let z_stride = layout.column_stride_z(size_x as usize) as i32;

    let ore_block = McOreVeinRule::ore_block(env, rule)?;
    let raw_ore_block = McOreVeinRule::raw_ore_block(env, rule)?;
    let filler_block = McOreVeinRule::filler_block(env, rule)?;
    let raw_ore_chance = McOreVeinRule::raw_ore_chance(env, rule)?;

    let evaluator_class = ENGINE_ORE_VEIN_EVALUATOR_CLASS.get(env, ENGINE_ORE_VEIN_EVALUATOR)?;
    let evaluator = env.new_object(
        evaluator_class,
        "(Lnet/minecraft/world/level/block/state/BlockState;Lnet/minecraft/world/level/block/state/BlockState;Lnet/minecraft/world/level/block/state/BlockState;FLnet/minecraft/world/level/levelgen/densityfunction/DensitySampler$Bound;Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler$Bound;Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler$Bound;[FIIIIIIIIIIJJ)V",
        &[
            JValue::Object(&ore_block),
            JValue::Object(&raw_ore_block),
            JValue::Object(&filler_block),
            JValue::Float(raw_ore_chance),
            JValue::Object(&density_sampler),
            JValue::Object(&richness_sampler),
            JValue::Object(&filler_gap_sampler),
            JValue::Object(&density_values),
            JValue::Int(min_x),
            JValue::Int(min_y),
            JValue::Int(min_z),
            JValue::Int(size_x),
            JValue::Int(size_y),
            JValue::Int(size_z),
            JValue::Int(x_stride),
            JValue::Int(z_stride),
            JValue::Int(positive_min_y),
            JValue::Int(positive_max_y),
            JValue::Long(seed_lo),
            JValue::Long(seed_hi),
        ],
    )?;
    Ok(Some(env.new_global_ref(&evaluator)?))
}

fn compile_rule(
    env: &mut JNIEnv<'_>,
    rule: &JObject<'_>,
    context: &JObject<'_>,
    builder: &mut RuleBuilder,
    depth: usize,
    total: &mut usize,
) -> Result<bool, NativeError> {
    if depth > MAX_DEPTH {
        return Ok(false);
    }

    if McSequenceRule::is_instance(env, rule)? {
        let sequence = McSequenceRule::sequence(env, rule)?;
        let len = JavaList::size(env, &sequence)?;
        let mut index: i32 = 0;
        while index < len {
            let item = JavaList::get(env, &sequence, index)?;
            if !compile_rule(env, &item, context, builder, depth + 1, total)? {
                return Ok(false);
            }
            index = index + 1;
        }
        return Ok(true);
    }

    if McConditionRule::is_instance(env, rule)? {
        *total = *total + 1;
        if *total >= MAX_INSTRUCTIONS {
            return Ok(false);
        }
        let condition = McConditionRule::if_true(env, rule)?;
        let compiled = compile_condition(env, &condition, context, builder, 0, false)?;
        let condition_index = if compiled >= 0 {
            compiled
        } else {
            let evaluator = McMaterialCondition::compile(env, &condition, context)?;
            let object = to_global_ref(env, &evaluator)?;
            builder.add_condition(env, K_GENERIC, 0, 0, 0, 0, Some(object), 0.0, 0.0)?
        };
        let pc = builder.emit(OP_CONDITION, condition_index, 0);

        let then_run = McConditionRule::then_run(env, rule)?;
        if !compile_rule(env, &then_run, context, builder, depth + 1, total)? {
            return Ok(false);
        }
        builder.patch_jump(pc, builder.code.len() as i32);
        return Ok(true);
    }

    if McMaterialRuleHolder::is_instance(env, rule)? {
        let holder = McMaterialRuleHolder::holder(env, rule)?;
        let inner = McHolder::value(env, &holder)?;
        if inner.is_null() {
            return Ok(false);
        }
        return compile_rule(env, &inner, context, builder, depth + 1, total);
    }

    *total = *total + 1;
    if *total >= MAX_INSTRUCTIONS {
        return Ok(false);
    }

    if McBlockRule::is_instance(env, rule)? {
        let state = McBlockRule::result_state(env, rule)?;
        let state_index = builder.states.len() as i32;
        builder.states.push(to_global_ref(env, &state)?);
        builder.emit(OP_BLOCK, state_index, 0);
        return Ok(true);
    }

    if McOreVeinRule::is_instance(env, rule)? {
        if let Some(evaluator) = compile_ore_vein(env, rule, context)? {
            let leaf_index = builder.leaves.len() as i32;
            builder.leaves.push(evaluator);
            builder.emit(OP_LEAF, leaf_index, 0);
            return Ok(true);
        }
    }

    let evaluator = McMaterialRule::compile(env, rule, context)?;
    let leaf_index = builder.leaves.len() as i32;
    builder.leaves.push(to_global_ref(env, &evaluator)?);
    builder.emit(OP_LEAF, leaf_index, 0);
    Ok(true)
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
    let mut builder = RuleBuilder::new();
    let compiled = rule.with_jobject(|jrule| {
        context.with_jobject(|jcontext| {
            compile_rule(&mut env, jrule, jcontext, &mut builder, 0, &mut total)
        })
    });
    match compiled {
        Ok(true) => {}
        Ok(false) => return Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            return Ok(JvmObject::null());
        }
    }
    let code = env.new_int_array(builder.code.len() as i32)?;
    env.set_int_array_region(&code, 0, &builder.code)?;
    let condition_data = env.new_int_array(builder.condition_data.len() as i32)?;
    env.set_int_array_region(&condition_data, 0, &builder.condition_data)?;
    let condition_kinds = env.new_int_array(builder.condition_kinds.len() as i32)?;
    env.set_int_array_region(&condition_kinds, 0, &builder.condition_kinds)?;
    let condition_doubles = env.new_double_array(builder.condition_doubles.len() as i32)?;
    env.set_double_array_region(&condition_doubles, 0, &builder.condition_doubles)?;
    let condition_longs = env.new_long_array(builder.condition_longs.len() as i32)?;
    env.set_long_array_region(&condition_longs, 0, &builder.condition_longs)?;
    let cache_epochs = env.new_int_array(builder.conditions.len() as i32)?;
    let cache_ints = env.new_int_array(builder.conditions.len() as i32)?;

    let state_class = McBlockState::jclass(&mut env)?;
    let states = env.new_object_array(builder.states.len() as i32, state_class, JObject::null())?;
    let holder_class = McHolder::jclass(&mut env)?;
    let biome_cache = env.new_object_array(
        builder.conditions.len() as i32,
        holder_class,
        JObject::null(),
    )?;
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
            "(Lnet/minecraft/world/level/levelgen/material/MaterialRuleContext;[I[Lnet/minecraft/world/level/block/state/BlockState;[Ljava/lang/Object;[I[I[D[J[Lnet/minecraft/world/level/levelgen/material/rule/RuleEvaluator;I[I[I[Lnet/minecraft/core/Holder;)V",
            &[
                JValue::Object(jcontext),
                JValue::Object(&code),
                JValue::Object(&states),
                JValue::Object(&conditions),
                JValue::Object(&condition_data),
                JValue::Object(&condition_kinds),
                JValue::Object(&condition_doubles),
                JValue::Object(&condition_longs),
                JValue::Object(&leaves),
                JValue::Int(builder.code.len() as i32),
                JValue::Object(&cache_epochs),
                JValue::Object(&cache_ints),
                JValue::Object(&biome_cache),
            ],
        )
    })?;
    Ok(JvmObject::from_local(evaluator))
}
