//! MC 26.3 surface material-rule bindings.

use mocha_jvm::mocha_bind;

use super::mc::{McBlockState, McDensityVolume};
use super::mc_worldgen::{McDensityFunction, McDensitySamplerSet, McHolder};
use super::mixin::JavaList;

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/material/rule/RuleEvaluator")]
pub trait McRuleEvaluator {
    #[rename("tryApply")]
    fn try_apply(&self, x: i32, y: i32, z: i32) -> McBlockState;
}

#[mocha_bind(
    interface = "net/minecraft/world/level/levelgen/material/condition/ConditionEvaluator"
)]
pub trait McConditionEvaluator {
    fn test(&self) -> bool;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/MaterialRuleContext")]
pub trait McMaterialRuleContext {
    #[rename("getBiome")]
    fn get_biome(&self) -> McHolder;

    #[rename("blockX")]
    fn block_x(&self) -> i32;

    #[rename("blockY")]
    fn block_y(&self) -> i32;

    #[rename("blockZ")]
    fn block_z(&self) -> i32;

    #[rename("surfaceDepth")]
    fn surface_depth(&self) -> i32;

    #[rename("stoneDepthAbove")]
    fn stone_depth_above(&self) -> i32;

    #[rename("stoneDepthBelow")]
    fn stone_depth_below(&self) -> i32;

    #[rename("waterHeight")]
    fn water_height(&self) -> i32;

    #[rename("getSurfaceSecondary")]
    fn get_surface_secondary(&self) -> f64;

    #[rename("getMinSurfaceLevel")]
    fn get_min_surface_level(&self) -> i32;

    #[rename("surfaceGradientX")]
    fn surface_gradient_x(&self) -> i32;

    #[rename("surfaceGradientZ")]
    fn surface_gradient_z(&self) -> i32;

    #[rename("resolveAnchorY")]
    fn resolve_anchor_y(&self, anchor: McVerticalAnchor) -> i32;

    #[rename("getNoiseSampler")]
    fn get_noise_sampler(&self, noise: McResourceKey, is_3d: bool) -> McDoubleSupplier;

    #[rename("getOrCreateRandomFactory")]
    fn get_or_create_random_factory(&self, id: McIdentifier) -> McSurfaceRandomFactory;

    #[field("densitySamplers")]
    fn density_samplers(&self) -> McDensitySamplerSet;

    #[field("expectedVolume")]
    fn expected_volume(&self) -> McDensityVolume;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/material/rule/MaterialRule")]
pub trait McMaterialRule {
    fn compile(&self, context: McMaterialRuleContext) -> McRuleEvaluator;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/material/condition/MaterialCondition")]
pub trait McMaterialCondition {
    fn compile(&self, context: McMaterialRuleContext) -> McConditionEvaluator;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/rule/SequenceRule")]
pub trait McSequenceRule {
    fn sequence(&self) -> JavaList;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/rule/ConditionRule")]
pub trait McConditionRule {
    #[rename("ifTrue")]
    fn if_true(&self) -> McMaterialCondition;

    #[rename("thenRun")]
    fn then_run(&self) -> McMaterialRule;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/rule/BlockRule")]
pub trait McBlockRule {
    #[rename("resultState")]
    fn result_state(&self) -> McBlockState;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/rule/OreVeinRule")]
pub trait McOreVeinRule {
    #[rename("oreBlock")]
    fn ore_block(&self) -> McBlockState;

    #[rename("rawOreBlock")]
    fn raw_ore_block(&self) -> McBlockState;

    #[rename("fillerBlock")]
    fn filler_block(&self) -> McBlockState;

    #[rename("rawOreChance")]
    fn raw_ore_chance(&self) -> f32;

    fn density(&self) -> McDensityFunction;

    fn richness(&self) -> McDensityFunction;

    #[rename("fillerGap")]
    fn filler_gap(&self) -> McDensityFunction;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/rule/MaterialRule$HolderHolder")]
pub trait McMaterialRuleHolder {
    fn holder(&self) -> McHolder;
}

#[mocha_bind(interface = "net/minecraft/core/HolderSet")]
pub trait McHolderSet {
    fn contains(&self, holder: McHolder) -> bool;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/BiomeCondition")]
pub trait McBiomeCondition {
    fn biomes(&self) -> McHolderSet;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/YCondition")]
pub trait McYCondition {
    fn anchor(&self) -> McVerticalAnchor;

    #[rename("surfaceDepthMultiplier")]
    fn surface_depth_multiplier(&self) -> i32;

    #[rename("addStoneDepth")]
    fn add_stone_depth(&self) -> bool;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/StoneDepthCondition")]
pub trait McStoneDepthCondition {
    fn offset(&self) -> i32;

    #[rename("addSurfaceDepth")]
    fn add_surface_depth(&self) -> bool;

    #[rename("secondaryDepthRange")]
    fn secondary_depth_range(&self) -> i32;

    #[rename("surfaceType")]
    fn surface_type(&self) -> McCaveSurface;
}

#[mocha_bind("net/minecraft/world/level/levelgen/placement/CaveSurface")]
pub trait McCaveSurface {
    #[field("CEILING")]
    fn ceiling() -> McCaveSurface;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/NoiseThresholdCondition")]
pub trait McNoiseThresholdCondition {
    fn noise(&self) -> McResourceKey;

    #[rename("minThreshold")]
    fn min_threshold(&self) -> f64;

    #[rename("maxThreshold")]
    fn max_threshold(&self) -> f64;

    #[rename("is3d")]
    fn is_3d(&self) -> bool;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/WaterCondition")]
pub trait McWaterCondition {
    fn offset(&self) -> i32;

    #[rename("surfaceDepthMultiplier")]
    fn surface_depth_multiplier(&self) -> i32;

    #[rename("addStoneDepth")]
    fn add_stone_depth(&self) -> bool;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/VerticalGradientCondition")]
pub trait McVerticalGradientCondition {
    #[rename("randomName")]
    fn random_name(&self) -> McIdentifier;

    #[rename("trueAtAndBelow")]
    fn true_at_and_below(&self) -> McVerticalAnchor;

    #[rename("falseAtAndAbove")]
    fn false_at_and_above(&self) -> McVerticalAnchor;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/NotCondition")]
pub trait McNotCondition {
    fn target(&self) -> McMaterialCondition;
}

#[mocha_bind(
    "net/minecraft/world/level/levelgen/material/condition/MaterialCondition$HolderHolder"
)]
pub trait McMaterialConditionHolder {
    fn holder(&self) -> McHolder;
}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/HoleCondition")]
pub trait McHoleCondition {}

#[mocha_bind(
    "net/minecraft/world/level/levelgen/material/condition/AbovePreliminarySurfaceCondition"
)]
pub trait McAbovePreliminarySurfaceCondition {}

#[mocha_bind("net/minecraft/world/level/levelgen/material/condition/SteepCondition")]
pub trait McSteepCondition {}

#[mocha_bind("net/minecraft/resources/ResourceKey")]
pub trait McResourceKey {}

#[mocha_bind("net/minecraft/resources/Identifier")]
pub trait McIdentifier {
    #[rename("withDefaultNamespace")]
    fn with_default_namespace(name: String) -> McIdentifier;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/VerticalAnchor")]
pub trait McVerticalAnchor {}

#[mocha_bind(interface = "java/util/function/DoubleSupplier")]
pub trait McDoubleSupplier {
    #[rename("getAsDouble")]
    fn get_as_double(&self) -> f64;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/PositionalRandomFactory")]
pub trait McSurfaceRandomFactory {
    fn at(&self, x: i32, y: i32, z: i32) -> McRandomSource;
}

#[mocha_bind(interface = "net/minecraft/util/RandomSource")]
pub trait McRandomSource {
    #[rename("nextFloat")]
    fn next_float(&self) -> f32;
}

#[mocha_bind("net/minecraft/util/Mth")]
pub trait McMth {
    fn map(value: f64, min: f64, max: f64, new_min: f64, new_max: f64) -> f64;
}
