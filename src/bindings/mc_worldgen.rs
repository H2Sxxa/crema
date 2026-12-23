//! Worldgen construction bindings: density router, sampler bounds, aquifers,
//! and the fused `doFill` pipeline.

use mocha_jvm::{Array, JvmObject, mocha_bind};

use super::jdk::{JavaBitSet, JavaFunction, JavaOptional};
use super::mc::{
    McBlock, McBlockPos, McBlockState, McChunkAccess, McDensityBuffer, McDensitySampler,
    McDensityVolume, McMaterialRule, McSamplerContext, McScopedDensityBuffer,
};

// ---------------------------------------------------------------------------
// MC 26.3 NoiseBasedChunkGenerator#doFill Fused Pipeline
// ---------------------------------------------------------------------------

#[mocha_bind(interface = "net/minecraft/core/Holder")]
pub trait McHolder {
    fn value(&self) -> JvmObject;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/densityfunction/DensityFunction")]
pub trait McDensityFunction {}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseRouter")]
pub trait McNoiseRouter {
    #[rename("finalDensity")]
    fn final_density(&self) -> McDensityFunction;
}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseGeneratorSettings")]
pub trait McNoiseGeneratorSettings {
    #[rename("noiseRouter")]
    fn noise_router(&self) -> McNoiseRouter;

    #[rename("defaultBlock")]
    fn default_block(&self) -> McBlockState;

    #[rename("defaultFluid")]
    fn default_fluid(&self) -> McBlockState;

    #[rename("seaLevel")]
    fn sea_level(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/DensitySampler$Bound")]
pub trait McDensitySamplerBound {
    #[field("sampler")]
    fn sampler(&self) -> McDensitySampler;

    #[field("context")]
    fn context(&self) -> McSamplerContext;

    #[rename("sampleVolume")]
    fn sample_volume_scoped(&self, vol: McDensityVolume) -> McScopedDensityBuffer;

    #[rename("sampleVolume")]
    fn sample_volume(&self, buf: McDensityBuffer, vol: McDensityVolume);

    #[rename("sampleValue")]
    fn sample_value(&self, x: i32, y: i32, z: i32) -> f32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/Beardifier")]
pub trait McBeardifier {
    #[field("CONTEXT_KEY", descriptor = "Lnet/minecraft/util/context/ContextKey;")]
    fn context_key() -> JvmObject;

    #[field(
        "affectedBox",
        descriptor = "Lnet/minecraft/world/level/levelgen/structure/BoundingBox;"
    )]
    fn affected_box(&self) -> JvmObject;

    #[field("pieces", descriptor = "Ljava/util/List;")]
    fn pieces(&self) -> JvmObject;

    #[field("junctions", descriptor = "Ljava/util/List;")]
    fn junctions(&self) -> JvmObject;
}

#[mocha_bind("net/minecraft/world/level/levelgen/Beardifier$Rigid")]
pub trait McBeardifierRigid {
    #[field(
        "box",
        descriptor = "Lnet/minecraft/world/level/levelgen/structure/BoundingBox;"
    )]
    fn rigid_box(&self) -> JvmObject;

    #[field(
        "terrainAdjustment",
        descriptor = "Lnet/minecraft/world/level/levelgen/structure/TerrainAdjustment;"
    )]
    fn terrain_adjustment(&self) -> JvmObject;

    #[field("groundLevelDelta")]
    fn ground_level_delta(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/structure/BoundingBox")]
pub trait McBoundingBox {
    #[field("minX")]
    fn min_x(&self) -> i32;

    #[field("minY")]
    fn min_y(&self) -> i32;

    #[field("minZ")]
    fn min_z(&self) -> i32;

    #[field("maxX")]
    fn max_x(&self) -> i32;

    #[field("maxY")]
    fn max_y(&self) -> i32;

    #[field("maxZ")]
    fn max_z(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/structure/TerrainAdjustment")]
pub trait McTerrainAdjustment {
    #[rename("ordinal")]
    fn ordinal(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/structure/pools/JigsawJunction")]
pub trait McJigsawJunction {
    #[rename("getSourceX")]
    fn source_x(&self) -> i32;

    #[rename("getSourceGroundY")]
    fn source_ground_y(&self) -> i32;

    #[rename("getSourceZ")]
    fn source_z(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/blending/Blender")]
pub trait McBlender {
    #[field("CONTEXT_KEY", descriptor = "Lnet/minecraft/util/context/ContextKey;")]
    fn context_key() -> JvmObject;

    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/densityfunction/DensitySamplerSet")]
pub trait McDensitySamplerSet {
    fn get(&self, func: McDensityFunction) -> McDensitySamplerBound;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/Aquifer")]
pub trait McAquifer {
    #[rename("computeSubstance")]
    fn compute_substance(&self, x: i32, y: i32, z: i32, density: f64) -> McBlockState;

    #[rename("shouldScheduleFluidUpdate")]
    fn should_schedule_fluid_update(&self) -> bool;
}

#[mocha_bind("net/minecraft/world/level/levelgen/Aquifer$FluidStatus")]
pub trait McFluidStatus {
    #[field("fluidLevel")]
    fn fluid_level(&self) -> i32;

    #[field("fluidType")]
    fn fluid_type(&self) -> McBlockState;

    fn at(&self, y: i32) -> McBlockState;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/Aquifer$FluidPicker")]
pub trait McFluidPicker {
    #[rename("computeFluid")]
    fn compute_fluid(&self, x: i32, y: i32, z: i32) -> McFluidStatus;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/PositionalRandomFactory")]
pub trait McPositionalRandomFactory {}

#[mocha_bind("net/minecraft/world/level/levelgen/Aquifer$NoiseBasedAquifer")]
pub trait McNoiseBasedAquifer {
    #[field("barrierNoise")]
    fn barrier_noise(&self) -> McDensitySamplerBound;

    #[field("fluidLevelFloodednessNoise")]
    fn fluid_level_floodedness_noise(&self) -> McDensitySamplerBound;

    #[field("fluidLevelSpreadNoise")]
    fn fluid_level_spread_noise(&self) -> McDensitySamplerBound;

    #[field("lavaNoise")]
    fn lava_noise(&self) -> McDensitySamplerBound;

    #[field("exclusion")]
    fn exclusion(&self) -> McDensitySamplerBound;

    #[field("surfaceLevel")]
    fn surface_level(&self) -> McDensitySamplerBound;

    #[field("positionalRandomFactory")]
    fn positional_random_factory(&self) -> McPositionalRandomFactory;

    #[field("globalFluidPicker")]
    fn global_fluid_picker(&self) -> McFluidPicker;

    #[field("skipSamplingAboveY")]
    fn skip_sampling_above_y(&self) -> i32;

    #[field("minGridX")]
    fn min_grid_x(&self) -> i32;

    #[field("minGridY")]
    fn min_grid_y(&self) -> i32;

    #[field("minGridZ")]
    fn min_grid_z(&self) -> i32;

    #[field("gridSizeX")]
    fn grid_size_x(&self) -> i32;

    #[field("gridSizeZ")]
    fn grid_size_z(&self) -> i32;

    #[field(
        "aquiferCache",
        descriptor = "[Lnet/minecraft/world/level/levelgen/Aquifer$FluidStatus;"
    )]
    fn aquifer_cache(&self) -> Array<JvmObject>;
}

#[mocha_bind(
    "net/minecraft/world/level/levelgen/XoroshiroRandomSource$XoroshiroPositionalRandomFactory"
)]
pub trait McXoroshiroPositionalRandomFactory {
    #[field("seedLo")]
    fn seed_lo(&self) -> i64;

    #[field("seedHi")]
    fn seed_hi(&self) -> i64;
}

#[mocha_bind("net/minecraft/world/level/block/Blocks")]
pub trait McBlocks {
    #[field("AIR", descriptor = "Lnet/minecraft/world/level/block/Block;")]
    fn air() -> McBlock;

    #[field("WATER", descriptor = "Lnet/minecraft/world/level/block/Block;")]
    fn water() -> McBlock;

    #[field("LAVA", descriptor = "Lnet/minecraft/world/level/block/Block;")]
    fn lava() -> McBlock;

    #[field("GRASS_BLOCK", descriptor = "Lnet/minecraft/world/level/block/Block;")]
    fn grass_block() -> McBlock;

    #[field("MYCELIUM", descriptor = "Lnet/minecraft/world/level/block/Block;")]
    fn mycelium() -> McBlock;

    #[field("DIRT", descriptor = "Lnet/minecraft/world/level/block/Block;")]
    fn dirt() -> McBlock;
}

#[mocha_bind("net/minecraft/world/level/dimension/DimensionType")]
pub trait McDimensionType {
    #[field("WAY_BELOW_MIN_Y")]
    fn way_below_min_y() -> i32;
}

#[mocha_bind("net/minecraft/SharedConstants")]
pub trait McSharedConstants {
    #[field("DEBUG_AQUIFERS")]
    fn debug_aquifers() -> bool;

    #[field("DEBUG_DISABLE_AQUIFERS")]
    fn debug_disable_aquifers() -> bool;

    #[field("DEBUG_DISABLE_FLUID_GENERATION")]
    fn debug_disable_fluid_generation() -> bool;

    #[field("DEBUG_DISABLE_ORE_VEINS")]
    fn debug_disable_ore_veins() -> bool;

    #[field("DEBUG_ORE_VEINS")]
    fn debug_ore_veins() -> bool;
}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseChunk")]
pub trait McNoiseChunk {
    fn volume(&self) -> McDensityVolume;
    fn aquifer(&self) -> McAquifer;

    #[rename("prepareColumn")]
    fn prepare_column(&self, x_index: i32, z_index: i32) -> Mc264NoiseColumn;

    #[rename("cachingSamplers")]
    fn caching_samplers(&self) -> McDensitySamplerSet;
}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseChunk")]
pub trait Mc264NoiseChunk {
    #[rename("crema$prepareChunkPlan")]
    fn crema_prepare_chunk_plan(&self);

    #[field("crema$columnPlan")]
    fn column_plan(&self) -> JvmObject;

    #[field("crema$columnPlan")]
    #[setter]
    fn set_column_plan(&self, value: JvmObject);

    #[field("densityBuffer")]
    fn density_buffer(&self) -> McScopedDensityBuffer;

    #[field("mutableColumn")]
    fn mutable_column(&self) -> Mc264NoiseColumn;

    #[field("columnMaxYs", descriptor = "[I")]
    fn column_max_ys(&self) -> Array<i32>;
}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseColumn")]
pub trait Mc264NoiseColumn {
    #[field(
        "blocks",
        descriptor = "[Lnet/minecraft/world/level/block/state/BlockState;"
    )]
    fn blocks(&self) -> Array<McBlockState>;

    #[field("fluidUpdates", descriptor = "Ljava/util/BitSet;")]
    fn fluid_updates(&self) -> JavaBitSet;

    #[field("topIndexY")]
    #[setter]
    fn set_top_index_y(&self, value: i32);

    #[field("surfaceGradientX")]
    #[setter]
    fn set_surface_gradient_x(&self, value: i32);

    #[field("surfaceGradientZ")]
    #[setter]
    fn set_surface_gradient_z(&self, value: i32);

    #[field(
        "SOLID",
        descriptor = "Lnet/minecraft/world/level/block/state/BlockState;"
    )]
    fn solid() -> McBlockState;

    #[field(
        "AIR",
        descriptor = "Lnet/minecraft/world/level/block/state/BlockState;"
    )]
    fn air() -> McBlockState;

    #[rename("crema$applyColumn")]
    fn crema_apply_column(
        &self,
        codes: Array<i32>,
        top_index: i32,
        gradient_x: i32,
        gradient_z: i32,
        size_y: i32,
    );

    #[rename("crema$applyChunkColumn")]
    fn crema_apply_chunk_column(
        &self,
        codes: Array<i8>,
        offset: i32,
        top_index: i32,
        gradient_x: i32,
        gradient_z: i32,
        size_y: i32,
    );
}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseBasedChunkGenerator")]
pub trait McNoiseBasedChunkGenerator {
    #[field("settings", descriptor = "Lnet/minecraft/core/Holder;")]
    fn settings(&self) -> McHolder;
}

#[mocha_bind("net/minecraft/world/level/levelgen/RandomState")]
pub trait McRandomState {
    #[rename("surfaceSystem")]
    fn surface_system(&self) -> McMaterialSystem;
}

#[mocha_bind("net/minecraft/world/level/levelgen/WorldGenerationContext")]
pub trait McWorldGenerationContext {}

#[mocha_bind("net/minecraft/world/level/levelgen/material/MaterialSystem")]
pub trait McMaterialSystem {
    #[rename("topMaterial")]
    fn top_material(
        &self,
        rule: McMaterialRule,
        random_state: McRandomState,
        context: McWorldGenerationContext,
        biome_function: JavaFunction,
        chunk: McChunkAccess,
        samplers: McDensitySamplerSet,
        pos: McBlockPos,
        has_fluid: bool,
    ) -> JavaOptional;
}
