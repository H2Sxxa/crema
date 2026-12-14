//! Worldgen construction bindings: density router, sampler bounds, aquifers,
//! and the fused `doFill` pipeline.

use mocha_jvm::mocha_bind;

use super::mc::{
    McBlockState, McDensityBuffer, McDensitySampler, McDensityVolume, McSamplerContext,
    McScopedDensityBuffer,
};

// ---------------------------------------------------------------------------
// MC 26.3 NoiseBasedChunkGenerator#doFill Fused Pipeline
// ---------------------------------------------------------------------------

#[mocha_bind(interface = "net/minecraft/core/Holder")]
pub trait McHolder {
    fn value(&self) -> Object;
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
}

#[mocha_bind("net/minecraft/world/level/levelgen/Beardifier")]
pub trait McBeardifier {
    #[field("CONTEXT_KEY", descriptor = "Lnet/minecraft/util/context/ContextKey;")]
    fn context_key() -> Object;

    #[field(
        "affectedBox",
        descriptor = "Lnet/minecraft/world/level/levelgen/structure/BoundingBox;"
    )]
    fn affected_box(&self) -> Object;

    #[field("pieces", descriptor = "Ljava/util/List;")]
    fn pieces(&self) -> Object;

    #[field("junctions", descriptor = "Ljava/util/List;")]
    fn junctions(&self) -> Object;
}

#[mocha_bind("net/minecraft/world/level/levelgen/Beardifier$Rigid")]
pub trait McBeardifierRigid {
    #[field(
        "box",
        descriptor = "Lnet/minecraft/world/level/levelgen/structure/BoundingBox;"
    )]
    fn rigid_box(&self) -> Object;

    #[field(
        "terrainAdjustment",
        descriptor = "Lnet/minecraft/world/level/levelgen/structure/TerrainAdjustment;"
    )]
    fn terrain_adjustment(&self) -> Object;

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
    fn context_key() -> Object;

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

#[mocha_bind("net/minecraft/world/level/levelgen/Aquifer$NoiseBasedAquifer")]
pub trait McNoiseBasedAquifer {
    #[field("surfaceLevel")]
    fn surface_level(&self) -> McDensitySamplerBound;

    #[field("skipSamplingAboveY")]
    fn skip_sampling_above_y(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseChunk")]
pub trait McNoiseChunk {
    fn volume(&self) -> McDensityVolume;
    fn aquifer(&self) -> McAquifer;

    #[rename("cachingSamplers")]
    fn caching_samplers(&self) -> McDensitySamplerSet;
}

#[mocha_bind("net/minecraft/world/level/levelgen/NoiseBasedChunkGenerator")]
pub trait McNoiseBasedChunkGenerator {
    #[field("settings", descriptor = "Lnet/minecraft/core/Holder;")]
    fn settings(&self) -> McHolder;
}
