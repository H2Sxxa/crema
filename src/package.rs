//! Centralized JVM package & class name definitions for Crema.
//!
//! To relocate the entire mod's JVM package (for example, `dev/crema` -> `dev/cream`),
//! change the single string literal in `root!()` below.
//!
//! If you rename the root package, also update the 3 static loader JSON files:
//! - `resources/fabric.mod.json`
//! - `resources/crema.mixins.json`
//! - `resources/crema.neoforge.mixins.json`

macro_rules! root {
    () => {
        "dev/crema"
    };
}

macro_rules! pkg {
    ($sub:literal) => {
        concat!(root!(), "/", $sub)
    };
}

/// Root JVM package in internal slash-separated form (e.g. `"dev/crema"`).
pub const ROOT: &str = root!();

/// MODID
pub const MOD_ID: &str = "crema";


// ---------------------------------------------------------------------------
// Core runtime, config, shared state & Mixin plugin
// ---------------------------------------------------------------------------
pub const CORE_NATIVE: &str = pkg!("core/CremaNative");
pub const CORE_CONFIG: &str = pkg!("core/CremaConfig");
pub const CORE_STATE: &str = pkg!("core/CremaState");
pub const CORE_STATS: &str = pkg!("core/CremaStats");
pub const CORE_TRANSFORMER: &str = pkg!("core/CremaTransformer");
pub const CORE_MIXIN_PLUGIN: &str = pkg!("core/CremaMixinPlugin");

// ---------------------------------------------------------------------------
// Native in-game Config Screen & loader UI bridges
// ---------------------------------------------------------------------------
pub const CONFIG_UI: &str = pkg!("config/CremaConfigUi");
pub const CONFIG_PROXY_HANDLER: &str = pkg!("config/CremaConfigProxyHandler");
pub const CONFIG_BUTTON_HANDLER: &str = pkg!("config/CremaButtonPressHandler");
pub const CONFIG_SCREEN_BRIDGE: &str = pkg!("config/CremaConfigScreenBridge");

// ---------------------------------------------------------------------------
// Loader entrypoints & version-specific Config Screen subclasses
// ---------------------------------------------------------------------------
pub const FABRIC_MOD: &str = pkg!("fabric/CremaFabricMod");
pub const FABRIC_MODMENU: &str = pkg!("fabric/CremaModMenu");
pub const FABRIC_CONFIG_SCREEN: &str = pkg!("fabric/CremaFabricConfigScreen");

pub const NEOFORGE_MOD: &str = pkg!("neoforge/CremaNeoForgeMod");
pub const MOJMAP_CONFIG_SCREEN: &str = pkg!("neoforge/CremaMojmapConfigScreen");

pub const FORGE_MOD: &str = pkg!("forge/CremaForgeMod");

pub const MC26_CONFIG_SCREEN: &str = pkg!("mc26/CremaMc26ConfigScreen");

// ---------------------------------------------------------------------------
// Native Rust acceleration engine bridges
// ---------------------------------------------------------------------------
pub const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");
pub const ENGINE_LIGHTING: &str = pkg!("engine/LightingNative");
pub const ENGINE_COLLISION: &str = pkg!("engine/CollisionNative");
pub const ENGINE_COMPRESSION: &str = pkg!("engine/CompressionNative");
pub const ENGINE_DEFLATE_STREAM: &str = pkg!("engine/CremaDeflateOutputStream");
pub const ENGINE_BITSTORAGE: &str = pkg!("engine/BitStorageNative");
pub const ENGINE_MESHING: &str = pkg!("engine/MeshingNative");
pub const ENGINE_REDSTONE: &str = pkg!("engine/RedstoneNative");
pub const ENGINE_PATHFINDER: &str = pkg!("engine/PathfinderNative");

// ---------------------------------------------------------------------------
// Version-partitioned declarative Mixin classes
// ---------------------------------------------------------------------------
pub const MIXIN_INTERMEDIARY_BITSTORAGE: &str = pkg!("mixin/intermediary/BitStorageMixin");
pub const MIXIN_INTERMEDIARY_COMPRESSION: &str = pkg!("mixin/intermediary/CompressionMixin");
pub const MIXIN_INTERMEDIARY_HUD_OVERLAY: &str = pkg!("mixin/intermediary/HudOverlayMixin");

pub const MIXIN_MOJMAP121_BITSTORAGE: &str = pkg!("mixin/mojmap121/BitStorageMixin");
pub const MIXIN_MOJMAP121_PALETTED_COUNT: &str = pkg!("mixin/mojmap121/PalettedContainerCountMixin");
pub const MIXIN_MOJMAP121_PALETTED_REENCODE: &str = pkg!("mixin/mojmap121/PalettedReencodeMixin");
pub const MIXIN_MOJMAP121_COMPRESSION: &str = pkg!("mixin/mojmap121/CompressionMixin");
pub const MIXIN_MOJMAP121_REGION_DECOMPRESS: &str = pkg!("mixin/mojmap121/RegionDecompressMixin");
pub const MIXIN_MOJMAP121_LIGHT_SCAN: &str = pkg!("mixin/mojmap121/LightSourceScanMixin");
pub const MIXIN_MOJMAP121_VIS_GRAPH: &str = pkg!("mixin/mojmap121/VisGraphMixin");
pub const MIXIN_MOJMAP121_HUD_OVERLAY: &str = pkg!("mixin/mojmap121/HudOverlayMixin");

pub const MIXIN_MC26_BITSTORAGE: &str = pkg!("mixin/mc26/BitStorageMixin");
pub const MIXIN_MC26_PALETTED_COUNT: &str = pkg!("mixin/mc26/PalettedContainerCountMixin");
pub const MIXIN_MC26_PALETTED_REENCODE: &str = pkg!("mixin/mc26/PalettedReencodeMixin");
pub const MIXIN_MC26_HEIGHTMAP_PRIME: &str = pkg!("mixin/mc26/HeightmapPrimeMixin");
pub const MIXIN_MC26_COMPRESSION: &str = pkg!("mixin/mc26/CompressionMixin");
pub const MIXIN_MC26_REGION_DECOMPRESS: &str = pkg!("mixin/mc26/RegionDecompressMixin");
pub const MIXIN_MC26_REGION_COMPRESS: &str = pkg!("mixin/mc26/RegionCompressMixin");
pub const MIXIN_MC26_DENSITY_BUFFER: &str = pkg!("mixin/mc26/DensityBufferMixin");
pub const MIXIN_MC26_NOISE: &str = pkg!("mixin/mc26/NoiseMixin");
pub const MIXIN_MC26_DENSITY_DAG: &str = pkg!("mixin/mc26/DensityDagMixin");
pub const MIXIN_MC26_CHUNK_DO_FILL: &str = pkg!("mixin/mc26/ChunkDoFillMixin");
pub const MIXIN_MC26_NOISE_STACK: &str = pkg!("mixin/mc26/NoiseStackMixin");
pub const MIXIN_MC26_SMEARED_NOISE: &str = pkg!("mixin/mc26/SmearedPerlinNoiseMixin");
pub const MIXIN_MC26_INTERPOLATED_SAMPLER: &str = pkg!("mixin/mc26/InterpolatedSamplerMixin");
pub const MIXIN_MC26_LIGHT_SCAN: &str = pkg!("mixin/mc26/LightSourceScanMixin");
pub const MIXIN_MC26_SKY_LIGHT_SOURCES: &str = pkg!("mixin/mc26/SkyLightSourcesMixin");
pub const MIXIN_MC26_BLOCK_LIGHT_PROPAGATE: &str = pkg!("mixin/mc26/BlockLightPropagateMixin");
pub const MIXIN_MC26_REDSTONE_WIRE: &str = pkg!("mixin/mc26/RedstoneWireMixin");
pub const MIXIN_MC26_ENTITY_COLLISION: &str = pkg!("mixin/mc26/EntitySectionCollisionMixin");
pub const MIXIN_MC26_VIS_GRAPH: &str = pkg!("mixin/mc26/VisGraphMixin");
pub const MIXIN_MC26_SECTION_COMPILER: &str = pkg!("mixin/mc26/SectionCompilerMixin");
pub const MIXIN_MC26_BUFFER_BUILDER: &str = pkg!("mixin/mc26/BufferBuilderMixin");
pub const MIXIN_MC26_POSE: &str = pkg!("mixin/mc26/PoseMixin");
pub const MIXIN_MC26_MODEL_PART: &str = pkg!("mixin/mc26/ModelPartCompileMixin");
pub const MIXIN_MC26_HUD_OVERLAY: &str = pkg!("mixin/mc26/HudOverlayMixin");
