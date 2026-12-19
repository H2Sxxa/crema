//! Declarative Minecraft runtime JNI bindings powered by `#[mocha_bind]`.
//!
//! Each trait automatically generates both compile-time bytecode emitters and
//! `OnceLock`-cached runtime JNI accessors (`jclass`, `is_instance`,
//! `get_field_unchecked`, `call_method_unchecked`) — zero manual `jfieldID`
//! or `jmethodID` boilerplate.

use mocha_jvm::{mocha_bind, Array, JvmObject};

use super::jdk::JavaBitSet;

pub use super::mc_surface::*;
pub use super::mc_worldgen::*;

// ---------------------------------------------------------------------------
// Chunk VisGraph / VisibilitySet (Meshing)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/client/renderer/chunk/VisGraph")]
pub trait McVisGraph {
    #[field("bitSet", descriptor = "Ljava/util/BitSet;")]
    fn bit_set(&self) -> JvmObject;

    #[field("empty")]
    fn empty(&self) -> i32;
}

#[mocha_bind("net/minecraft/client/renderer/chunk/VisibilitySet")]
pub trait McVisibilitySet {
    #[ctor]
    fn new() -> JvmObject;

    #[rename("setAll")]
    fn set_all(&self, visible: bool);

    #[field("data", descriptor = "Ljava/util/BitSet;")]
    fn data(&self) -> JvmObject;
}

// ---------------------------------------------------------------------------
// PalettedContainer / SimpleBitStorage / Palette (BitStorage & Lighting)
// ---------------------------------------------------------------------------

#[mocha_bind(interface = "net/minecraft/util/BitStorage")]
pub trait McBitStorage {
    fn set(&self, index: i32, value: i32);

    #[rename("getRaw")]
    fn get_raw(&self) -> Array<i64>;

    #[rename("getBits")]
    fn get_bits(&self) -> i32;

    #[rename("getSize")]
    fn get_size(&self) -> i32;
}

#[mocha_bind("net/minecraft/util/SimpleBitStorage")]
pub trait McSimpleBitStorage {
    #[field("data")]
    fn data(&self) -> Array<i64>;

    #[field("bits")]
    fn bits(&self) -> i32;

    #[field("size")]
    fn size(&self) -> i32;

    #[rename("getRaw")]
    fn get_raw(&self) -> Array<i64>;

    #[rename("getBits")]
    fn get_bits(&self) -> i32;

    #[rename("getSize")]
    fn get_size(&self) -> i32;
}

#[mocha_bind(interface = "net/minecraft/world/level/chunk/PaletteResize")]
pub trait McPaletteResize {
    #[rename("noResizeExpected")]
    fn no_resize_expected() -> McPaletteResize;
}

#[mocha_bind(interface = "net/minecraft/world/level/chunk/Palette")]
pub trait McPalette {
    #[rename("getSize")]
    fn get_size(&self) -> i32;

    #[rename("valueFor")]
    fn value_for(&self, id: i32) -> JvmObject;

    #[rename("idFor")]
    fn id_for(&self, value: JvmObject, resize: McPaletteResize) -> i32;
}

#[mocha_bind("net/minecraft/world/level/chunk/PalettedContainer$Data")]
pub trait McPalettedContainerData {
    #[field("storage", descriptor = "Lnet/minecraft/util/BitStorage;")]
    fn storage(&self) -> JvmObject;

    #[field("palette")]
    fn palette(&self) -> McPalette;
}

#[mocha_bind("net/minecraft/world/level/chunk/PalettedContainer")]
pub trait McPalettedContainer {
    #[field("data")]
    fn data(&self) -> McPalettedContainerData;

    #[rename("crema$palette")]
    fn crema_palette(&self) -> McPalette;

    #[rename("crema$storage")]
    fn crema_storage(&self) -> McBitStorage;
}

#[mocha_bind(interface = "net/minecraft/world/level/chunk/PalettedContainer$CountConsumer")]
pub trait McCountConsumer {
    fn accept(&self, value: JvmObject, count: i32);
}

// ---------------------------------------------------------------------------
// Chunk / BlockState / MutableBlockPos (Lighting)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/level/ChunkPos")]
pub trait McChunkPos {
    #[rename("x")]
    fn x(&self) -> i32;

    #[rename("z")]
    fn z(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/chunk/LevelChunkSection")]
pub trait McLevelChunkSection {
    #[field("states")]
    fn states(&self) -> McPalettedContainer;

    #[rename("getStates")]
    fn get_states(&self) -> McPalettedContainer;

    #[rename("hasOnlyAir")]
    fn has_only_air(&self) -> bool;

    #[rename("getBlockState")]
    fn get_block_state(&self, x: i32, y: i32, z: i32) -> McBlockState;

    #[rename("setBlockState")]
    fn set_block_state(
        &self,
        x: i32,
        y: i32,
        z: i32,
        state: McBlockState,
        use_locks: bool,
    ) -> McBlockState;

    #[rename("recalcBlockCounts")]
    fn recalc_block_counts(&self);
}

#[mocha_bind(interface = "net/minecraft/util/BitStorage")]
pub trait McBitStorageSet {
    fn set(&self, index: i32, value: i32);
}

#[mocha_bind("net/minecraft/world/level/chunk/SingleValuePalette")]
pub trait McSingleValuePalette {}

#[mocha_bind("net/minecraft/world/level/chunk/ChunkAccess")]
pub trait McChunkAccess {
    #[rename("getSections")]
    fn sections(&self) -> Array<McLevelChunkSection>;

    #[rename("getSection")]
    fn get_section(&self, index: i32) -> McLevelChunkSection;

    #[rename("getSectionsCount")]
    fn get_sections_count(&self) -> i32;

    #[rename("getSectionIndex")]
    fn get_section_index(&self, y: i32) -> i32;

    #[rename("getBlockState")]
    fn get_block_state(&self, pos: McBlockPos) -> McBlockState;

    #[rename("setBlockState")]
    fn set_block_state(&self, pos: McBlockPos, state: McBlockState) -> McBlockState;

    #[field("chunkPos")]
    fn chunk_pos(&self) -> McChunkPos;

    #[rename("getPos")]
    fn get_pos(&self) -> McChunkPos;

    #[rename("getMinSectionY")]
    fn get_min_section_y(&self) -> i32;

    #[rename("getMinY")]
    fn get_min_y(&self) -> i32;

    #[rename("getOrCreateHeightmapUnprimed")]
    fn get_or_create_heightmap_unprimed(&self, kind: McHeightmapTypes) -> McHeightmap;

    #[rename("markPosForPostProcessing")]
    fn mark_pos_for_postprocessing(&self, pos: McBlockPos);
}

#[mocha_bind("net/minecraft/world/level/chunk/ProtoChunk")]
pub trait McProtoChunk {}

#[mocha_bind(interface = "net/minecraft/world/level/chunk/BlockColumn")]
pub trait McBlockColumn {
    #[rename("getBlock")]
    fn get_block(&self, y: i32) -> McBlockState;
}

#[mocha_bind("net/minecraft/world/level/levelgen/Heightmap$Types")]
pub trait McHeightmapTypes {
    #[field(
        "OCEAN_FLOOR_WG",
        descriptor = "Lnet/minecraft/world/level/levelgen/Heightmap$Types;"
    )]
    fn ocean_floor_wg() -> McHeightmapTypes;

    #[field(
        "WORLD_SURFACE_WG",
        descriptor = "Lnet/minecraft/world/level/levelgen/Heightmap$Types;"
    )]
    fn world_surface_wg() -> McHeightmapTypes;
}

#[mocha_bind("net/minecraft/world/level/levelgen/Heightmap")]
pub trait McHeightmap {
    #[field("data", descriptor = "Lnet/minecraft/util/BitStorage;")]
    fn data(&self) -> JvmObject;

    #[field("isOpaque", descriptor = "Ljava/util/function/Predicate;")]
    fn is_opaque(&self) -> JvmObject;

    #[rename("getFirstAvailable")]
    fn get_first_available(&self, x: i32, z: i32) -> i32;

    fn update(&self, x: i32, y: i32, z: i32, state: McBlockState) -> bool;
}

#[mocha_bind("net/minecraft/world/level/block/Block")]
pub trait McBlock {
    #[rename("defaultBlockState")]
    fn default_block_state(&self) -> McBlockState;
}

#[mocha_bind("net/minecraft/tags/TagKey")]
pub trait McTagKey {}

#[mocha_bind("net/minecraft/tags/BlockTags")]
pub trait McBlockTags {
    #[field("UNCARVABLE", descriptor = "Lnet/minecraft/tags/TagKey;")]
    fn uncarvable() -> McTagKey;
}

#[mocha_bind("net/minecraft/world/level/block/state/properties/Property")]
pub trait McProperty {}

#[mocha_bind(interface = "java/lang/Comparable")]
pub trait JavaComparable {
    #[rename("compareTo")]
    fn compare_to(&self, other: JvmObject) -> i32;
}

#[mocha_bind("net/minecraft/world/level/material/FluidState")]
pub trait McFluidState {
    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
}

#[mocha_bind("net/minecraft/world/level/material/Fluid")]
pub trait McFluid {
    #[rename("defaultFluidState")]
    fn default_fluid_state(&self) -> McFluidState;
}

#[mocha_bind("net/minecraft/world/level/material/Fluids")]
pub trait McFluids {
    #[field("EMPTY", descriptor = "Lnet/minecraft/world/level/material/Fluid;")]
    fn empty() -> McFluid;
}

#[mocha_bind("net/minecraft/world/level/block/state/BlockState")]
pub trait McBlockState {
    #[rename("getLightEmission")]
    fn get_light_emission(&self) -> i32;

    #[rename("getLightDampening")]
    fn get_light_block(&self) -> i32;

    #[rename("propagatesSkylightDown")]
    fn propagates_skylight_down(&self) -> bool;

    #[rename("canOcclude")]
    fn can_occlude(&self) -> bool;

    #[rename("useShapeForLightOcclusion")]
    fn use_shape_for_light_occlusion(&self) -> bool;

    #[rename("isAir")]
    fn is_air(&self) -> bool;

    #[rename("isSolidRender")]
    fn is_solid_render(&self) -> bool;

    #[rename("getBlock")]
    fn get_block(&self) -> McBlock;

    #[rename("getFluidState")]
    fn get_fluid_state(&self) -> McFluidState;

    #[rename("getValue")]
    fn get_value(&self, prop: McProperty) -> JavaComparable;

    #[rename("setValue")]
    fn set_value(&self, prop: McProperty, value: JavaComparable) -> JvmObject;

    #[java(name = "is", descriptor = "(Ljava/lang/Object;)Z")]
    fn is_block(&self, block: McBlock) -> bool;

    #[java(name = "is", descriptor = "(Lnet/minecraft/tags/TagKey;)Z")]
    fn is_tag(&self, tag: McTagKey) -> bool;
}

#[mocha_bind("net/minecraft/world/level/chunk/CarvingMask")]
pub trait McCarvingMask {
    #[rename("minY")]
    fn min_y(&self) -> i32;

    #[rename("maxY")]
    fn max_y(&self) -> i32;

    #[field("mask", descriptor = "Ljava/util/BitSet;")]
    fn mask(&self) -> JavaBitSet;

    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
}

#[mocha_bind(interface = "net/minecraft/world/level/chunk/CarvingMask$Filter")]
pub trait McCarvingMaskFilter {
    fn test(&self, x: i32, y: i32, z: i32) -> bool;
}

#[mocha_bind("net/minecraft/world/level/lighting/ChunkSkyLightSources")]
pub trait McChunkSkyLightSources {
    #[field("minY")]
    fn min_y(&self) -> i32;

    #[field("heightmap", descriptor = "Lnet/minecraft/util/BitStorage;")]
    fn heightmap(&self) -> JvmObject;

    #[rename("getLowestSourceY")]
    fn get_lowest_source_y(&self, x: i32, z: i32) -> i32;

    #[rename("getHighestLowestSourceY")]
    fn get_highest_lowest_source_y(&self) -> i32;
}

#[mocha_bind("net/minecraft/core/BlockPos$MutableBlockPos")]
pub trait McMutableBlockPos {
    #[ctor]
    fn new() -> McMutableBlockPos;

    fn set(&self, x: i32, y: i32, z: i32) -> McMutableBlockPos;
}

// ---------------------------------------------------------------------------
// RegionFileVersion (Compression)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/level/chunk/storage/RegionFileVersion")]
pub trait McRegionFileVersion {
    #[rename("getId")]
    fn get_id(&self) -> i32;
}

// ---------------------------------------------------------------------------
// PerlinNoise / SmearedPerlinNoise / NoiseStack / DensityVolume (Noise)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/DensityBuffer")]
pub trait McDensityBuffer {
    #[field("values")]
    fn values(&self) -> Array<f32>;

    #[field("size")]
    fn size(&self) -> i32;

    #[rename("crema$values")]
    fn crema_values(&self) -> Array<f32>;

    #[rename("createUnpooled")]
    fn create_unpooled(size: i32) -> McDensityBuffer;
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/DensityVolume")]
pub trait McDensityVolume {
    #[ctor]
    fn new(
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
        step_x: i32,
        step_y: i32,
        step_z: i32,
    ) -> McDensityVolume;

    #[field("sizeX")]
    fn size_x(&self) -> i32;
    #[field("sizeY")]
    fn size_y(&self) -> i32;
    #[field("sizeZ")]
    fn size_z(&self) -> i32;
    #[field("minBlockX")]
    fn min_x(&self) -> i32;
    #[field("minBlockY")]
    fn min_y(&self) -> i32;
    #[field("minBlockZ")]
    fn min_z(&self) -> i32;
    #[field("stepBlockX")]
    fn step_x(&self) -> i32;
    #[field("stepBlockY")]
    fn step_y(&self) -> i32;
    #[field("stepBlockZ")]
    fn step_z(&self) -> i32;

    #[rename("sizeX")]
    fn get_size_x(&self) -> i32;
    #[rename("sizeY")]
    fn get_size_y(&self) -> i32;
    #[rename("sizeZ")]
    fn get_size_z(&self) -> i32;
    #[rename("minBlockX")]
    fn get_min_x(&self) -> i32;
    #[rename("minBlockY")]
    fn get_min_y(&self) -> i32;
    #[rename("minBlockZ")]
    fn get_min_z(&self) -> i32;
    #[rename("stepBlockX")]
    fn get_step_x(&self) -> i32;
    #[rename("stepBlockY")]
    fn get_step_y(&self) -> i32;
    #[rename("stepBlockZ")]
    fn get_step_z(&self) -> i32;

    #[rename("size")]
    fn size(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/synth/PerlinNoise")]
pub trait McPerlinNoise {
    #[field("perms")]
    fn perms(&self) -> Array<i8>;
    #[field("offsetX")]
    fn offset_x(&self) -> f64;
    #[field("offsetY")]
    fn offset_y(&self) -> f64;
    #[field("offsetZ")]
    fn offset_z(&self) -> f64;
}

#[mocha_bind("net/minecraft/world/level/levelgen/synth/SmearedPerlinNoise")]
pub trait McSmearedPerlinNoise {
    #[field("fudgeYScale")]
    fn fudge_y_scale(&self) -> f64;
}

#[mocha_bind("net/minecraft/world/level/levelgen/synth/NoiseStack$Layer")]
pub trait McNoiseStackLayer {
    #[field(
        "noise",
        descriptor = "Lnet/minecraft/world/level/levelgen/synth/Noise;"
    )]
    fn noise(&self) -> JvmObject;
    #[field("frequency")]
    fn frequency(&self) -> f64;
    #[field("amplitude")]
    fn amplitude(&self) -> f32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/synth/NoiseStack")]
pub trait McNoiseStack {
    #[field(
        "layers",
        descriptor = "[Lnet/minecraft/world/level/levelgen/synth/NoiseStack$Layer;"
    )]
    fn layers(&self) -> Array<JvmObject>;
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/ScopedDensityBuffer")]
pub trait McScopedDensityBuffer {
    fn close(&self);
}

#[mocha_bind("net/minecraft/util/context/ContextKey")]
pub trait McContextKey {}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/SamplerContext")]
pub trait McSamplerContext {
    #[rename("acquireBuffer")]
    fn acquire_buffer(&self, vol: McDensityVolume) -> McScopedDensityBuffer;

    #[rename("getField")]
    fn get_field(&self, key: McContextKey) -> JvmObject;

    #[rename("getFieldOrDefault")]
    fn get_field_or_default(&self, key: McContextKey, fallback: JvmObject) -> JvmObject;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/densityfunction/DensitySampler")]
pub trait McDensitySampler {
    #[rename("sampleVolume")]
    fn sample_volume(&self, ctx: McSamplerContext, buf: McDensityBuffer, vol: McDensityVolume);

    #[rename("sampleValue")]
    fn sample_value(&self, ctx: McSamplerContext, x: i32, y: i32, z: i32) -> f32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/op/InterpolatedFunction$Sampler")]
pub trait McInterpolatedSampler {
    #[field("input")]
    fn input(&self) -> McDensitySampler;
    #[field("cellSizeXz")]
    fn cell_size_xz(&self) -> i32;
    #[field("cellSizeY")]
    fn cell_size_y(&self) -> i32;

    #[rename("input")]
    fn get_input(&self) -> McDensitySampler;
    #[rename("cellSizeXz")]
    fn get_cell_size_xz(&self) -> i32;
    #[rename("cellSizeY")]
    fn get_cell_size_y(&self) -> i32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$Cache")]
pub trait Mc264UpscalerCache {}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/op/upscale/UpscaleFunction$Mode")]
pub trait Mc264UpscaleMode {
    #[rename("ordinal")]
    fn ordinal(&self) -> i32;
}

#[mocha_bind(
    "net/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$AxisPlan"
)]
pub trait Mc264UpscalerAxisPlan {
    fn mode(&self) -> Mc264UpscaleMode;

    #[rename("cellOutputCount")]
    fn cell_output_count(&self) -> i32;

    #[rename("minCellOutput")]
    fn min_cell_output(&self) -> i32;

    #[rename("cellSize")]
    fn cell_size(&self) -> i32;
}

#[mocha_bind(
    interface = "net/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler"
)]
pub trait Mc264Upscaler {
    #[rename("upscale")]
    fn upscale(
        cache: Mc264UpscalerCache,
        plan_x: Mc264UpscalerAxisPlan,
        plan_y: Mc264UpscalerAxisPlan,
        plan_z: Mc264UpscalerAxisPlan,
        output: McDensityBuffer,
        output_volume: McDensityVolume,
        input: McDensityBuffer,
        input_volume: McDensityVolume,
    );
}

// ---------------------------------------------------------------------------
// MC 26.3 LightEngine / DataLayer / SectionPos / BlockPos (Lighting BFS)
// ---------------------------------------------------------------------------

#[mocha_bind("io/github/h2sxxa/crema/engine/CremaLightPaletteHelper")]
pub trait McCremaLightPaletteHelper {
    fn fill_sections(
        storage: McLayerLightSectionStorage,
        chunk: McChunkAccess,
        chunk_x: i32,
        chunk_z: i32,
        min_section_y: i32,
        section_count: i32,
        out: Array<i32>,
        block_size: i32,
    ) -> i32;
}

#[mocha_bind("io/github/h2sxxa/crema/engine/CremaLightBoundaryHelper")]
pub trait McCremaLightBoundaryHelper {
    fn extract_face(
        storage: McLayerLightSectionStorage,
        chunk: McChunkAccess,
        neighbor_x: i32,
        neighbor_z: i32,
        target_min_section_y: i32,
        target_sections: i32,
        face: i32,
        out: Array<i8>,
    ) -> i32;
}

#[mocha_bind("io/github/h2sxxa/crema/engine/CremaLightLayerHelper")]
pub trait McCremaLightLayerHelper {
    fn read_sections(
        storage: McLayerLightSectionStorage,
        chunk_x: i32,
        chunk_z: i32,
        min_section_y: i32,
        section_count: i32,
        out: Array<i8>,
    ) -> i32;

    fn write_sections(
        storage: McLayerLightSectionStorage,
        chunk_x: i32,
        chunk_z: i32,
        min_section_y: i32,
        section_count: i32,
        input: Array<i8>,
    ) -> i32;
}

#[mocha_bind("net/minecraft/world/level/chunk/DataLayer")]
pub trait McDataLayer {
    #[rename("getData")]
    fn get_data(&self) -> Array<i8>;
}

#[mocha_bind("net/minecraft/world/level/lighting/LayerLightSectionStorage")]
pub trait McLayerLightSectionStorage {
    #[rename("storingLightForSection")]
    fn storing_light_for_section(&self, section_pos: i64) -> bool;

    #[rename("lightOnInSection")]
    fn light_on_in_section(&self, section_pos: i64) -> bool;

    #[rename("getDataLayerToWrite")]
    fn get_data_layer_to_write(&self, section_pos: i64) -> McDataLayer;

    #[rename("getDataLayer")]
    fn get_data_layer(&self, section_pos: i64, updating: bool) -> McDataLayer;

    #[rename("crema$getDataLayer")]
    fn crema_get_data_layer(&self, section_pos: i64, updating: bool) -> McDataLayer;

    #[rename("crema$getDataLayerToWrite")]
    fn crema_get_data_layer_to_write(&self, section_pos: i64) -> McDataLayer;

    #[rename("crema$storingLightForSection")]
    fn crema_storing_light_for_section(&self, section_pos: i64) -> bool;

    #[rename("markSectionAndNeighborsAsAffected")]
    fn mark_section_and_neighbors_as_affected(&self, section_pos: i64);
}

#[mocha_bind("net/minecraft/world/level/lighting/LightEngine$QueueEntry")]
pub trait McLightQueueEntry {
    #[ffm]
    #[rename("increaseLightFromEmission")]
    fn increase_light_from_emission_ffm(level: i32, from_empty_shape: bool) -> i64;
}

#[mocha_bind(interface = "net/minecraft/world/level/chunk/LightChunk")]
pub trait McLightChunk {}

#[mocha_bind("net/minecraft/world/level/lighting/LightEngine")]
pub trait McLightEngine {
    #[field(
        "storage",
        descriptor = "Lnet/minecraft/world/level/lighting/LayerLightSectionStorage;"
    )]
    fn storage(&self) -> McLayerLightSectionStorage;

    #[rename("getChunk")]
    fn get_chunk(&self, cx: i32, cz: i32) -> McLightChunk;

    #[rename("setLightEnabled")]
    fn set_light_enabled(&self, chunk_pos: McChunkPos, enabled: bool);

    #[rename("enqueueIncrease")]
    fn enqueue_increase(&self, block_pos: i64, entry: i64);
}

#[mocha_bind("net/minecraft/world/level/lighting/SkyLightEngine")]
pub trait McSkyLightEngine {
    #[rename("getChunkSources")]
    fn get_chunk_sources(&self, cx: i32, cz: i32) -> McChunkSkyLightSources;
}

#[mocha_bind("net/minecraft/world/level/lighting/SkyLightSectionStorage")]
pub trait McSkyLightSectionStorage {
    #[rename("getTopSectionY")]
    fn get_top_section_y(&self, zero_node: i64) -> i32;

    #[rename("getBottomSectionY")]
    fn get_bottom_section_y(&self) -> i32;
}

#[mocha_bind("net/minecraft/core/SectionPos")]
pub trait McSectionPos {
    fn x(&self) -> i32;
    fn y(&self) -> i32;
    fn z(&self) -> i32;

    #[rename("asLong")]
    fn as_long(&self) -> i64;

    #[ffm]
    #[rename("asLong")]
    fn as_long_ffm(x: i32, y: i32, z: i32) -> i64;
}

#[mocha_bind("net/minecraft/core/BlockPos")]
pub trait McBlockPos {
    #[ctor]
    fn new(x: i32, y: i32, z: i32) -> JvmObject;

    #[rename("getX")]
    fn get_x(&self) -> i32;

    #[rename("getY")]
    fn get_y(&self) -> i32;

    #[rename("getZ")]
    fn get_z(&self) -> i32;

    #[ffm]
    #[rename("asLong")]
    fn as_long_ffm(x: i32, y: i32, z: i32) -> i64;
}

// ---------------------------------------------------------------------------
// MC 26.3 RedstoneWireEvaluator / Level (Redstone Topological Solver)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/level/block/RedstoneWireBlock")]
pub trait McRedstoneWireBlock {
    #[field(
        "POWER",
        descriptor = "Lnet/minecraft/world/level/block/state/properties/IntegerProperty;"
    )]
    fn power_prop() -> JvmObject;
}

#[mocha_bind("net/minecraft/world/level/redstone/RedstoneWireEvaluator")]
pub trait McRedstoneWireEvaluator {
    #[field(
        "wireBlock",
        descriptor = "Lnet/minecraft/world/level/block/RedstoneWireBlock;"
    )]
    fn wire_block(&self) -> JvmObject;

    #[rename("getBlockSignal")]
    fn get_block_signal(&self, level: McLevel, pos: McBlockPos) -> i32;
}

#[mocha_bind("net/minecraft/world/level/Level")]
pub trait McLevel {
    #[rename("getBlockState")]
    fn get_block_state(&self, pos: McBlockPos) -> McBlockState;

    #[rename("setBlock")]
    fn set_block(&self, pos: McBlockPos, state: McBlockState, flags: i32) -> bool;

    #[rename("updateNeighborsAt")]
    fn update_neighbors_at(&self, pos: McBlockPos, block: McBlock);
}

// ---------------------------------------------------------------------------
// MC 26.3 SectionCompiler / RenderSectionRegion / SectionCopy (Meshing)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/client/renderer/chunk/SectionCopy")]
pub trait McSectionCopy {
    #[field("section")]
    fn section(&self) -> McPalettedContainer;

    #[field("blockEntities", descriptor = "Ljava/util/Map;")]
    fn block_entities(&self) -> JvmObject;
}

#[mocha_bind("net/minecraft/client/renderer/chunk/RenderSectionRegion")]
pub trait McRenderSectionRegion {
    #[field(
        "sections",
        descriptor = "[Lnet/minecraft/client/renderer/chunk/SectionCopy;"
    )]
    fn sections(&self) -> Array<JvmObject>;

    #[field("minSectionX")]
    fn min_section_x(&self) -> i32;

    #[field("minSectionY")]
    fn min_section_y(&self) -> i32;

    #[field("minSectionZ")]
    fn min_section_z(&self) -> i32;
}

#[mocha_bind("net/minecraft/client/renderer/chunk/SectionCompiler$Results")]
pub trait McSectionCompilerResults {
    #[ctor]
    fn new() -> JvmObject;

    #[field("visibilitySet")]
    fn visibility_set(&self) -> McVisibilitySet;
}

// ---------------------------------------------------------------------------
// MC 26.3 MultiNoiseBiomeSource / Climate$RTree (6D Biome SIMD BVH)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/level/biome/Climate$Parameter")]
pub trait McClimateParameter {
    #[field("min")]
    fn min(&self) -> i64;
    #[field("max")]
    fn max(&self) -> i64;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$RTree$Node")]
pub trait McClimateRTreeNode {
    #[field(
        "parameterSpace",
        descriptor = "[Lnet/minecraft/world/level/biome/Climate$Parameter;"
    )]
    fn parameter_space(&self) -> Array<JvmObject>;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$RTree$SubTree")]
pub trait McClimateRTreeSubTree {
    #[field(
        "children",
        descriptor = "[Lnet/minecraft/world/level/biome/Climate$RTree$Node;"
    )]
    fn children(&self) -> Array<JvmObject>;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$RTree$Leaf")]
pub trait McClimateRTreeLeaf {
    #[field("value", descriptor = "Ljava/lang/Object;")]
    fn value(&self) -> JvmObject;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$RTree")]
pub trait McClimateRTree {
    #[field(
        "root",
        descriptor = "Lnet/minecraft/world/level/biome/Climate$RTree$Node;"
    )]
    fn root(&self) -> McClimateRTreeNode;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$ParameterList")]
pub trait McClimateParameterList {
    #[field("index")]
    fn index(&self) -> McClimateRTree;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$Sampler")]
pub trait McClimateSampler {
    fn temperature(&self) -> McDensitySamplerBound;
    fn humidity(&self) -> McDensitySamplerBound;
    fn continentalness(&self) -> McDensitySamplerBound;
    fn erosion(&self) -> McDensitySamplerBound;
    fn depth(&self) -> McDensitySamplerBound;
    fn weirdness(&self) -> McDensitySamplerBound;

    fn sample(&self, x: i32, y: i32, z: i32) -> McClimateTargetPoint;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$TargetPoint")]
pub trait McClimateTargetPoint {}

#[mocha_bind(interface = "net/minecraft/world/level/biome/BiomeResolver")]
pub trait McBiomeResolver {
    #[rename("getNoiseBiome")]
    fn get_noise_biome(&self, x: i32, y: i32, z: i32) -> McHolder;
}

#[mocha_bind(interface = "net/minecraft/world/level/biome/BiomeResolver")]
pub trait Mc264BiomeResolver {
    #[rename("getBiome")]
    fn get_biome(&self, x: i32, y: i32, z: i32) -> McHolder;
}

#[mocha_bind(interface = "net/minecraft/world/level/biome/NoiseBiomeResolver")]
pub trait Mc264NoiseBiomeResolver {
    #[rename("getNoiseBiome")]
    fn get_noise_biome(&self, x: i32, y: i32, z: i32) -> McHolder;
}

#[mocha_bind("net/minecraft/server/level/WorldGenRegion")]
pub trait McWorldGenRegion {
    #[field(
        "uncachedBiomeResolver",
        descriptor = "Lnet/minecraft/world/level/biome/BiomeResolver;"
    )]
    fn uncached_biome_resolver_field(&self) -> McBiomeResolver;

    #[java(
        name = "crema$uncachedBiomeResolver",
        descriptor = "()Lnet/minecraft/world/level/biome/BiomeResolver;"
    )]
    fn uncached_biome_resolver(&self) -> JvmObject;
}

#[mocha_bind("net/minecraft/world/level/biome/BiomeManager")]
pub trait McBiomeManager {
    #[field(
        "noiseBiomeSource",
        descriptor = "Lnet/minecraft/world/level/biome/BiomeResolver;"
    )]
    fn noise_biome_source(&self) -> JvmObject;

    #[field("biomeZoomSeed")]
    fn biome_zoom_seed(&self) -> i64;
}

#[mocha_bind("net/minecraft/world/level/biome/BiomeManager")]
pub trait Mc264BiomeManager {
    #[field(
        "noiseBiomeSource",
        descriptor = "Lnet/minecraft/world/level/biome/NoiseBiomeResolver;"
    )]
    fn noise_biome_source(&self) -> Mc264NoiseBiomeResolver;

    #[field("biomeZoomSeed")]
    fn biome_zoom_seed(&self) -> i64;
}

#[mocha_bind("net/minecraft/world/level/biome/MultiNoiseBiomeSource")]
pub trait McMultiNoiseBiomeSource {
    fn parameters(&self) -> McClimateParameterList;

    fn get_noise_biome(&self, target: McClimateTargetPoint) -> McHolder;
}

// ---------------------------------------------------------------------------
// MC 26.3 Client Occlusion Culling (Frustum, RenderSection, SectionMesh)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/client/renderer/culling/Frustum")]
pub trait McFrustum {
    #[field("matrix")]
    fn matrix(&self) -> JomlMatrix4f;
    #[rename("crema$matrix")]
    fn crema_matrix(&self) -> JomlMatrix4f;
    #[rename("getCamX")]
    fn get_cam_x(&self) -> f64;
    #[rename("getCamY")]
    fn get_cam_y(&self) -> f64;
    #[rename("getCamZ")]
    fn get_cam_z(&self) -> f64;
}

#[mocha_bind("net/minecraft/core/Direction")]
pub trait McDirection {
    #[field("UP")]
    fn up() -> McDirection;
    #[field("DOWN")]
    fn down() -> McDirection;
    #[field("NORTH")]
    fn north() -> McDirection;
    #[field("SOUTH")]
    fn south() -> McDirection;
    #[field("EAST")]
    fn east() -> McDirection;
    #[field("WEST")]
    fn west() -> McDirection;
}

#[mocha_bind(interface = "net/minecraft/client/renderer/chunk/SectionMesh")]
pub trait McSectionMesh {
    #[rename("hasRenderableLayers")]
    fn has_renderable_layers(&self) -> bool;
    #[rename("facesCanSeeEachother")]
    fn faces_can_see_eachother(&self, a: McDirection, b: McDirection) -> bool;
}

#[mocha_bind("net/minecraft/client/renderer/chunk/SectionRenderDispatcher$RenderSection")]
pub trait McRenderSection {
    #[rename("getSectionNode")]
    fn get_section_node(&self) -> i64;
    #[rename("getSectionMesh")]
    fn get_section_mesh(&self) -> McSectionMesh;
}

// ---------------------------------------------------------------------------
// MC 26.3 Client Rendering: ModelPart / BufferBuilder / ByteBufferBuilder / JOML
// ---------------------------------------------------------------------------

#[mocha_bind("org/joml/Matrix4f")]
pub trait JomlMatrix4f {
    fn get(&self, arr: Array<f32>) -> Array<f32>;
    fn m00(&self) -> f32;
    fn m01(&self) -> f32;
    fn m02(&self) -> f32;
    fn m10(&self) -> f32;
    fn m11(&self) -> f32;
    fn m12(&self) -> f32;
    fn m20(&self) -> f32;
    fn m21(&self) -> f32;
    fn m22(&self) -> f32;
    fn m30(&self) -> f32;
    fn m31(&self) -> f32;
    fn m32(&self) -> f32;
}

#[mocha_bind("org/joml/Matrix3f")]
pub trait JomlMatrix3f {
    fn m00(&self) -> f32;
    fn m01(&self) -> f32;
    fn m02(&self) -> f32;
    fn m10(&self) -> f32;
    fn m11(&self) -> f32;
    fn m12(&self) -> f32;
    fn m20(&self) -> f32;
    fn m21(&self) -> f32;
    fn m22(&self) -> f32;
}

#[mocha_bind(interface = "org/joml/Vector3fc")]
pub trait JomlVector3fc {
    fn x(&self) -> f32;
    fn y(&self) -> f32;
    fn z(&self) -> f32;
}

#[mocha_bind("com/mojang/blaze3d/vertex/PoseStack$Pose")]
pub trait McPose {
    fn pose(&self) -> JomlMatrix4f;
    fn normal(&self) -> JomlMatrix3f;

    #[field("trustedNormals")]
    fn trusted_normals(&self) -> bool;

    #[rename("crema$trustedNormals")]
    fn crema_trusted_normals(&self) -> bool;
}

#[mocha_bind("com/mojang/blaze3d/vertex/ByteBufferBuilder")]
pub trait McByteBufferBuilder {
    fn reserve(&self, bytes: i32) -> i64;
}

#[mocha_bind("com/mojang/blaze3d/vertex/BufferBuilder")]
pub trait McBufferBuilder {
    #[field("buffer")]
    fn buffer(&self) -> McByteBufferBuilder;

    #[field("entityFormat")]
    fn entity_format(&self) -> bool;

    #[field("vertexSize")]
    fn vertex_size(&self) -> i32;

    #[field("building")]
    fn building(&self) -> bool;

    #[field("elementsToFill")]
    fn elements_to_fill(&self) -> i32;

    #[field("vertices")]
    fn vertices(&self) -> i32;

    #[field("vertices")]
    #[setter]
    fn set_vertices(&self, val: i32);

    #[field("vertexPointer")]
    #[setter]
    fn set_vertex_pointer(&self, val: i64);

    #[rename("crema$reserveEntity")]
    fn crema_reserve_entity(&self, num_verts: i32) -> i64;
}

#[mocha_bind("net/minecraft/client/model/geom/ModelPart$Vertex")]
pub trait McModelVertex {
    #[rename("worldX")]
    fn world_x(&self) -> f32;
    #[rename("worldY")]
    fn world_y(&self) -> f32;
    #[rename("worldZ")]
    fn world_z(&self) -> f32;
    fn u(&self) -> f32;
    fn v(&self) -> f32;
}

#[mocha_bind("net/minecraft/client/model/geom/ModelPart$Polygon")]
pub trait McModelPolygon {
    #[field(
        "vertices",
        descriptor = "[Lnet/minecraft/client/model/geom/ModelPart$Vertex;"
    )]
    fn vertices(&self) -> Array<JvmObject>;
    fn normal(&self) -> JomlVector3fc;
}

#[mocha_bind("net/minecraft/client/model/geom/ModelPart$Cube")]
pub trait McModelCube {
    #[field(
        "polygons",
        descriptor = "[Lnet/minecraft/client/model/geom/ModelPart$Polygon;"
    )]
    fn polygons(&self) -> Array<JvmObject>;
}

#[mocha_bind("net/minecraft/client/model/geom/ModelPart")]
pub trait McModelPart {
    #[field("cubes", descriptor = "Ljava/util/List;")]
    fn cubes(&self) -> JvmObject;
}
