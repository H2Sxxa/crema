//! Declarative Minecraft runtime JNI bindings powered by `#[mocha_bind]`.
//!
//! Each trait automatically generates both compile-time bytecode emitters and
//! `OnceLock`-cached runtime JNI accessors (`jclass`, `is_instance`,
//! `get_field_unchecked`, `call_method_unchecked`) — zero manual `jfieldID`
//! or `jmethodID` boilerplate.

use mocha_jvm::mocha_bind;

// ---------------------------------------------------------------------------
// Chunk VisGraph / VisibilitySet (Meshing)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/client/renderer/chunk/VisGraph")]
pub trait McVisGraph {
    #[field("bitSet", descriptor = "Ljava/util/BitSet;")]
    fn bit_set(&self) -> Object;

    #[field("empty")]
    fn empty(&self) -> i32;
}

#[mocha_bind("net/minecraft/client/renderer/chunk/VisibilitySet")]
pub trait McVisibilitySet {
    #[ctor]
    fn new() -> Object;

    #[rename("setAll")]
    fn set_all(&self, visible: bool);

    #[field("data", descriptor = "Ljava/util/BitSet;")]
    fn data(&self) -> Object;
}

// ---------------------------------------------------------------------------
// PalettedContainer / SimpleBitStorage / Palette (BitStorage & Lighting)
// ---------------------------------------------------------------------------

#[mocha_bind(interface = "net/minecraft/util/BitStorage")]
pub trait McBitStorage {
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
    fn value_for(&self, id: i32) -> Object;

    #[rename("idFor")]
    fn id_for(&self, value: Object, resize: McPaletteResize) -> i32;
}

#[mocha_bind("net/minecraft/world/level/chunk/PalettedContainer$Data")]
pub trait McPalettedContainerData {
    #[field("storage", descriptor = "Lnet/minecraft/util/BitStorage;")]
    fn storage(&self) -> Object;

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
    fn accept(&self, value: Object, count: i32);
}

// ---------------------------------------------------------------------------
// Chunk / BlockState / MutableBlockPos (Lighting)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/level/ChunkPos")]
pub trait McChunkPos {
    #[field("x")]
    fn x(&self) -> i32;

    #[field("z")]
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

#[mocha_bind("net/minecraft/world/level/chunk/SingleValuePalette")]
pub trait McSingleValuePalette {}

#[mocha_bind("net/minecraft/world/level/chunk/ChunkAccess")]
pub trait McChunkAccess {
    #[field(
        "sections",
        descriptor = "[Lnet/minecraft/world/level/chunk/LevelChunkSection;"
    )]
    fn sections(&self) -> Array<Object>;

    #[rename("getSection")]
    fn get_section(&self, index: i32) -> McLevelChunkSection;

    #[rename("getSectionsCount")]
    fn get_sections_count(&self) -> i32;

    #[field("chunkPos")]
    fn chunk_pos(&self) -> McChunkPos;

    #[rename("getMinSectionY")]
    fn get_min_section_y(&self) -> i32;

    #[rename("getMinY")]
    fn get_min_y(&self) -> i32;

    #[rename("getOrCreateHeightmapUnprimed")]
    fn get_or_create_heightmap_unprimed(&self, kind: McHeightmapTypes) -> McHeightmap;

    #[rename("markPosForPostprocessing")]
    fn mark_pos_for_postprocessing(&self, pos: McBlockPos);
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
    fn data(&self) -> Object;

    #[field("isOpaque", descriptor = "Ljava/util/function/Predicate;")]
    fn is_opaque(&self) -> Object;
}

#[mocha_bind("net/minecraft/world/level/block/Block")]
pub trait McBlock {}

#[mocha_bind("net/minecraft/world/level/block/state/properties/Property")]
pub trait McProperty {}

#[mocha_bind(interface = "java/lang/Comparable")]
pub trait JavaComparable {}

#[mocha_bind("net/minecraft/world/level/material/FluidState")]
pub trait McFluidState {
    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
}

#[mocha_bind("net/minecraft/world/level/block/state/BlockState")]
pub trait McBlockState {
    #[rename("getLightEmission")]
    fn get_light_emission(&self) -> i32;

    #[rename("getLightDampening")]
    fn get_light_block(&self) -> i32;

    #[rename("propagatesSkylightDown")]
    fn propagates_skylight_down(&self) -> bool;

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
    fn set_value(&self, prop: McProperty, value: JavaComparable) -> Object;
}

#[mocha_bind("net/minecraft/world/level/lighting/ChunkSkyLightSources")]
pub trait McChunkSkyLightSources {
    #[field("minY")]
    fn min_y(&self) -> i32;

    #[field("heightmap", descriptor = "Lnet/minecraft/util/BitStorage;")]
    fn heightmap(&self) -> Object;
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
    fn noise(&self) -> Object;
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
    fn layers(&self) -> Array<Object>;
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
    fn get_field(&self, key: McContextKey) -> Object;

    #[rename("getFieldOrDefault")]
    fn get_field_or_default(&self, key: McContextKey, fallback: Object) -> Object;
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

// ---------------------------------------------------------------------------
// MC 26.3 LightEngine / DataLayer / SectionPos / BlockPos (Lighting BFS)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/level/chunk/DataLayer")]
pub trait McDataLayer {
    #[rename("getData")]
    fn get_data(&self) -> Array<i8>;
}

#[mocha_bind("net/minecraft/world/level/lighting/LayerLightSectionStorage")]
pub trait McLayerLightSectionStorage {
    #[rename("storingLightForSection")]
    fn storing_light_for_section(&self, section_pos: i64) -> bool;

    #[rename("getDataLayerToWrite")]
    fn get_data_layer_to_write(&self, section_pos: i64) -> McDataLayer;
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

    #[rename("enqueueIncrease")]
    fn enqueue_increase(&self, block_pos: i64, entry: i64);
}

#[mocha_bind("net/minecraft/core/SectionPos")]
pub trait McSectionPos {
    fn x(&self) -> i32;
    fn y(&self) -> i32;
    fn z(&self) -> i32;

    #[ffm]
    #[rename("asLong")]
    fn as_long_ffm(x: i32, y: i32, z: i32) -> i64;
}

#[mocha_bind("net/minecraft/core/BlockPos")]
pub trait McBlockPos {
    #[ctor]
    fn new(x: i32, y: i32, z: i32) -> Object;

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
    fn power_prop() -> Object;
}

#[mocha_bind("net/minecraft/world/level/redstone/RedstoneWireEvaluator")]
pub trait McRedstoneWireEvaluator {
    #[field(
        "wireBlock",
        descriptor = "Lnet/minecraft/world/level/block/RedstoneWireBlock;"
    )]
    fn wire_block(&self) -> Object;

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
    fn block_entities(&self) -> Object;
}

#[mocha_bind("net/minecraft/client/renderer/chunk/RenderSectionRegion")]
pub trait McRenderSectionRegion {
    #[field(
        "sections",
        descriptor = "[Lnet/minecraft/client/renderer/chunk/SectionCopy;"
    )]
    fn sections(&self) -> Array<Object>;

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
    fn new() -> Object;

    #[field("visibilitySet")]
    fn visibility_set(&self) -> McVisibilitySet;
}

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
    fn parameter_space(&self) -> Array<Object>;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$RTree$SubTree")]
pub trait McClimateRTreeSubTree {
    #[field(
        "children",
        descriptor = "[Lnet/minecraft/world/level/biome/Climate$RTree$Node;"
    )]
    fn children(&self) -> Array<Object>;
}

#[mocha_bind("net/minecraft/world/level/biome/Climate$RTree$Leaf")]
pub trait McClimateRTreeLeaf {
    #[field("value", descriptor = "Ljava/lang/Object;")]
    fn value(&self) -> Object;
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
pub trait McBiomeResolver {}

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
    fn vertices(&self) -> Array<Object>;
    fn normal(&self) -> JomlVector3fc;
}

#[mocha_bind("net/minecraft/client/model/geom/ModelPart$Cube")]
pub trait McModelCube {
    #[field(
        "polygons",
        descriptor = "[Lnet/minecraft/client/model/geom/ModelPart$Polygon;"
    )]
    fn polygons(&self) -> Array<Object>;
}

#[mocha_bind("net/minecraft/client/model/geom/ModelPart")]
pub trait McModelPart {
    #[field("cubes", descriptor = "Ljava/util/List;")]
    fn cubes(&self) -> Object;
}
