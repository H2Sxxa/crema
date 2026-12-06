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
}

#[mocha_bind(interface = "net/minecraft/world/level/chunk/PalettedContainer$CountConsumer")]
pub trait McCountConsumer {
    fn accept(&self, value: Object, count: i32);
}

// ---------------------------------------------------------------------------
// Entity / AABB / EntitySection (Collision)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/world/phys/AABB")]
pub trait McAabb {
    #[field("minX")]
    fn min_x(&self) -> f64;
    #[field("minY")]
    fn min_y(&self) -> f64;
    #[field("minZ")]
    fn min_z(&self) -> f64;
    #[field("maxX")]
    fn max_x(&self) -> f64;
    #[field("maxY")]
    fn max_y(&self) -> f64;
    #[field("maxZ")]
    fn max_z(&self) -> f64;
}

#[mocha_bind("net/minecraft/world/entity/Entity")]
pub trait McEntity {
    #[field("bb")]
    fn bb(&self) -> McAabb;
}

#[mocha_bind(interface = "net/minecraft/world/level/entity/EntityAccess")]
pub trait McEntityAccess {
    #[rename("getBoundingBox")]
    fn get_bounding_box(&self) -> McAabb;
}

#[mocha_bind("net/minecraft/util/ClassInstanceMultiMap")]
pub trait McClassInstanceMultiMap {
    #[field("allInstances", descriptor = "Ljava/util/List;")]
    fn all_instances(&self) -> Object;
}

#[mocha_bind("net/minecraft/world/level/entity/EntitySection")]
pub trait McEntitySection {
    #[field("storage")]
    fn storage(&self) -> McClassInstanceMultiMap;
}

#[mocha_bind("net/minecraft/util/Continuation")]
pub trait McContinuation {
    #[rename("shouldAbort")]
    fn should_abort(&self) -> bool;

    #[field("CONTINUE", descriptor = "Lnet/minecraft/util/Continuation;")]
    fn continue_val() -> McContinuation;

    #[field("ABORT", descriptor = "Lnet/minecraft/util/Continuation;")]
    fn abort_val() -> McContinuation;
}

#[mocha_bind(interface = "net/minecraft/util/AbortableIterationConsumer")]
pub trait McAbortableIterationConsumer {
    #[rename("accept")]
    fn accept_mc26(&self, item: Object) -> McContinuation;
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
}

#[mocha_bind("net/minecraft/world/level/chunk/ChunkAccess")]
pub trait McChunkAccess {
    #[field("sections", descriptor = "[Lnet/minecraft/world/level/chunk/LevelChunkSection;")]
    fn sections(&self) -> Array<Object>;

    #[field("chunkPos")]
    fn chunk_pos(&self) -> McChunkPos;

    #[rename("getMinSectionY")]
    fn get_min_section_y(&self) -> i32;

    #[rename("getMinY")]
    fn get_min_y(&self) -> i32;

    #[rename("getOrCreateHeightmapUnprimed")]
    fn get_or_create_heightmap_unprimed(&self, kind: McHeightmapTypes) -> McHeightmap;
}

#[mocha_bind("net/minecraft/world/level/levelgen/Heightmap$Types")]
pub trait McHeightmapTypes {}

#[mocha_bind("net/minecraft/world/level/levelgen/Heightmap")]
pub trait McHeightmap {
    #[field("data", descriptor = "Lnet/minecraft/util/BitStorage;")]
    fn data(&self) -> Object;

    #[field("isOpaque", descriptor = "Ljava/util/function/Predicate;")]
    fn is_opaque(&self) -> Object;
}

#[mocha_bind("net/minecraft/world/level/block/state/BlockState")]
pub trait McBlockState {
    #[rename("getLightEmission")]
    fn get_light_emission(&self) -> i32;

    #[rename("getLightBlock")]
    fn get_light_block(&self) -> i32;

    #[rename("propagatesSkylightDown")]
    fn propagates_skylight_down(&self) -> bool;

    #[rename("useShapeForLightOcclusion")]
    fn use_shape_for_light_occlusion(&self) -> bool;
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
    #[field("noise", descriptor = "Lnet/minecraft/world/level/levelgen/synth/Noise;")]
    fn noise(&self) -> Object;
    #[field("frequency")]
    fn frequency(&self) -> f64;
    #[field("amplitude")]
    fn amplitude(&self) -> f32;
}

#[mocha_bind("net/minecraft/world/level/levelgen/synth/NoiseStack")]
pub trait McNoiseStack {
    #[field("layers", descriptor = "[Lnet/minecraft/world/level/levelgen/synth/NoiseStack$Layer;")]
    fn layers(&self) -> Array<Object>;
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/ScopedDensityBuffer")]
pub trait McScopedDensityBuffer {
    fn close(&self);
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/SamplerContext")]
pub trait McSamplerContext {
    #[rename("acquireBuffer")]
    fn acquire_buffer(&self, vol: McDensityVolume) -> McScopedDensityBuffer;
}

#[mocha_bind(interface = "net/minecraft/world/level/levelgen/densityfunction/DensitySampler")]
pub trait McDensitySampler {
    #[rename("sampleVolume")]
    fn sample_volume(&self, ctx: McSamplerContext, buf: McDensityBuffer, vol: McDensityVolume);
}

#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/op/InterpolatedFunction$Sampler")]
pub trait McInterpolatedSampler {
    #[field("input")]
    fn input(&self) -> McDensitySampler;
    #[field("cellSizeXz")]
    fn cell_size_xz(&self) -> i32;
    #[field("cellSizeY")]
    fn cell_size_y(&self) -> i32;
}
