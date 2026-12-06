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
