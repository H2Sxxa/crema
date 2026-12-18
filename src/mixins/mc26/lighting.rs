//! MC 26.x lighting scanner, sky-light heightmap & block-light relaxation Mixins.

use mocha_jvm::{mocha_class, mocha_class_impl, Array, JvmObject};

use crate::bindings::mc::{
    McBitStorage, McBlockState, McChunkAccess, McChunkPos, McChunkSkyLightSources, McDataLayer,
    McLayerLightSectionStorage, McLevelChunkSection, McLightEngine, McPalette, McPalettedContainer,
};
use crate::bindings::mixin::{At, CallbackInfo, Inject, JavaBiConsumer, Mixin, Unique};
use crate::config::CremaConfig;
use crate::modules::lighting;
use crate::package::*;

#[mocha_class(pkg!("mixin/mc26/LightSourceScanMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.chunk.ChunkAccess"]
})]
pub struct Mc26LightSourceScanMixin;

#[mocha_class_impl]
impl Mc26LightSourceScanMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["findBlockLightSources(Ljava/util/function/BiConsumer;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_find_light_sources(&self, consumer: JavaBiConsumer, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::lighting_enabled() {
                if lighting::find_chunk_block_light_sources_object(self, consumer) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("engine/CremaSkyLightHelper"))]
pub struct Mc26SkyLightHelper;

#[mocha_class_impl]
impl Mc26SkyLightHelper {
    /// Zero-JNI sky-light heightmap fill:
    /// - Skips `hasOnlyAir()` sections in 1 cycle.
    /// - Classifies section palettes in pure C2-inlined JVM bytecode into four 64-bit masks
    ///   (`m0..m3`), bailing out immediately with zero JNI cost on partial-shape occluders.
    /// - Crosses to Rust only via 0-JNI Panama FFM (`critical(true)`) to unpack bit storage
    ///   and resolve all 256 columns in thread-local L1 scratch, then packs `heightmap.data`.
    pub fn fill_from(min_y: i32, hm_obj: JvmObject, chunk: McChunkAccess) -> bool {
        if hm_obj == JvmObject::null() {
            return false;
        }
        let hm: McBitStorage = hm_obj.cast::<McBitStorage>();
        let hm_bits: i32 = McBitStorage::get_bits(hm);
        if hm_bits < 1 {
            return false;
        }
        if hm_bits > 16 {
            return false;
        }
        if McBitStorage::get_size(hm) != 256 {
            return false;
        }
        let hm_raw: Array<i64> = McBitStorage::get_raw(hm);
        if hm_raw == JvmObject::null() {
            return false;
        }
        let sec_count: i32 = McChunkAccess::get_sections_count(chunk);
        let min_sec_y: i32 = McChunkAccess::get_min_section_y(chunk);

        lighting::sky_light_begin_raw(min_y);
        let mut remaining: i32 = 256;
        let mut sec_idx: i32 = sec_count - 1;
        while sec_idx >= 0 {
            if remaining == 0 {
                sec_idx = -1;
            } else {
                let sec: McLevelChunkSection = McChunkAccess::get_section(chunk, sec_idx);
                if sec != JvmObject::null() {
                    if !McLevelChunkSection::has_only_air(sec) {
                        let states: McPalettedContainer = McLevelChunkSection::get_states(sec);
                        if states != JvmObject::null() {
                            let pal: McPalette = McPalettedContainer::crema_palette(states);
                            let storage: McBitStorage = McPalettedContainer::crema_storage(states);
                            if pal != JvmObject::null() {
                                if storage != JvmObject::null() {
                                    let pal_size: i32 = McPalette::get_size(pal);
                                    if pal_size <= 0 {
                                        return false;
                                    }
                                    if pal_size > 256 {
                                        return false;
                                    }
                                    let mut m0: i64 = 0i64;
                                    let mut m1: i64 = 0i64;
                                    let mut m2: i64 = 0i64;
                                    let mut m3: i64 = 0i64;
                                    let mut pid: i32 = 0;
                                    while pid < pal_size {
                                        let st_obj: JvmObject = McPalette::value_for(pal, pid);
                                        if st_obj != JvmObject::null() {
                                            let st: McBlockState = st_obj.cast::<McBlockState>();
                                            if McBlockState::use_shape_for_light_occlusion(st) {
                                                return false;
                                            }
                                            let mut blocks: bool =
                                                !McBlockState::propagates_skylight_down(st);
                                            if !blocks {
                                                if McBlockState::get_light_block(st) > 0 {
                                                    blocks = true;
                                                }
                                            }
                                            if blocks {
                                                if pid < 64 {
                                                    m0 = m0 | (1i64 << pid);
                                                } else if pid < 128 {
                                                    m1 = m1 | (1i64 << (pid - 64));
                                                } else if pid < 192 {
                                                    m2 = m2 | (1i64 << (pid - 128));
                                                } else {
                                                    m3 = m3 | (1i64 << (pid - 192));
                                                }
                                            }
                                        }
                                        pid = pid + 1;
                                    }
                                    if (m0 | m1 | m2 | m3) != 0i64 {
                                        let base_y: i32 = (min_sec_y + sec_idx) << 4;
                                        let bits: i32 = McBitStorage::get_bits(storage);
                                        if bits == 0 {
                                            if pal_size == 1 {
                                                if (m0 & 1i64) != 0i64 {
                                                    remaining = lighting::sky_light_fill_solid_raw(
                                                        base_y + 16,
                                                    );
                                                }
                                            }
                                        } else {
                                            if bits > 8 {
                                                return false;
                                            }
                                            if McBitStorage::get_size(storage) != 4096 {
                                                return false;
                                            }
                                            let raw: Array<i64> = McBitStorage::get_raw(storage);
                                            if raw == JvmObject::null() {
                                                return false;
                                            }
                                            remaining = lighting::sky_light_scan_section_raw(
                                                raw, bits, base_y, m0, m1, m2, m3,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                sec_idx = sec_idx - 1;
            }
        }

        lighting::sky_light_finish_raw(hm_raw, hm_bits, min_y)
    }
}

#[mocha_class(pkg!("mixin/mc26/SkyLightSourcesMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.lighting.ChunkSkyLightSources"]
})]
pub struct Mc26SkyLightSourcesMixin;

#[mocha_class_impl]
impl Mc26SkyLightSourcesMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["fillFrom(Lnet/minecraft/world/level/chunk/ChunkAccess;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_fill_sky_light_sources(&self, chunk: McChunkAccess, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::lighting_enabled() {
                if Mc26SkyLightHelper::fill_from(
                    McChunkSkyLightSources::min_y(self),
                    McChunkSkyLightSources::heightmap(self),
                    chunk,
                ) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/BlockLightPropagateMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.lighting.BlockLightEngine"]
})]
pub struct Mc26BlockLightPropagateMixin;

#[mocha_class_impl]
impl Mc26BlockLightPropagateMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["propagateLightSources(Lnet/minecraft/world/level/ChunkPos;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_propagate_block_light_sources(&self, chunk_pos: McChunkPos, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::lighting_enabled() {
                if lighting::propagate_block_light_sources_object(self, chunk_pos) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/SkyLightPropagateMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.lighting.SkyLightEngine"]
})]
pub struct Mc26SkyLightPropagateMixin;

#[mocha_class_impl]
impl Mc26SkyLightPropagateMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["propagateLightSources(Lnet/minecraft/world/level/ChunkPos;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_propagate_sky_light_sources(&self, chunk_pos: McChunkPos, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::lighting_enabled() {
                if lighting::propagate_sky_light_sources_object(self, chunk_pos) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

/// Public bridge for batched light-engine transactions.
#[mocha_class(pkg!("mixin/mc26/LightEngineBatchMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.lighting.LightEngine"]
})]
pub struct Mc26LightEngineBatchMixin;

#[mocha_class_impl]
impl Mc26LightEngineBatchMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Unique)]
    #[rename("crema$enqueueIncrease")]
    pub fn crema_enqueue_increase(&self, pos: i64, entry: i64) {
        McLightEngine::enqueue_increase(self, pos, entry);
    }
}

/// Public bridge for batched affected-section transactions.
#[mocha_class(pkg!("mixin/mc26/LayerLightStorageMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.lighting.LayerLightSectionStorage"]
})]
pub struct Mc26LayerLightStorageMixin;

#[mocha_class_impl]
impl Mc26LayerLightStorageMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Unique)]
    #[rename("crema$markSectionAffected")]
    pub fn crema_mark_section_affected(&self, section_pos: i64) {
        McLayerLightSectionStorage::mark_section_and_neighbors_as_affected(self, section_pos);
    }

    #[annotate(Unique)]
    #[rename("crema$getDataLayer")]
    pub fn crema_get_data_layer(&self, section_pos: i64, updating: bool) -> McDataLayer {
        McLayerLightSectionStorage::get_data_layer(self, section_pos, updating)
    }

    #[annotate(Unique)]
    #[rename("crema$getDataLayerToWrite")]
    pub fn crema_get_data_layer_to_write(&self, section_pos: i64) -> McDataLayer {
        McLayerLightSectionStorage::get_data_layer_to_write(self, section_pos)
    }

    #[annotate(Unique)]
    #[rename("crema$storingLightForSection")]
    pub fn crema_storing_light_for_section(&self, section_pos: i64) -> bool {
        McLayerLightSectionStorage::storing_light_for_section(self, section_pos)
    }
}

/// Packs every block-state light property in a palette into one `int[]` without
/// crossing the native boundary per palette entry.
#[mocha_class(pkg!("engine/CremaLightPaletteHelper"))]
pub struct CremaLightPaletteHelper;

#[mocha_class_impl]
impl CremaLightPaletteHelper {
    pub fn fill_props(palette: McPalette, out: Array<i32>, offset: i32, capacity: i32) -> i32 {
        let size: i32 = McPalette::get_size(palette);
        if size <= 0 || size > capacity {
            return -1;
        }
        let mut pid: i32 = 0;
        while pid < size {
            let state_obj: JvmObject = McPalette::value_for(palette, pid);
            let mut packed: i32 = 15 | (1 << 8);
            if state_obj != JvmObject::null() {
                let state: McBlockState = state_obj.cast::<McBlockState>();
                if McBlockState::use_shape_for_light_occlusion(state) {
                    return -1;
                }
                let mut opacity: i32 = McBlockState::get_light_block(state);
                if opacity < 1 {
                    opacity = 1;
                }
                if opacity > 15 {
                    opacity = 15;
                }
                let mut emission: i32 = McBlockState::get_light_emission(state);
                if emission < 0 {
                    emission = 0;
                }
                if emission > 15 {
                    emission = 15;
                }
                // `LightEngine.isEmptyShape` is true whenever shape-dependent
                // occlusion is disabled, which is the only case accepted here.
                packed = opacity | (emission << 4) | (1 << 8);
            }
            out[offset + pid] = packed;
            pid += 1;
        }
        size
    }

    pub fn fill_sections(
        storage: McLayerLightSectionStorage,
        chunk: McChunkAccess,
        chunk_x: i32,
        chunk_z: i32,
        min_section_y: i32,
        section_count: i32,
        out: Array<i32>,
        block_size: i32,
    ) -> i32 {
        let mut section_index: i32 = 0;
        while section_index < section_count {
            let base: i32 = section_index * block_size;
            let section_y: i32 = min_section_y + section_index;
            let mut section_pos: i64 = (chunk_x as i64) & 0x3F_FFFF;
            section_pos = section_pos << 42;
            section_pos = section_pos | (((chunk_z as i64) & 0x3F_FFFF) << 20);
            section_pos = section_pos | ((section_y as i64) & 0xFFFFF);
            if !McLayerLightSectionStorage::crema_storing_light_for_section(storage, section_pos) {
                out[base] = -2;
            } else {
                let section: McLevelChunkSection = McChunkAccess::get_section(chunk, section_index);
                if section == JvmObject::null() {
                    out[base] = -2;
                } else if McLevelChunkSection::has_only_air(section) {
                    out[base] = 0;
                } else {
                    let states: McPalettedContainer = McLevelChunkSection::get_states(section);
                    if states == JvmObject::null() {
                        out[base] = -1;
                    } else {
                        let palette: McPalette = McPalettedContainer::crema_palette(states);
                        if palette == JvmObject::null() {
                            out[base] = -1;
                        } else {
                            out[base] = Self::fill_props(palette, out, base + 1, block_size - 1);
                        }
                    }
                }
            }
            section_index = section_index + 1;
        }
        section_count
    }
}

/// Batches `DataLayer` nibble reads and writes across all sections of a chunk.
///
/// The flat buffers use 2048 bytes per section. Writes use a 2049-byte stride so
/// the leading byte can carry the per-section dirty flag without a second array.
#[mocha_class(pkg!("engine/CremaLightLayerHelper"))]
pub struct CremaLightLayerHelper;

#[mocha_class_impl]
impl CremaLightLayerHelper {
    pub fn read_sections(
        storage: McLayerLightSectionStorage,
        chunk_x: i32,
        chunk_z: i32,
        min_section_y: i32,
        section_count: i32,
        out: Array<i8>,
    ) -> i32 {
        let mut found: i32 = 0;
        let mut section_index: i32 = 0;
        while section_index < section_count {
            let section_y: i32 = min_section_y + section_index;
            let mut section_pos: i64 = (chunk_x as i64) & 0x3F_FFFF;
            section_pos = section_pos << 42;
            section_pos = section_pos | (((chunk_z as i64) & 0x3F_FFFF) << 20);
            section_pos = section_pos | ((section_y as i64) & 0xFFFFF);
            let layer: McDataLayer =
                McLayerLightSectionStorage::crema_get_data_layer(storage, section_pos, true);
            if layer != JvmObject::null() {
                let data: Array<i8> = McDataLayer::get_data(layer);
                if data != JvmObject::null() {
                    let base: i32 = section_index << 11;
                    let mut index: i32 = 0;
                    while index < 2048 {
                        out[base + index] = data[index];
                        index = index + 1;
                    }
                    found = found + 1;
                }
            }
            section_index = section_index + 1;
        }
        found
    }

    pub fn write_sections(
        storage: McLayerLightSectionStorage,
        chunk_x: i32,
        chunk_z: i32,
        min_section_y: i32,
        section_count: i32,
        input: Array<i8>,
    ) -> i32 {
        let mut written: i32 = 0;
        let mut section_index: i32 = 0;
        while section_index < section_count {
            let base: i32 = section_index * 2049;
            if input[base] != 0 {
                let section_y: i32 = min_section_y + section_index;
                let mut section_pos: i64 = (chunk_x as i64) & 0x3F_FFFF;
                section_pos = section_pos << 42;
                section_pos = section_pos | (((chunk_z as i64) & 0x3F_FFFF) << 20);
                section_pos = section_pos | ((section_y as i64) & 0xFFFFF);
                let layer: McDataLayer =
                    McLayerLightSectionStorage::crema_get_data_layer_to_write(storage, section_pos);
                if layer == JvmObject::null() {
                    return -1;
                }
                let data: Array<i8> = McDataLayer::get_data(layer);
                if data == JvmObject::null() {
                    return -1;
                }
                let mut index: i32 = 0;
                while index < 2048 {
                    data[index] = input[base + 1 + index];
                    index = index + 1;
                }
                written = written + 1;
            }
            section_index = section_index + 1;
        }
        written
    }
}

/// Extracts one face of a neighboring chunk's light layers into a flat byte array.
///
/// Layout for each face is `[section][y][along]`; all section and array accesses
/// execute inside this single JVM call, avoiding per-section JNI round trips.
#[mocha_class(pkg!("engine/CremaLightBoundaryHelper"))]
pub struct CremaLightBoundaryHelper;

#[mocha_class_impl]
impl CremaLightBoundaryHelper {
    pub fn extract_face(
        storage: McLayerLightSectionStorage,
        chunk: McChunkAccess,
        neighbor_x: i32,
        neighbor_z: i32,
        target_min_section_y: i32,
        target_sections: i32,
        face: i32,
        out: Array<i8>,
    ) -> i32 {
        let neighbor_min_section_y: i32 = McChunkAccess::get_min_section_y(chunk);
        let neighbor_sections: i32 = McChunkAccess::get_sections_count(chunk);
        let face_base: i32 = face * target_sections * 256;
        let mut section_index: i32 = 0;
        while section_index < target_sections {
            let world_section_y: i32 = target_min_section_y + section_index;
            let neighbor_index: i32 = world_section_y - neighbor_min_section_y;
            if neighbor_index >= 0 {
                if neighbor_index < neighbor_sections {
                    let mut section_pos: i64 = (neighbor_x as i64) & 0x3F_FFFF;
                    section_pos = section_pos << 42;
                    section_pos = section_pos | (((neighbor_z as i64) & 0x3F_FFFF) << 20);
                    section_pos = section_pos | ((world_section_y as i64) & 0xFFFFF);
                    let layer: McDataLayer = McLayerLightSectionStorage::crema_get_data_layer(
                        storage,
                        section_pos,
                        true,
                    );
                    if layer != JvmObject::null() {
                        let data: Array<i8> = McDataLayer::get_data(layer);
                        if data != JvmObject::null() {
                            let section_base: i32 = face_base + (section_index << 8);
                            let mut y: i32 = 0;
                            while y < 16 {
                                let mut along: i32 = 0;
                                while along < 16 {
                                    let mut x: i32 = 0;
                                    let mut z: i32 = 0;
                                    if face == 0 {
                                        x = along;
                                        z = 15;
                                    } else if face == 1 {
                                        x = along;
                                        z = 0;
                                    } else if face == 2 {
                                        x = 15;
                                        z = along;
                                    } else {
                                        x = 0;
                                        z = along;
                                    }
                                    let index: i32 = (y << 8) | (z << 4) | x;
                                    let raw: i32 = data[index >> 1] as i32;
                                    let mut level: i32 = 0;
                                    if (index & 1) == 0 {
                                        level = raw & 15;
                                    } else {
                                        level = (raw & 255) >> 4;
                                    }
                                    out[section_base + (y << 4) + along] = level as i8;
                                    along = along + 1;
                                }
                                y = y + 1;
                            }
                        }
                    }
                }
            }
            section_index = section_index + 1;
        }
        target_sections * 256
    }
}
