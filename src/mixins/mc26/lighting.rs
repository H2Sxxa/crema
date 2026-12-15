//! MC 26.x lighting scanner, sky-light heightmap & block-light relaxation Mixins.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::{
    McBitStorage, McBlockState, McChunkAccess, McChunkPos, McChunkSkyLightSources,
    McLevelChunkSection, McPalette, McPalettedContainer,
};
use crate::bindings::mixin::{At, CallbackInfo, Inject, JavaBiConsumer, Mixin};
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
                        let states: McPalettedContainer =
                            McLevelChunkSection::get_states(sec);
                        if states != JvmObject::null() {
                            let pal: McPalette = McPalettedContainer::crema_palette(states);
                            let storage: McBitStorage =
                                McPalettedContainer::crema_storage(states);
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
                                                    remaining =
                                                        lighting::sky_light_fill_solid_raw(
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
                                            let raw: Array<i64> =
                                                McBitStorage::get_raw(storage);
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
