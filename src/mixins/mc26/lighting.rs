//! MC 26.x lighting scanner, sky-light heightmap & block-light relaxation Mixins.

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_LIGHT_SCAN)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.ChunkAccess"] })]
pub mod mc26_light_scan_mixin {
    use crate::bindings::mixin::{At, CallbackInfo, Inject, JavaBiConsumer, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::lighting;

    pub fn new() {}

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

#[mocha_class(crate::package::MIXIN_MC26_SKY_LIGHT_SOURCES)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.lighting.ChunkSkyLightSources"] })]
pub mod mc26_sky_light_sources_mixin {
    use crate::bindings::mc::McChunkAccess;
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::lighting;

    pub fn new() {}

    #[annotate(Inject {
        method: &["fillFrom(Lnet/minecraft/world/level/chunk/ChunkAccess;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_fill_sky_light_sources(&self, chunk: McChunkAccess, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::lighting_enabled() {
                if lighting::fill_sky_light_sources_object(self, chunk) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_BLOCK_LIGHT_PROPAGATE)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.lighting.BlockLightEngine"] })]
pub mod mc26_block_light_propagate_mixin {
    use crate::bindings::mc::McChunkPos;
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::lighting;

    pub fn new() {}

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
