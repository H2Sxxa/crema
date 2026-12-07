//! MC 26.x lighting scanner, sky-light heightmap & block-light BFS propagation Mixins.

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_LIGHT_SCAN)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.ChunkAccess"] })]
pub mod mc26_light_scan_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["findBlockLightSources(Ljava/util/function/BiConsumer;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_find_light_sources(
        &self,
        consumer: crate::bindings::mixin::JavaBiConsumer,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::lighting_enabled() {
                if crate::modules::lighting::find_chunk_block_light_sources_object(self, consumer) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_SKY_LIGHT_SOURCES)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.lighting.ChunkSkyLightSources"],
})]
pub mod mc26_sky_light_sources_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["fillFrom(Lnet/minecraft/world/level/chunk/ChunkAccess;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_fill_sky_light_sources(
        &self,
        chunk: crate::bindings::mc::McChunkAccess,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::lighting_enabled() {
                if crate::modules::lighting::fill_sky_light_sources_object(self, chunk) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_BLOCK_LIGHT_PROPAGATE)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.lighting.BlockLightEngine"]
})]
pub mod mc26_block_light_propagate_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["propagateLightSources(Lnet/minecraft/world/level/ChunkPos;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_propagate_block_light_sources(
        &self,
        chunk_pos: crate::bindings::mc::McChunkPos,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::lighting_enabled() {
                if crate::modules::lighting::propagate_block_light_sources_object(self, chunk_pos) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}
