//! 26.4 whole-chunk terrain planning hook.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::mc::{McCarvingMask, McChunkAccess};
use crate::bindings::mc_worldgen::Mc264NoiseChunk;
use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
use crate::package::*;

#[mocha_class(pkg!("mixin/mc264/ChunkTerrainBuilderChunkPlanMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.ChunkTerrainBuilder"],
})]
pub struct Mc264ChunkTerrainBuilderChunkPlanMixin {}

#[mocha_class_impl]
impl Mc264ChunkTerrainBuilderChunkPlanMixin {
    #[annotate(Inject {
        method: &["fillChunk(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/NoiseChunk;Lnet/minecraft/world/level/chunk/CarvingMask;)V"],
        at: vec![At("HEAD")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_prepare_chunk_plan(
        &self,
        _chunk: McChunkAccess,
        noise_chunk: Mc264NoiseChunk,
        _mask: McCarvingMask,
        _ci: CallbackInfo,
    ) {
        Mc264NoiseChunk::crema_prepare_chunk_plan(noise_chunk);
    }
}
