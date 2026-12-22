//! 26.4 whole-chunk terrain planning hook.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::TypedHandleExt;
use crate::bindings::mc::{McCarvingMask, McChunkAccess, McNoiseChunk};
use crate::bindings::mc_worldgen::Mc264NoiseChunk;
use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
use crate::config::CremaConfig;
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
        if !CremaConfig::master_enabled() || !CremaConfig::noise_enabled() {
            Mc264NoiseChunk::set_column_plan(noise_chunk, JvmObject::null());
            return;
        }
        let core: McNoiseChunk = noise_chunk.cast::<McNoiseChunk>();
        let aquifer: JvmObject = McNoiseChunk::aquifer(core).cast::<JvmObject>();
        let volume: JvmObject = McNoiseChunk::volume(core).cast::<JvmObject>();
        let density_buffer: JvmObject =
            Mc264NoiseChunk::density_buffer(noise_chunk).cast::<JvmObject>();
        let column_max_ys: JvmObject =
            Mc264NoiseChunk::column_max_ys(noise_chunk).cast::<JvmObject>();
        let plan: JvmObject = crate::modules::aquifer::chunk_plan::prepare_chunk_plan_264(
            aquifer,
            volume,
            density_buffer,
            column_max_ys,
        );
        Mc264NoiseChunk::set_column_plan(noise_chunk, plan);
    }
}
