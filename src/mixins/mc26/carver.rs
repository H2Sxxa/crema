//! MC 26.x carver Mixin.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaFunction;
use crate::bindings::mc::{McCarvingMask, McCarvingMaskFilter, McChunkAccess, McMaterialRule};
use crate::bindings::mc_worldgen::{McNoiseChunk, McRandomState, McWorldGenerationContext};
use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
use crate::config::CremaConfig;
use crate::modules::carver::JvmCarverFill;
use crate::package::*;

#[mocha_class(pkg!("mixin/mc26/CarverMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator"]
})]
pub struct Mc26CarverMixin;

#[mocha_class_impl]
impl Mc26CarverMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &[
            "applyCarvingMask(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/chunk/CarvingMask;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/levelgen/material/rule/MaterialRule;Lnet/minecraft/world/level/levelgen/WorldGenerationContext;Lnet/minecraft/world/level/levelgen/NoiseChunk;Ljava/util/function/Function;Lnet/minecraft/world/level/chunk/CarvingMask$Filter;)V"
        ],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_apply_carving_mask(
        &self,
        chunk: McChunkAccess,
        mask: McCarvingMask,
        random_state: McRandomState,
        material_rule: McMaterialRule,
        context: McWorldGenerationContext,
        noise_chunk: McNoiseChunk,
        biome_function: JavaFunction,
        filter: McCarvingMaskFilter,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            if JvmCarverFill::apply(
                chunk,
                mask,
                random_state,
                material_rule,
                context,
                noise_chunk,
                biome_function,
                filter,
            ) {
                CallbackInfo::cancel(ci);
            }
        }
    }
}
