//! Minecraft 26.4 biome resolver and zoom-cache Mixins.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::{
    Mc264BiomeManager, Mc264NoiseBiomeResolver, McClimateSampler, McHolder,
};
use crate::bindings::TypedHandleExt;
use crate::bindings::mixin::{
    At, AtTarget, CallbackInfoReturnable, Inject, Mixin, Redirect, Unique,
};
use crate::config::CremaConfig;
use crate::modules::{biome, biome_point};
use crate::package::*;

#[mocha_class(pkg!("mixin/mc264/MultiNoiseBiomeSourceMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.biome.MultiNoiseBiomeSource"],
})]
pub struct Mc264BiomeSourceMixin;

#[mocha_class_impl]
impl Mc264BiomeSourceMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["createResolver(Lnet/minecraft/world/level/biome/Climate$Sampler;)Lnet/minecraft/world/level/biome/NoiseBiomeResolver;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_create_point_resolver(
        &self,
        sampler: McClimateSampler,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::biome_enabled() {
            let resolver: JvmObject =
                biome_point::create_point_biome_resolver_object_264(self, sampler);
            if resolver != JvmObject::null() {
                CallbackInfoReturnable::set_return_value(cir, resolver);
            }
        }
    }

    #[annotate(Inject {
        method: &["createResolverForChunk(Lnet/minecraft/world/level/biome/Climate$Sampler;IIIIII)Lnet/minecraft/world/level/biome/NoiseBiomeResolver;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_create_resolver_for_chunk(
        &self,
        sampler: McClimateSampler,
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::biome_enabled() {
            let resolver: JvmObject = biome::create_chunk_biome_resolver_object_264(
                self, sampler, min_x, min_y, min_z, size_x, size_y, size_z,
            );
            if resolver != JvmObject::null() {
                CallbackInfoReturnable::set_return_value(cir, resolver);
            }
        }
    }
}

/// Caches the dense point resolver and eight-corner zoom selection for
/// 26.4's `BiomeManager#getBiome`, where the underlying field is now a
/// `NoiseBiomeResolver`.
#[mocha_class(pkg!("mixin/mc264/BiomeManagerMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.biome.BiomeManager"],
})]
pub struct Mc264BiomeManagerMixin {
    #[annotate(Unique)]
    #[rename("crema$biomeCache")]
    biome_cache: JvmObject,
}

#[mocha_class_impl]
impl Mc264BiomeManagerMixin {
    pub fn new() -> Self {
        Self {
            biome_cache: JvmObject::null(),
        }
    }

    #[annotate(Inject {
        method: &["getBiome(III)Lnet/minecraft/core/Holder;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_zoom_biome(&self, x: i32, y: i32, z: i32, cir: CallbackInfoReturnable) {
        if self.biome_cache == JvmObject::null() {
            if !CremaConfig::master_enabled() || !CremaConfig::biome_enabled() {
                return;
            }
            let resolver: JvmObject = Mc264BiomeManager::noise_biome_source(self).cast::<JvmObject>();
            if !resolver.is_instance::<biome_point::PointBiomeResolverCore>() {
                return;
            }
            self.biome_cache = biome::BiomeQuartCache::create();
            let cache: biome::BiomeQuartCache = self.biome_cache.cast::<biome::BiomeQuartCache>();
            let seed: i64 = Mc264BiomeManager::biome_zoom_seed(self);
            cache.prepare_region(resolver, seed, x >> 4, z >> 4, -32, 6, 128, 6);
        }
        let cache: biome::BiomeQuartCache = self.biome_cache.cast::<biome::BiomeQuartCache>();
        let holder: McHolder = cache.resolve_zoomed(x, y, z);
        let null_holder: McHolder = JvmObject::null().cast::<McHolder>();
        if holder != null_holder {
            CallbackInfoReturnable::set_return_value(cir, holder);
        }
    }

    #[annotate(Redirect {
        method: &["getBiome(III)Lnet/minecraft/core/Holder;"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/biome/NoiseBiomeResolver;getNoiseBiome(III)Lnet/minecraft/core/Holder;",
        }],
        require: 0,
    })]
    pub fn crema_get_noise_biome(
        &self,
        resolver: Mc264NoiseBiomeResolver,
        x: i32,
        y: i32,
        z: i32,
    ) -> McHolder {
        if self.biome_cache != JvmObject::null()
            && resolver.is_instance::<biome_point::PointBiomeResolverCore>()
        {
            let cache: biome::BiomeQuartCache = self.biome_cache.cast::<biome::BiomeQuartCache>();
            return cache.resolve(resolver.cast::<JvmObject>(), x, y, z);
        }
        Mc264NoiseBiomeResolver::get_noise_biome(resolver, x, y, z)
    }
}
