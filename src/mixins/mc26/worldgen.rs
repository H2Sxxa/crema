//! MC 26.x terrain worldgen & noise Mixins (DensityBuffer, DensityDAG, NoiseStack, Noise, Interpolated).

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaInteger, JavaMath, JavaSystem};
use crate::bindings::mc::{
    McBiomeManager, McBiomeResolver, McBlock, McBlockState, McChunkAccess, McClimateSampler,
    McDensityBuffer, McDensitySampler, McDensitySamplerBound, McDensityVolume, McFluidState,
    McHeightmap, McHeightmapTypes, McInterpolatedSampler, McMutableBlockPos, McPerlinNoise,
    McSamplerContext, McScopedDensityBuffer, McSmearedPerlinNoise, McWorldGenRegion,
};
use crate::bindings::mc_worldgen::{
    McAquifer, McBlocks, McDensityFunction, McDensitySamplerSet, McHolder,
    McNoiseBasedChunkGenerator, McNoiseChunk, McNoiseGeneratorSettings, McNoiseRouter,
    McSharedConstants,
};
use crate::bindings::mixin::{
    At, AtTarget, CallbackInfo, CallbackInfoReturnable, Inject, Mc26DensityBuffer,
    Mc26DensityVolume, Mc26SamplerContext, Mixin, Redirect, Unique,
};
use crate::config::CremaConfig;
use crate::modules::{aquifer, beardifier, biome, biome_point, density_vm, noise};
use crate::package::*;

#[mocha_class(pkg!("mixin/mc26/AquiferMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.Aquifer$NoiseBasedAquifer"],
})]
pub struct Mc26AquiferMixin;

#[mocha_class_impl]
impl Mc26AquiferMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["maxSurfaceLevel(IIII)I"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_max_surface_level(
        &self,
        x0: i32,
        z0: i32,
        x1: i32,
        z1: i32,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            let value: i32 = aquifer::aquifer_max_surface_level(self, x0, z0, x1, z1);
            if value != -2147483648 {
                let boxed: JavaInteger = JavaInteger::value_of(value);
                CallbackInfoReturnable::set_return_value(cir, boxed);
            }
        }
    }
}

#[mocha_class(pkg!("engine/JvmAquiferFill"))]
pub struct JvmAquiferFill;

#[mocha_class_impl]
impl JvmAquiferFill {
    /// Replays the vanilla `doFill` write loop from a buffer of substance codes.
    ///
    /// Code layout: low two bits select `defaultBlock`/`air`/`water`/`lava`,
    /// bit 2 carries `shouldScheduleFluidUpdate`. Palette IDs are resolved once
    /// per section, then every block is written directly to `BitStorage`;
    /// section counts are recomputed once per touched section. Heightmap and
    /// post-processing updates keep the vanilla column-major top-down order.
    pub fn fill(
        chunk: McChunkAccess,
        values: Array<f32>,
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
        default_block: McBlockState,
    ) -> bool {
        if size_x <= 0 || size_y <= 0 || size_z <= 0 {
            return false;
        }
        let ocean: McHeightmap = McChunkAccess::get_or_create_heightmap_unprimed(
            chunk,
            McHeightmapTypes::ocean_floor_wg(),
        );
        let surface: McHeightmap = McChunkAccess::get_or_create_heightmap_unprimed(
            chunk,
            McHeightmapTypes::world_surface_wg(),
        );
        if ocean == JvmObject::null() || surface == JvmObject::null() {
            return false;
        }
        let air: McBlockState = McBlock::default_block_state(McBlocks::air());
        let water: McBlockState = McBlock::default_block_state(McBlocks::water());
        let lava: McBlockState = McBlock::default_block_state(McBlocks::lava());
        let default_is_air: bool = default_block == air;
        let default_has_fluid: bool =
            !McFluidState::is_empty(McBlockState::get_fluid_state(default_block));
        let water_has_fluid: bool = !McFluidState::is_empty(McBlockState::get_fluid_state(water));
        let lava_has_fluid: bool = !McFluidState::is_empty(McBlockState::get_fluid_state(lava));
        let filled: bool = aquifer::fill_blocks_native(
            chunk,
            values,
            min_x,
            min_y,
            min_z,
            size_x,
            size_y,
            size_z,
            default_block,
        );
        if !filled {
            return false;
        }

        let mut pos: McMutableBlockPos = McMutableBlockPos::new();
        let mut iz: i32 = 0;
        while iz < size_z {
            let z: i32 = min_z + iz;
            let local_z: i32 = z & 15;
            let mut ix: i32 = 0;
            while ix < size_x {
                let x: i32 = min_x + ix;
                let local_x: i32 = x & 15;
                let column_base: i32 = (iz * size_x + ix) * size_y;
                let mut limits_ready: bool = false;
                let mut ocean_limit: i32 = 0;
                let mut surface_limit: i32 = 0;
                let mut iy: i32 = size_y - 1;
                while iy >= 0 {
                    let y: i32 = min_y + iy;
                    let index: i32 = column_base + iy;
                    let code: i32 = values[index] as i32;
                    let kind: i32 = code & 3;
                    if kind != 1 {
                        let mut state: McBlockState = default_block;
                        let mut has_fluid: bool = default_has_fluid;
                        if kind == 2 {
                            state = water;
                            has_fluid = water_has_fluid;
                        } else if kind == 3 {
                            state = lava;
                            has_fluid = lava_has_fluid;
                        }
                        if !(kind == 0 && default_is_air) {
                            if !limits_ready {
                                ocean_limit =
                                    McHeightmap::get_first_available(ocean, local_x, local_z) - 2;
                                surface_limit =
                                    McHeightmap::get_first_available(surface, local_x, local_z) - 2;
                                limits_ready = true;
                            }
                            if y > ocean_limit
                                && McHeightmap::update(ocean, local_x, y, local_z, state)
                            {
                                ocean_limit =
                                    McHeightmap::get_first_available(ocean, local_x, local_z) - 2;
                            }
                            if y > surface_limit
                                && McHeightmap::update(surface, local_x, y, local_z, state)
                            {
                                surface_limit =
                                    McHeightmap::get_first_available(surface, local_x, local_z) - 2;
                            }
                            if (code & 4) != 0 && has_fluid {
                                McMutableBlockPos::set(pos, x, y, z);
                                McChunkAccess::mark_pos_for_postprocessing(chunk, pos);
                            }
                        }
                    }
                    iy = iy - 1;
                }
                ix = ix + 1;
            }
            iz = iz + 1;
        }
        true
    }
}

/// Replaces the `doFill` density/aquifer loop while keeping the vanilla
/// `debugPreliminarySurfaceLevel` behavior out of the fast path.
#[mocha_class(pkg!("mixin/mc26/AquiferFillMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator"],
})]
pub struct Mc26AquiferFillMixin;

#[mocha_class_impl]
impl Mc26AquiferFillMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["doFill(Lnet/minecraft/world/level/levelgen/NoiseChunk;Lnet/minecraft/world/level/chunk/ChunkAccess;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_fill_aquifer(
        &self,
        noise_chunk: McNoiseChunk,
        chunk: McChunkAccess,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled()
            && CremaConfig::noise_enabled()
            && !McSharedConstants::debug_aquifers()
            && !McSharedConstants::debug_disable_fluid_generation()
        {
            let volume: McDensityVolume = McNoiseChunk::volume(noise_chunk);
            if McDensityVolume::get_step_x(volume) == 1
                && McDensityVolume::get_step_y(volume) == 1
                && McDensityVolume::get_step_z(volume) == 1
            {
                let holder: McHolder = McNoiseBasedChunkGenerator::settings(self);
                let settings: McNoiseGeneratorSettings = McHolder::value(holder);
                let router: McNoiseRouter = McNoiseGeneratorSettings::noise_router(settings);
                let final_density: McDensityFunction = McNoiseRouter::final_density(router);
                let samplers: McDensitySamplerSet = McNoiseChunk::caching_samplers(noise_chunk);
                let bound: McDensitySamplerBound =
                    McDensitySamplerSet::get(samplers, final_density);
                if bound != JvmObject::null() {
                    let scoped: McScopedDensityBuffer =
                        McDensitySamplerBound::sample_volume_scoped(bound, volume);
                    if scoped != JvmObject::null() {
                        let values: Array<f32> = McDensityBuffer::crema_values(scoped);
                        let aquifer_obj: McAquifer = McNoiseChunk::aquifer(noise_chunk);
                        let min_x: i32 = McDensityVolume::get_min_x(volume);
                        let min_y: i32 = McDensityVolume::get_min_y(volume);
                        let min_z: i32 = McDensityVolume::get_min_z(volume);
                        let size_x: i32 = McDensityVolume::get_size_x(volume);
                        let size_y: i32 = McDensityVolume::get_size_y(volume);
                        let size_z: i32 = McDensityVolume::get_size_z(volume);
                        let result: i32 = aquifer::aquifer_compute_substance_batch(
                            aquifer_obj,
                            min_x,
                            min_y,
                            min_z,
                            size_x,
                            size_y,
                            size_z,
                            values,
                        );
                        if result == 0 {
                            let default_block: McBlockState =
                                McNoiseGeneratorSettings::default_block(settings);
                            let filled: bool = JvmAquiferFill::fill(
                                chunk,
                                values,
                                min_x,
                                min_y,
                                min_z,
                                size_x,
                                size_y,
                                size_z,
                                default_block,
                            );
                            McScopedDensityBuffer::close(scoped);
                            if filled {
                                CallbackInfo::cancel(ci);
                            }
                        } else {
                            McScopedDensityBuffer::close(scoped);
                        }
                    }
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/DensityBufferMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.DensityBuffer"],
})]
pub struct Mc26DensityBufferMixin;

#[mocha_class_impl]
impl Mc26DensityBufferMixin {
    pub fn new() -> Self {
        Self
    }

    #[rename("crema$values")]
    pub fn crema_values(&self) -> Array<f32> {
        McDensityBuffer::values(self)
    }
}

#[mocha_class(pkg!("mixin/mc26/DensityDagMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.DensitySampler$Bound"],
})]
pub struct Mc26DensityDagMixin;

#[mocha_class_impl]
impl Mc26DensityDagMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["sampleVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_eval_density_dag(
        &self,
        buffer: Mc26DensityBuffer,
        volume: Mc26DensityVolume,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::noise_enabled() {
                let sampler: McDensitySampler = McDensitySamplerBound::sampler(self);
                let id_hash: i32 = JavaSystem::identity_hash_code(sampler);
                let bound_hash: i32 = JavaSystem::identity_hash_code(self);
                let size_x: i32 = McDensityVolume::get_size_x(volume);
                let size_y: i32 = McDensityVolume::get_size_y(volume);
                let size_z: i32 = McDensityVolume::get_size_z(volume);
                let values: Array<f32> = McDensityBuffer::crema_values(buffer);
                let min_x: i32 = McDensityVolume::get_min_x(volume);
                let min_y: i32 = McDensityVolume::get_min_y(volume);
                let min_z: i32 = McDensityVolume::get_min_z(volume);
                let step_x: i32 = McDensityVolume::get_step_x(volume);
                let step_y: i32 = McDensityVolume::get_step_y(volume);
                let step_z: i32 = McDensityVolume::get_step_z(volume);
                let result: i32 = density_vm::eval_density_dag_raw_by_hash(
                    id_hash, values, size_x, size_y, size_z, min_x, min_y, min_z, step_x, step_y,
                    step_z,
                );
                if result == 0 {
                    CallbackInfo::cancel(ci);
                } else if result == -1 {
                    let slot: i32 =
                        density_vm::register_density_dag_object(sampler, size_x, size_y, size_z);
                    if slot >= 0 {
                        if density_vm::eval_density_dag_raw(
                            slot, values, size_x, size_y, size_z, min_x, min_y, min_z, step_x,
                            step_y, step_z,
                        ) {
                            CallbackInfo::cancel(ci);
                        }
                    } else if slot == -3 {
                        if density_vm::eval_bound_density_dag_args(
                            self, bound_hash, values, size_x, size_y, size_z, min_x, min_y, min_z,
                            step_x, step_y, step_z,
                        ) {
                            CallbackInfo::cancel(ci);
                        }
                    }
                } else if result == -3 {
                    if density_vm::eval_bound_density_dag_args(
                        self, bound_hash, values, size_x, size_y, size_z, min_x, min_y, min_z,
                        step_x, step_y, step_z,
                    ) {
                        CallbackInfo::cancel(ci);
                    }
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/DensitySamplerPointMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.DensitySampler$Bound"],
})]
pub struct Mc26DensitySamplerPointMixin;

#[mocha_class_impl]
impl Mc26DensitySamplerPointMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Redirect {
        method: &["sampleValue(III)F"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;sampleValue(Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;III)F",
        }],
        require: 0,
    })]
    pub fn crema_sample_value(
        &self,
        sampler: McDensitySampler,
        context: McSamplerContext,
        x: i32,
        y: i32,
        z: i32,
    ) -> f32 {
        if CremaConfig::master_enabled() {
            if CremaConfig::noise_enabled() {
                let value: f32 = density_vm::eval_density_sampler_point(sampler, context, x, y, z);
                if value == value {
                    return value;
                }
            }
        }
        McDensitySampler::sample_value(sampler, context, x, y, z)
    }
}

#[mocha_class(pkg!("mixin/mc26/BeardifierMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.Beardifier"],
})]
pub struct Mc26BeardifierMixin;

#[mocha_class_impl]
impl Mc26BeardifierMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["sampleVolume(Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_sample_beardifier_volume(
        &self,
        _context: Mc26SamplerContext,
        buffer: Mc26DensityBuffer,
        volume: Mc26DensityVolume,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::noise_enabled() {
                if beardifier::sample_beardifier_volume_object(self, buffer, volume) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/NoiseStackMixin"))]
#[annotate(Mixin {
    targets: &[
        "net.minecraft.world.level.levelgen.synth.NoiseStack",
        "net.minecraft.world.level.levelgen.synth.NoiseStack$Perlin",
        "net.minecraft.world.level.levelgen.synth.NoiseStack$SmearedPerlin",
    ],
})]
pub struct Mc26NoiseStackMixin;

#[mocha_class_impl]
impl Mc26NoiseStackMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_add_stack_to_volume(
        &self,
        buf: Mc26DensityBuffer,
        vol: Mc26DensityVolume,
        xz_scale: f64,
        y_scale: f64,
        amplitude: f32,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::noise_enabled() {
                if noise::add_noise_stack_to_volume_object(
                    self, buf, vol, xz_scale, y_scale, amplitude,
                ) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/SmearedPerlinNoiseMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.synth.SmearedPerlinNoise"]
})]
pub struct Mc26SmearedNoiseMixin;

#[mocha_class_impl]
impl Mc26SmearedNoiseMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_add_smeared_to_volume(
        &self,
        buf: Mc26DensityBuffer,
        vol: Mc26DensityVolume,
        xz_scale: f64,
        y_scale: f64,
        amplitude: f32,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::noise_enabled() {
                if noise::add_smeared_perlin_to_volume_raw(
                    McPerlinNoise::perms(self),
                    McPerlinNoise::offset_x(self),
                    McPerlinNoise::offset_y(self),
                    McPerlinNoise::offset_z(self),
                    McSmearedPerlinNoise::fudge_y_scale(self),
                    McDensityBuffer::crema_values(buf),
                    McDensityVolume::get_size_x(vol),
                    McDensityVolume::get_size_y(vol),
                    McDensityVolume::get_size_z(vol),
                    McDensityVolume::get_min_x(vol),
                    McDensityVolume::get_min_y(vol),
                    McDensityVolume::get_min_z(vol),
                    McDensityVolume::get_step_x(vol),
                    McDensityVolume::get_step_y(vol),
                    McDensityVolume::get_step_z(vol),
                    xz_scale,
                    y_scale,
                    amplitude,
                ) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/NoiseMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.synth.PerlinNoise"]
})]
pub struct Mc26NoiseMixin;

#[mocha_class_impl]
impl Mc26NoiseMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_add_to_volume(
        &self,
        buf: Mc26DensityBuffer,
        vol: Mc26DensityVolume,
        xz_scale: f64,
        y_scale: f64,
        amplitude: f32,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::noise_enabled() {
                if noise::add_perlin_to_volume_raw(
                    McPerlinNoise::perms(self),
                    McPerlinNoise::offset_x(self),
                    McPerlinNoise::offset_y(self),
                    McPerlinNoise::offset_z(self),
                    McDensityBuffer::crema_values(buf),
                    McDensityVolume::get_size_x(vol),
                    McDensityVolume::get_size_y(vol),
                    McDensityVolume::get_size_z(vol),
                    McDensityVolume::get_min_x(vol),
                    McDensityVolume::get_min_y(vol),
                    McDensityVolume::get_min_z(vol),
                    McDensityVolume::get_step_x(vol),
                    McDensityVolume::get_step_y(vol),
                    McDensityVolume::get_step_z(vol),
                    xz_scale,
                    y_scale,
                    amplitude,
                ) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/InterpolatedSamplerMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.op.InterpolatedFunction$Sampler"],
})]
pub struct Mc26InterpolatedSamplerMixin;

#[mocha_class_impl]
impl Mc26InterpolatedSamplerMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["sampleWithBlockStep(Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_sample_with_block_step(
        &self,
        s_ctx: Mc26SamplerContext,
        buf: Mc26DensityBuffer,
        vol: Mc26DensityVolume,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::noise_enabled() {
                let cell_xz: i32 = McInterpolatedSampler::get_cell_size_xz(self);
                let cell_y: i32 = McInterpolatedSampler::get_cell_size_y(self);
                let d_sx: i32 = McDensityVolume::get_size_x(vol);
                let d_sy: i32 = McDensityVolume::get_size_y(vol);
                let d_sz: i32 = McDensityVolume::get_size_z(vol);
                if cell_xz > 0 && cell_y > 0 && d_sx > 0 && d_sy > 0 && d_sz > 0 {
                    let d_min_x: i32 = McDensityVolume::get_min_x(vol);
                    let d_min_y: i32 = McDensityVolume::get_min_y(vol);
                    let d_min_z: i32 = McDensityVolume::get_min_z(vol);
                    let max_x: i32 = d_min_x + d_sx - 1;
                    let max_y: i32 = d_min_y + d_sy - 1;
                    let max_z: i32 = d_min_z + d_sz - 1;
                    let min_cx: i32 = JavaMath::floor_div(d_min_x, cell_xz);
                    let min_cy: i32 = JavaMath::floor_div(d_min_y, cell_y);
                    let min_cz: i32 = JavaMath::floor_div(d_min_z, cell_xz);
                    let max_cx: i32 = JavaMath::floor_div(max_x, cell_xz);
                    let max_cy: i32 = JavaMath::floor_div(max_y, cell_y);
                    let max_cz: i32 = JavaMath::floor_div(max_z, cell_xz);
                    let mut c_sx: i32 = max_cx - min_cx + 1;
                    if JavaMath::floor_mod(max_x, cell_xz) != 0 {
                        c_sx = c_sx + 1;
                    }
                    let mut c_sy: i32 = max_cy - min_cy + 1;
                    if JavaMath::floor_mod(max_y, cell_y) != 0 {
                        c_sy = c_sy + 1;
                    }
                    let mut c_sz: i32 = max_cz - min_cz + 1;
                    if JavaMath::floor_mod(max_z, cell_xz) != 0 {
                        c_sz = c_sz + 1;
                    }
                    let c_min_x: i32 = min_cx * cell_xz;
                    let c_min_y: i32 = min_cy * cell_y;
                    let c_min_z: i32 = min_cz * cell_xz;

                    let coarse_vol: McDensityVolume = McDensityVolume::new(
                        c_sx, c_sy, c_sz, c_min_x, c_min_y, c_min_z, cell_xz, cell_y, cell_xz,
                    );
                    let coarse_buf: McScopedDensityBuffer =
                        McSamplerContext::acquire_buffer(s_ctx, coarse_vol);
                    if coarse_buf != JvmObject::null() {
                        let input: McDensitySampler = McInterpolatedSampler::get_input(self);
                        McDensitySampler::sample_volume(input, s_ctx, coarse_buf, coarse_vol);
                        let ok: bool = noise::trilinear_interpolate_raw(
                            McDensityBuffer::crema_values(coarse_buf),
                            c_sx,
                            c_sy,
                            c_sz,
                            c_min_x,
                            c_min_y,
                            c_min_z,
                            McDensityBuffer::crema_values(buf),
                            d_sx,
                            d_sy,
                            d_sz,
                            d_min_x,
                            d_min_y,
                            d_min_z,
                            cell_xz,
                            cell_y,
                        );
                        McScopedDensityBuffer::close(coarse_buf);
                        if ok {
                            CallbackInfo::cancel(ci);
                        }
                    }
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/MultiNoiseBiomeSourceMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.biome.MultiNoiseBiomeSource"]
})]
pub struct Mc26BiomeSourceMixin;

#[mocha_class_impl]
impl Mc26BiomeSourceMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["createResolver(Lnet/minecraft/world/level/biome/Climate$Sampler;)Lnet/minecraft/world/level/biome/BiomeResolver;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_create_point_resolver(
        &self,
        sampler: McClimateSampler,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::biome_enabled() {
                let resolver: JvmObject =
                    biome_point::create_point_biome_resolver_object(self, sampler);
                if resolver != JvmObject::null() {
                    CallbackInfoReturnable::set_return_value(cir, resolver);
                }
            }
        }
    }

    #[annotate(Inject {
        method: &["createResolverForChunk(Lnet/minecraft/world/level/biome/Climate$Sampler;IIIIII)Lnet/minecraft/world/level/biome/BiomeResolver;"],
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
        if CremaConfig::master_enabled() {
            if CremaConfig::biome_enabled() {
                let resolver: JvmObject = biome::create_chunk_biome_resolver_object(
                    self, sampler, min_x, min_y, min_z, size_x, size_y, size_z,
                );
                if resolver != JvmObject::null() {
                    CallbackInfoReturnable::set_return_value(cir, resolver);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/BiomeManagerMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.biome.BiomeManager"]
})]
pub struct Mc26BiomeManagerMixin {
    #[annotate(Unique)]
    #[rename("crema$biomeCache")]
    biome_cache: JvmObject,
}

#[mocha_class_impl]
impl Mc26BiomeManagerMixin {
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
            let mut resolver: JvmObject = McBiomeManager::noise_biome_source(self);
            if resolver.is_instance::<McWorldGenRegion>() {
                let region: McWorldGenRegion = resolver.cast::<McWorldGenRegion>();
                resolver = McWorldGenRegion::uncached_biome_resolver(region);
            }
            if !resolver.is_instance::<biome::PointBiomeResolver>() {
                return;
            }
            self.biome_cache = biome::BiomeQuartCache::create();
            let cache: biome::BiomeQuartCache = self.biome_cache.cast::<biome::BiomeQuartCache>();
            let seed: i64 = McBiomeManager::biome_zoom_seed(self);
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
            target: "Lnet/minecraft/world/level/biome/BiomeResolver;getNoiseBiome(III)Lnet/minecraft/core/Holder;",
        }],
        require: 0,
    })]
    pub fn crema_get_noise_biome(
        &self,
        resolver: McBiomeResolver,
        x: i32,
        y: i32,
        z: i32,
    ) -> McHolder {
        if self.biome_cache != JvmObject::null() {
            let cache: biome::BiomeQuartCache = self.biome_cache.cast::<biome::BiomeQuartCache>();
            return cache.resolve(resolver, x, y, z);
        }
        McBiomeResolver::get_noise_biome(resolver, x, y, z)
    }
}

#[mocha_class(pkg!("mixin/mc26/WorldGenRegionMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.server.level.WorldGenRegion"]
})]
pub struct Mc26WorldGenRegionMixin;

#[mocha_class_impl]
impl Mc26WorldGenRegionMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Unique)]
    #[rename("crema$uncachedBiomeResolver")]
    pub fn crema_uncached_biome_resolver(&self) -> McBiomeResolver {
        McWorldGenRegion::uncached_biome_resolver_field(self)
    }
}
