//! MC 26.x terrain worldgen & noise Mixins (DensityBuffer, DensityDAG, NoiseStack, Noise, Interpolated).

use mocha_jvm::mocha_class;

use crate::package::{pkg, root};

#[mocha_class(pkg!("mixin/mc26/AquiferMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.Aquifer$NoiseBasedAquifer"],
})]
pub mod mc26_aquifer_mixin {
    use crate::bindings::jdk::JavaInteger;
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::aquifer;

    pub fn new() {}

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

#[mocha_class(pkg!("mixin/mc26/DensityBufferMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.DensityBuffer"],
})]
pub mod mc26_density_buffer_mixin {
    use crate::bindings::mc::McDensityBuffer;
    use crate::bindings::mixin::Mixin;
    use mocha_jvm::Array;

    pub fn new() {}

    #[rename("crema$values")]
    pub fn crema_values(&self) -> Array<f32> {
        McDensityBuffer::values(self)
    }
}

#[mocha_class(pkg!("mixin/mc26/DensityDagMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.DensitySampler$Bound"],
})]
pub mod mc26_density_dag_mixin {
    use crate::bindings::jdk::JavaSystem;
    use crate::bindings::mc::{
        McDensityBuffer, McDensitySampler, McDensitySamplerBound, McDensityVolume,
    };
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mc26DensityBuffer, Mc26DensityVolume, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::density_vm;
    use mocha_jvm::Array;

    pub fn new() {}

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
pub mod mc26_density_sampler_point_mixin {
    use crate::bindings::mc::{McDensitySampler, McSamplerContext};
    use crate::bindings::mixin::{AtTarget, Mixin, Redirect};
    use crate::config::CremaConfig;
    use crate::modules::density_vm;

    pub fn new() {}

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
pub mod mc26_beardifier_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mc26DensityBuffer, Mc26DensityVolume, Mc26SamplerContext, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::beardifier;

    pub fn new() {}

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
pub mod mc26_noise_stack_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mc26DensityBuffer, Mc26DensityVolume, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::noise;

    pub fn new() {}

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
#[annotate(Mixin { targets: &["net.minecraft.world.level.levelgen.synth.SmearedPerlinNoise"] })]
pub mod mc26_smeared_noise_mixin {
    use crate::bindings::mc::{
        McDensityBuffer, McDensityVolume, McPerlinNoise, McSmearedPerlinNoise,
    };
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mc26DensityBuffer, Mc26DensityVolume, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::noise;

    pub fn new() {}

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
#[annotate(Mixin { targets: &["net.minecraft.world.level.levelgen.synth.PerlinNoise"] })]
pub mod mc26_noise_mixin {
    use crate::bindings::mc::{McDensityBuffer, McDensityVolume, McPerlinNoise};
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mc26DensityBuffer, Mc26DensityVolume, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::noise;

    pub fn new() {}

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
pub mod mc26_interpolated_sampler_mixin {
    use crate::bindings::jdk::JavaMath;
    use crate::bindings::mc::{
        McDensityBuffer, McDensitySampler, McDensityVolume, McInterpolatedSampler,
        McSamplerContext, McScopedDensityBuffer,
    };
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mc26DensityBuffer, Mc26DensityVolume, Mc26SamplerContext, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::noise;

    pub fn new() {}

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

                    let coarse_vol: McDensityVolume = construct(
                        "net/minecraft/world/level/levelgen/densityfunction/DensityVolume",
                        "(IIIIIIIII)V",
                        c_sx,
                        c_sy,
                        c_sz,
                        c_min_x,
                        c_min_y,
                        c_min_z,
                        cell_xz,
                        cell_y,
                        cell_xz,
                    );
                    let coarse_buf: McScopedDensityBuffer =
                        McSamplerContext::acquire_buffer(s_ctx, coarse_vol);
                    if coarse_buf != null {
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
#[annotate(Mixin { targets: &["net.minecraft.world.level.biome.MultiNoiseBiomeSource"] })]
pub mod mc26_biome_source_mixin {
    use crate::bindings::mc::McClimateSampler;
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::biome;
    use mocha_jvm::Object;

    pub fn new() {}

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
                let resolver: Object = biome::create_point_biome_resolver_object(self, sampler);
                if resolver != null {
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
                let resolver: Object = biome::create_chunk_biome_resolver_object(
                    self, sampler, min_x, min_y, min_z, size_x, size_y, size_z,
                );
                if resolver != null {
                    CallbackInfoReturnable::set_return_value(cir, resolver);
                }
            }
        }
    }
}
