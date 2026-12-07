//! MC 26.x terrain worldgen & noise Mixins (DensityDAG, ChunkDoFill, NoiseStack, Interpolated).

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_DENSITY_BUFFER)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.DensityBuffer"],
})]
pub mod mc26_density_buffer_mixin {
    pub fn new() {}

    #[rename("crema$values")]
    pub fn crema_values(&self) -> mocha_jvm::Array<f32> {
        crate::bindings::mc::McDensityBuffer::values(self)
    }
}

#[mocha_class(crate::package::MIXIN_MC26_DENSITY_DAG)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.DensitySampler$Bound"],
})]
pub mod mc26_density_dag_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["sampleVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_eval_density_dag(
        &self,
        buffer: crate::bindings::mixin::Mc26DensityBuffer,
        volume: crate::bindings::mixin::Mc26DensityVolume,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::noise_enabled() {
                if crate::modules::density_vm::eval_bound_density_dag_object(self, buffer, volume) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_CHUNK_DO_FILL)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator"]
})]
pub mod mc26_chunk_do_fill_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["doFill(Lnet/minecraft/world/level/levelgen/NoiseChunk;Lnet/minecraft/world/level/chunk/ChunkAccess;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_do_fill(
        &self,
        noise_chunk: crate::bindings::mc::McNoiseChunk,
        chunk: crate::bindings::mc::McChunkAccess,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::noise_enabled() {
                if crate::modules::chunk_fill::fused_chunk_do_fill_object(self, noise_chunk, chunk) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_NOISE_STACK)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.levelgen.synth.NoiseStack"] })]
pub mod mc26_noise_stack_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_add_stack_to_volume(
        &self,
        buf: crate::bindings::mixin::Mc26DensityBuffer,
        vol: crate::bindings::mixin::Mc26DensityVolume,
        xz_scale: f64,
        y_scale: f64,
        amplitude: f32,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::noise_enabled() {
                if crate::modules::noise::add_noise_stack_to_volume_object(
                    self, buf, vol, xz_scale, y_scale, amplitude,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_SMEARED_NOISE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.levelgen.synth.SmearedPerlinNoise"] })]
pub mod mc26_smeared_noise_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_add_smeared_to_volume(
        &self,
        buf: crate::bindings::mixin::Mc26DensityBuffer,
        vol: crate::bindings::mixin::Mc26DensityVolume,
        xz_scale: f64,
        y_scale: f64,
        amplitude: f32,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::noise_enabled() {
                if crate::modules::noise::add_smeared_perlin_to_volume_raw(
                    crate::bindings::mc::McPerlinNoise::perms(self),
                    crate::bindings::mc::McPerlinNoise::offset_x(self),
                    crate::bindings::mc::McPerlinNoise::offset_y(self),
                    crate::bindings::mc::McPerlinNoise::offset_z(self),
                    crate::bindings::mc::McSmearedPerlinNoise::fudge_y_scale(self),
                    crate::bindings::mc::McDensityBuffer::crema_values(buf),
                    crate::bindings::mc::McDensityVolume::get_size_x(vol),
                    crate::bindings::mc::McDensityVolume::get_size_y(vol),
                    crate::bindings::mc::McDensityVolume::get_size_z(vol),
                    crate::bindings::mc::McDensityVolume::get_min_x(vol),
                    crate::bindings::mc::McDensityVolume::get_min_y(vol),
                    crate::bindings::mc::McDensityVolume::get_min_z(vol),
                    crate::bindings::mc::McDensityVolume::get_step_x(vol),
                    crate::bindings::mc::McDensityVolume::get_step_y(vol),
                    crate::bindings::mc::McDensityVolume::get_step_z(vol),
                    xz_scale,
                    y_scale,
                    amplitude,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_NOISE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.levelgen.synth.PerlinNoise"] })]
pub mod mc26_noise_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_add_to_volume(
        &self,
        buf: crate::bindings::mixin::Mc26DensityBuffer,
        vol: crate::bindings::mixin::Mc26DensityVolume,
        xz_scale: f64,
        y_scale: f64,
        amplitude: f32,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::noise_enabled() {
                if crate::modules::noise::add_perlin_to_volume_raw(
                    crate::bindings::mc::McPerlinNoise::perms(self),
                    crate::bindings::mc::McPerlinNoise::offset_x(self),
                    crate::bindings::mc::McPerlinNoise::offset_y(self),
                    crate::bindings::mc::McPerlinNoise::offset_z(self),
                    crate::bindings::mc::McDensityBuffer::crema_values(buf),
                    crate::bindings::mc::McDensityVolume::get_size_x(vol),
                    crate::bindings::mc::McDensityVolume::get_size_y(vol),
                    crate::bindings::mc::McDensityVolume::get_size_z(vol),
                    crate::bindings::mc::McDensityVolume::get_min_x(vol),
                    crate::bindings::mc::McDensityVolume::get_min_y(vol),
                    crate::bindings::mc::McDensityVolume::get_min_z(vol),
                    crate::bindings::mc::McDensityVolume::get_step_x(vol),
                    crate::bindings::mc::McDensityVolume::get_step_y(vol),
                    crate::bindings::mc::McDensityVolume::get_step_z(vol),
                    xz_scale,
                    y_scale,
                    amplitude,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_INTERPOLATED_SAMPLER)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.levelgen.densityfunction.op.InterpolatedFunction$Sampler"] })]
pub mod mc26_interpolated_sampler_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["sampleWithBlockStep(Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_sample_with_block_step(
        &self,
        s_ctx: crate::bindings::mixin::Mc26SamplerContext,
        buf: crate::bindings::mixin::Mc26DensityBuffer,
        vol: crate::bindings::mixin::Mc26DensityVolume,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::noise_enabled() {
                if crate::modules::noise::interpolate_block_step_object(self, s_ctx, buf, vol) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}
