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
                let sampler: crate::bindings::mc::McDensitySampler =
                    crate::bindings::mc::McDensitySamplerBound::sampler(self);
                let id_hash: i32 = crate::bindings::jdk::JavaSystem::identity_hash_code(sampler);
                let mut slot: i32 = crate::modules::density_vm::get_density_dag_slot_raw(id_hash);
                if slot == -1 {
                    slot = crate::modules::density_vm::register_density_dag_object(sampler);
                }
                if slot >= 0 {
                    if crate::modules::density_vm::eval_density_dag_raw(
                        slot,
                        crate::bindings::mc::McDensityBuffer::crema_values(buffer),
                        crate::bindings::mc::McDensityVolume::get_size_x(volume),
                        crate::bindings::mc::McDensityVolume::get_size_y(volume),
                        crate::bindings::mc::McDensityVolume::get_size_z(volume),
                        crate::bindings::mc::McDensityVolume::get_min_x(volume),
                        crate::bindings::mc::McDensityVolume::get_min_y(volume),
                        crate::bindings::mc::McDensityVolume::get_min_z(volume),
                        crate::bindings::mc::McDensityVolume::get_step_x(volume),
                        crate::bindings::mc::McDensityVolume::get_step_y(volume),
                        crate::bindings::mc::McDensityVolume::get_step_z(volume),
                    ) {
                        crate::bindings::mixin::CallbackInfo::cancel(ci);
                    }
                } else if slot == -3 {
                    if crate::modules::density_vm::eval_bound_density_dag_object(
                        self, buffer, volume,
                    ) {
                        crate::bindings::mixin::CallbackInfo::cancel(ci);
                    }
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
                let cell_xz: i32 = crate::bindings::mc::McInterpolatedSampler::get_cell_size_xz(self);
                let cell_y: i32 = crate::bindings::mc::McInterpolatedSampler::get_cell_size_y(self);
                let d_sx: i32 = crate::bindings::mc::McDensityVolume::get_size_x(vol);
                let d_sy: i32 = crate::bindings::mc::McDensityVolume::get_size_y(vol);
                let d_sz: i32 = crate::bindings::mc::McDensityVolume::get_size_z(vol);
                if cell_xz > 0 {
                    if cell_y > 0 {
                        if d_sx > 0 {
                            if d_sy > 0 {
                                if d_sz > 0 {
                                    let d_min_x: i32 =
                                        crate::bindings::mc::McDensityVolume::get_min_x(vol);
                                    let d_min_y: i32 =
                                        crate::bindings::mc::McDensityVolume::get_min_y(vol);
                                    let d_min_z: i32 =
                                        crate::bindings::mc::McDensityVolume::get_min_z(vol);
                                    let max_x: i32 = d_min_x + d_sx - 1;
                                    let max_y: i32 = d_min_y + d_sy - 1;
                                    let max_z: i32 = d_min_z + d_sz - 1;
                                    let min_cx: i32 =
                                        crate::bindings::jdk::JavaMath::floor_div(d_min_x, cell_xz);
                                    let min_cy: i32 =
                                        crate::bindings::jdk::JavaMath::floor_div(d_min_y, cell_y);
                                    let min_cz: i32 =
                                        crate::bindings::jdk::JavaMath::floor_div(d_min_z, cell_xz);
                                    let max_cx: i32 =
                                        crate::bindings::jdk::JavaMath::floor_div(max_x, cell_xz);
                                    let max_cy: i32 =
                                        crate::bindings::jdk::JavaMath::floor_div(max_y, cell_y);
                                    let max_cz: i32 =
                                        crate::bindings::jdk::JavaMath::floor_div(max_z, cell_xz);
                                    let mut c_sx: i32 = max_cx - min_cx + 1;
                                    if crate::bindings::jdk::JavaMath::floor_mod(max_x, cell_xz) != 0 {
                                        c_sx = c_sx + 1;
                                    }
                                    let mut c_sy: i32 = max_cy - min_cy + 1;
                                    if crate::bindings::jdk::JavaMath::floor_mod(max_y, cell_y) != 0 {
                                        c_sy = c_sy + 1;
                                    }
                                    let mut c_sz: i32 = max_cz - min_cz + 1;
                                    if crate::bindings::jdk::JavaMath::floor_mod(max_z, cell_xz) != 0 {
                                        c_sz = c_sz + 1;
                                    }
                                    let c_min_x: i32 = min_cx * cell_xz;
                                    let c_min_y: i32 = min_cy * cell_y;
                                    let c_min_z: i32 = min_cz * cell_xz;

                                    let coarse_vol: crate::bindings::mc::McDensityVolume =
                                        construct(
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
                                    let coarse_buf: crate::bindings::mc::McScopedDensityBuffer =
                                        crate::bindings::mc::McSamplerContext::acquire_buffer(
                                            s_ctx, coarse_vol,
                                        );
                                    if coarse_buf != null {
                                        let input: crate::bindings::mc::McDensitySampler =
                                            crate::bindings::mc::McInterpolatedSampler::get_input(
                                                self,
                                            );
                                        crate::bindings::mc::McDensitySampler::sample_volume(
                                            input, s_ctx, coarse_buf, coarse_vol,
                                        );
                                        let ok: bool =
                                            crate::modules::noise::trilinear_interpolate_raw(
                                                crate::bindings::mc::McDensityBuffer::crema_values(
                                                    coarse_buf,
                                                ),
                                                c_sx,
                                                c_sy,
                                                c_sz,
                                                c_min_x,
                                                c_min_y,
                                                c_min_z,
                                                crate::bindings::mc::McDensityBuffer::crema_values(
                                                    buf,
                                                ),
                                                d_sx,
                                                d_sy,
                                                d_sz,
                                                d_min_x,
                                                d_min_y,
                                                d_min_z,
                                                cell_xz,
                                                cell_y,
                                            );
                                        crate::bindings::mc::McScopedDensityBuffer::close(
                                            coarse_buf,
                                        );
                                        if ok {
                                            crate::bindings::mixin::CallbackInfo::cancel(ci);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
