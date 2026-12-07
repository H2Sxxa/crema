//! Version-partitioned declarative SpongePowered Mixin classes.
//!
//! Every Mixin lives under an explicit version/mapping subpackage gated by
//! `dev.crema.core.CremaMixinPlugin` (`IMixinConfigPlugin`):
//! - `dev.crema.mixin.intermediary.*` — Fabric 1.20.x–1.21.x (Intermediary)
//! - `dev.crema.mixin.mojmap121.*`    — NeoForge 1.21.x (Mojmap + `GuiGraphics`)
//! - `dev.crema.mixin.mc26.*`         — MC 26.x+ (Unobfuscated Mojmap + `GuiGraphicsExtractor`)

use mocha_jvm::mocha_class;

// ===========================================================================
// 1. Fabric 1.20.x–1.21.x (Intermediary): `dev.crema.mixin.intermediary.*`
// ===========================================================================

#[mocha_class(crate::package::MIXIN_INTERMEDIARY_BITSTORAGE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_3508"] })]
pub mod intermediary_bitstorage_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["method_39892([I)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_unpack_bit_storage(
        &self,
        out: mocha_jvm::Array<i32>,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::unpack_packed_array_object(self, out) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_INTERMEDIARY_COMPRESSION)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_2532"] })]
pub mod intermediary_compression_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_encode_packet(
        &self,
        _ctx: crate::bindings::mixin::NettyChannelHandlerContext,
        msg: crate::bindings::mixin::NettyByteBuf,
        out: crate::bindings::mixin::NettyByteBuf,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                if crate::modules::compression::encode_netty_packet(self, msg, out) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_INTERMEDIARY_HUD_OVERLAY)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_329"] })]
pub mod intermediary_hud_overlay_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["method_1753(Lnet/minecraft/class_332;Lnet/minecraft/class_9779;)V"],
        at: vec![crate::bindings::mixin::At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_render_hud(
        &self,
        graphics: crate::bindings::mc_gui::FabricDrawContext,
        _tick_counter: crate::bindings::mc_gui::FabricRenderTickCounter,
        _ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::hud_overlay_enabled() {
                crate::config_screen::on_hud_render(graphics, 0);
            }
        }
    }
}

// ===========================================================================
// 2. NeoForge 1.21.x (Mojmap + GuiGraphics): `dev.crema.mixin.mojmap121.*`
// ===========================================================================

#[mocha_class(crate::package::MIXIN_MOJMAP121_BITSTORAGE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mojmap121_bitstorage_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["unpack([I)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_unpack_bit_storage(
        &self,
        out: mocha_jvm::Array<i32>,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::unpack_bit_storage_raw(
                    crate::bindings::mc::McSimpleBitStorage::get_raw(self),
                    crate::bindings::mc::McSimpleBitStorage::get_bits(self),
                    crate::bindings::mc::McSimpleBitStorage::get_size(self),
                    out,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MOJMAP121_PALETTED_COUNT)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mojmap121_paletted_count_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["count(Lnet/minecraft/world/level/chunk/PalettedContainer$CountConsumer;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_count_paletted(
        &self,
        consumer: crate::bindings::mixin::MojmapCountConsumer,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::count_paletted_container_object(self, consumer) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MOJMAP121_PALETTED_REENCODE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mojmap121_paletted_reencode_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["reencodeContents(Lnet/minecraft/util/BitStorage;Lnet/minecraft/world/level/chunk/Palette;Lnet/minecraft/world/level/chunk/Palette;)[I"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_reencode_contents(
        storage: crate::bindings::mixin::MojmapBitStorage,
        old_palette: crate::bindings::mixin::MojmapPalette,
        new_palette: crate::bindings::mixin::MojmapPalette,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                let remapped: mocha_jvm::Object =
                    crate::modules::bitstorage::reencode_paletted_contents_object(
                        storage,
                        old_palette,
                        new_palette,
                    );
                if remapped != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        remapped,
                    );
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MOJMAP121_COMPRESSION)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mojmap121_compression_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_encode_packet(
        &self,
        _ctx: crate::bindings::mixin::NettyChannelHandlerContext,
        msg: crate::bindings::mixin::NettyByteBuf,
        out: crate::bindings::mixin::NettyByteBuf,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                if crate::modules::compression::encode_netty_packet(self, msg, out) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MOJMAP121_REGION_DECOMPRESS)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mojmap121_region_decompress_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/InputStream;)Ljava/io/InputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_input(
        &self,
        raw_in: crate::bindings::mixin::JavaInputStream,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                let fast_stream: mocha_jvm::Object =
                    crate::modules::compression::decompress_region_input_stream(self, raw_in);
                if fast_stream != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        fast_stream,
                    );
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MOJMAP121_LIGHT_SCAN)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.ChunkAccess"] })]
pub mod mojmap121_light_scan_mixin {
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

#[mocha_class(crate::package::MIXIN_MOJMAP121_VIS_GRAPH)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.client.renderer.chunk.VisGraph"] })]
pub mod mojmap121_vis_graph_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["resolve()Lnet/minecraft/client/renderer/chunk/VisibilitySet;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_resolve_vis_graph(
        &self,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::meshing_enabled() {
                let result: mocha_jvm::Object =
                    crate::modules::meshing::resolve_vis_graph_object(self);
                if result != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MOJMAP121_HUD_OVERLAY)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.client.gui.Gui"] })]
pub mod mojmap121_hud_overlay_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["render(Lnet/minecraft/client/gui/GuiGraphics;Lnet/minecraft/client/DeltaTracker;)V"],
        at: vec![crate::bindings::mixin::At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_render_hud(
        &self,
        graphics: crate::bindings::mc_gui::MojmapGuiGraphics,
        _delta: crate::bindings::mc_gui::MojmapDeltaTracker,
        _ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::hud_overlay_enabled() {
                crate::config_screen::on_hud_render(graphics, 1);
            }
        }
    }
}

// ===========================================================================
// 3. Minecraft 26.x+ (Unobfuscated + GuiGraphicsExtractor): `dev.crema.mixin.mc26.*`
// ===========================================================================

#[mocha_class(crate::package::MIXIN_MC26_BITSTORAGE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mc26_bitstorage_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["unpack([I)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_unpack_bit_storage(
        &self,
        out: mocha_jvm::Array<i32>,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::unpack_bit_storage_raw(
                    crate::bindings::mc::McSimpleBitStorage::get_raw(self),
                    crate::bindings::mc::McSimpleBitStorage::get_bits(self),
                    crate::bindings::mc::McSimpleBitStorage::get_size(self),
                    out,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_COMPRESSION)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mc26_compression_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_encode_packet(
        &self,
        _ctx: crate::bindings::mixin::NettyChannelHandlerContext,
        msg: crate::bindings::mixin::NettyByteBuf,
        out: crate::bindings::mixin::NettyByteBuf,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                if crate::modules::compression::encode_netty_packet(self, msg, out) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_REGION_DECOMPRESS)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_decompress_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/InputStream;)Ljava/io/InputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_input(
        &self,
        raw_in: crate::bindings::mixin::JavaInputStream,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                let fast_stream: mocha_jvm::Object =
                    crate::modules::compression::decompress_region_input_stream(self, raw_in);
                if fast_stream != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        fast_stream,
                    );
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_REGION_COMPRESS)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_compress_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/OutputStream;)Ljava/io/OutputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_output(
        &self,
        raw_out: crate::bindings::mixin::JavaOutputStream,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                let fast_stream: mocha_jvm::Object =
                    crate::modules::compression::compress_region_output_stream(self, raw_out);
                if fast_stream != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        fast_stream,
                    );
                }
            }
        }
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
                if crate::modules::noise::add_smeared_perlin_to_volume_object(
                    self, buf, vol, xz_scale, y_scale, amplitude,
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
                if crate::modules::noise::add_perlin_to_volume_object(
                    self, buf, vol, xz_scale, y_scale, amplitude,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_PALETTED_COUNT)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mc26_paletted_count_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["count(Lnet/minecraft/world/level/chunk/PalettedContainer$CountConsumer;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_count_paletted(
        &self,
        consumer: crate::bindings::mixin::MojmapCountConsumer,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::count_paletted_container_object(self, consumer) {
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

#[mocha_class(crate::package::MIXIN_MC26_PALETTED_REENCODE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mc26_paletted_reencode_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["reencodeContents(Lnet/minecraft/util/BitStorage;Lnet/minecraft/world/level/chunk/Palette;Lnet/minecraft/world/level/chunk/Palette;)[I"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_reencode_contents(
        storage: crate::bindings::mixin::MojmapBitStorage,
        old_palette: crate::bindings::mixin::MojmapPalette,
        new_palette: crate::bindings::mixin::MojmapPalette,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                let remapped: mocha_jvm::Object =
                    crate::modules::bitstorage::reencode_paletted_contents_object(
                        storage,
                        old_palette,
                        new_palette,
                    );
                if remapped != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        remapped,
                    );
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_HEIGHTMAP_PRIME)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.levelgen.Heightmap"],
})]
pub mod mc26_heightmap_prime_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["primeHeightmaps(Lnet/minecraft/world/level/chunk/ChunkAccess;Ljava/util/Set;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_prime_heightmaps(
        chunk: crate::bindings::mc::McChunkAccess,
        types: crate::bindings::mixin::JavaSet,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::prime_heightmaps_object(chunk, types) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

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

#[mocha_class(crate::package::MIXIN_MC26_ENTITY_COLLISION)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.entity.EntitySection"] })]
pub mod mc26_entity_collision_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["getEntities(Lnet/minecraft/world/phys/AABB;Lnet/minecraft/util/AbortableIterationConsumer;)Lnet/minecraft/util/Continuation;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_filter_entity_section(
        &self,
        aabb: crate::bindings::mixin::MojmapAabb,
        consumer: crate::bindings::mixin::MojmapAbortableConsumer,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::collision_enabled() {
                let result: mocha_jvm::Object =
                    crate::modules::collision::filter_entity_section_aabb_object(
                        self, aabb, consumer,
                    );
                if result != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_VIS_GRAPH)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.client.renderer.chunk.VisGraph"] })]
pub mod mc26_vis_graph_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["resolve()Lnet/minecraft/client/renderer/chunk/VisibilitySet;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_resolve_vis_graph(
        &self,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::meshing_enabled() {
                let result: mocha_jvm::Object =
                    crate::modules::meshing::resolve_vis_graph_object(self);
                if result != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_HUD_OVERLAY)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.client.gui.Hud"] })]
pub mod mc26_hud_overlay_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["extractRenderState(Lnet/minecraft/client/gui/GuiGraphicsExtractor;Lnet/minecraft/client/DeltaTracker;)V"],
        at: vec![crate::bindings::mixin::At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_render_hud_26(
        &self,
        graphics: crate::bindings::mc_gui::Mc26GuiGraphicsExtractor,
        _delta: crate::bindings::mc_gui::MojmapDeltaTracker,
        _ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::hud_overlay_enabled() {
                crate::config_screen::on_hud_render(graphics, 2);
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

#[mocha_class(crate::package::MIXIN_MC26_REDSTONE_WIRE)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.redstone.DefaultRedstoneWireEvaluator"]
})]
pub mod mc26_redstone_wire_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["updatePowerStrength(Lnet/minecraft/world/level/Level;Lnet/minecraft/core/BlockPos;Lnet/minecraft/world/level/block/state/BlockState;Lnet/minecraft/world/level/redstone/Orientation;Z)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_update_power_strength(
        &self,
        level: crate::bindings::mc::McLevel,
        pos: crate::bindings::mc::McBlockPos,
        state: crate::bindings::mc::McBlockState,
        _orientation: crate::bindings::mixin::McRedstoneOrientation,
        _added: bool,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::redstone_enabled() {
                if crate::modules::redstone::update_wire_power_object(self, level, pos, state) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_SECTION_COMPILER)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.client.renderer.chunk.SectionCompiler"]
})]
pub mod mc26_section_compiler_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["compile(Lnet/minecraft/core/SectionPos;Lnet/minecraft/client/renderer/chunk/RenderSectionRegion;Lcom/mojang/blaze3d/vertex/VertexSorting;Lnet/minecraft/client/renderer/SectionBufferBuilderPack;)Lnet/minecraft/client/renderer/chunk/SectionCompiler$Results;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_compile_section(
        &self,
        _section_pos: crate::bindings::mc::McSectionPos,
        region: crate::bindings::mc::McRenderSectionRegion,
        _sorting: crate::bindings::mixin::McVertexSorting,
        _pack: crate::bindings::mixin::McSectionBufferBuilderPack,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::meshing_enabled() {
                let result: mocha_jvm::Object =
                    crate::modules::meshing::try_fast_compile_section_object(region);
                if result != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(cir, result);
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

#[mocha_class(crate::package::MIXIN_MC26_MODEL_PART)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.client.model.geom.ModelPart"]
})]
pub mod mc26_model_part_compile_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["compile(Lcom/mojang/blaze3d/vertex/PoseStack$Pose;Lcom/mojang/blaze3d/vertex/VertexConsumer;III)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_compile_model_part(
        &self,
        pose: crate::bindings::mixin::McPoseStackPose,
        consumer: crate::bindings::mixin::McVertexConsumer,
        light: i32,
        overlay: i32,
        color: i32,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::meshing_enabled() {
                if crate::modules::render::compile_model_part_object(
                    self, pose, consumer, light, overlay, color,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}
