//! Version-partitioned declarative SpongePowered Mixin classes.
//!
//! Every Mixin lives under an explicit version/mapping subpackage gated by
//! `dev.crema.core.CremaMixinPlugin` (`IMixinConfigPlugin`):
//! - `dev.crema.mixin.intermediary.*` — Fabric 1.20.x–1.21.x (Intermediary)
//! - `dev.crema.mixin.mojmap121.*`    — NeoForge 1.21.x (Mojmap + `GuiGraphics`)
//! - `dev.crema.mixin.mc26.*`         — MC 26.x+ (Unobfuscated Mojmap + `GuiGraphicsExtractor`)

use mocha_jvm::mocha_jvm_class;

// ===========================================================================
// 1. Fabric 1.20.x–1.21.x (Intermediary): `dev.crema.mixin.intermediary.*`
// ===========================================================================

#[mocha_jvm_class(crate::package::MIXIN_INTERMEDIARY_BITSTORAGE)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_3508"] })]
pub mod intermediary_bitstorage_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["method_39892([I)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_unpackBitStorage(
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

#[mocha_jvm_class(crate::package::MIXIN_INTERMEDIARY_COMPRESSION)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_2532"] })]
pub mod intermediary_compression_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_encodePacket(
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

#[mocha_jvm_class(crate::package::MIXIN_INTERMEDIARY_HUD_OVERLAY)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_329"] })]
pub mod intermediary_hud_overlay_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["method_1753(Lnet/minecraft/class_332;Lnet/minecraft/class_9779;)V"],
        at: vec![crate::bindings::mixin::At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_renderHud(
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

#[mocha_jvm_class(crate::package::MIXIN_MOJMAP121_BITSTORAGE)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mojmap121_bitstorage_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["unpack([I)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_unpackBitStorage(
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

#[mocha_jvm_class(crate::package::MIXIN_MOJMAP121_COMPRESSION)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mojmap121_compression_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_encodePacket(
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

#[mocha_jvm_class(crate::package::MIXIN_MOJMAP121_REGION_DECOMPRESS)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mojmap121_region_decompress_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/InputStream;)Ljava/io/InputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_wrapInput(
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

#[mocha_jvm_class(crate::package::MIXIN_MOJMAP121_HUD_OVERLAY)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.client.gui.Gui"] })]
pub mod mojmap121_hud_overlay_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["render(Lnet/minecraft/client/gui/GuiGraphics;Lnet/minecraft/client/DeltaTracker;)V"],
        at: vec![crate::bindings::mixin::At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_renderHud(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_BITSTORAGE)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mc26_bitstorage_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["unpack([I)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_unpackBitStorage(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_COMPRESSION)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mc26_compression_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_encodePacket(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_REGION_DECOMPRESS)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_decompress_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/InputStream;)Ljava/io/InputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_wrapInput(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_REGION_COMPRESS)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_compress_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/OutputStream;)Ljava/io/OutputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_wrapOutput(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_NOISE_STACK)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.levelgen.synth.NoiseStack"] })]
pub mod mc26_noise_stack_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_addStackToVolume(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_SMEARED_NOISE)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.levelgen.synth.SmearedPerlinNoise"] })]
pub mod mc26_smeared_noise_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_addSmearedToVolume(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_NOISE)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.levelgen.synth.PerlinNoise"] })]
pub mod mc26_noise_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["addToVolume(Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;DDF)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_addToVolume(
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

#[mocha_jvm_class(crate::package::MIXIN_MC26_HUD_OVERLAY)]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.client.gui.Hud"] })]
pub mod mc26_hud_overlay_mixin {
    pub fn new() {}

    #[jvm(crate::bindings::mixin::Inject {
        method: &["extractRenderState(Lnet/minecraft/client/gui/GuiGraphicsExtractor;Lnet/minecraft/client/DeltaTracker;)V"],
        at: vec![crate::bindings::mixin::At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    #[allow(non_snake_case)]
    pub fn crema_renderHud26(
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
