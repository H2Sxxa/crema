//! Declarative SpongePowered Mixin classes authored with `#[mocha_jvm_class]`
//! and upstream `#[mocha_annotation]` bindings (`crate::bindings::mixin`).

use mocha_jvm::mocha_jvm_class;

// ---------------------------------------------------------------------------
// 1. BitStorage / PackedIntegerArray SWAR Unpack Mixins
// ---------------------------------------------------------------------------

/// Fabric Intermediary Mixin targeting `PackedIntegerArray#writePaletteIndices(int[])`.
#[mocha_jvm_class("dev/crema/mixin/CremaBitStorageMixin")]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_3508"] })]
pub mod fabric_bitstorage_mixin {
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

/// NeoForge / MC 26.x Mojmap Mixin targeting `SimpleBitStorage#unpack(int[])`.
#[mocha_jvm_class("dev/crema/mixin/CremaMojmapBitStorageMixin")]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mojmap_bitstorage_mixin {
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

// ---------------------------------------------------------------------------
// 2. Network Compression (`zlib-rs` SIMD) Mixins
// ---------------------------------------------------------------------------

/// Fabric Intermediary Mixin targeting `PacketDeflater#encode` (`net.minecraft.class_2532`).
#[mocha_jvm_class("dev/crema/mixin/CremaCompressionMixin")]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_2532"] })]
pub mod fabric_compression_mixin {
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

/// NeoForge / MC 26.x Mojmap Mixin targeting `CompressionEncoder#encode`.
#[mocha_jvm_class("dev/crema/mixin/CremaMojmapCompressionMixin")]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mojmap_compression_mixin {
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

/// Mojmap / MC 26.x Mixin targeting `.mca` chunk storage `RegionFileVersion#wrap(InputStream)`.
#[mocha_jvm_class("dev/crema/mixin/CremaRegionDecompressMixin")]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod region_decompress_mixin {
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

// ---------------------------------------------------------------------------
// 3. MC 26.3 Terrain Noise Volume (`PerlinNoise#addToVolume`) Mixin
// ---------------------------------------------------------------------------

/// MC 26.3 Mixin targeting `PerlinNoise#addToVolume(DensityBuffer, DensityVolume, double, double, float)`.
#[mocha_jvm_class("dev/crema/mixin/CremaMc26NoiseMixin")]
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

// ---------------------------------------------------------------------------
// 4. In-Game Live Performance HUD Overlay Mixins
// ---------------------------------------------------------------------------

/// Fabric Intermediary Mixin targeting `InGameHud#render(DrawContext, RenderTickCounter)`.
#[mocha_jvm_class("dev/crema/mixin/CremaHudOverlayMixin")]
#[jvm(crate::bindings::mixin::Mixin { targets: &["net.minecraft.class_329"] })]
pub mod fabric_hud_overlay_mixin {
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

/// Minecraft 26.3 Mixin targeting `net.minecraft.client.gui.Hud#extractRenderState`.
#[mocha_jvm_class("dev/crema/mixin/CremaMc26HudOverlayMixin")]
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
