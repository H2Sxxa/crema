//! NeoForge 1.21.x (Mojmap) Mixin classes (dev.crema.mixin.mojmap121.*).

use mocha_jvm::mocha_class;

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
