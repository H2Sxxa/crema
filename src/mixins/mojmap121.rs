//! NeoForge 1.21.x (Mojmap) Mixin classes (io.github.h2sxxa.crema.mixin.mojmap121.*).

use mocha_jvm::mocha_class;

use crate::package::{pkg, root};

#[mocha_class(pkg!("mixin/mojmap121/BitStorageMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mojmap121_bitstorage_mixin {
    use crate::bindings::mc::McSimpleBitStorage;
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;
    use mocha_jvm::Array;

    pub fn new() {}

    #[annotate(Inject {
        method: &["unpack([I)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_unpack_bit_storage(&self, out: Array<i32>, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                if bitstorage::unpack_bit_storage_raw(
                    McSimpleBitStorage::get_raw(self),
                    McSimpleBitStorage::get_bits(self),
                    McSimpleBitStorage::get_size(self),
                    out,
                ) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mojmap121/PalettedContainerCountMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mojmap121_paletted_count_mixin {
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin, MojmapCountConsumer};
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;

    pub fn new() {}

    #[annotate(Inject {
        method: &["count(Lnet/minecraft/world/level/chunk/PalettedContainer$CountConsumer;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_count_paletted(&self, consumer: MojmapCountConsumer, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                if bitstorage::count_paletted_container_object(self, consumer) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mojmap121/PalettedReencodeMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mojmap121_paletted_reencode_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfoReturnable, Inject, Mixin, MojmapBitStorage, MojmapPalette,
    };
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;
    use mocha_jvm::Object;

    pub fn new() {}

    #[annotate(Inject {
        method: &["reencodeContents(Lnet/minecraft/util/BitStorage;Lnet/minecraft/world/level/chunk/Palette;Lnet/minecraft/world/level/chunk/Palette;)[I"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_reencode_contents(
        storage: MojmapBitStorage,
        old_palette: MojmapPalette,
        new_palette: MojmapPalette,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                let remapped: Object = bitstorage::reencode_paletted_contents_object(
                    storage,
                    old_palette,
                    new_palette,
                );
                if remapped != null {
                    CallbackInfoReturnable::set_return_value(cir, remapped);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mojmap121/CompressionMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mojmap121_compression_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mixin, NettyByteBuf, NettyChannelHandlerContext,
    };
    use crate::config::CremaConfig;
    use crate::modules::compression;

    pub fn new() {}

    #[annotate(Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_encode_packet(
        &self,
        _ctx: NettyChannelHandlerContext,
        msg: NettyByteBuf,
        out: NettyByteBuf,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::compression_enabled() {
                if compression::encode_netty_packet(self, msg, out) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mojmap121/RegionDecompressMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mojmap121_region_decompress_mixin {
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, JavaInputStream, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::compression;
    use mocha_jvm::Object;

    pub fn new() {}

    #[annotate(Inject {
        method: &["wrap(Ljava/io/InputStream;)Ljava/io/InputStream;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_input(&self, raw_in: JavaInputStream, cir: CallbackInfoReturnable) {
        if CremaConfig::master_enabled() {
            if CremaConfig::compression_enabled() {
                let fast_stream: Object = compression::decompress_region_input_stream(self, raw_in);
                if fast_stream != null {
                    CallbackInfoReturnable::set_return_value(cir, fast_stream);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mojmap121/LightSourceScanMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.ChunkAccess"] })]
pub mod mojmap121_light_scan_mixin {
    use crate::bindings::mixin::{At, CallbackInfo, Inject, JavaBiConsumer, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::lighting;

    pub fn new() {}

    #[annotate(Inject {
        method: &["findBlockLightSources(Ljava/util/function/BiConsumer;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_find_light_sources(&self, consumer: JavaBiConsumer, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::lighting_enabled() {
                if lighting::find_chunk_block_light_sources_object(self, consumer) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mojmap121/VisGraphMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.client.renderer.chunk.VisGraph"] })]
pub mod mojmap121_vis_graph_mixin {
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::meshing;
    use mocha_jvm::Object;

    pub fn new() {}

    #[annotate(Inject {
        method: &["resolve()Lnet/minecraft/client/renderer/chunk/VisibilitySet;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_resolve_vis_graph(&self, cir: CallbackInfoReturnable) {
        if CremaConfig::master_enabled() {
            if CremaConfig::meshing_enabled() {
                let result: Object = meshing::resolve_vis_graph_object(self);
                if result != null {
                    CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mojmap121/HudOverlayMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.client.gui.Gui"] })]
pub mod mojmap121_hud_overlay_mixin {
    use crate::bindings::mc_gui::{MojmapDeltaTracker, MojmapGuiGraphics};
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::config_screen;

    pub fn new() {}

    #[annotate(Inject {
        method: &["render(Lnet/minecraft/client/gui/GuiGraphics;Lnet/minecraft/client/DeltaTracker;)V"],
        at: vec![At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_render_hud(
        &self,
        graphics: MojmapGuiGraphics,
        _delta: MojmapDeltaTracker,
        _ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::hud_overlay_enabled() {
                config_screen::on_hud_render(graphics, 1);
            }
        }
    }
}
