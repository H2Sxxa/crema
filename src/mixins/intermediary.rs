//! Fabric 1.20.x–1.21.x (Intermediary) Mixin classes (io.github.h2sxxa.crema.mixin.intermediary.*).

use mocha_jvm::{Array, mocha_class, mocha_class_impl};

use crate::bindings::mc_gui::{FabricDrawContext, FabricRenderTickCounter};
use crate::bindings::mixin::{
    At, CallbackInfo, Inject, Mixin, NettyByteBuf, NettyChannelHandlerContext,
};
use crate::config::CremaConfig;
use crate::config_screen;
use crate::modules::{bitstorage, compression};
use crate::package::*;

#[mocha_class(pkg!("mixin/intermediary/BitStorageMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.class_3508"] })]
pub struct IntermediaryBitStorageMixin;

#[mocha_class_impl]
impl IntermediaryBitStorageMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["method_39892([I)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_unpack_bit_storage(&self, out: Array<i32>, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                if bitstorage::unpack_packed_array_object(self, out) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/intermediary/CompressionMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.class_2532"] })]
pub struct IntermediaryCompressionMixin;

#[mocha_class_impl]
impl IntermediaryCompressionMixin {
    pub fn new() -> Self {
        Self
    }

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

#[mocha_class(pkg!("mixin/intermediary/HudOverlayMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.class_329"] })]
pub struct IntermediaryHudOverlayMixin;

#[mocha_class_impl]
impl IntermediaryHudOverlayMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["method_1753(Lnet/minecraft/class_332;Lnet/minecraft/class_9779;)V"],
        at: vec![At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_render_hud(
        &self,
        graphics: FabricDrawContext,
        _tick_counter: FabricRenderTickCounter,
        _ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::hud_overlay_enabled() {
                config_screen::on_hud_render(graphics, 0);
            }
        }
    }
}
