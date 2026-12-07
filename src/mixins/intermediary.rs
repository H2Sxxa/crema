//! Fabric 1.20.x–1.21.x (Intermediary) Mixin classes (dev.crema.mixin.intermediary.*).

use mocha_jvm::mocha_class;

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
