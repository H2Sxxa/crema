//! MC 26.x client rendering & HUD Mixins (VisGraph, SectionCompiler, HudOverlay).

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_VIS_GRAPH)]
#[annotate(Mixin { targets: &["net.minecraft.client.renderer.chunk.VisGraph"] })]
pub mod mc26_vis_graph_mixin {
    use mocha_jvm::Object;
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::meshing;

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

#[mocha_class(crate::package::MIXIN_MC26_SECTION_COMPILER)]
#[annotate(Mixin { targets: &["net.minecraft.client.renderer.chunk.SectionCompiler"] })]
pub mod mc26_section_compiler_mixin {
    use mocha_jvm::Object;
    use crate::bindings::mc::{McRenderSectionRegion, McSectionPos};
    use crate::bindings::mixin::{
        At, CallbackInfoReturnable, Inject, McSectionBufferBuilderPack, McVertexSorting, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::meshing;

    pub fn new() {}

    #[annotate(Inject {
        method: &["compile(Lnet/minecraft/core/SectionPos;Lnet/minecraft/client/renderer/chunk/RenderSectionRegion;Lcom/mojang/blaze3d/vertex/VertexSorting;Lnet/minecraft/client/renderer/SectionBufferBuilderPack;)Lnet/minecraft/client/renderer/chunk/SectionCompiler$Results;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_compile_section(
        &self,
        _section_pos: McSectionPos,
        region: McRenderSectionRegion,
        _sorting: McVertexSorting,
        _pack: McSectionBufferBuilderPack,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::meshing_enabled() {
                let result: Object = meshing::try_fast_compile_section_object(region);
                if result != null {
                    CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_HUD_OVERLAY)]
#[annotate(Mixin { targets: &["net.minecraft.client.gui.Hud"] })]
pub mod mc26_hud_overlay_mixin {
    use crate::bindings::mc_gui::{Mc26GuiGraphicsExtractor, MojmapDeltaTracker};
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::meshing;

    pub fn new() {}

    #[annotate(Inject {
        method: &["extractRenderState(Lnet/minecraft/client/gui/GuiGraphicsExtractor;Lnet/minecraft/client/DeltaTracker;)V"],
        at: vec![At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_render_hud_26(
        &self,
        graphics: Mc26GuiGraphicsExtractor,
        _delta: MojmapDeltaTracker,
        _ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::hud_overlay_enabled() {
                crate::config_screen::hud_overlay::render_mc26(graphics);
            }
        }
    }
}
