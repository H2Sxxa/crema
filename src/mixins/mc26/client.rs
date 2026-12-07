//! MC 26.x client rendering & HUD Mixins (VisGraph, SectionCompiler, ModelPart, HudOverlay).

use mocha_jvm::mocha_class;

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
