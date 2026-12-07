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

#[mocha_class(crate::package::MIXIN_MC26_BUFFER_BUILDER)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["com.mojang.blaze3d.vertex.BufferBuilder"]
})]
pub mod mc26_buffer_builder_mixin {
    pub fn new() {}

    #[rename("crema$reserveEntity")]
    pub fn crema_reserve_entity(&self, num_verts: i32) -> i64 {
        if crate::bindings::mc::McBufferBuilder::entity_format(self) {
            if crate::bindings::mc::McBufferBuilder::vertex_size(self) == 36 {
                if crate::bindings::mc::McBufferBuilder::building(self) {
                    if crate::bindings::mc::McBufferBuilder::elements_to_fill(self) == 0 {
                        let cur_verts: i32 = crate::bindings::mc::McBufferBuilder::vertices(self);
                        let next_verts: i32 = cur_verts + num_verts;
                        if next_verts < 16777215 {
                            let ptr: i64 = crate::bindings::mc::McByteBufferBuilder::reserve(
                                crate::bindings::mc::McBufferBuilder::buffer(self),
                                num_verts * 36,
                            );
                            if ptr != 0i64 {
                                crate::bindings::mc::McBufferBuilder::set_vertices(
                                    self, next_verts,
                                );
                                crate::bindings::mc::McBufferBuilder::set_vertex_pointer(
                                    self, ptr,
                                );
                                return ptr;
                            }
                        }
                    }
                }
            }
        }
        0i64
    }
}

#[mocha_class(crate::package::MIXIN_MC26_POSE)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["com.mojang.blaze3d.vertex.PoseStack$Pose"]
})]
pub mod mc26_pose_mixin {
    pub fn new() {}

    #[rename("crema$trustedNormals")]
    pub fn crema_trusted_normals(&self) -> bool {
        crate::bindings::mc::McPose::trusted_normals(self)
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
                if instance_of(consumer, "com/mojang/blaze3d/vertex/BufferBuilder") {
                    let id_hash: i32 = crate::bindings::jdk::JavaSystem::identity_hash_code(self);
                    let mut num_verts: i32 =
                        crate::modules::render::get_model_vert_count_raw(id_hash);
                    if num_verts < 0 {
                        num_verts = crate::modules::render::register_model_part_object(self);
                    }
                    if num_verts == 0 {
                        crate::bindings::mixin::CallbackInfo::cancel(ci);
                        return;
                    }
                    if num_verts > 0 {
                        let bb: crate::bindings::mc::McBufferBuilder =
                            check_cast(consumer, "com/mojang/blaze3d/vertex/BufferBuilder");
                        let dst_ptr: i64 =
                            crate::bindings::mc::McBufferBuilder::crema_reserve_entity(
                                bb, num_verts,
                            );
                        if dst_ptr != 0i64 {
                            let pm: crate::bindings::mc::JomlMatrix4f =
                                crate::bindings::mc::McPose::pose(pose);
                            let nm: crate::bindings::mc::JomlMatrix3f =
                                crate::bindings::mc::McPose::normal(pose);
                            if crate::modules::render::write_model_part_raw(
                                id_hash,
                                crate::bindings::mc::JomlMatrix4f::m00(pm),
                                crate::bindings::mc::JomlMatrix4f::m01(pm),
                                crate::bindings::mc::JomlMatrix4f::m02(pm),
                                crate::bindings::mc::JomlMatrix4f::m10(pm),
                                crate::bindings::mc::JomlMatrix4f::m11(pm),
                                crate::bindings::mc::JomlMatrix4f::m12(pm),
                                crate::bindings::mc::JomlMatrix4f::m20(pm),
                                crate::bindings::mc::JomlMatrix4f::m21(pm),
                                crate::bindings::mc::JomlMatrix4f::m22(pm),
                                crate::bindings::mc::JomlMatrix4f::m30(pm),
                                crate::bindings::mc::JomlMatrix4f::m31(pm),
                                crate::bindings::mc::JomlMatrix4f::m32(pm),
                                crate::bindings::mc::JomlMatrix3f::m00(nm),
                                crate::bindings::mc::JomlMatrix3f::m01(nm),
                                crate::bindings::mc::JomlMatrix3f::m02(nm),
                                crate::bindings::mc::JomlMatrix3f::m10(nm),
                                crate::bindings::mc::JomlMatrix3f::m11(nm),
                                crate::bindings::mc::JomlMatrix3f::m12(nm),
                                crate::bindings::mc::JomlMatrix3f::m20(nm),
                                crate::bindings::mc::JomlMatrix3f::m21(nm),
                                crate::bindings::mc::JomlMatrix3f::m22(nm),
                                crate::bindings::mc::McPose::crema_trusted_normals(pose),
                                light,
                                overlay,
                                color,
                                dst_ptr,
                            ) {
                                crate::bindings::mixin::CallbackInfo::cancel(ci);
                            }
                        }
                    }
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
