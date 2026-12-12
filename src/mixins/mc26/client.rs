//! MC 26.x client rendering & HUD Mixins (VisGraph, SectionCompiler, HudOverlay).

use mocha_jvm::mocha_class;

use crate::package::{pkg, root};

#[mocha_class(pkg!("mixin/mc26/VisGraphMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.client.renderer.chunk.VisGraph"] })]
pub mod mc26_vis_graph_mixin {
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

#[mocha_class(pkg!("mixin/mc26/SectionCompilerMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.client.renderer.chunk.SectionCompiler"] })]
pub mod mc26_section_compiler_mixin {
    use crate::bindings::mc::{McRenderSectionRegion, McSectionPos};
    use crate::bindings::mixin::{
        At, CallbackInfoReturnable, Inject, McSectionBufferBuilderPack, McVertexSorting, Mixin,
    };
    use crate::config::CremaConfig;
    use crate::modules::meshing;
    use mocha_jvm::Object;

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

#[mocha_class(pkg!("mixin/mc26/FrustumMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.client.renderer.culling.Frustum"] })]
pub mod mc26_frustum_mixin {
    use crate::bindings::mc::{JomlMatrix4f, McFrustum};
    use crate::bindings::mixin::Mixin;

    pub fn new() {}

    #[rename("crema$matrix")]
    pub fn crema_matrix(&self) -> JomlMatrix4f {
        McFrustum::matrix(self)
    }
}

#[mocha_class(pkg!("engine/CremaOcclusionHelper"))]
pub mod mc26_occlusion_helper {
    use crate::bindings::mc::{
        JomlMatrix4f, McDirection, McFrustum, McRenderSection, McSectionMesh,
    };
    use crate::bindings::mixin::JavaList;
    use crate::modules::occlusion;
    use mocha_jvm::{Array, Object};

    #[rename("cremaMat16")]
    pub static mut CREMA_MAT16: Array<f32> = null;
    #[rename("cremaNodes")]
    pub static mut CREMA_NODES: Array<i64> = null;
    #[rename("cremaSolid")]
    pub static mut CREMA_SOLID: Array<i8> = null;
    #[rename("cremaVis")]
    pub static mut CREMA_VIS: Array<i8> = null;
    #[rename("cremaCap")]
    pub static mut CREMA_CAP: i32 = 0;
    #[rename("lastCamX")]
    pub static mut LAST_CAM_X: f64 = 0.0;
    #[rename("lastCamY")]
    pub static mut LAST_CAM_Y: f64 = 0.0;
    #[rename("lastCamZ")]
    pub static mut LAST_CAM_Z: f64 = 0.0;
    #[rename("lastM0")]
    pub static mut LAST_M0: f32 = 0.0;
    #[rename("lastM5")]
    pub static mut LAST_M5: f32 = 0.0;
    #[rename("lastM10")]
    pub static mut LAST_M10: f32 = 0.0;
    #[rename("lastM14")]
    pub static mut LAST_M14: f32 = 0.0;
    #[rename("lastN")]
    pub static mut LAST_N: i32 = -1;
    #[rename("lastCulled")]
    pub static mut LAST_CULLED: i32 = 0;
    #[rename("cacheAge")]
    pub static mut CACHE_AGE: i32 = 0;

    pub fn cull_frustum(frustum: McFrustum, out_sections: JavaList) {
        let n: i32 = JavaList::size(out_sections);
        if n >= 64 {
            if n <= 262144 {
                if n > CREMA_CAP {
                    occlusion::init_occlusion_scratch(n);
                    LAST_N = -1;
                }
                if n <= CREMA_CAP {
                    if CREMA_MAT16 != null {
                        let vp: JomlMatrix4f = McFrustum::crema_matrix(frustum);
                        JomlMatrix4f::get(vp, CREMA_MAT16);
                        let cam_x: f64 = McFrustum::get_cam_x(frustum);
                        let cam_y: f64 = McFrustum::get_cam_y(frustum);
                        let cam_z: f64 = McFrustum::get_cam_z(frustum);
                        let m0: f32 = CREMA_MAT16[0];
                        let m5: f32 = CREMA_MAT16[5];
                        let m10: f32 = CREMA_MAT16[10];
                        let m14: f32 = CREMA_MAT16[14];

                        let mut cache_hit: bool = false;
                        if n == LAST_N {
                            if CACHE_AGE < 30 {
                                if cam_x == LAST_CAM_X {
                                    if cam_y == LAST_CAM_Y {
                                        if cam_z == LAST_CAM_Z {
                                            if m0 == LAST_M0 {
                                                if m5 == LAST_M5 {
                                                    if m10 == LAST_M10 {
                                                        if m14 == LAST_M14 {
                                                            cache_hit = true;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let mut culled: i32 = LAST_CULLED;
                        if cache_hit {
                            CACHE_AGE = CACHE_AGE + 1;
                        } else {
                            let up: McDirection = McDirection::up();
                            let down: McDirection = McDirection::down();
                            let north: McDirection = McDirection::north();
                            let south: McDirection = McDirection::south();
                            let east: McDirection = McDirection::east();
                            let west: McDirection = McDirection::west();
                            let mut i: i32 = 0;
                            while i < n {
                                let sec: McRenderSection =
                                    JavaList::get(out_sections, i) as McRenderSection;
                                CREMA_NODES[i] = McRenderSection::get_section_node(sec);
                                let mesh: McSectionMesh = McRenderSection::get_section_mesh(sec);
                                let mut solid: i32 = 0;
                                if McSectionMesh::has_renderable_layers(mesh) {
                                    if !McSectionMesh::faces_can_see_eachother(mesh, up, down) {
                                        if !McSectionMesh::faces_can_see_eachother(
                                            mesh, north, south,
                                        ) {
                                            if !McSectionMesh::faces_can_see_eachother(
                                                mesh, east, west,
                                            ) {
                                                solid = 1;
                                            }
                                        }
                                    }
                                }
                                CREMA_SOLID[i] = solid;
                                i = i + 1;
                            }
                            culled = occlusion::cull_sections_hiz_raw(
                                CREMA_MAT16,
                                cam_x,
                                cam_y,
                                cam_z,
                                CREMA_NODES,
                                CREMA_SOLID,
                                n,
                                CREMA_VIS,
                            );
                            LAST_CAM_X = cam_x;
                            LAST_CAM_Y = cam_y;
                            LAST_CAM_Z = cam_z;
                            LAST_M0 = m0;
                            LAST_M5 = m5;
                            LAST_M10 = m10;
                            LAST_M14 = m14;
                            LAST_N = n;
                            LAST_CULLED = culled;
                            CACHE_AGE = 0;
                        }

                        if culled > 0 {
                            let mut write: i32 = 0;
                            let mut read: i32 = 0;
                            while read < n {
                                if CREMA_VIS[read] != 0 {
                                    if write != read {
                                        let item: Object = JavaList::get(out_sections, read);
                                        JavaList::set(out_sections, write, item);
                                    }
                                    write = write + 1;
                                }
                                read = read + 1;
                            }
                            let mut k: i32 = n - 1;
                            while k >= write {
                                JavaList::remove(out_sections, k);
                                k = k - 1;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/SectionOcclusionGraphMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.client.renderer.SectionOcclusionGraph"] })]
pub mod mc26_occlusion_graph_mixin {
    use crate::bindings::mc::McFrustum;
    use crate::bindings::mixin::{At, CallbackInfo, Inject, JavaList, Mixin};
    use crate::config::CremaConfig;

    pub fn new() {}

    #[annotate(Inject {
        method: &["addSectionsInFrustum(Lnet/minecraft/client/renderer/culling/Frustum;Ljava/util/List;Ljava/util/List;)V"],
        at: vec![At("TAIL")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_hiz_cull_sections(
        &self,
        frustum: McFrustum,
        out_sections: JavaList,
        _nearby: JavaList,
        _ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::occlusion_enabled() {
                super::mc26_occlusion_helper::cull_frustum(frustum, out_sections);
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/HudOverlayMixin"))]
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
