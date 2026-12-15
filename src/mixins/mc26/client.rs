//! MC 26.x client rendering & HUD Mixins (VisGraph, SectionCompiler, HudOverlay).

use mocha_jvm::{Array, JvmObject, JvmStatic, mocha_class, mocha_class_impl};

use crate::bindings::mc::{
    JomlMatrix4f, McDirection, McFrustum, McRenderSection, McRenderSectionRegion, McSectionMesh,
    McSectionPos,
};
use crate::bindings::mc_gui::{Mc26GuiGraphicsExtractor, MojmapDeltaTracker};
use crate::bindings::mixin::{
    At, CallbackInfo, CallbackInfoReturnable, Inject, JavaList, McSectionBufferBuilderPack,
    McVertexSorting, Mixin,
};
use crate::config::CremaConfig;
use crate::modules::{meshing, occlusion};
use crate::package::*;

#[mocha_class(pkg!("mixin/mc26/VisGraphMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.client.renderer.chunk.VisGraph"]
})]
pub struct Mc26VisGraphMixin;

#[mocha_class_impl]
impl Mc26VisGraphMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["resolve()Lnet/minecraft/client/renderer/chunk/VisibilitySet;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_resolve_vis_graph(&self, cir: CallbackInfoReturnable) {
        if CremaConfig::master_enabled() {
            if CremaConfig::meshing_enabled() {
                let result: JvmObject = meshing::resolve_vis_graph_object(self);
                if result != JvmObject::null() {
                    CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/SectionCompilerMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.client.renderer.chunk.SectionCompiler"]
})]
pub struct Mc26SectionCompilerMixin;

#[mocha_class_impl]
impl Mc26SectionCompilerMixin {
    pub fn new() -> Self {
        Self
    }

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
                let result: JvmObject = meshing::try_fast_compile_section_object(region);
                if result != JvmObject::null() {
                    CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/FrustumMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.client.renderer.culling.Frustum"]
})]
pub struct Mc26FrustumMixin;

#[mocha_class_impl]
impl Mc26FrustumMixin {
    pub fn new() -> Self {
        Self
    }

    #[rename("crema$matrix")]
    pub fn crema_matrix(&self) -> JomlMatrix4f {
        McFrustum::matrix(self)
    }
}

#[mocha_class(pkg!("engine/CremaOcclusionHelper"))]
pub struct Mc26OcclusionHelper;

#[mocha_class_impl]
impl Mc26OcclusionHelper {
    #[rename("cremaMat16")]
    pub const CREMA_MAT16: JvmStatic<Array<f32>> = JvmStatic::new();
    #[rename("cremaNodes")]
    pub const CREMA_NODES: JvmStatic<Array<i64>> = JvmStatic::new();
    #[rename("cremaSolid")]
    pub const CREMA_SOLID: JvmStatic<Array<i8>> = JvmStatic::new();
    #[rename("cremaVis")]
    pub const CREMA_VIS: JvmStatic<Array<i8>> = JvmStatic::new();
    #[rename("cremaCap")]
    pub const CREMA_CAP: JvmStatic<i32> = JvmStatic::new();
    #[rename("lastCamX")]
    pub const LAST_CAM_X: JvmStatic<f64> = JvmStatic::new();
    #[rename("lastCamY")]
    pub const LAST_CAM_Y: JvmStatic<f64> = JvmStatic::new();
    #[rename("lastCamZ")]
    pub const LAST_CAM_Z: JvmStatic<f64> = JvmStatic::new();
    #[rename("lastM0")]
    pub const LAST_M0: JvmStatic<f32> = JvmStatic::new();
    #[rename("lastM5")]
    pub const LAST_M5: JvmStatic<f32> = JvmStatic::new();
    #[rename("lastM10")]
    pub const LAST_M10: JvmStatic<f32> = JvmStatic::new();
    #[rename("lastM14")]
    pub const LAST_M14: JvmStatic<f32> = JvmStatic::new();
    #[rename("lastN")]
    pub const LAST_N: JvmStatic<i32> = JvmStatic::new();
    #[rename("lastCulled")]
    pub const LAST_CULLED: JvmStatic<i32> = JvmStatic::new();
    #[rename("cacheAge")]
    pub const CACHE_AGE: JvmStatic<i32> = JvmStatic::new();

    pub fn cull_frustum(frustum: McFrustum, out_sections: JavaList) {
        let n: i32 = JavaList::size(out_sections);
        if n >= 64 {
            if n <= 262144 {
                if n > Mc26OcclusionHelper::CREMA_CAP.get() {
                    occlusion::init_occlusion_scratch(n);
                    Mc26OcclusionHelper::LAST_N.set(-1);
                }
                if n <= Mc26OcclusionHelper::CREMA_CAP.get() {
                    let mat16: Array<f32> = Mc26OcclusionHelper::CREMA_MAT16.get();
                    let vis: Array<i8> = Mc26OcclusionHelper::CREMA_VIS.get();
                    if mat16 != JvmObject::null() {
                        let vp: JomlMatrix4f = McFrustum::crema_matrix(frustum);
                        JomlMatrix4f::get(vp, mat16);
                        let cam_x: f64 = McFrustum::get_cam_x(frustum);
                        let cam_y: f64 = McFrustum::get_cam_y(frustum);
                        let cam_z: f64 = McFrustum::get_cam_z(frustum);
                        let m0: f32 = mat16[0];
                        let m5: f32 = mat16[5];
                        let m10: f32 = mat16[10];
                        let m14: f32 = mat16[14];

                        let mut cache_hit: bool = false;
                        if n == Mc26OcclusionHelper::LAST_N.get() {
                            if Mc26OcclusionHelper::CACHE_AGE.get() < 30 {
                                if cam_x == Mc26OcclusionHelper::LAST_CAM_X.get() {
                                    if cam_y == Mc26OcclusionHelper::LAST_CAM_Y.get() {
                                        if cam_z == Mc26OcclusionHelper::LAST_CAM_Z.get() {
                                            if m0 == Mc26OcclusionHelper::LAST_M0.get() {
                                                if m5 == Mc26OcclusionHelper::LAST_M5.get() {
                                                    if m10 == Mc26OcclusionHelper::LAST_M10.get() {
                                                        if m14
                                                            == Mc26OcclusionHelper::LAST_M14.get()
                                                        {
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

                        let mut culled: i32 = Mc26OcclusionHelper::LAST_CULLED.get();
                        if cache_hit {
                            let age: i32 = Mc26OcclusionHelper::CACHE_AGE.get();
                            Mc26OcclusionHelper::CACHE_AGE.set(age + 1);
                        } else {
                            let nodes: Array<i64> = Mc26OcclusionHelper::CREMA_NODES.get();
                            let solid_arr: Array<i8> = Mc26OcclusionHelper::CREMA_SOLID.get();
                            let up: McDirection = McDirection::up();
                            let down: McDirection = McDirection::down();
                            let north: McDirection = McDirection::north();
                            let south: McDirection = McDirection::south();
                            let east: McDirection = McDirection::east();
                            let west: McDirection = McDirection::west();
                            let mut i: i32 = 0;
                            while i < n {
                                let sec: McRenderSection = JavaList::get(out_sections, i);
                                nodes[i] = McRenderSection::get_section_node(sec);
                                let mesh: McSectionMesh =
                                    McRenderSection::get_section_mesh(sec);
                                let mut solid: i32 = 0;
                                if McSectionMesh::has_renderable_layers(mesh) {
                                    if !McSectionMesh::faces_can_see_eachother(
                                        mesh, up, down,
                                    ) {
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
                                solid_arr[i] = solid;
                                i = i + 1;
                            }
                            culled = occlusion::cull_sections_hiz_raw(
                                mat16, cam_x, cam_y, cam_z, nodes, solid_arr, n, vis,
                            );
                            Mc26OcclusionHelper::LAST_CAM_X.set(cam_x);
                            Mc26OcclusionHelper::LAST_CAM_Y.set(cam_y);
                            Mc26OcclusionHelper::LAST_CAM_Z.set(cam_z);
                            Mc26OcclusionHelper::LAST_M0.set(m0);
                            Mc26OcclusionHelper::LAST_M5.set(m5);
                            Mc26OcclusionHelper::LAST_M10.set(m10);
                            Mc26OcclusionHelper::LAST_M14.set(m14);
                            Mc26OcclusionHelper::LAST_N.set(n);
                            Mc26OcclusionHelper::LAST_CULLED.set(culled);
                            Mc26OcclusionHelper::CACHE_AGE.set(0);
                        }

                        if culled > 0 {
                            let mut write: i32 = 0;
                            let mut read: i32 = 0;
                            while read < n {
                                if vis[read] != 0 {
                                    if write != read {
                                        let item: JvmObject = JavaList::get(out_sections, read);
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
#[annotate(Mixin {
    targets: &["net.minecraft.client.renderer.SectionOcclusionGraph"]
})]
pub struct Mc26SectionOcclusionGraphMixin;

#[mocha_class_impl]
impl Mc26SectionOcclusionGraphMixin {
    pub fn new() -> Self {
        Self
    }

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
                Mc26OcclusionHelper::cull_frustum(frustum, out_sections);
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/HudOverlayMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.client.gui.Hud"] })]
pub struct Mc26HudOverlayMixin;

#[mocha_class_impl]
impl Mc26HudOverlayMixin {
    pub fn new() -> Self {
        Self
    }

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
                crate::config_screen::CremaHudOverlay::render_mc26(graphics);
            }
        }
    }
}
