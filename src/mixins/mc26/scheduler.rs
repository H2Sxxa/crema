//! Optional SpongePowered Mixin bridge for the worldgen DAG scheduler.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaBoolean, JavaCompletableFuture, JavaUtilList};
use crate::bindings::mc_scheduler::{
    McChunkGenerationTask, McChunkMap, McChunkStep, McGeneratingChunkMap, McGenerationChunkHolder,
    McStaticCache2D,
};
use crate::bindings::mixin::{At, CallbackInfo, CallbackInfoReturnable, Inject, Mixin, Unique};
use crate::modules::scheduler::host::SchedulerHost;
use crate::package::*;

#[mocha_class(pkg!("mixin/mc26/SchedulerChunkMapMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.server.level.ChunkMap"],
})]
pub struct SchedulerChunkMapMixin;

#[mocha_class_impl]
impl SchedulerChunkMapMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["runGenerationTasks()V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_run_generation_tasks(&self, ci: CallbackInfo) {
        if SchedulerHost::ensure_started() {
            let tasks: JavaUtilList = McChunkMap::pending_generation_tasks(self);
            SchedulerHost::submit(self, tasks);
            JavaUtilList::clear(tasks);
            CallbackInfo::cancel(ci);
        }
    }

    #[annotate(Inject {
        method: &["hasWork()Z"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_has_work(&self, cir: CallbackInfoReturnable) {
        if SchedulerHost::is_started() {
            if SchedulerHost::has_work(self) {
                let value: JavaBoolean = JavaBoolean::value_of(true);
                CallbackInfoReturnable::set_return_value(cir, value);
            }
        }
    }

    #[annotate(Inject {
        method: &["close()V"],
        at: vec![At("HEAD")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_close(&self, _ci: CallbackInfo) {
        if SchedulerHost::is_started() {
            SchedulerHost::close_map(self);
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/SchedulerHolderMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.server.level.GenerationChunkHolder"],
})]
pub struct SchedulerHolderMixin;

#[mocha_class_impl]
impl SchedulerHolderMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Unique)]
    #[rename("crema$applyStep")]
    pub fn crema_apply_step(
        &self,
        step: McChunkStep,
        chunk_map: McGeneratingChunkMap,
        cache: McStaticCache2D,
    ) -> JavaCompletableFuture {
        McGenerationChunkHolder::original_apply_step(self, step, chunk_map, cache)
    }
}

#[mocha_class(pkg!("mixin/mc26/SchedulerTaskMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.server.level.ChunkGenerationTask"],
})]
pub struct SchedulerTaskMixin;

#[mocha_class_impl]
impl SchedulerTaskMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Unique)]
    #[rename("crema$cache")]
    pub fn crema_cache(&self) -> McStaticCache2D {
        McChunkGenerationTask::original_cache(self)
    }

    #[annotate(Unique)]
    #[rename("crema$releaseClaim")]
    pub fn crema_release_claim(&self) {
        McChunkGenerationTask::original_release_claim(self);
    }

    #[annotate(Unique)]
    #[rename("crema$canLoadWithoutGeneration")]
    pub fn crema_can_load_without_generation(&self) -> bool {
        McChunkGenerationTask::original_can_load_without_generation(self)
    }

    #[annotate(Unique)]
    #[rename("crema$isMarkedForCancellation")]
    pub fn crema_is_marked_for_cancellation(&self) -> bool {
        McChunkGenerationTask::original_marked_for_cancellation(self)
    }

    #[annotate(Inject {
        method: &["markForCancellation()V"],
        at: vec![At("HEAD")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_on_task_cancel(&self, _ci: CallbackInfo) {
        SchedulerHost::on_task_cancel(self);
    }
}
