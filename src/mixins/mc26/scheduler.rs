//! Optional MC 26.x chunk-task batch scheduling.

use mocha_jvm::mocha_class;

use crate::package::{pkg, root};

#[mocha_class(pkg!("mixin/mc26/SchedulerBatchMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.server.level.ChunkTaskDispatcher"],
})]
pub mod mc26_scheduler_batch_mixin {
    use crate::bindings::mc_scheduler::{
        JRunnable, McChunkTaskDispatcher, McTaskScheduler, McTasksForChunk,
    };
    use crate::bindings::mixin::{At, CallbackInfo, Final, Inject, Mixin, Shadow, Unique};
    use crate::config::CremaConfig;
    use crate::package::{pkg, root};

    pub struct Fields {
        #[annotate(Shadow)]
        #[annotate(Final)]
        executor: McTaskScheduler,
    }

    pub fn new() {}

    #[rename("crema$pollTask")]
    #[annotate(Unique)]
    pub fn crema_poll_task(&self) {
        McChunkTaskDispatcher::poll_task(self);
    }

    #[annotate(Inject {
        method: &["scheduleForExecution(Lnet/minecraft/server/level/ChunkTaskPriorityQueue$TasksForChunk;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_schedule_batch(&self, tasks: McTasksForChunk, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            let batch: JRunnable = construct(
                pkg!("scheduler/ChunkBatch"),
                "(Lnet/minecraft/server/level/ChunkTaskDispatcher;Ljava/util/List;)V",
                self,
                McTasksForChunk::tasks(tasks),
            );
            McTaskScheduler::schedule(this.executor, batch);
            CallbackInfo::cancel(ci);
        }
    }
}
