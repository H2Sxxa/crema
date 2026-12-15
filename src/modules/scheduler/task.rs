//! Scheduler task wrapper data class.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::mc_scheduler::{
    McChunkGenerationTask, McChunkStatus, McGenerationChunkHolder, McStaticCache2D,
};
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerTask"))]
#[derive(Clone, Copy)]
pub struct SchedulerTask {
    pub runtime: SchedulerRuntime,
    pub java_task: McChunkGenerationTask,
    pub center: McGenerationChunkHolder,
    pub cache: McStaticCache2D,
    pub target_status: McChunkStatus,
    pub target_index: i32,
    pub center_x: i32,
    pub center_z: i32,
    pub phase: i32,
    pub pending: i32,
    pub failed: bool,
    pub cancelled: bool,
    pub finished: bool,
    pub task_seq: i64,
}

#[mocha_class_impl]
impl SchedulerTask {
    pub fn new(
        runtime: SchedulerRuntime,
        java_task: McChunkGenerationTask,
        center: McGenerationChunkHolder,
        cache: McStaticCache2D,
        target_status: McChunkStatus,
        target_index: i32,
        center_x: i32,
        center_z: i32,
        task_seq: i64,
    ) -> Self {
        Self {
            runtime,
            java_task,
            center,
            cache,
            target_status,
            target_index,
            center_x,
            center_z,
            phase: 0,
            pending: 0,
            failed: false,
            cancelled: false,
            finished: false,
            task_seq,
        }
    }
}
