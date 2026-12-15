//! Scheduler DAG node data class.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaArrayList;
use crate::bindings::mc_scheduler::{
    McChunkStatus, McChunkStep, McGenerationChunkHolder, McStaticCache2D,
};
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerNode"))]
#[derive(Clone, Copy)]
pub struct SchedulerNode {
    pub runtime: SchedulerRuntime,
    pub holder: McGenerationChunkHolder,
    pub status: McChunkStatus,
    pub status_index: i32,
    pub step: McChunkStep,
    pub cache: McStaticCache2D,
    pub state: i32,
    pub waiting: i32,
    pub expanded: bool,
    pub queued: bool,
    pub failed: bool,
    pub priority: i32,
    pub sequence: i64,
    pub dependents: JavaArrayList,
    pub tasks: JavaArrayList,
    pub feature_rank: i64,
}

#[mocha_class_impl]
impl SchedulerNode {
    pub fn new(
        runtime: SchedulerRuntime,
        holder: McGenerationChunkHolder,
        status: McChunkStatus,
        status_index: i32,
        step: McChunkStep,
        cache: McStaticCache2D,
        sequence: i64,
        feature_rank: i64,
    ) -> Self {
        let dependents: JavaArrayList = JavaArrayList::new();
        let tasks: JavaArrayList = JavaArrayList::new();
        Self {
            runtime,
            holder,
            status,
            status_index,
            step,
            cache,
            state: 0,
            waiting: 0,
            expanded: false,
            queued: false,
            failed: false,
            priority: 0,
            sequence,
            dependents,
            tasks,
            feature_rank,
        }
    }
}
