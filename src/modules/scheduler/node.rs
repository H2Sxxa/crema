//! Scheduler DAG node data class.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaArrayList;
use crate::bindings::mc_scheduler::{McChunkStep, McGenerationChunkHolder, McStaticCache2D};
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerNode"))]
#[derive(Clone, Copy)]
pub struct SchedulerNode {
    pub runtime: SchedulerRuntime,
    pub holder: McGenerationChunkHolder,
    pub status_index: i32,
    pub step: McChunkStep,
    pub cache: McStaticCache2D,
    pub state: i32,
    pub waiting: i32,
    pub failed: bool,
    pub priority: i32,
    pub sequence: i64,
    pub origin_task: i64,
    pub last_waiter_task: i64,
    pub dependents: JavaArrayList,
    pub tasks: JavaArrayList,
    pub feature_rank: i64,
}

#[mocha_class_impl]
impl SchedulerNode {
    pub fn new(
        runtime: SchedulerRuntime,
        holder: McGenerationChunkHolder,
        status_index: i32,
        step: McChunkStep,
        cache: McStaticCache2D,
        sequence: i64,
        origin_task: i64,
        feature_rank: i64,
    ) -> Self {
        let dependents: JavaArrayList = JavaArrayList::new();
        let tasks: JavaArrayList = JavaArrayList::new();
        Self {
            runtime,
            holder,
            status_index,
            step,
            cache,
            state: 0,
            waiting: 0,
            failed: false,
            priority: 0,
            sequence,
            origin_task,
            last_waiter_task: -1i64,
            dependents,
            tasks,
            feature_rank,
        }
    }
}
