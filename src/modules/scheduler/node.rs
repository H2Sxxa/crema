//! Scheduler DAG node data class.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaArrays, JavaCollections, JavaUtilList};
use crate::bindings::mc_scheduler::{McChunkStep, McGenerationChunkHolder, McStaticCache2D};
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::modules::scheduler::task::SchedulerTask;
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
    // Flat arrays replace per-node ArrayLists. `*_len` is the live prefix and
    // `*_cap` is the allocated length; consumed entries are nulled immediately.
    pub dependents: Array<JvmObject>,
    pub dependents_len: i32,
    pub dependents_cap: i32,
    pub tasks: Array<JvmObject>,
    pub tasks_len: i32,
    pub tasks_cap: i32,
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
        let mut dependents_capacity: i32 = 24;
        if status_index == 1 {
            // STRUCTURE_STARTS is the widest fan-out in the vanilla DAG.
            dependents_capacity = 384;
        }
        let mut tasks_capacity: i32 = 32;
        if status_index <= 1 {
            tasks_capacity = 128;
        } else if status_index <= 3 {
            tasks_capacity = 64;
        }
        let dependents: Array<JvmObject> = Self::new_list(dependents_capacity);
        let tasks: Array<JvmObject> = Self::new_list(tasks_capacity);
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
            dependents_len: 0,
            dependents_cap: dependents_capacity,
            tasks,
            tasks_len: 0,
            tasks_cap: tasks_capacity,
            feature_rank,
        }
    }

    pub fn new_list(capacity: i32) -> Array<JvmObject> {
        JavaUtilList::to_array(JavaCollections::n_copies(capacity, JvmObject::null()))
    }

    pub fn next_capacity(capacity: i32, length: i32) -> i32 {
        let mut next_capacity: i32 = capacity + (capacity >> 1);
        if next_capacity <= length {
            next_capacity = length + 1;
        }
        next_capacity
    }

    pub fn dependent_count(node: SchedulerNode) -> i32 {
        node.dependents_len
    }

    pub fn add_dependent(node: SchedulerNode, dependent: SchedulerNode) {
        let length: i32 = node.dependents_len;
        if length >= node.dependents_cap {
            Self::grow_dependents(node, length);
        }
        node.dependents[length] = dependent;
        node.dependents_len = length + 1;
    }

    pub fn grow_dependents(node: SchedulerNode, length: i32) {
        let next_capacity: i32 = Self::next_capacity(node.dependents_cap, length);
        node.dependents = JavaArrays::copy_of_objects(node.dependents, next_capacity);
        node.dependents_cap = next_capacity;
    }

    pub fn take_dependent(node: SchedulerNode, index: i32) -> SchedulerNode {
        let value: JvmObject = node.dependents[index];
        node.dependents[index] = JvmObject::null();
        value.cast::<SchedulerNode>()
    }

    pub fn finish_dependents(node: SchedulerNode) {
        node.dependents_len = 0;
    }

    pub fn task_count(node: SchedulerNode) -> i32 {
        node.tasks_len
    }

    pub fn add_task(node: SchedulerNode, task: SchedulerTask) {
        let length: i32 = node.tasks_len;
        if length >= node.tasks_cap {
            Self::grow_tasks(node, length);
        }
        node.tasks[length] = task;
        node.tasks_len = length + 1;
    }

    pub fn grow_tasks(node: SchedulerNode, length: i32) {
        let next_capacity: i32 = Self::next_capacity(node.tasks_cap, length);
        node.tasks = JavaArrays::copy_of_objects(node.tasks, next_capacity);
        node.tasks_cap = next_capacity;
    }

    pub fn take_task(node: SchedulerNode, index: i32) -> SchedulerTask {
        let value: JvmObject = node.tasks[index];
        node.tasks[index] = JvmObject::null();
        value.cast::<SchedulerTask>()
    }

    pub fn finish_tasks(node: SchedulerNode) {
        node.tasks_len = 0;
    }
}
