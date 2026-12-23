//! Scheduler DAG node data class.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaArrays;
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
    pub grid_index: i32,
    pub step: McChunkStep,
    pub cache: McStaticCache2D,
    pub state: i32,
    pub waiting: i32,
    pub failed: bool,
    pub completion_success: bool,
    pub priority: i32,
    pub sequence: i64,
    pub origin_task: i64,
    pub last_waiter_task: i64,
    // Radius around this node's position for which every STRUCTURE_STARTS
    // node in this node's transitive dependency closure is guaranteed to be
    // completed before this node. -1 means the closure contains no
    // STRUCTURE_STARTS node. Computed once during dependency expansion so
    // dependents can prune redundant direct halo edges without assuming that
    // a generation step's descendants also used generation steps.
    pub starts_radius: i32,
    // Flat arrays replace per-node ArrayLists. `*_len` is the live prefix and
    // `*_cap` is the allocated length; consumed entries are nulled immediately.
    pub dependents: Array<JvmObject>,
    pub dependents_len: i32,
    pub dependents_cap: i32,
    pub tasks: Array<JvmObject>,
    pub tasks_len: i32,
    pub tasks_cap: i32,
    pub feature_rank: i64,
    pub write_radius: i32,
    pub is_barrier: bool,
}

#[mocha_class_impl]
impl SchedulerNode {
    pub fn new(
        runtime: SchedulerRuntime,
        holder: McGenerationChunkHolder,
        status_index: i32,
        grid_index: i32,
        step: McChunkStep,
        cache: McStaticCache2D,
        sequence: i64,
        origin_task: i64,
        feature_rank: i64,
        write_radius: i32,
    ) -> Self {
        // Waiter and dependent arrays are allocated on first use: most nodes
        // in a fully covered generation batch never register a task waiter,
        // and outer-halo nodes often have no dependents.
        let dependents: Array<JvmObject> = runtime.empty_objects;
        let tasks: Array<JvmObject> = runtime.empty_objects;
        Self {
            runtime,
            holder,
            status_index,
            grid_index,
            step,
            cache,
            state: 0,
            waiting: 0,
            failed: false,
            completion_success: false,
            priority: 0,
            sequence,
            origin_task,
            last_waiter_task: -1i64,
            starts_radius: if status_index == 1 { 0 } else { -1 },
            dependents,
            dependents_len: 0,
            dependents_cap: 0,
            tasks,
            tasks_len: 0,
            tasks_cap: 0,
            feature_rank,
            write_radius,
            is_barrier: false,
        }
    }

    pub fn new_barrier(runtime: SchedulerRuntime, sequence: i64, dependents_capacity: i32) -> Self {
        let empty_holder: McGenerationChunkHolder =
            JvmObject::null().cast::<McGenerationChunkHolder>();
        let empty_step: McChunkStep = JvmObject::null().cast::<McChunkStep>();
        let empty_cache: McStaticCache2D = JvmObject::null().cast::<McStaticCache2D>();
        let negative_index: i32 = -1;
        let negative_long: i64 = -1i64;
        let barrier: SchedulerNode = Self::new(
            runtime,
            empty_holder,
            negative_index,
            negative_index,
            empty_step,
            empty_cache,
            sequence,
            negative_long,
            negative_long,
            0,
        );
        barrier.is_barrier = true;
        barrier.dependents =
            JavaArrays::copy_of_objects(runtime.empty_objects, dependents_capacity);
        barrier.dependents_cap = dependents_capacity;
        barrier
    }

    pub fn next_capacity(capacity: i32, length: i32) -> i32 {
        let mut next_capacity: i32 = capacity * 2;
        if next_capacity <= 0 {
            next_capacity = 1;
        }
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
            if node.dependents_cap <= 0 {
                let initial: i32 = Self::initial_dependents_capacity(node.status_index);
                let mut capacity: i32 = initial;
                if capacity <= length {
                    capacity = length + 1;
                }
                let runtime: SchedulerRuntime = node.runtime;
                node.dependents = JavaArrays::copy_of_objects(runtime.empty_objects, capacity);
                node.dependents_cap = capacity;
            } else {
                Self::grow_dependents(node, length);
            }
        }
        node.dependents[length] = dependent;
        node.dependents_len = length + 1;
    }

    pub fn initial_dependents_capacity(status_index: i32) -> i32 {
        if status_index == 1 || (status_index >= 3 && status_index <= 6) {
            return 16;
        }
        if status_index == 9 {
            return 0;
        }
        2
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
            if node.tasks_cap <= 0 {
                let initial: i32 = Self::initial_tasks_capacity(node.status_index);
                let mut capacity: i32 = initial;
                if capacity <= length {
                    capacity = length + 1;
                }
                let runtime: SchedulerRuntime = node.runtime;
                node.tasks = JavaArrays::copy_of_objects(runtime.empty_objects, capacity);
                node.tasks_cap = capacity;
            } else {
                Self::grow_tasks(node, length);
            }
        }
        node.tasks[length] = task;
        node.tasks_len = length + 1;
    }

    pub fn initial_tasks_capacity(status_index: i32) -> i32 {
        if status_index <= 1 {
            return 9;
        }
        if status_index <= 3 {
            return 12;
        }
        if status_index == 4 {
            return 9;
        }
        if status_index <= 6 {
            return 9;
        }
        if status_index >= 7 {
            return 1;
        }
        0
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
