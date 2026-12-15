//! DAG expansion, dependency edges, task phase machine, and callbacks.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{
    JavaArrayList, JavaCompletableFuture, JavaIdentityHashMap, JavaMath, JavaUtilList,
};
use crate::bindings::mc::McChunkPos;
use crate::bindings::mc_scheduler::{
    McChunkDependencies, McChunkGenerationTask, McChunkPyramid, McChunkResult, McChunkStatus,
    McChunkStep, McGenerationChunkHolder, McStaticCache2D,
};
use crate::modules::scheduler::callbacks::SchedulerNodeDone;
use crate::modules::scheduler::host::SchedulerHost;
use crate::modules::scheduler::node::SchedulerNode;
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::modules::scheduler::task::SchedulerTask;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerGraph"))]
pub struct SchedulerGraph;

#[mocha_class_impl]
impl SchedulerGraph {
    pub fn on_node_future_done(node: SchedulerNode, value: JvmObject, throwable: JvmObject) {
        let mut success: bool = false;
        if throwable == JvmObject::null() {
            if value != JvmObject::null() {
                let result: McChunkResult = value.cast::<McChunkResult>();
                success = McChunkResult::is_success(result);
            }
        }
        SchedulerHost::lock();
        mocha_jvm::try_catch! {
            try {
                Self::complete_node_locked(node, success);
            } finally {
                SchedulerHost::unlock();
            }
        }
    }

    pub fn complete_node_locked(node: SchedulerNode, success: bool) {
        let state: i32 = node.state;
        if state == 3 || state == 4 {
            return;
        }
        if success {
            let runtime_value: SchedulerRuntime = node.runtime;
            node.state = 3;
            runtime_value.active_nodes = runtime_value.active_nodes - 1;
            Self::notify_tasks_locked(node, false);
            let dependents: JavaArrayList = node.dependents;
            let count: i32 = JavaArrayList::size(dependents);
            let mut index: i32 = 0;
            while index < count {
                let dependent: SchedulerNode = JavaArrayList::get(dependents, index);
                let state: i32 = dependent.state;
                if state == 0 {
                    let waiting: i32 = dependent.waiting;
                    let next_waiting: i32 = waiting - 1;
                    dependent.waiting = next_waiting;
                    if next_waiting <= 0 {
                        if dependent.failed {
                            Self::fail_node_locked(dependent);
                        } else {
                            Self::enqueue_node_locked(dependent);
                        }
                    }
                }
                index = index + 1;
            }
            JavaArrayList::clear(dependents);
            let tasks: JavaArrayList = node.tasks;
            JavaArrayList::clear(tasks);
        } else {
            Self::fail_node_locked(node);
        }
    }

    pub fn fail_node_locked(start: SchedulerNode) {
        let stack: JavaArrayList = JavaArrayList::new();
        let start_state: i32 = start.state;
        if start_state != 3 && start_state != 4 {
            start.failed = true;
            start.state = 4;
            let runtime_value: SchedulerRuntime = start.runtime;
            runtime_value.active_nodes = runtime_value.active_nodes - 1;
            Self::remove_slot_locked(start);
            let _added: bool = JavaArrayList::add(stack, start);
        }
        while JavaArrayList::size(stack) > 0 {
            let current_index: i32 = JavaArrayList::size(stack) - 1;
            let current: SchedulerNode = JavaArrayList::remove(stack, current_index);
            Self::notify_tasks_locked(current, true);
            let dependents: JavaArrayList = current.dependents;
            let count: i32 = JavaArrayList::size(dependents);
            let mut index: i32 = 0;
            while index < count {
                let dependent: SchedulerNode = JavaArrayList::get(dependents, index);
                let state: i32 = dependent.state;
                if state != 3 && state != 4 {
                    dependent.failed = true;
                    dependent.state = 4;
                    let runtime_value: SchedulerRuntime = dependent.runtime;
                    runtime_value.active_nodes = runtime_value.active_nodes - 1;
                    Self::remove_slot_locked(dependent);
                    let _added: bool = JavaArrayList::add(stack, dependent);
                }
                index = index + 1;
            }
            JavaArrayList::clear(dependents);
            let tasks: JavaArrayList = current.tasks;
            JavaArrayList::clear(tasks);
        }
    }

    pub fn remove_slot_locked(node_value: SchedulerNode) {
        let runtime_value: SchedulerRuntime = node_value.runtime;
        let slots_map: JavaIdentityHashMap = runtime_value.holder_slots;
        let slots: JavaArrayList = JavaIdentityHashMap::get(slots_map, node_value.holder);
        if slots != JvmObject::null() {
            let index: i32 = node_value.status_index;
            let current: SchedulerNode = JavaArrayList::get(slots, index);
            if current == node_value {
                let _old: JvmObject = JavaArrayList::set(slots, index, JvmObject::null());
            }
        }
    }

    pub fn notify_tasks_locked(node: SchedulerNode, failed: bool) {
        let tasks: JavaArrayList = node.tasks;
        let count: i32 = JavaArrayList::size(tasks);
        let mut index: i32 = 0;
        while index < count {
            let task_value: SchedulerTask = JavaArrayList::get(tasks, index);
            if !task_value.finished {
                if failed {
                    task_value.failed = true;
                }
                task_value.pending = task_value.pending - 1;
                let pending: i32 = task_value.pending;
                if pending <= 0 {
                    Self::advance_task_locked(task_value);
                }
            }
            index = index + 1;
        }
    }

    pub fn advance_task_locked(task_value: SchedulerTask) {
        let mut running: bool = true;
        while running {
            let runtime_value: SchedulerRuntime = task_value.runtime;
            if task_value.finished {
                running = false;
            } else if task_value.failed || task_value.cancelled || runtime_value.closed {
                if task_value.pending <= 0 {
                    Self::finish_task_locked(task_value, task_value.failed);
                }
                running = false;
            } else if task_value.pending > 0 {
                running = false;
            } else {
                let phase: i32 = task_value.phase;
                if phase == 0 {
                    let can_load: bool = McChunkGenerationTask::crema_can_load_without_generation(
                        task_value.java_task,
                    );
                    task_value.phase = 2;
                    if can_load {
                        Self::expand_all_layers_locked(task_value, false);
                    } else {
                        Self::schedule_big_empty_locked(task_value);
                        Self::expand_all_layers_locked(task_value, true);
                    }
                } else {
                    Self::finish_task_locked(task_value, task_value.failed);
                    running = false;
                }
            }
        }
    }

    pub fn finish_task_locked(task_value: SchedulerTask, _failed: bool) {
        if task_value.finished {
            return;
        }
        task_value.finished = true;
        let runtime_value: SchedulerRuntime = task_value.runtime;
        runtime_value.active_tasks = runtime_value.active_tasks - 1;
        let tasks_list: JavaArrayList = runtime_value.tasks;
        let _removed: bool = JavaArrayList::remove_item(tasks_list, task_value);
        SchedulerHost::unregister_task(task_value.java_task);
        McChunkGenerationTask::crema_release_claim(task_value.java_task);
        if runtime_value.active_tasks == 0 && runtime_value.active_nodes == 0 {
            let slots_map: JavaIdentityHashMap = runtime_value.holder_slots;
            JavaIdentityHashMap::clear(slots_map);
            JavaArrayList::clear(tasks_list);
        }
    }

    pub fn submit_task_locked(runtime_value: SchedulerRuntime, java_task: McChunkGenerationTask) {
        let center_holder: McGenerationChunkHolder = McChunkGenerationTask::get_center(java_task);
        let cache: McStaticCache2D = McChunkGenerationTask::crema_cache(java_task);
        let target_status: McChunkStatus = McChunkGenerationTask::target_status(java_task);
        let target_index: i32 = McChunkStatus::get_index(target_status);
        let pos: McChunkPos = McGenerationChunkHolder::get_pos(center_holder);
        let center_x: i32 = McChunkPos::x(pos);
        let center_z: i32 = McChunkPos::z(pos);
        let task_seq: i64 = SchedulerHost::next_sequence();
        let task_value: SchedulerTask = SchedulerTask::new(
            runtime_value,
            java_task,
            cache,
            target_status,
            target_index,
            center_x,
            center_z,
            task_seq,
        );
        let tasks_list: JavaArrayList = runtime_value.tasks;
        let _added: bool = JavaArrayList::add(tasks_list, task_value);
        runtime_value.active_tasks = runtime_value.active_tasks + 1;
        SchedulerHost::register_task(java_task, task_value);
        if McChunkGenerationTask::crema_is_marked_for_cancellation(java_task) {
            task_value.cancelled = true;
            Self::finish_task_locked(task_value, true);
            return;
        }
        Self::schedule_initial_empty_locked(task_value);
        if task_value.pending <= 0 {
            Self::advance_task_locked(task_value);
        }
    }

    pub fn schedule_initial_empty_locked(task_value: SchedulerTask) {
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let loading_pyramid: McChunkPyramid = runtime_value.loading_pyramid;
        let target_status: McChunkStatus = task_value.target_status;
        let target_step: McChunkStep = McChunkPyramid::get_step_to(loading_pyramid, target_status);
        let empty_status: McChunkStatus = McChunkStatus::empty();
        let radius: i32 = McChunkStep::get_accumulated_radius_of(target_step, empty_status);
        let empty_step: McChunkStep = McChunkPyramid::get_step_to(loading_pyramid, empty_status);
        let cache: McStaticCache2D = task_value.cache;
        Self::schedule_square_locked(runtime_value, task_value, 0, radius, empty_step, cache);
    }

    pub fn schedule_big_empty_locked(task_value: SchedulerTask) {
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let generation_pyramid: McChunkPyramid = runtime_value.generation_pyramid;
        let loading_pyramid: McChunkPyramid = runtime_value.loading_pyramid;
        let target_status: McChunkStatus = task_value.target_status;
        let target_step: McChunkStep =
            McChunkPyramid::get_step_to(generation_pyramid, target_status);
        let empty_status: McChunkStatus = McChunkStatus::empty();
        let radius: i32 = McChunkStep::get_accumulated_radius_of(target_step, empty_status);
        let empty_step: McChunkStep = McChunkPyramid::get_step_to(loading_pyramid, empty_status);
        let cache: McStaticCache2D = task_value.cache;
        Self::schedule_square_locked(runtime_value, task_value, 0, radius, empty_step, cache);
    }

    pub fn schedule_square_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        status_index: i32,
        radius: i32,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) {
        let center_x: i32 = task_value.center_x;
        let center_z: i32 = task_value.center_z;
        let min_x: i32 = center_x - radius;
        let max_x: i32 = center_x + radius;
        let min_z: i32 = center_z - radius;
        let max_z: i32 = center_z + radius;
        let mut x: i32 = min_x;
        while x <= max_x {
            let mut z: i32 = min_z;
            while z <= max_z {
                let holder_value: McGenerationChunkHolder = McStaticCache2D::get(cache, x, z);
                let _node_value: SchedulerNode = Self::ensure_node_locked(
                    runtime_value,
                    task_value,
                    holder_value,
                    status_index,
                    step_value,
                    cache,
                );
                z = z + 1;
            }
            x = x + 1;
        }
    }

    pub fn expand_all_layers_locked(task_value: SchedulerTask, use_generation: bool) {
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let cache: McStaticCache2D = task_value.cache;
        let target_status: McChunkStatus = task_value.target_status;
        let target_index: i32 = task_value.target_index;
        let status_list: JavaUtilList = runtime_value.status_list;
        let source_pyramid: McChunkPyramid = if use_generation {
            runtime_value.generation_pyramid
        } else {
            runtime_value.loading_pyramid
        };
        let target_step: McChunkStep = McChunkPyramid::get_step_to(source_pyramid, target_status);
        let center_x: i32 = task_value.center_x;
        let center_z: i32 = task_value.center_z;
        let mut status_index: i32 = 1;
        while status_index <= target_index {
            let status: McChunkStatus = JavaUtilList::get(status_list, status_index);
            let radius: i32 = McChunkStep::get_accumulated_radius_of(target_step, status);
            let min_x: i32 = center_x - radius;
            let max_x: i32 = center_x + radius;
            let min_z: i32 = center_z - radius;
            let max_z: i32 = center_z + radius;
            let mut x: i32 = min_x;
            while x <= max_x {
                let mut z: i32 = min_z;
                while z <= max_z {
                    let holder_value: McGenerationChunkHolder = McStaticCache2D::get(cache, x, z);
                    let persisted: McChunkStatus =
                        McGenerationChunkHolder::get_persisted_status(holder_value);
                    let mut use_gen: bool = true;
                    if persisted != JvmObject::null() {
                        use_gen = McChunkStatus::is_after(status, persisted);
                    }
                    let pyramid: McChunkPyramid = if use_gen {
                        runtime_value.generation_pyramid
                    } else {
                        runtime_value.loading_pyramid
                    };
                    let step_value: McChunkStep = McChunkPyramid::get_step_to(pyramid, status);
                    let _node_value: SchedulerNode = Self::ensure_node_locked(
                        runtime_value,
                        task_value,
                        holder_value,
                        status_index,
                        step_value,
                        cache,
                    );
                    z = z + 1;
                }
                x = x + 1;
            }
            status_index = status_index + 1;
        }
    }

    pub fn slots_for_holder_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
    ) -> JavaArrayList {
        let slots_map: JavaIdentityHashMap = runtime_value.holder_slots;
        let existing: JavaArrayList = JavaIdentityHashMap::get(slots_map, holder_value);
        if existing != JvmObject::null() {
            return existing;
        }
        let slots: JavaArrayList = JavaArrayList::new();
        let mut index: i32 = 0;
        while index < 10 {
            let _added: bool = JavaArrayList::add(slots, JvmObject::null());
            index = index + 1;
        }
        let _old: JvmObject = JavaIdentityHashMap::put(slots_map, holder_value, slots);
        slots
    }

    pub fn ensure_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        holder_value: McGenerationChunkHolder,
        status_index: i32,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let slots: JavaArrayList = Self::slots_for_holder_locked(runtime_value, holder_value);
        let existing: SchedulerNode = JavaArrayList::get(slots, status_index);
        if existing != JvmObject::null() {
            Self::add_waiter_locked(existing, task_value);
            return existing;
        }
        let sequence: i64 = SchedulerHost::next_sequence();
        let write_radius: i32 = McChunkStep::block_state_write_radius(step_value);
        let mut feature_rank: i64 = -1i64;
        if write_radius > 0 {
            feature_rank = sequence;
        }
        let node_value: SchedulerNode = SchedulerNode::new(
            runtime_value,
            holder_value,
            status_index,
            step_value,
            cache,
            sequence,
            task_value.task_seq,
            feature_rank,
        );
        let _old: JvmObject = JavaArrayList::set(slots, status_index, node_value);
        runtime_value.active_nodes = runtime_value.active_nodes + 1;
        Self::add_waiter_locked(node_value, task_value);
        Self::expand_node_deps_locked(runtime_value, task_value, node_value, step_value, cache);
        if !node_value.failed && write_radius > 0 {
            Self::register_write_order_locked(
                runtime_value,
                node_value,
                holder_value,
                cache,
                write_radius,
            );
        }
        Self::finalize_node_locked(runtime_value, node_value);
        node_value
    }

    pub fn expand_node_deps_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        node_value: SchedulerNode,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) {
        let deps: McChunkDependencies = McChunkStep::direct_dependencies(step_value);
        let size: i32 = McChunkDependencies::size(deps);
        if size <= 0 {
            return;
        }
        let max_radius: i32 = size - 1;
        let holder_value: McGenerationChunkHolder = node_value.holder;
        let pos: McChunkPos = McGenerationChunkHolder::get_pos(holder_value);
        let x: i32 = McChunkPos::x(pos);
        let z: i32 = McChunkPos::z(pos);
        let mut dx: i32 = -max_radius;
        while dx <= max_radius {
            let mut dz: i32 = -max_radius;
            while dz <= max_radius {
                let abs_x: i32 = JavaMath::abs(dx);
                let abs_z: i32 = JavaMath::abs(dz);
                let distance: i32 = JavaMath::max(abs_x, abs_z);
                if distance < size {
                    let dep_status: McChunkStatus = McChunkDependencies::get(deps, distance);
                    let dep_index: i32 = McChunkStatus::get_index(dep_status);
                    let dep_holder: McGenerationChunkHolder =
                        McStaticCache2D::get(cache, x + dx, z + dz);
                    let dep_step: McChunkStep = Self::step_for_holder_locked(
                        runtime_value,
                        dep_holder,
                        dep_status,
                        dep_index,
                    );
                    let dep_node: SchedulerNode = Self::ensure_node_locked(
                        runtime_value,
                        task_value,
                        dep_holder,
                        dep_index,
                        dep_step,
                        cache,
                    );
                    Self::add_edge_locked(dep_node, node_value);
                }
                dz = dz + 1;
            }
            dx = dx + 1;
        }
    }

    pub fn step_for_holder_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
        status_value: McChunkStatus,
        status_index: i32,
    ) -> McChunkStep {
        let loading_pyramid: McChunkPyramid = runtime_value.loading_pyramid;
        if status_index == 0 {
            return McChunkPyramid::get_step_to(loading_pyramid, status_value);
        }
        let persisted: McChunkStatus = McGenerationChunkHolder::get_persisted_status(holder_value);
        let mut use_gen: bool = true;
        if persisted != JvmObject::null() {
            use_gen = McChunkStatus::is_after(status_value, persisted);
        }
        if use_gen {
            let generation_pyramid: McChunkPyramid = runtime_value.generation_pyramid;
            return McChunkPyramid::get_step_to(generation_pyramid, status_value);
        }
        McChunkPyramid::get_step_to(loading_pyramid, status_value)
    }

    pub fn add_edge_locked(dependency: SchedulerNode, dependent: SchedulerNode) {
        if dependency == dependent {
            return;
        }
        let state: i32 = dependency.state;
        if state == 3 {
            return;
        }
        if state == 4 {
            dependent.failed = true;
            return;
        }
        dependent.waiting = dependent.waiting + 1;
        let dependents: JavaArrayList = dependency.dependents;
        let _added: bool = JavaArrayList::add(dependents, dependent);
    }

    pub fn register_write_order_locked(
        runtime_value: SchedulerRuntime,
        node_value: SchedulerNode,
        holder_value: McGenerationChunkHolder,
        cache: McStaticCache2D,
        write_radius: i32,
    ) {
        let rank: i64 = node_value.feature_rank;
        let status_index: i32 = node_value.status_index;
        let pos: McChunkPos = McGenerationChunkHolder::get_pos(holder_value);
        let x: i32 = McChunkPos::x(pos);
        let z: i32 = McChunkPos::z(pos);
        let range: i32 = write_radius * 2;
        let mut dx: i32 = -range;
        while dx <= range {
            let mut dz: i32 = -range;
            while dz <= range {
                if dx != 0 || dz != 0 {
                    let other_holder: McGenerationChunkHolder =
                        McStaticCache2D::get(cache, x + dx, z + dz);
                    let slots: JavaArrayList =
                        Self::slots_for_holder_locked(runtime_value, other_holder);
                    let other_node: SchedulerNode = JavaArrayList::get(slots, status_index);
                    if other_node != JvmObject::null() {
                        let other_radius: i32 =
                            McChunkStep::block_state_write_radius(other_node.step);
                        if other_radius > 0 {
                            let other_rank: i64 = other_node.feature_rank;
                            if rank > other_rank {
                                Self::add_edge_locked(other_node, node_value);
                            } else if rank < other_rank {
                                let other_state: i32 = other_node.state;
                                if other_state == 0 {
                                    Self::add_edge_locked(node_value, other_node);
                                } else if other_state != 3 && other_state != 4 {
                                    node_value.failed = true;
                                }
                            }
                        }
                    }
                }
                dz = dz + 1;
            }
            dx = dx + 1;
        }
    }

    pub fn finalize_node_locked(runtime_value: SchedulerRuntime, node_value: SchedulerNode) {
        if node_value.failed {
            Self::fail_node_locked(node_value);
            return;
        }
        let state: i32 = node_value.state;
        if state != 0 {
            return;
        }
        let waiting: i32 = node_value.waiting;
        if waiting > 0 {
            return;
        }
        if runtime_value.closed {
            Self::fail_node_locked(node_value);
            return;
        }
        Self::enqueue_node_locked(node_value);
    }

    pub fn add_waiter_locked(node_value: SchedulerNode, task_value: SchedulerTask) {
        if task_value.finished {
            return;
        }
        let state: i32 = node_value.state;
        if state == 3 {
            return;
        }
        if state == 4 {
            task_value.failed = true;
            return;
        }
        if node_value.last_waiter_task == task_value.task_seq {
            return;
        }
        node_value.last_waiter_task = task_value.task_seq;
        let tasks: JavaArrayList = node_value.tasks;
        let _added: bool = JavaArrayList::add(tasks, task_value);
        task_value.pending = task_value.pending + 1;
    }

    pub fn enqueue_node_locked(node_value: SchedulerNode) {
        let runtime_value: SchedulerRuntime = node_value.runtime;
        if runtime_value.closed {
            Self::fail_node_locked(node_value);
            return;
        }
        let state: i32 = node_value.state;
        if state != 0 {
            return;
        }
        let holder: McGenerationChunkHolder = node_value.holder;
        let level: i32 = McGenerationChunkHolder::get_queue_level(holder);
        node_value.priority = level;
        node_value.state = 1;
        SchedulerHost::push_ready_locked(node_value);
        SchedulerHost::signal_workers_locked();
    }

    pub fn execute_node(node_value: SchedulerNode) {
        let runtime_value: SchedulerRuntime = node_value.runtime;
        let future: JavaCompletableFuture = McGenerationChunkHolder::crema_apply_step(
            node_value.holder,
            node_value.step,
            runtime_value.chunk_map,
            node_value.cache,
        );
        let callback: SchedulerNodeDone = SchedulerNodeDone::new(node_value);
        let _ignored: JavaCompletableFuture =
            JavaCompletableFuture::when_complete(future, callback);
    }

    pub fn close_runtime_locked(runtime_value: SchedulerRuntime) {
        runtime_value.closed = true;
    }
}
