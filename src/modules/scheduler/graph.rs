//! DAG expansion, dependency edges, task phase machine, and callbacks.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{
    JavaArrayList, JavaCollections, JavaCompletableFuture, JavaIdentityHashMap, JavaUtilList,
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
use crate::modules::scheduler::slots::SchedulerSlots;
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
            let count: i32 = SchedulerNode::dependent_count(node);
            let mut index: i32 = 0;
            while index < count {
                let dependent: SchedulerNode = SchedulerNode::take_dependent(node, index);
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
            SchedulerNode::finish_dependents(node);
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
            let count: i32 = SchedulerNode::dependent_count(current);
            let mut index: i32 = 0;
            while index < count {
                let dependent: SchedulerNode = SchedulerNode::take_dependent(current, index);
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
            SchedulerNode::finish_dependents(current);
        }
    }

    pub fn remove_slot_locked(node_value: SchedulerNode) {
        let runtime_value: SchedulerRuntime = node_value.runtime;
        let slots_map: JavaIdentityHashMap = runtime_value.holder_slots;
        let slots: SchedulerSlots = JavaIdentityHashMap::get(slots_map, node_value.holder);
        if slots != JvmObject::null() {
            let index: i32 = node_value.status_index;
            let current: SchedulerNode = SchedulerSlots::get(slots, index);
            if current == node_value {
                SchedulerSlots::clear(slots, index);
            }
        }
    }

    pub fn notify_tasks_locked(node: SchedulerNode, failed: bool) {
        let count: i32 = SchedulerNode::task_count(node);
        let mut index: i32 = 0;
        while index < count {
            let task_value: SchedulerTask = SchedulerNode::take_task(node, index);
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
        SchedulerNode::finish_tasks(node);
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
            runtime_value.grid_size = 0;
            runtime_value.slot_grid = Self::empty_grid();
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
        Self::ensure_grid_locked(runtime_value, task_value);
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
                    x,
                    z,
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
                        x,
                        z,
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

    pub fn ensure_grid_locked(runtime_value: SchedulerRuntime, task_value: SchedulerTask) {
        if runtime_value.grid_size > 0 {
            return;
        }
        // One grid per active batch. Normal chunk batches stay inside this
        // 64x64 window; anything outside is still handled by `holder_slots`.
        let size: i32 = 64;
        let total: i32 = size * size;
        let grid: Array<JvmObject> =
            JavaUtilList::to_array(JavaCollections::n_copies(total, JvmObject::null()));
        runtime_value.slot_grid = grid;
        let half_size: i32 = size / 2;
        runtime_value.grid_min_x = task_value.center_x - half_size;
        runtime_value.grid_min_z = task_value.center_z - half_size;
        runtime_value.grid_size = size;
    }

    pub fn empty_grid() -> Array<JvmObject> {
        JavaUtilList::to_array(JavaCollections::n_copies(0, JvmObject::null()))
    }

    pub fn grid_slots_locked(runtime_value: SchedulerRuntime, x: i32, z: i32) -> JvmObject {
        let size: i32 = runtime_value.grid_size;
        if size <= 0 {
            return JvmObject::null();
        }
        let grid_x: i32 = x - runtime_value.grid_min_x;
        let grid_z: i32 = z - runtime_value.grid_min_z;
        if grid_x < 0 || grid_x >= size || grid_z < 0 || grid_z >= size {
            return JvmObject::null();
        }
        let grid: Array<JvmObject> = runtime_value.slot_grid;
        grid[grid_z * size + grid_x]
    }

    pub fn store_grid_slots_locked(
        runtime_value: SchedulerRuntime,
        x: i32,
        z: i32,
        slots: SchedulerSlots,
    ) {
        let size: i32 = runtime_value.grid_size;
        if size <= 0 {
            return;
        }
        let grid_x: i32 = x - runtime_value.grid_min_x;
        let grid_z: i32 = z - runtime_value.grid_min_z;
        if grid_x < 0 || grid_x >= size || grid_z < 0 || grid_z >= size {
            return;
        }
        let mut grid: Array<JvmObject> = runtime_value.slot_grid;
        grid[grid_z * size + grid_x] = slots;
    }

    pub fn slots_for_position_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
        x: i32,
        z: i32,
    ) -> SchedulerSlots {
        // The grid hit avoids both the identity-map probe and holder lookup.
        let cached: JvmObject = Self::grid_slots_locked(runtime_value, x, z);
        if cached != JvmObject::null() {
            return cached.cast::<SchedulerSlots>();
        }
        Self::load_slots_for_position_locked(runtime_value, holder_value, x, z)
    }

    pub fn load_slots_for_position_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
        x: i32,
        z: i32,
    ) -> SchedulerSlots {
        let slots: SchedulerSlots = Self::slots_for_holder_locked(runtime_value, holder_value);
        Self::store_grid_slots_locked(runtime_value, x, z, slots);
        slots
    }

    pub fn slots_for_dependency_locked(
        runtime_value: SchedulerRuntime,
        x: i32,
        z: i32,
        cache: McStaticCache2D,
    ) -> SchedulerSlots {
        let cached: JvmObject = Self::grid_slots_locked(runtime_value, x, z);
        if cached != JvmObject::null() {
            return cached.cast::<SchedulerSlots>();
        }
        Self::load_slots_for_dependency_locked(runtime_value, x, z, cache)
    }

    pub fn load_slots_for_dependency_locked(
        runtime_value: SchedulerRuntime,
        x: i32,
        z: i32,
        cache: McStaticCache2D,
    ) -> SchedulerSlots {
        let holder_value: McGenerationChunkHolder = McStaticCache2D::get(cache, x, z);
        let slots: SchedulerSlots = Self::slots_for_holder_locked(runtime_value, holder_value);
        Self::store_grid_slots_locked(runtime_value, x, z, slots);
        slots
    }

    pub fn slots_for_holder_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
    ) -> SchedulerSlots {
        let slots_map: JavaIdentityHashMap = runtime_value.holder_slots;
        let existing: SchedulerSlots = JavaIdentityHashMap::get(slots_map, holder_value);
        if existing != JvmObject::null() {
            return existing;
        }
        let slots: SchedulerSlots = SchedulerSlots::new();
        let _old: JvmObject = JavaIdentityHashMap::put(slots_map, holder_value, slots);
        slots
    }

    pub fn ensure_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        holder_value: McGenerationChunkHolder,
        x: i32,
        z: i32,
        status_index: i32,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let slots: SchedulerSlots =
            Self::slots_for_position_locked(runtime_value, holder_value, x, z);
        let existing: SchedulerNode = SchedulerSlots::get(slots, status_index);
        if existing != JvmObject::null() {
            Self::add_waiter_locked(existing, task_value);
            return existing;
        }
        Self::create_node_locked(
            runtime_value,
            task_value,
            holder_value,
            status_index,
            slots,
            step_value,
            cache,
        )
    }

    pub fn create_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        holder_value: McGenerationChunkHolder,
        status_index: i32,
        slots: SchedulerSlots,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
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
        SchedulerSlots::set(slots, status_index, node_value);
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
        let holder_value: McGenerationChunkHolder = node_value.holder;
        let pos: McChunkPos = McGenerationChunkHolder::get_pos(holder_value);
        let x: i32 = McChunkPos::x(pos);
        let z: i32 = McChunkPos::z(pos);
        // Walk Chebyshev rings so each distance looks up its dependency status
        // once. This visits exactly the same square as the old row-major scan,
        // but avoids per-cell abs/max and repeated status lookups.
        let mut distance: i32 = 0;
        while distance < size {
            let dep_status: McChunkStatus = McChunkDependencies::get(deps, distance);
            let dep_index: i32 = McChunkStatus::get_index(dep_status);
            if distance == 0 {
                let dep_node: SchedulerNode = Self::dependency_node_locked(
                    runtime_value,
                    task_value,
                    x,
                    z,
                    dep_status,
                    dep_index,
                    cache,
                );
                Self::add_edge_locked(dep_node, node_value);
            } else {
                let mut dx: i32 = -distance;
                while dx <= distance {
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + dx,
                        z - distance,
                        dep_status,
                        dep_index,
                        cache,
                    );
                    Self::add_edge_locked(dep_node, node_value);
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + dx,
                        z + distance,
                        dep_status,
                        dep_index,
                        cache,
                    );
                    Self::add_edge_locked(dep_node, node_value);
                    dx = dx + 1;
                }
                let inner: i32 = distance - 1;
                let mut dz: i32 = -inner;
                while dz <= inner {
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x - distance,
                        z + dz,
                        dep_status,
                        dep_index,
                        cache,
                    );
                    Self::add_edge_locked(dep_node, node_value);
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + distance,
                        z + dz,
                        dep_status,
                        dep_index,
                        cache,
                    );
                    Self::add_edge_locked(dep_node, node_value);
                    dz = dz + 1;
                }
            }
            distance = distance + 1;
        }
    }

    pub fn dependency_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        dep_x: i32,
        dep_z: i32,
        dep_status: McChunkStatus,
        dep_index: i32,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let slots: SchedulerSlots =
            Self::slots_for_dependency_locked(runtime_value, dep_x, dep_z, cache);
        let existing: SchedulerNode = SchedulerSlots::get(slots, dep_index);
        if existing != JvmObject::null() {
            if existing.last_waiter_task != task_value.task_seq {
                Self::add_waiter_locked(existing, task_value);
            }
            return existing;
        }
        Self::create_dependency_node_locked(
            runtime_value,
            task_value,
            dep_x,
            dep_z,
            dep_status,
            dep_index,
            slots,
            cache,
        )
    }

    pub fn create_dependency_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        dep_x: i32,
        dep_z: i32,
        dep_status: McChunkStatus,
        dep_index: i32,
        slots: SchedulerSlots,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let dep_holder: McGenerationChunkHolder = McStaticCache2D::get(cache, dep_x, dep_z);
        let dep_step: McChunkStep =
            Self::step_for_holder_locked(runtime_value, dep_holder, dep_status, dep_index);
        Self::create_node_locked(
            runtime_value,
            task_value,
            dep_holder,
            dep_index,
            slots,
            dep_step,
            cache,
        )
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
        SchedulerNode::add_dependent(dependency, dependent);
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
                    let slots: SchedulerSlots = Self::slots_for_position_locked(
                        runtime_value,
                        other_holder,
                        x + dx,
                        z + dz,
                    );
                    let other_node: SchedulerNode = SchedulerSlots::get(slots, status_index);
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
        SchedulerNode::add_task(node_value, task_value);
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
