//! Scheduler DAG lifecycle and task progress.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaArrayList, JavaCompletableFuture, JavaIdentityHashMap};
use crate::bindings::mc::McChunkPos;
use crate::bindings::mc_scheduler::{
    McChunkGenerationTask, McChunkResult, McChunkStatus, McChunkStep, McGenerationChunkHolder,
    McStaticCache2D,
};
use crate::modules::scheduler::callbacks::SchedulerNodeDone;
use crate::modules::scheduler::host::SchedulerHost;
use crate::modules::scheduler::layout::SchedulerLayout;
use crate::modules::scheduler::meta::SchedulerStatusMeta;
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
        SchedulerHost::complete_node_async(node, success);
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
            if SchedulerNode::task_count(node) > 0 {
                Self::notify_tasks_locked(node, false);
            }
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
                        } else if dependent.is_barrier {
                            Self::complete_node_locked(dependent, true);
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
        if node_value.is_barrier {
            return;
        }
        let runtime_value: SchedulerRuntime = node_value.runtime;
        let grid_index: i32 = node_value.grid_index;
        if grid_index >= 0 {
            let mut grid: Array<JvmObject> = runtime_value.slot_grid;
            let current: SchedulerNode = grid[grid_index].cast::<SchedulerNode>();
            if current == node_value {
                grid[grid_index] = JvmObject::null();
            }
            return;
        }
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
        if task_value.finished || task_value.pending > 0 {
            return;
        }
        let runtime_value: SchedulerRuntime = task_value.runtime;
        if task_value.phase == 0 {
            Self::drain_phase0_tasks_locked(runtime_value);
        } else {
            Self::finish_task_locked(task_value, task_value.failed);
        }
    }

    pub fn drain_phase0_tasks_locked(runtime_value: SchedulerRuntime) {
        let tasks_list: JavaArrayList = runtime_value.tasks;
        let mut index: i32 = 0;
        let mut blocked: bool = false;
        while !blocked && index < JavaArrayList::size(tasks_list) {
            let task_value: SchedulerTask =
                JavaArrayList::get(tasks_list, index).cast::<SchedulerTask>();
            if task_value.finished {
                index = index + 1;
            } else if task_value.phase == 0 {
                if task_value.failed || task_value.cancelled || runtime_value.closed {
                    if task_value.pending <= 0 {
                        Self::finish_task_locked(task_value, task_value.failed);
                    } else {
                        blocked = true;
                    }
                } else if task_value.pending <= 0 {
                    Self::expand_task_locked(task_value);
                    if !task_value.finished && task_value.pending <= 0 {
                        Self::finish_task_locked(task_value, task_value.failed);
                    } else if !task_value.finished {
                        index = index + 1;
                    }
                } else {
                    blocked = true;
                }
            } else {
                index = index + 1;
            }
        }
    }

    pub fn expand_task_locked(task_value: SchedulerTask) {
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let can_load: bool =
            McChunkGenerationTask::crema_can_load_without_generation(task_value.java_task);
        task_value.phase = 2;
        let metas: Array<JvmObject> = runtime_value.metas;
        let target_meta: SchedulerStatusMeta =
            metas[task_value.target_index].cast::<SchedulerStatusMeta>();
        if can_load {
            task_value.layer_radius_plan = target_meta.load_radius_plan;
            task_value.waiter_floor = Self::covered_load_waiter_floor(task_value);
            SchedulerLayout::expand_all_layers_locked(task_value, false);
        } else {
            task_value.layer_radius_plan = target_meta.gen_radius_plan;
            let floor: i32 = Self::covered_waiter_floor(task_value);
            task_value.waiter_floor = floor;
            if floor < 1 {
                SchedulerLayout::schedule_big_empty_locked(task_value);
            }
            SchedulerLayout::expand_all_layers_locked(task_value, true);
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
            runtime_value.slot_grid = runtime_value.empty_objects;
            let segment_tables: Array<JvmObject> = runtime_value.segment_tables;
            let mut table_index: i32 = 0;
            while table_index < 10 {
                segment_tables[table_index] = JvmObject::null();
                table_index = table_index + 1;
            }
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
        SchedulerLayout::ensure_grid_locked(runtime_value, task_value);
        SchedulerLayout::schedule_initial_empty_locked(task_value);
        if task_value.pending <= 0 {
            Self::advance_task_locked(task_value);
        }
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
        if node_value.status_index < task_value.waiter_floor {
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

    pub fn touch_waiter_locked(node_value: SchedulerNode, task_value: SchedulerTask) {
        if node_value.last_waiter_task != task_value.task_seq
            && node_value.status_index >= task_value.waiter_floor
        {
            Self::add_waiter_locked(node_value, task_value);
        }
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
        if JavaCompletableFuture::is_done(future) {
            let mut success: bool = false;
            mocha_jvm::try_catch! {
                try {
                    let value: JvmObject = JavaCompletableFuture::join(future);
                    if value != JvmObject::null() {
                        let result: McChunkResult = value.cast::<McChunkResult>();
                        success = McChunkResult::is_success(result);
                    }
                } catch (_err: JvmObject) {
                    success = false;
                }
            }
            SchedulerHost::complete_node_async(node_value, success);
            return;
        }
        let callback: SchedulerNodeDone = SchedulerNodeDone::new(node_value);
        let _ignored: JavaCompletableFuture =
            JavaCompletableFuture::when_complete(future, callback);
    }

    pub fn close_runtime_locked(runtime_value: SchedulerRuntime) {
        runtime_value.closed = true;
    }

    // For a generation task each layer is a centered square whose radius
    // shrinks as status increases. Higher generation steps depend on lower
    // statuses in rings around themselves. Waiting only on status K..target
    // still proves completion of every lower layer when:
    //   1. status 1 always depends on the same-position EMPTY node, and
    //   2. each status m step's leading dependency ring for status m-1 has
    //      radius halo such that R[m-1] == R[m] + halo, and
    //   3. when halo > 0, every status-m node on the boundary of layer m uses
    //      the generation step (interior nodes are covered by their own
    //      same-position dependency, while the boundary halo reaches outward).
    // RETURNING the largest covered K skips redundant low-layer waiters; K=1
    // still skips only the EMPTY layer, and K=0 falls back to full tracking.
    pub fn covered_waiter_floor(task_value: SchedulerTask) -> i32 {
        let target_index: i32 = task_value.target_index;
        if target_index < 1 {
            return 0;
        }
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let metas: Array<JvmObject> = runtime_value.metas;
        let target_meta: SchedulerStatusMeta = metas[target_index].cast::<SchedulerStatusMeta>();
        let radius_plan: i64 = target_meta.gen_radius_plan;
        let radius0: i32 = SchedulerStatusMeta::radius(radius_plan, 0);
        let radius1: i32 = SchedulerStatusMeta::radius(radius_plan, 1);
        if radius0 != radius1 {
            return 0;
        }
        let status1_meta: SchedulerStatusMeta = metas[1].cast::<SchedulerStatusMeta>();
        if status1_meta.gen_dep_size < 1 || status1_meta.load_dep_size < 1 {
            return 0;
        }
        if SchedulerStatusMeta::dep_index(status1_meta.gen_dep_plan, 0) != 0 {
            return 0;
        }
        if SchedulerStatusMeta::dep_index(status1_meta.load_dep_plan, 0) != 0 {
            return 0;
        }
        let mut floor: i32 = 1;
        let mut status_index: i32 = 2;
        let mut covered: bool = true;
        while status_index <= target_index && covered {
            let meta_value: SchedulerStatusMeta = metas[status_index].cast::<SchedulerStatusMeta>();
            let previous: i32 = status_index - 1;
            let mut distance: i32 = 0;
            while distance < meta_value.gen_dep_size
                && SchedulerStatusMeta::dep_index(meta_value.gen_dep_plan, distance) == previous
            {
                distance = distance + 1;
            }
            if distance == 0 {
                covered = false;
            } else {
                let halo_radius: i32 = distance - 1;
                let previous_radius: i32 = SchedulerStatusMeta::radius(radius_plan, previous);
                let current_radius: i32 = SchedulerStatusMeta::radius(radius_plan, status_index);
                let mut generation_ok: bool = true;
                if halo_radius > 0 {
                    generation_ok = Self::boundary_uses_generation_locked(
                        task_value,
                        status_index,
                        current_radius,
                        meta_value.gen_step,
                    );
                }
                if previous_radius == current_radius + halo_radius && generation_ok {
                    floor = status_index;
                    status_index = status_index + 1;
                } else {
                    covered = false;
                }
            }
        }
        floor
    }

    // Loading steps form a center-to-center chain, except LIGHT which needs a
    // radius-1 halo of INITIALIZE_LIGHT. When the whole task is load-only,
    // every node uses the loading step, so the same closure argument as
    // `covered_waiter_floor` applies without mixed generation boundaries.
    pub fn covered_load_waiter_floor(task_value: SchedulerTask) -> i32 {
        let target_index: i32 = task_value.target_index;
        if target_index < 1 {
            return 0;
        }
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let metas: Array<JvmObject> = runtime_value.metas;
        let target_meta: SchedulerStatusMeta = metas[target_index].cast::<SchedulerStatusMeta>();
        let radius_plan: i64 = target_meta.load_radius_plan;
        let radius0: i32 = SchedulerStatusMeta::radius(radius_plan, 0);
        let radius1: i32 = SchedulerStatusMeta::radius(radius_plan, 1);
        if radius0 != radius1 {
            return 0;
        }
        let status1_meta: SchedulerStatusMeta = metas[1].cast::<SchedulerStatusMeta>();
        if status1_meta.load_dep_size < 1
            || SchedulerStatusMeta::dep_index(status1_meta.load_dep_plan, 0) != 0
        {
            return 0;
        }
        let mut floor: i32 = 1;
        let mut status_index: i32 = 2;
        let mut covered: bool = true;
        while status_index <= target_index && covered {
            let meta_value: SchedulerStatusMeta = metas[status_index].cast::<SchedulerStatusMeta>();
            let previous: i32 = status_index - 1;
            let mut distance: i32 = 0;
            while distance < meta_value.load_dep_size
                && SchedulerStatusMeta::dep_index(meta_value.load_dep_plan, distance) == previous
            {
                distance = distance + 1;
            }
            if distance == 0 {
                covered = false;
            } else {
                let halo_radius: i32 = distance - 1;
                let previous_radius: i32 = SchedulerStatusMeta::radius(radius_plan, previous);
                let current_radius: i32 = SchedulerStatusMeta::radius(radius_plan, status_index);
                if previous_radius == current_radius + halo_radius {
                    floor = status_index;
                    status_index = status_index + 1;
                } else {
                    covered = false;
                }
            }
        }
        floor
    }

    pub fn boundary_uses_generation_locked(
        task_value: SchedulerTask,
        status_index: i32,
        radius: i32,
        generation_step: McChunkStep,
    ) -> bool {
        if radius <= 0 {
            return Self::position_uses_generation_locked(
                task_value,
                status_index,
                0,
                0,
                generation_step,
            );
        }
        let mut offset: i32 = -radius;
        while offset <= radius {
            if !Self::position_uses_generation_locked(
                task_value,
                status_index,
                offset,
                -radius,
                generation_step,
            ) {
                return false;
            }
            if !Self::position_uses_generation_locked(
                task_value,
                status_index,
                offset,
                radius,
                generation_step,
            ) {
                return false;
            }
            offset = offset + 1;
        }
        offset = -radius + 1;
        while offset < radius {
            if !Self::position_uses_generation_locked(
                task_value,
                status_index,
                -radius,
                offset,
                generation_step,
            ) {
                return false;
            }
            if !Self::position_uses_generation_locked(
                task_value,
                status_index,
                radius,
                offset,
                generation_step,
            ) {
                return false;
            }
            offset = offset + 1;
        }
        true
    }

    pub fn position_uses_generation_locked(
        task_value: SchedulerTask,
        status_index: i32,
        dx: i32,
        dz: i32,
        generation_step: McChunkStep,
    ) -> bool {
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let x: i32 = task_value.center_x + dx;
        let z: i32 = task_value.center_z + dz;
        let grid_size: i32 = runtime_value.grid_size;
        let mut checked_grid: bool = false;
        if grid_size > 0 {
            let cell_x: i32 = x - runtime_value.grid_min_x;
            let cell_z: i32 = z - runtime_value.grid_min_z;
            if cell_x >= 0 && cell_x < grid_size && cell_z >= 0 && cell_z < grid_size {
                checked_grid = true;
                let area: i32 = grid_size * grid_size;
                let grid: Array<JvmObject> = runtime_value.slot_grid;
                let node_obj: JvmObject = grid[status_index * area + cell_z * grid_size + cell_x];
                if node_obj != JvmObject::null() {
                    let node_value: SchedulerNode = node_obj.cast::<SchedulerNode>();
                    return node_value.step == generation_step;
                }
            }
        }
        let cache: McStaticCache2D = task_value.cache;
        let holder_obj: JvmObject = McStaticCache2D::get(cache, x, z);
        let holder_value: McGenerationChunkHolder = holder_obj.cast::<McGenerationChunkHolder>();
        if !checked_grid {
            let slots: SchedulerSlots =
                SchedulerLayout::find_slots_for_holder_locked(runtime_value, holder_value);
            if slots != JvmObject::null() {
                let node_value: SchedulerNode = SchedulerSlots::get(slots, status_index);
                if node_value != JvmObject::null() {
                    return node_value.step == generation_step;
                }
            }
        }
        let persisted: McChunkStatus = McGenerationChunkHolder::get_persisted_status(holder_value);
        if persisted == JvmObject::null() {
            return true;
        }
        let persisted_index: i32 = McChunkStatus::get_index(persisted);
        persisted_index < status_index
    }
}
