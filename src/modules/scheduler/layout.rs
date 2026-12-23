//! Scheduler grid layout and node materialization.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaArrays, JavaIdentityHashMap};
use crate::bindings::mc::McChunkPos;
use crate::bindings::mc_scheduler::{
    McChunkStatus, McChunkStep, McGenerationChunkHolder, McStaticCache2D,
};
use crate::modules::scheduler::deps::SchedulerDeps;
use crate::modules::scheduler::graph::SchedulerGraph;
use crate::modules::scheduler::host::SchedulerHost;
use crate::modules::scheduler::meta::SchedulerStatusMeta;
use crate::modules::scheduler::node::SchedulerNode;
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::modules::scheduler::slots::SchedulerSlots;
use crate::modules::scheduler::task::SchedulerTask;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerLayout"))]
pub struct SchedulerLayout;

#[mocha_class_impl]
impl SchedulerLayout {
    pub fn schedule_initial_empty_locked(task_value: SchedulerTask) {
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let metas: Array<JvmObject> = runtime_value.metas;
        let target_meta: SchedulerStatusMeta =
            metas[task_value.target_index].cast::<SchedulerStatusMeta>();
        let radius: i32 = SchedulerStatusMeta::radius(target_meta.load_radius_plan, 0);
        let empty_meta: SchedulerStatusMeta = metas[0].cast::<SchedulerStatusMeta>();
        let empty_step: McChunkStep = empty_meta.load_step;
        let cache: McStaticCache2D = task_value.cache;
        Self::schedule_square_locked(runtime_value, task_value, 0, radius, empty_step, cache);
    }

    pub fn schedule_big_empty_locked(task_value: SchedulerTask) {
        let runtime_value: SchedulerRuntime = task_value.runtime;
        let metas: Array<JvmObject> = runtime_value.metas;
        let target_meta: SchedulerStatusMeta =
            metas[task_value.target_index].cast::<SchedulerStatusMeta>();
        let radius: i32 = SchedulerStatusMeta::radius(target_meta.gen_radius_plan, 0);
        let empty_meta: SchedulerStatusMeta = metas[0].cast::<SchedulerStatusMeta>();
        let empty_step: McChunkStep = empty_meta.load_step;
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
        let track_waiters: bool = status_index >= task_value.waiter_floor;
        let grid_size: i32 = runtime_value.grid_size;
        if grid_size > 0 {
            let grid_min_x: i32 = runtime_value.grid_min_x;
            let grid_min_z: i32 = runtime_value.grid_min_z;
            if min_x >= grid_min_x
                && max_x < grid_min_x + grid_size
                && min_z >= grid_min_z
                && max_z < grid_min_z + grid_size
            {
                let base: i32 = status_index * (grid_size * grid_size)
                    + (min_z - grid_min_z) * grid_size
                    + (min_x - grid_min_x);
                let mut x: i32 = min_x;
                while x <= max_x {
                    let mut index: i32 = base + (x - min_x);
                    let mut z: i32 = min_z;
                    while z <= max_z {
                        let holder_value: McGenerationChunkHolder =
                            McStaticCache2D::get(cache, x, z);
                        let existing: SchedulerNode = Self::find_holder_node_locked(
                            runtime_value,
                            holder_value,
                            status_index,
                            index,
                        );
                        if existing != JvmObject::null() {
                            if track_waiters {
                                SchedulerGraph::touch_waiter_locked(existing, task_value);
                            }
                        } else {
                            let _created: SchedulerNode = Self::create_or_fallback_node_locked(
                                runtime_value,
                                task_value,
                                holder_value,
                                x,
                                z,
                                status_index,
                                step_value,
                                index,
                                cache,
                            );
                        }
                        z = z + 1;
                        index = index + grid_size;
                    }
                    x = x + 1;
                }
                return;
            }
        }
        let mut x: i32 = min_x;
        while x <= max_x {
            let mut z: i32 = min_z;
            while z <= max_z {
                let _node_value: SchedulerNode = Self::ensure_node_locked(
                    runtime_value,
                    task_value,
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
        let target_index: i32 = task_value.target_index;
        let metas: Array<JvmObject> = runtime_value.metas;
        let target_meta: SchedulerStatusMeta = metas[target_index].cast::<SchedulerStatusMeta>();
        let radius_plan: i64 = if use_generation {
            target_meta.gen_radius_plan
        } else {
            target_meta.load_radius_plan
        };
        let center_x: i32 = task_value.center_x;
        let center_z: i32 = task_value.center_z;
        let mut status_index: i32 = task_value.waiter_floor;
        if status_index < 1 {
            status_index = 1;
        }
        while status_index <= target_index {
            let radius: i32 = SchedulerStatusMeta::radius(radius_plan, status_index);
            let track_waiters: bool = status_index >= task_value.waiter_floor;
            let min_x: i32 = center_x - radius;
            let max_x: i32 = center_x + radius;
            let min_z: i32 = center_z - radius;
            let max_z: i32 = center_z + radius;
            let grid_size: i32 = runtime_value.grid_size;
            let mut used_grid: bool = false;
            if grid_size > 0 {
                let grid_min_x: i32 = runtime_value.grid_min_x;
                let grid_min_z: i32 = runtime_value.grid_min_z;
                if min_x >= grid_min_x
                    && max_x < grid_min_x + grid_size
                    && min_z >= grid_min_z
                    && max_z < grid_min_z + grid_size
                {
                    let base: i32 = status_index * (grid_size * grid_size)
                        + (min_z - grid_min_z) * grid_size
                        + (min_x - grid_min_x);
                    let mut x: i32 = min_x;
                    while x <= max_x {
                        let mut index: i32 = base + (x - min_x);
                        let mut z: i32 = min_z;
                        while z <= max_z {
                            let holder_value: McGenerationChunkHolder =
                                McStaticCache2D::get(cache, x, z);
                            let existing: SchedulerNode = Self::find_holder_node_locked(
                                runtime_value,
                                holder_value,
                                status_index,
                                index,
                            );
                            if existing != JvmObject::null() {
                                if track_waiters {
                                    SchedulerGraph::touch_waiter_locked(existing, task_value);
                                }
                            } else {
                                let step_value: McChunkStep = Self::step_for_holder_locked(
                                    runtime_value,
                                    holder_value,
                                    status_index,
                                );
                                let _created: SchedulerNode = Self::create_or_fallback_node_locked(
                                    runtime_value,
                                    task_value,
                                    holder_value,
                                    x,
                                    z,
                                    status_index,
                                    step_value,
                                    index,
                                    cache,
                                );
                            }
                            z = z + 1;
                            index = index + grid_size;
                        }
                        x = x + 1;
                    }
                    used_grid = true;
                }
            }
            if used_grid {
                status_index = status_index + 1;
                continue;
            }
            let mut x: i32 = min_x;
            while x <= max_x {
                let mut z: i32 = min_z;
                while z <= max_z {
                    let _node_value: SchedulerNode = Self::ensure_status_node_locked(
                        runtime_value,
                        task_value,
                        x,
                        z,
                        status_index,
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
        let total: i32 = size * size * runtime_value.status_count;
        let grid: Array<JvmObject> =
            JavaArrays::copy_of_objects(runtime_value.empty_objects, total);
        runtime_value.slot_grid = grid;
        let half_size: i32 = size / 2;
        runtime_value.grid_min_x = task_value.center_x - half_size;
        runtime_value.grid_min_z = task_value.center_z - half_size;
        runtime_value.grid_size = size;
    }

    pub fn grid_index_locked(
        runtime_value: SchedulerRuntime,
        x: i32,
        z: i32,
        status_index: i32,
    ) -> i32 {
        if status_index < 0 || status_index >= runtime_value.status_count {
            return -1;
        }
        let size: i32 = runtime_value.grid_size;
        if size <= 0 {
            return -1;
        }
        let grid_x: i32 = x - runtime_value.grid_min_x;
        let grid_z: i32 = z - runtime_value.grid_min_z;
        if grid_x < 0 || grid_x >= size || grid_z < 0 || grid_z >= size {
            return -1;
        }
        status_index * (size * size) + grid_z * size + grid_x
    }

    pub fn find_slots_for_holder_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
    ) -> SchedulerSlots {
        let slots_map: JavaIdentityHashMap = runtime_value.holder_slots;
        JavaIdentityHashMap::get(slots_map, holder_value)
    }

    pub fn slots_for_holder_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
    ) -> SchedulerSlots {
        let existing: SchedulerSlots =
            Self::find_slots_for_holder_locked(runtime_value, holder_value);
        if existing != JvmObject::null() {
            return existing;
        }
        let slots: SchedulerSlots = SchedulerSlots::new();
        let slots_map: JavaIdentityHashMap = runtime_value.holder_slots;
        let _old: JvmObject = JavaIdentityHashMap::put(slots_map, holder_value, slots);
        slots
    }

    pub fn ensure_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        x: i32,
        z: i32,
        status_index: i32,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let grid_index: i32 = Self::grid_index_locked(runtime_value, x, z, status_index);
        let holder_value: McGenerationChunkHolder = McStaticCache2D::get(cache, x, z);
        let existing: SchedulerNode =
            Self::find_holder_node_locked(runtime_value, holder_value, status_index, grid_index);
        if existing != JvmObject::null() {
            SchedulerGraph::touch_waiter_locked(existing, task_value);
            return existing;
        }
        Self::create_or_fallback_node_locked(
            runtime_value,
            task_value,
            holder_value,
            x,
            z,
            status_index,
            step_value,
            grid_index,
            cache,
        )
    }

    pub fn ensure_status_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        x: i32,
        z: i32,
        status_index: i32,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let grid_index: i32 = Self::grid_index_locked(runtime_value, x, z, status_index);
        let holder_value: McGenerationChunkHolder = McStaticCache2D::get(cache, x, z);
        let existing: SchedulerNode =
            Self::find_holder_node_locked(runtime_value, holder_value, status_index, grid_index);
        if existing != JvmObject::null() {
            SchedulerGraph::touch_waiter_locked(existing, task_value);
            return existing;
        }
        let step_value: McChunkStep =
            Self::step_for_holder_locked(runtime_value, holder_value, status_index);
        Self::create_or_fallback_node_locked(
            runtime_value,
            task_value,
            holder_value,
            x,
            z,
            status_index,
            step_value,
            grid_index,
            cache,
        )
    }

    pub fn find_holder_node_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
        status_index: i32,
        grid_index: i32,
    ) -> SchedulerNode {
        if holder_value == JvmObject::null() {
            return JvmObject::null().cast::<SchedulerNode>();
        }
        if grid_index >= 0 {
            let grid: Array<JvmObject> = runtime_value.slot_grid;
            let grid_node: SchedulerNode = grid[grid_index].cast::<SchedulerNode>();
            if grid_node != JvmObject::null()
                && grid_node.holder == holder_value
                && Self::node_matches_holder_status_locked(holder_value, grid_node)
            {
                return grid_node;
            }
        }
        let slots: SchedulerSlots = Self::find_slots_for_holder_locked(runtime_value, holder_value);
        if slots == JvmObject::null() {
            return JvmObject::null().cast::<SchedulerNode>();
        }
        let slot_node: SchedulerNode = SchedulerSlots::get(slots, status_index);
        if slot_node == JvmObject::null()
            || !Self::node_matches_holder_status_locked(holder_value, slot_node)
        {
            return JvmObject::null().cast::<SchedulerNode>();
        }
        slot_node
    }

    pub fn node_matches_holder_status_locked(
        holder_value: McGenerationChunkHolder,
        node_value: SchedulerNode,
    ) -> bool {
        if node_value.state != 3 && node_value.state != 4 {
            return true;
        }
        let persisted: McChunkStatus = McGenerationChunkHolder::get_persisted_status(holder_value);
        if persisted == JvmObject::null() {
            return false;
        }
        node_value.status_index <= 0
            || McChunkStatus::get_index(persisted) >= node_value.status_index
    }

    pub fn find_node_locked(
        runtime_value: SchedulerRuntime,
        cache: McStaticCache2D,
        x: i32,
        z: i32,
        status_index: i32,
    ) -> SchedulerNode {
        let holder_value: McGenerationChunkHolder = McStaticCache2D::get(cache, x, z);
        let grid_index: i32 = Self::grid_index_locked(runtime_value, x, z, status_index);
        Self::find_holder_node_locked(runtime_value, holder_value, status_index, grid_index)
    }

    pub fn create_or_fallback_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        holder_value: McGenerationChunkHolder,
        x: i32,
        z: i32,
        status_index: i32,
        step_value: McChunkStep,
        grid_index: i32,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        if grid_index >= 0 {
            let grid: Array<JvmObject> = runtime_value.slot_grid;
            let occupant: SchedulerNode = grid[grid_index].cast::<SchedulerNode>();
            if occupant == JvmObject::null() || occupant.state == 3 || occupant.state == 4 {
                return Self::create_node_locked(
                    runtime_value,
                    task_value,
                    holder_value,
                    status_index,
                    JvmObject::null().cast::<SchedulerSlots>(),
                    grid_index,
                    step_value,
                    cache,
                );
            }
        }
        let slots: SchedulerSlots = Self::slots_for_holder_locked(runtime_value, holder_value);
        Self::create_node_locked(
            runtime_value,
            task_value,
            holder_value,
            status_index,
            slots,
            -1,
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
        grid_index: i32,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let sequence: i64 = SchedulerHost::next_sequence();
        let metas: Array<JvmObject> = runtime_value.metas;
        let meta_value: SchedulerStatusMeta = metas[status_index].cast::<SchedulerStatusMeta>();
        let mut write_radius: i32 = meta_value.load_write_radius;
        if step_value == meta_value.gen_step {
            write_radius = meta_value.gen_write_radius;
        }
        let mut feature_rank: i64 = -1i64;
        let mut node_x: i32 = 0;
        let mut node_z: i32 = 0;
        if write_radius > 0 {
            let pos: McChunkPos = McGenerationChunkHolder::get_pos(holder_value);
            node_x = McChunkPos::x(pos);
            node_z = McChunkPos::z(pos);
            let radius: i32 =
                SchedulerStatusMeta::radius(task_value.layer_radius_plan, status_index);
            let span: i32 = radius * 2 + 1;
            let dx: i32 = node_x - task_value.center_x;
            let dz: i32 = node_z - task_value.center_z;
            let local_order: i32 = (dx + radius) * span + (dz + radius);
            feature_rank = task_value.task_seq * 64i64 + (local_order as i64);
        }
        let node_value: SchedulerNode = SchedulerNode::new(
            runtime_value,
            holder_value,
            status_index,
            grid_index,
            step_value,
            cache,
            sequence,
            task_value.task_seq,
            feature_rank,
            write_radius,
        );
        if grid_index >= 0 {
            let mut grid: Array<JvmObject> = runtime_value.slot_grid;
            grid[grid_index] = node_value;
        } else {
            SchedulerSlots::set(slots, status_index, node_value);
        }
        runtime_value.active_nodes = runtime_value.active_nodes + 1;
        if status_index >= task_value.waiter_floor {
            SchedulerGraph::add_waiter_locked(node_value, task_value);
        }
        SchedulerDeps::expand_node_deps_locked(
            runtime_value,
            task_value,
            node_value,
            step_value,
            cache,
        );
        if !node_value.failed && write_radius > 0 {
            SchedulerDeps::register_write_order_locked(
                runtime_value,
                node_value,
                cache,
                write_radius,
                node_x,
                node_z,
            );
        }
        SchedulerGraph::finalize_node_locked(runtime_value, node_value);
        node_value
    }

    pub fn step_for_holder_locked(
        runtime_value: SchedulerRuntime,
        holder_value: McGenerationChunkHolder,
        status_index: i32,
    ) -> McChunkStep {
        let metas: Array<JvmObject> = runtime_value.metas;
        let meta_value: SchedulerStatusMeta = metas[status_index].cast::<SchedulerStatusMeta>();
        if status_index == 0 {
            return meta_value.load_step;
        }
        let persisted: McChunkStatus = McGenerationChunkHolder::get_persisted_status(holder_value);
        if persisted == JvmObject::null() {
            return meta_value.gen_step;
        }
        let persisted_index: i32 = McChunkStatus::get_index(persisted);
        if status_index > persisted_index {
            return meta_value.gen_step;
        }
        meta_value.load_step
    }
}
