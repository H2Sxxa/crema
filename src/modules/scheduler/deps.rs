//! Scheduler dependency expansion and feature write ordering.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::McChunkPos;
use crate::bindings::mc_scheduler::{McChunkStep, McGenerationChunkHolder, McStaticCache2D};
use crate::modules::scheduler::graph::SchedulerGraph;
use crate::modules::scheduler::layout::SchedulerLayout;
use crate::modules::scheduler::meta::SchedulerStatusMeta;
use crate::modules::scheduler::node::SchedulerNode;
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::modules::scheduler::segments::{SchedulerSegmentTable, SchedulerSegments};
use crate::modules::scheduler::slots::SchedulerSlots;
use crate::modules::scheduler::task::SchedulerTask;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerDeps"))]
pub struct SchedulerDeps;

#[mocha_class_impl]
impl SchedulerDeps {
    pub fn expand_node_deps_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        node_value: SchedulerNode,
        step_value: McChunkStep,
        cache: McStaticCache2D,
    ) {
        let metas: Array<JvmObject> = runtime_value.metas;
        let node_meta: SchedulerStatusMeta =
            metas[node_value.status_index].cast::<SchedulerStatusMeta>();
        let node_is_generation: bool = step_value == node_meta.gen_step;
        let mut size: i32 = node_meta.load_dep_size;
        let mut dep_plan: i64 = node_meta.load_dep_plan;
        if node_is_generation {
            size = node_meta.gen_dep_size;
            dep_plan = node_meta.gen_dep_plan;
        }
        if size <= 0 {
            return;
        }
        let holder_value: McGenerationChunkHolder = node_value.holder;
        let pos: McChunkPos = McGenerationChunkHolder::get_pos(holder_value);
        let x: i32 = McChunkPos::x(pos);
        let z: i32 = McChunkPos::z(pos);
        let dep0_index: i32 = SchedulerStatusMeta::dep_index(dep_plan, 0);
        let dep0_meta: SchedulerStatusMeta = metas[dep0_index].cast::<SchedulerStatusMeta>();
        let dep0_generation_step: McChunkStep = dep0_meta.gen_step;
        let mut dep0_is_generation: bool = false;
        let mut uniform_dep: i32 = node_meta.load_uniform_dep;
        if node_is_generation {
            uniform_dep = node_meta.gen_uniform_dep;
        }
        let grid_size: i32 = runtime_value.grid_size;
        if grid_size > 0 {
            let max_radius: i32 = size - 1;
            let cell_x: i32 = x - runtime_value.grid_min_x;
            let cell_z: i32 = z - runtime_value.grid_min_z;
            if cell_x >= max_radius
                && cell_x + max_radius < grid_size
                && cell_z >= max_radius
                && cell_z + max_radius < grid_size
            {
                let area: i32 = grid_size * grid_size;
                if size > 1 && uniform_dep >= 0 {
                    let radius: i32 = size - 1;
                    if radius >= 4 {
                        let table: SchedulerSegmentTable = SchedulerSegments::table_for_locked(
                            runtime_value,
                            node_value.status_index,
                            uniform_dep,
                            radius,
                        );
                        let mut dz: i32 = -radius;
                        while dz <= radius {
                            let barrier: SchedulerNode = SchedulerSegments::barrier_for_row_locked(
                                runtime_value,
                                task_value,
                                table,
                                x,
                                z,
                                cell_x,
                                cell_z,
                                dz,
                                cache,
                            );
                            SchedulerGraph::add_edge_locked(barrier, node_value);
                            dz = dz + 1;
                        }
                        return;
                    }
                }
                let mut distance: i32 = 0;
                while distance < size {
                    let dep_index: i32 = SchedulerStatusMeta::dep_index(dep_plan, distance);
                    let status_base: i32 = dep_index * area;
                    if distance == 0 {
                        let grid_index: i32 = status_base + cell_z * grid_size + cell_x;
                        let dep_node: SchedulerNode = Self::dependency_node_grid_locked(
                            runtime_value,
                            task_value,
                            x,
                            z,
                            dep_index,
                            grid_index,
                            cache,
                        );
                        SchedulerGraph::add_edge_locked(dep_node, node_value);
                        dep0_is_generation = dep_node.step == dep0_generation_step;
                    } else {
                        // Generation steps expand structure-aware layers with a
                        // structure_starts halo. When the same-position parent
                        // was also generated, that parent already has the full
                        // transitive halo (for example, STRUCTURE_REFERENCES
                        // covers structure_starts radius 8), so adding the
                        // duplicate direct halo only bloats the graph.
                        let skip_structure_halo: bool = node_is_generation
                            && dep0_is_generation
                            && dep0_index != 1
                            && dep_index == 1;
                        if skip_structure_halo {
                            distance = distance + 1;
                            continue;
                        }
                        let mut dx: i32 = -distance;
                        let mut top_index: i32 =
                            status_base + (cell_z - distance) * grid_size + (cell_x - distance);
                        let mut bottom_index: i32 =
                            status_base + (cell_z + distance) * grid_size + (cell_x - distance);
                        while dx <= distance {
                            let dep_node: SchedulerNode = Self::dependency_node_grid_locked(
                                runtime_value,
                                task_value,
                                x + dx,
                                z - distance,
                                dep_index,
                                top_index,
                                cache,
                            );
                            SchedulerGraph::add_edge_locked(dep_node, node_value);
                            let dep_node: SchedulerNode = Self::dependency_node_grid_locked(
                                runtime_value,
                                task_value,
                                x + dx,
                                z + distance,
                                dep_index,
                                bottom_index,
                                cache,
                            );
                            SchedulerGraph::add_edge_locked(dep_node, node_value);
                            dx = dx + 1;
                            top_index = top_index + 1;
                            bottom_index = bottom_index + 1;
                        }
                        let inner: i32 = distance - 1;
                        let mut dz: i32 = -inner;
                        let mut left_index: i32 =
                            status_base + (cell_z - inner) * grid_size + (cell_x - distance);
                        let mut right_index: i32 =
                            status_base + (cell_z - inner) * grid_size + (cell_x + distance);
                        while dz <= inner {
                            let dep_node: SchedulerNode = Self::dependency_node_grid_locked(
                                runtime_value,
                                task_value,
                                x - distance,
                                z + dz,
                                dep_index,
                                left_index,
                                cache,
                            );
                            SchedulerGraph::add_edge_locked(dep_node, node_value);
                            let dep_node: SchedulerNode = Self::dependency_node_grid_locked(
                                runtime_value,
                                task_value,
                                x + distance,
                                z + dz,
                                dep_index,
                                right_index,
                                cache,
                            );
                            SchedulerGraph::add_edge_locked(dep_node, node_value);
                            dz = dz + 1;
                            left_index = left_index + grid_size;
                            right_index = right_index + grid_size;
                        }
                    }
                    distance = distance + 1;
                }
                return;
            }
        }
        // Walk Chebyshev rings so each distance looks up its dependency status
        // once. This visits exactly the same square as the old row-major scan,
        // but avoids per-cell abs/max and repeated status lookups.
        let mut distance: i32 = 0;
        while distance < size {
            let dep_index: i32 = SchedulerStatusMeta::dep_index(dep_plan, distance);
            if distance == 0 {
                let dep_node: SchedulerNode =
                    Self::dependency_node_locked(runtime_value, task_value, x, z, dep_index, cache);
                SchedulerGraph::add_edge_locked(dep_node, node_value);
                dep0_is_generation = dep_node.step == dep0_generation_step;
            } else {
                let skip_structure_halo: bool =
                    node_is_generation && dep0_is_generation && dep0_index != 1 && dep_index == 1;
                if skip_structure_halo {
                    distance = distance + 1;
                    continue;
                }
                let mut dx: i32 = -distance;
                while dx <= distance {
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + dx,
                        z - distance,
                        dep_index,
                        cache,
                    );
                    SchedulerGraph::add_edge_locked(dep_node, node_value);
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + dx,
                        z + distance,
                        dep_index,
                        cache,
                    );
                    SchedulerGraph::add_edge_locked(dep_node, node_value);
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
                        dep_index,
                        cache,
                    );
                    SchedulerGraph::add_edge_locked(dep_node, node_value);
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + distance,
                        z + dz,
                        dep_index,
                        cache,
                    );
                    SchedulerGraph::add_edge_locked(dep_node, node_value);
                    dz = dz + 1;
                }
            }
            distance = distance + 1;
        }
    }

    pub fn dependency_node_grid_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        dep_x: i32,
        dep_z: i32,
        dep_index: i32,
        grid_index: i32,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let grid: Array<JvmObject> = runtime_value.slot_grid;
        let existing: SchedulerNode = grid[grid_index].cast::<SchedulerNode>();
        if existing != JvmObject::null() {
            if existing.status_index >= task_value.waiter_floor {
                SchedulerGraph::touch_waiter_locked(existing, task_value);
            }
            return existing;
        }
        let dep_holder: McGenerationChunkHolder = McStaticCache2D::get(cache, dep_x, dep_z);
        let dep_step: McChunkStep =
            SchedulerLayout::step_for_holder_locked(runtime_value, dep_holder, dep_index);
        SchedulerLayout::create_node_locked(
            runtime_value,
            task_value,
            dep_holder,
            dep_index,
            JvmObject::null().cast::<SchedulerSlots>(),
            grid_index,
            dep_step,
            cache,
        )
    }

    pub fn dependency_node_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        dep_x: i32,
        dep_z: i32,
        dep_index: i32,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let grid_index: i32 =
            SchedulerLayout::grid_index_locked(runtime_value, dep_x, dep_z, dep_index);
        if grid_index >= 0 {
            return Self::dependency_node_grid_locked(
                runtime_value,
                task_value,
                dep_x,
                dep_z,
                dep_index,
                grid_index,
                cache,
            );
        }
        let dep_holder: McGenerationChunkHolder = McStaticCache2D::get(cache, dep_x, dep_z);
        let slots: SchedulerSlots =
            SchedulerLayout::slots_for_holder_locked(runtime_value, dep_holder);
        let existing: SchedulerNode = SchedulerSlots::get(slots, dep_index);
        if existing != JvmObject::null() {
            if existing.status_index >= task_value.waiter_floor {
                SchedulerGraph::touch_waiter_locked(existing, task_value);
            }
            return existing;
        }
        let dep_step: McChunkStep =
            SchedulerLayout::step_for_holder_locked(runtime_value, dep_holder, dep_index);
        SchedulerLayout::create_node_locked(
            runtime_value,
            task_value,
            dep_holder,
            dep_index,
            slots,
            -1,
            dep_step,
            cache,
        )
    }

    pub fn register_write_order_locked(
        runtime_value: SchedulerRuntime,
        node_value: SchedulerNode,
        cache: McStaticCache2D,
        write_radius: i32,
        x: i32,
        z: i32,
    ) {
        let status_index: i32 = node_value.status_index;
        let range: i32 = write_radius * 2;
        let grid_size: i32 = runtime_value.grid_size;
        let node_grid_index: i32 = node_value.grid_index;
        if grid_size > 0 && node_grid_index >= 0 {
            let area: i32 = grid_size * grid_size;
            let status_base: i32 = status_index * area;
            let cell_in_layer: i32 = node_grid_index - status_base;
            let cell_z: i32 = cell_in_layer / grid_size;
            let cell_x: i32 = cell_in_layer - cell_z * grid_size;
            if cell_x >= range
                && cell_x + range < grid_size
                && cell_z >= range
                && cell_z + range < grid_size
            {
                let grid: Array<JvmObject> = runtime_value.slot_grid;
                let center_index: i32 = node_grid_index;
                let mut dz: i32 = -range;
                while dz <= range {
                    let row_base: i32 = center_index + dz * grid_size;
                    let mut dx: i32 = -range;
                    while dx <= range {
                        let other_index: i32 = row_base + dx;
                        if other_index != center_index {
                            let other_node: SchedulerNode =
                                grid[other_index].cast::<SchedulerNode>();
                            Self::link_write_order_locked(node_value, other_node);
                        }
                        dx = dx + 1;
                    }
                    dz = dz + 1;
                }
                return;
            }
        }
        let mut dx: i32 = -range;
        while dx <= range {
            let mut dz: i32 = -range;
            while dz <= range {
                if dx != 0 || dz != 0 {
                    let other_x: i32 = x + dx;
                    let other_z: i32 = z + dz;
                    let other_index: i32 = SchedulerLayout::grid_index_locked(
                        runtime_value,
                        other_x,
                        other_z,
                        status_index,
                    );
                    let mut other_node: SchedulerNode = JvmObject::null().cast::<SchedulerNode>();
                    if other_index >= 0 {
                        let grid: Array<JvmObject> = runtime_value.slot_grid;
                        other_node = grid[other_index].cast::<SchedulerNode>();
                    } else {
                        let other_holder: McGenerationChunkHolder =
                            McStaticCache2D::get(cache, other_x, other_z);
                        let slots: SchedulerSlots = SchedulerLayout::find_slots_for_holder_locked(
                            runtime_value,
                            other_holder,
                        );
                        if slots == JvmObject::null() {
                            other_node = JvmObject::null().cast::<SchedulerNode>();
                        } else {
                            other_node = SchedulerSlots::get(slots, status_index);
                        }
                    }
                    if other_node != JvmObject::null() {
                        Self::link_write_order_locked(node_value, other_node);
                    }
                }
                dz = dz + 1;
            }
            dx = dx + 1;
        }
    }

    pub fn link_write_order_locked(node_value: SchedulerNode, other_node: SchedulerNode) {
        if other_node == JvmObject::null() || other_node.write_radius <= 0 {
            return;
        }
        let rank: i64 = node_value.feature_rank;
        let other_rank: i64 = other_node.feature_rank;
        if rank > other_rank {
            SchedulerGraph::add_edge_locked(other_node, node_value);
        } else if rank < other_rank {
            let other_state: i32 = other_node.state;
            if other_state == 0 {
                SchedulerGraph::add_edge_locked(node_value, other_node);
            } else if other_state != 3 && other_state != 4 {
                node_value.failed = true;
            }
        }
    }
}
