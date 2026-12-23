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
        let mut dep0_origin_task: i64 = -1i64;
        let mut dep0_starts_radius: i32 = -1;
        let mut starts_radius: i32 = -1;
        if node_value.status_index == 1 {
            starts_radius = 0;
        }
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
                        if uniform_dep == 1 {
                            node_value.starts_radius = radius;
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
                        dep0_origin_task = dep_node.origin_task;
                        dep0_starts_radius = dep_node.starts_radius;
                        if dep0_starts_radius > starts_radius {
                            starts_radius = dep0_starts_radius;
                        }
                    } else {
                        // A generation node's same-position parent often
                        // already reaches this node's STRUCTURE_STARTS halo
                        // transitively. When this task materialized that
                        // parent, its actual graph closure (not the static
                        // generation radius) proves which halo rings are
                        // already covered, so duplicate direct edges can be
                        // skipped even with mixed generation/loading steps.
                        let skip_structure_halo: bool = node_is_generation
                            && dep0_origin_task == task_value.task_seq
                            && dep_index == 1
                            && dep0_starts_radius >= distance;
                        if skip_structure_halo {
                            distance = distance + 1;
                            continue;
                        }
                        let mut ring_min_starts: i32 = i32::MAX;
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
                            if dep_node.starts_radius < ring_min_starts {
                                ring_min_starts = dep_node.starts_radius;
                            }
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
                            if dep_node.starts_radius < ring_min_starts {
                                ring_min_starts = dep_node.starts_radius;
                            }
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
                            if dep_node.starts_radius < ring_min_starts {
                                ring_min_starts = dep_node.starts_radius;
                            }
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
                            if dep_node.starts_radius < ring_min_starts {
                                ring_min_starts = dep_node.starts_radius;
                            }
                            dz = dz + 1;
                            left_index = left_index + grid_size;
                            right_index = right_index + grid_size;
                        }
                        starts_radius =
                            Self::merge_ring_starts_radius(starts_radius, distance, ring_min_starts);
                    }
                    distance = distance + 1;
                }
                node_value.starts_radius = starts_radius;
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
                dep0_origin_task = dep_node.origin_task;
                dep0_starts_radius = dep_node.starts_radius;
                if dep0_starts_radius > starts_radius {
                    starts_radius = dep0_starts_radius;
                }
            } else {
                let skip_structure_halo: bool = node_is_generation
                    && dep0_origin_task == task_value.task_seq
                    && dep_index == 1
                    && dep0_starts_radius >= distance;
                if skip_structure_halo {
                    distance = distance + 1;
                    continue;
                }
                let mut ring_min_starts: i32 = i32::MAX;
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
                    if dep_node.starts_radius < ring_min_starts {
                        ring_min_starts = dep_node.starts_radius;
                    }
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + dx,
                        z + distance,
                        dep_index,
                        cache,
                    );
                    SchedulerGraph::add_edge_locked(dep_node, node_value);
                    if dep_node.starts_radius < ring_min_starts {
                        ring_min_starts = dep_node.starts_radius;
                    }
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
                    if dep_node.starts_radius < ring_min_starts {
                        ring_min_starts = dep_node.starts_radius;
                    }
                    let dep_node: SchedulerNode = Self::dependency_node_locked(
                        runtime_value,
                        task_value,
                        x + distance,
                        z + dz,
                        dep_index,
                        cache,
                    );
                    SchedulerGraph::add_edge_locked(dep_node, node_value);
                    if dep_node.starts_radius < ring_min_starts {
                        ring_min_starts = dep_node.starts_radius;
                    }
                    dz = dz + 1;
                }
                starts_radius =
                    Self::merge_ring_starts_radius(starts_radius, distance, ring_min_starts);
            }
            distance = distance + 1;
        }
        node_value.starts_radius = starts_radius;
    }

    // Extend a node's contiguous STRUCTURE_STARTS coverage with one dependency
    // ring. `ring_min` is the weakest starts radius among nodes in the ring;
    // the ring covers the annulus [distance - ring_min, distance + ring_min].
    // The new radius is only accepted when that annulus touches the already
    // covered square, so the stored radius always describes a gap-free square.
    pub fn merge_ring_starts_radius(starts_radius: i32, distance: i32, ring_min: i32) -> i32 {
        if ring_min < 0 || distance - ring_min > starts_radius + 1 {
            return starts_radius;
        }
        let reach: i32 = distance + ring_min;
        if reach > starts_radius {
            reach
        } else {
            starts_radius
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
        let dep_holder: McGenerationChunkHolder = McStaticCache2D::get(cache, dep_x, dep_z);
        let existing: SchedulerNode = SchedulerLayout::find_holder_node_locked(
            runtime_value,
            dep_holder,
            dep_index,
            grid_index,
        );
        if existing != JvmObject::null() {
            if existing.status_index >= task_value.waiter_floor {
                SchedulerGraph::touch_waiter_locked(existing, task_value);
            }
            return existing;
        }
        let dep_step: McChunkStep =
            SchedulerLayout::step_for_holder_locked(runtime_value, dep_holder, dep_index);
        SchedulerLayout::create_or_fallback_node_locked(
            runtime_value,
            task_value,
            dep_holder,
            dep_x,
            dep_z,
            dep_index,
            dep_step,
            grid_index,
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
        let existing: SchedulerNode =
            SchedulerLayout::find_node_locked(runtime_value, cache, dep_x, dep_z, dep_index);
        if existing != JvmObject::null() {
            if existing.status_index >= task_value.waiter_floor {
                SchedulerGraph::touch_waiter_locked(existing, task_value);
            }
            return existing;
        }
        let dep_holder: McGenerationChunkHolder = McStaticCache2D::get(cache, dep_x, dep_z);
        let dep_step: McChunkStep =
            SchedulerLayout::step_for_holder_locked(runtime_value, dep_holder, dep_index);
        let slots: SchedulerSlots =
            SchedulerLayout::slots_for_holder_locked(runtime_value, dep_holder);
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
                let mut dz: i32 = -range;
                while dz <= range {
                    let mut dx: i32 = -range;
                    while dx <= range {
                        if dx != 0 || dz != 0 {
                            let other_node: SchedulerNode = SchedulerLayout::find_node_locked(
                                runtime_value,
                                cache,
                                x + dx,
                                z + dz,
                                status_index,
                            );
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
                    let other_node: SchedulerNode = SchedulerLayout::find_node_locked(
                        runtime_value,
                        cache,
                        other_x,
                        other_z,
                        status_index,
                    );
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
