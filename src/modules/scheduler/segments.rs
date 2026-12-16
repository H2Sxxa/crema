//! Row-segment aggregation for wide uniform dependency squares.
//!
//! `STRUCTURE_REFERENCES` depends on the full 17x17 square of
//! `STRUCTURE_STARTS` nodes (289 edges per node). A row-segment barrier covers
//! one 17-node row of that square and is shared by every dependent node with
//! the same center X. Each dependent then needs only 17 segment edges instead
//! of 289 leaf edges, while completion semantics stay identical: a segment
//! completes exactly when all of its leaves completed, and fails when any leaf
//! fails.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaArrays;
use crate::bindings::mc_scheduler::McStaticCache2D;
use crate::modules::scheduler::deps::SchedulerDeps;
use crate::modules::scheduler::graph::SchedulerGraph;
use crate::modules::scheduler::host::SchedulerHost;
use crate::modules::scheduler::node::SchedulerNode;
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::modules::scheduler::task::SchedulerTask;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerSegmentTable"))]
#[derive(Clone, Copy)]
pub struct SchedulerSegmentTable {
    pub dep_index: i32,
    pub radius: i32,
    pub row_len: i32,
    pub width: i32,
    pub cells: Array<JvmObject>,
}

#[mocha_class_impl]
impl SchedulerSegmentTable {
    pub fn new(
        dep_index: i32,
        radius: i32,
        row_len: i32,
        width: i32,
        cells: Array<JvmObject>,
    ) -> Self {
        Self {
            dep_index,
            radius,
            row_len,
            width,
            cells,
        }
    }
}

#[mocha_class(pkg!("scheduler/SchedulerSegments"))]
pub struct SchedulerSegments;

#[mocha_class_impl]
impl SchedulerSegments {
    pub fn table_for_locked(
        runtime_value: SchedulerRuntime,
        node_status_index: i32,
        dep_index: i32,
        radius: i32,
    ) -> SchedulerSegmentTable {
        let tables: Array<JvmObject> = runtime_value.segment_tables;
        let grid_size: i32 = runtime_value.grid_size;
        let existing_obj: JvmObject = tables[node_status_index];
        if existing_obj != JvmObject::null() {
            let existing: SchedulerSegmentTable = existing_obj.cast::<SchedulerSegmentTable>();
            if existing.dep_index == dep_index
                && existing.radius == radius
                && existing.width == grid_size
            {
                return existing;
            }
        }
        let row_len: i32 = radius * 2 + 1;
        let height: i32 = grid_size + radius * 2;
        let cells: Array<JvmObject> =
            JavaArrays::copy_of_objects(runtime_value.empty_objects, grid_size * height);
        let table: SchedulerSegmentTable =
            SchedulerSegmentTable::new(dep_index, radius, row_len, grid_size, cells);
        tables[node_status_index] = table;
        table
    }

    pub fn barrier_for_row_locked(
        runtime_value: SchedulerRuntime,
        task_value: SchedulerTask,
        table: SchedulerSegmentTable,
        center_x: i32,
        center_z: i32,
        cell_x: i32,
        cell_z: i32,
        dz: i32,
        cache: McStaticCache2D,
    ) -> SchedulerNode {
        let radius: i32 = table.radius;
        let width: i32 = table.width;
        let row_index: i32 = cell_z + radius + dz;
        let table_index: i32 = row_index * width + cell_x;
        let cells: Array<JvmObject> = table.cells;
        let existing_obj: JvmObject = cells[table_index];
        if existing_obj != JvmObject::null() {
            let existing: SchedulerNode = existing_obj.cast::<SchedulerNode>();
            // A completed barrier may have covered a previous holder object at
            // the same coordinate. Holders are replaced when chunks unload and
            // reload, so a completed barrier is not proof for the current
            // holder. Rebuild it from the current cache; still-pending
            // barriers remain shared across dependents.
            if existing.state != 3 && existing.state != 4 {
                return existing;
            }
        }
        let barrier: SchedulerNode = SchedulerNode::new_barrier(
            runtime_value,
            SchedulerHost::next_sequence(),
            table.row_len,
        );
        runtime_value.active_nodes = runtime_value.active_nodes + 1;
        let grid_size: i32 = runtime_value.grid_size;
        let area: i32 = grid_size * grid_size;
        let dep_index: i32 = table.dep_index;
        let status_base: i32 = dep_index * area;
        let grid_row: i32 = cell_z + dz;
        let start_cell_x: i32 = cell_x - radius;
        let row_world_z: i32 = center_z + dz;
        let row_len: i32 = table.row_len;
        let mut column: i32 = 0;
        while column < row_len {
            let dep_world_x: i32 = center_x - radius + column;
            let dep_grid_index: i32 = status_base + grid_row * grid_size + start_cell_x + column;
            let dep_node: SchedulerNode = SchedulerDeps::dependency_node_grid_locked(
                runtime_value,
                task_value,
                dep_world_x,
                row_world_z,
                dep_index,
                dep_grid_index,
                cache,
            );
            SchedulerGraph::add_edge_locked(dep_node, barrier);
            column = column + 1;
        }
        cells[table_index] = barrier;
        if barrier.failed {
            SchedulerGraph::fail_node_locked(barrier);
        } else {
            let waiting: i32 = barrier.waiting;
            if waiting <= 0 {
                SchedulerGraph::complete_node_locked(barrier, true);
            }
        }
        barrier
    }
}
