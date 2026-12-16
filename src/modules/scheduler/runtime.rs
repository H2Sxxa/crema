//! Per-ChunkMap scheduler runtime state.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaArrayList, JavaCollections, JavaIdentityHashMap, JavaUtilList};
use crate::bindings::mc_scheduler::{McChunkPyramid, McGeneratingChunkMap};
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerRuntime"))]
#[derive(Clone, Copy)]
pub struct SchedulerRuntime {
    pub chunk_map: McGeneratingChunkMap,
    pub holder_slots: JavaIdentityHashMap,
    pub tasks: JavaArrayList,
    // Coordinate-indexed fast path for the common working set. Coordinates
    // outside this grid fall back to `holder_slots`, so the grid is only a
    // cache and never changes which holder owns a node.
    pub slot_grid: Array<JvmObject>,
    pub status_list: JavaUtilList,
    pub generation_pyramid: McChunkPyramid,
    pub loading_pyramid: McChunkPyramid,
    pub closed: bool,
    pub active_nodes: i32,
    pub active_tasks: i32,
    pub grid_min_x: i32,
    pub grid_min_z: i32,
    pub grid_size: i32,
}

#[mocha_class_impl]
impl SchedulerRuntime {
    pub fn new(
        chunk_map: McGeneratingChunkMap,
        status_list: JavaUtilList,
        generation_pyramid: McChunkPyramid,
        loading_pyramid: McChunkPyramid,
    ) -> Self {
        let holder_slots: JavaIdentityHashMap = JavaIdentityHashMap::new();
        let tasks: JavaArrayList = JavaArrayList::new();
        let slot_grid: Array<JvmObject> =
            JavaUtilList::to_array(JavaCollections::n_copies(0, JvmObject::null()));
        Self {
            chunk_map,
            holder_slots,
            tasks,
            slot_grid,
            status_list,
            generation_pyramid,
            loading_pyramid,
            closed: false,
            active_nodes: 0,
            active_tasks: 0,
            grid_min_x: 0,
            grid_min_z: 0,
            grid_size: 0,
        }
    }
}
