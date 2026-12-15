//! Per-ChunkMap scheduler runtime state.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaArrayList, JavaIdentityHashMap, JavaUtilList};
use crate::bindings::mc_scheduler::{McChunkPyramid, McGeneratingChunkMap};
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerRuntime"))]
#[derive(Clone, Copy)]
pub struct SchedulerRuntime {
    pub chunk_map: McGeneratingChunkMap,
    pub holder_slots: JavaIdentityHashMap,
    pub tasks: JavaArrayList,
    pub status_list: JavaUtilList,
    pub generation_pyramid: McChunkPyramid,
    pub loading_pyramid: McChunkPyramid,
    pub closed: bool,
    pub active_nodes: i32,
    pub active_tasks: i32,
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
        Self {
            chunk_map,
            holder_slots,
            tasks,
            status_list,
            generation_pyramid,
            loading_pyramid,
            closed: false,
            active_nodes: 0,
            active_tasks: 0,
        }
    }
}
