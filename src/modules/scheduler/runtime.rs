//! Per-ChunkMap scheduler runtime state.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{
    JavaArrayList, JavaArrays, JavaCollections, JavaIdentityHashMap, JavaUtilList,
};
use crate::bindings::mc_scheduler::{
    McChunkDependencies, McChunkPyramid, McChunkStatus, McChunkStep, McGeneratingChunkMap,
};
use crate::modules::scheduler::meta::SchedulerStatusMeta;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerRuntime"))]
#[derive(Clone, Copy)]
pub struct SchedulerRuntime {
    pub chunk_map: McGeneratingChunkMap,
    pub holder_slots: JavaIdentityHashMap,
    pub tasks: JavaArrayList,
    // Coordinate-indexed fast path for the common working set. Each cell holds
    // one direct node slot per chunk status (`status_index * area + z * size + x`),
    // avoiding one `SchedulerSlots` object and identity-map entry per in-grid holder.
    // Coordinates outside this grid fall back to `holder_slots`, so the grid is
    // only a cache and never changes which holder owns a node.
    pub slot_grid: Array<JvmObject>,
    pub empty_objects: Array<JvmObject>,
    pub metas: Array<JvmObject>,
    pub segment_tables: Array<JvmObject>,
    pub status_list: JavaUtilList,
    pub generation_pyramid: McChunkPyramid,
    pub loading_pyramid: McChunkPyramid,
    pub closed: bool,
    pub active_nodes: i32,
    pub active_tasks: i32,
    pub grid_min_x: i32,
    pub grid_min_z: i32,
    pub grid_size: i32,
    pub status_count: i32,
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
        let empty_objects: Array<JvmObject> = JavaUtilList::to_array(JavaCollections::empty_list());
        let slot_grid: Array<JvmObject> = empty_objects;
        let status_count: i32 = JavaUtilList::size(status_list);
        let segment_tables: Array<JvmObject> =
            JavaArrays::copy_of_objects(empty_objects, status_count);
        let status_array: Array<JvmObject> = JavaUtilList::to_array(status_list);
        let metas: Array<JvmObject> = JavaArrays::copy_of_objects(empty_objects, status_count);
        let mut meta_index: i32 = 0;
        while meta_index < status_count {
            let status_value: McChunkStatus = status_array[meta_index].cast::<McChunkStatus>();
            let gen_step: McChunkStep =
                McChunkPyramid::get_step_to(generation_pyramid, status_value);
            let load_step: McChunkStep = McChunkPyramid::get_step_to(loading_pyramid, status_value);
            let gen_deps: McChunkDependencies = McChunkStep::direct_dependencies(gen_step);
            let load_deps: McChunkDependencies = McChunkStep::direct_dependencies(load_step);
            let gen_dep_size: i32 = McChunkDependencies::size(gen_deps);
            let load_dep_size: i32 = McChunkDependencies::size(load_deps);
            let mut gen_dep_plan: i64 = 0i64;
            let mut load_dep_plan: i64 = 0i64;
            let mut distance: i32 = 0;
            while distance < gen_dep_size {
                let dep_status: McChunkStatus = McChunkDependencies::get(gen_deps, distance);
                let dep_index: i32 = McChunkStatus::get_index(dep_status);
                gen_dep_plan = gen_dep_plan | ((dep_index as i64) << (distance * 4));
                distance = distance + 1;
            }
            distance = 0;
            while distance < load_dep_size {
                let dep_status: McChunkStatus = McChunkDependencies::get(load_deps, distance);
                let dep_index: i32 = McChunkStatus::get_index(dep_status);
                load_dep_plan = load_dep_plan | ((dep_index as i64) << (distance * 4));
                distance = distance + 1;
            }
            let mut gen_radius_plan: i64 = 0i64;
            let mut load_radius_plan: i64 = 0i64;
            let mut radius_index: i32 = 0;
            while radius_index <= meta_index {
                let radius_status: McChunkStatus =
                    status_array[radius_index].cast::<McChunkStatus>();
                let gen_radius: i32 =
                    McChunkStep::get_accumulated_radius_of(gen_step, radius_status);
                let load_radius: i32 =
                    McChunkStep::get_accumulated_radius_of(load_step, radius_status);
                gen_radius_plan = gen_radius_plan | ((gen_radius as i64) << (radius_index * 4));
                load_radius_plan = load_radius_plan | ((load_radius as i64) << (radius_index * 4));
                radius_index = radius_index + 1;
            }
            let mut gen_uniform_dep: i32 = -1;
            if gen_dep_size > 1 {
                let first_dep: i32 = SchedulerStatusMeta::dep_index(gen_dep_plan, 0);
                let mut uniform: bool = true;
                let mut check_distance: i32 = 1;
                while check_distance < gen_dep_size {
                    if SchedulerStatusMeta::dep_index(gen_dep_plan, check_distance) != first_dep {
                        uniform = false;
                    }
                    check_distance = check_distance + 1;
                }
                if uniform {
                    gen_uniform_dep = first_dep;
                }
            }
            let mut load_uniform_dep: i32 = -1;
            if load_dep_size > 1 {
                let first_dep: i32 = SchedulerStatusMeta::dep_index(load_dep_plan, 0);
                let mut uniform: bool = true;
                let mut check_distance: i32 = 1;
                while check_distance < load_dep_size {
                    if SchedulerStatusMeta::dep_index(load_dep_plan, check_distance) != first_dep {
                        uniform = false;
                    }
                    check_distance = check_distance + 1;
                }
                if uniform {
                    load_uniform_dep = first_dep;
                }
            }
            let meta_value: SchedulerStatusMeta = SchedulerStatusMeta::new(
                status_value,
                gen_step,
                load_step,
                gen_dep_size,
                gen_dep_plan,
                load_dep_size,
                load_dep_plan,
                gen_uniform_dep,
                load_uniform_dep,
                gen_radius_plan,
                load_radius_plan,
                McChunkStep::block_state_write_radius(gen_step),
                McChunkStep::block_state_write_radius(load_step),
            );
            metas[meta_index] = meta_value;
            meta_index = meta_index + 1;
        }
        Self {
            chunk_map,
            holder_slots,
            tasks,
            slot_grid,
            empty_objects,
            metas,
            segment_tables,
            status_list,
            generation_pyramid,
            loading_pyramid,
            closed: false,
            active_nodes: 0,
            active_tasks: 0,
            grid_min_x: 0,
            grid_min_z: 0,
            grid_size: 0,
            status_count,
        }
    }
}
