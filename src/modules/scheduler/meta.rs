//! Precomputed per-status worldgen step metadata for the scheduler.
//!
//! Every `(holder, status)` node needs the same two `ChunkStep` objects (the
//! generation and loading variants), the dependency status per Chebyshev
//! radius, and the accumulated layer radius for each target status. Resolving
//! those through `ChunkPyramid` / `ChunkStep` for every node and every
//! dependency ring is pure repeated lookup work, so the runtime resolves them
//! once per chunk map instead.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::mc_scheduler::{McChunkStatus, McChunkStep};
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerStatusMeta"))]
#[derive(Clone, Copy)]
pub struct SchedulerStatusMeta {
    pub status: McChunkStatus,
    pub gen_step: McChunkStep,
    pub load_step: McChunkStep,
    // Dependency status index packed in 4-bit fields by Chebyshev distance.
    pub gen_dep_size: i32,
    pub gen_dep_plan: i64,
    pub load_dep_size: i32,
    pub load_dep_plan: i64,
    pub gen_uniform_dep: i32,
    pub load_uniform_dep: i32,
    // Accumulated layer radius packed in 4-bit fields by status index.
    pub gen_radius_plan: i64,
    pub load_radius_plan: i64,
    pub gen_write_radius: i32,
    pub load_write_radius: i32,
}

#[mocha_class_impl]
impl SchedulerStatusMeta {
    pub fn new(
        status: McChunkStatus,
        gen_step: McChunkStep,
        load_step: McChunkStep,
        gen_dep_size: i32,
        gen_dep_plan: i64,
        load_dep_size: i32,
        load_dep_plan: i64,
        gen_uniform_dep: i32,
        load_uniform_dep: i32,
        gen_radius_plan: i64,
        load_radius_plan: i64,
        gen_write_radius: i32,
        load_write_radius: i32,
    ) -> Self {
        Self {
            status,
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
            gen_write_radius,
            load_write_radius,
        }
    }

    pub fn dep_index(plan: i64, distance: i32) -> i32 {
        ((plan >> (distance * 4)) & 15i64) as i32
    }

    pub fn radius(plan: i64, status_index: i32) -> i32 {
        ((plan >> (status_index * 4)) & 15i64) as i32
    }
}
