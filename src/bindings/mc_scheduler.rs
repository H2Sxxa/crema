//! MC 26.x chunk-status task and worldgen context bindings.

use mocha_jvm::{JvmObject, mocha_bind};

use crate::bindings::jdk::{JavaCompletableFuture, JavaUtilList};
use crate::bindings::mc::McChunkAccess;

/// `java.lang.Runnable`.
#[mocha_bind(interface = "java/lang/Runnable")]
pub trait JRunnable {
    fn run(&self);
}

/// `net.minecraft.server.level.ChunkMap`.
#[mocha_bind("net/minecraft/server/level/ChunkMap")]
pub trait McChunkMap {
    #[field("pendingGenerationTasks")]
    fn pending_generation_tasks(&self) -> JavaUtilList;
}

/// `net.minecraft.server.level.GeneratingChunkMap`.
#[mocha_bind(interface = "net/minecraft/server/level/GeneratingChunkMap")]
pub trait McGeneratingChunkMap {}

/// `net.minecraft.world.level.chunk.status.WorldGenContext`.
#[mocha_bind("net/minecraft/world/level/chunk/status/WorldGenContext")]
pub trait McWorldGenContext {}

/// `net.minecraft.util.StaticCache2D`.
#[mocha_bind("net/minecraft/util/StaticCache2D")]
pub trait McStaticCache2D {
    fn get(&self, x: i32, z: i32) -> JvmObject;
}

/// `net.minecraft.world.level.chunk.status.ChunkPyramid`.
#[mocha_bind("net/minecraft/world/level/chunk/status/ChunkPyramid")]
pub trait McChunkPyramid {
    #[field("GENERATION_PYRAMID")]
    fn generation_pyramid() -> McChunkPyramid;

    #[field("LOADING_PYRAMID")]
    fn loading_pyramid() -> McChunkPyramid;

    #[rename("getStepTo")]
    fn get_step_to(&self, status: McChunkStatus) -> McChunkStep;
}

/// `net.minecraft.world.level.chunk.status.ChunkDependencies`.
#[mocha_bind("net/minecraft/world/level/chunk/status/ChunkDependencies")]
pub trait McChunkDependencies {
    fn size(&self) -> i32;
    fn get(&self, index: i32) -> McChunkStatus;

    #[rename("getRadius")]
    fn get_radius(&self) -> i32;
}

/// `net.minecraft.world.level.chunk.status.ChunkStatus`.
#[mocha_bind("net/minecraft/world/level/chunk/status/ChunkStatus")]
pub trait McChunkStatus {
    #[field("EMPTY")]
    fn empty() -> McChunkStatus;

    #[rename("getIndex")]
    fn get_index(&self) -> i32;

    #[rename("getParent")]
    fn get_parent(&self) -> McChunkStatus;

    #[rename("getName")]
    fn get_name(&self) -> String;

    #[rename("isAfter")]
    fn is_after(&self, other: McChunkStatus) -> bool;

    #[rename("isBefore")]
    fn is_before(&self, other: McChunkStatus) -> bool;

    #[rename("isOrBefore")]
    fn is_or_before(&self, other: McChunkStatus) -> bool;

    #[rename("getStatusList")]
    fn get_status_list() -> crate::bindings::jdk::JavaUtilList;
}

/// `net.minecraft.world.level.chunk.status.ChunkStep`.
#[mocha_bind("net/minecraft/world/level/chunk/status/ChunkStep")]
pub trait McChunkStep {
    #[rename("targetStatus")]
    fn target_status(&self) -> McChunkStatus;

    #[rename("task")]
    fn task(&self) -> McChunkStatusTask;

    #[rename("directDependencies")]
    fn direct_dependencies(&self) -> McChunkDependencies;

    #[rename("blockStateWriteRadius")]
    fn block_state_write_radius(&self) -> i32;

    #[rename("getAccumulatedRadiusOf")]
    fn get_accumulated_radius_of(&self, status: McChunkStatus) -> i32;
}

/// `net.minecraft.world.level.chunk.status.ChunkStatusTask`.
#[mocha_bind(interface = "net/minecraft/world/level/chunk/status/ChunkStatusTask")]
pub trait McChunkStatusTask {
    #[rename("doWork")]
    fn do_work(
        &self,
        context: McWorldGenContext,
        step: McChunkStep,
        cache: McStaticCache2D,
        chunk: McChunkAccess,
    ) -> JavaCompletableFuture;
}

/// `net.minecraft.server.level.ChunkResult`.
#[mocha_bind(interface = "net/minecraft/server/level/ChunkResult")]
pub trait McChunkResult {
    #[rename("isSuccess")]
    fn is_success(&self) -> bool;
}

/// `net.minecraft.server.level.GenerationChunkHolder`.
#[mocha_bind("net/minecraft/server/level/GenerationChunkHolder")]
pub trait McGenerationChunkHolder {
    #[rename("getPos")]
    fn get_pos(&self) -> crate::bindings::mc::McChunkPos;

    #[rename("getQueueLevel")]
    fn get_queue_level(&self) -> i32;

    #[rename("getPersistedStatus")]
    fn get_persisted_status(&self) -> McChunkStatus;

    #[rename("crema$applyStep")]
    fn crema_apply_step(
        &self,
        step: McChunkStep,
        chunk_map: McGeneratingChunkMap,
        cache: McStaticCache2D,
    ) -> JavaCompletableFuture;

    #[rename("applyStep")]
    fn original_apply_step(
        &self,
        step: McChunkStep,
        chunk_map: McGeneratingChunkMap,
        cache: McStaticCache2D,
    ) -> JavaCompletableFuture;
}

/// `net.minecraft.server.level.ChunkGenerationTask`.
#[mocha_bind("net/minecraft/server/level/ChunkGenerationTask")]
pub trait McChunkGenerationTask {
    #[field("targetStatus")]
    fn target_status(&self) -> McChunkStatus;

    #[rename("getCenter")]
    fn get_center(&self) -> McGenerationChunkHolder;

    #[rename("crema$cache")]
    fn crema_cache(&self) -> McStaticCache2D;

    #[rename("crema$releaseClaim")]
    fn crema_release_claim(&self);

    #[rename("crema$canLoadWithoutGeneration")]
    fn crema_can_load_without_generation(&self) -> bool;

    #[rename("crema$isMarkedForCancellation")]
    fn crema_is_marked_for_cancellation(&self) -> bool;

    #[field("cache")]
    fn original_cache(&self) -> McStaticCache2D;

    #[field("markedForCancellation")]
    fn original_marked_for_cancellation(&self) -> bool;

    #[rename("releaseClaim")]
    fn original_release_claim(&self);

    #[rename("canLoadWithoutGeneration")]
    fn original_can_load_without_generation(&self) -> bool;

    #[rename("markForCancellation")]
    fn mark_for_cancellation(&self);
}
