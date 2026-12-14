//! MC 26.x chunk-task dispatcher and scheduler bindings.

use mocha_jvm::mocha_bind;

/// `java.lang.Runnable`.
#[mocha_bind(interface = "java/lang/Runnable")]
pub trait JRunnable {
    fn run(&self);
}

/// `net.minecraft.util.thread.TaskScheduler<Runnable>`.
#[mocha_bind("net/minecraft/util/thread/TaskScheduler")]
pub trait McTaskScheduler {
    fn schedule(&self, task: JRunnable);
}

/// `net.minecraft.server.level.ChunkTaskDispatcher`.
#[mocha_bind("net/minecraft/server/level/ChunkTaskDispatcher")]
pub trait McChunkTaskDispatcher {
    #[rename("pollTask")]
    fn poll_task(&self);

    #[rename("crema$pollTask")]
    fn crema_poll_task(&self);
}

/// `net.minecraft.server.level.ChunkTaskPriorityQueue$TasksForChunk`.
#[mocha_bind("net/minecraft/server/level/ChunkTaskPriorityQueue$TasksForChunk")]
pub trait McTasksForChunk {
    fn tasks(&self) -> crate::bindings::jdk::JavaUtilList;
}
