//! Optional chunk-generation scheduling fast paths.

use mocha_jvm::mocha_class;

use crate::package::{pkg, root};

/// One `TasksForChunk` batch replayed on a single worldgen-lane submission.
#[mocha_class(pkg!("scheduler/ChunkBatch"), implements = [JRunnable])]
pub mod chunk_batch {
    use crate::bindings::jdk::JavaUtilList;
    use crate::bindings::mc_scheduler::{JRunnable, McChunkTaskDispatcher};

    pub struct Fields {
        dispatcher: McChunkTaskDispatcher,
        tasks: JavaUtilList,
    }

    pub fn new(dispatcher: McChunkTaskDispatcher, tasks: JavaUtilList) {
        this.dispatcher = dispatcher;
        this.tasks = tasks;
    }

    pub fn run(&self) {
        let tasks: JavaUtilList = this.tasks;
        let mut index: i32 = 0;
        let size: i32 = JavaUtilList::size(tasks);
        while index < size {
            let task: JRunnable = JavaUtilList::get(tasks, index) as JRunnable;
            JRunnable::run(task);
            index = index + 1;
        }
        McChunkTaskDispatcher::crema_poll_task(this.dispatcher);
    }
}
