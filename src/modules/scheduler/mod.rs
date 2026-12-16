//! Optional pure-JVM worldgen DAG scheduler.

pub mod callbacks;
pub mod deps;
pub mod graph;
pub mod host;
pub mod layout;
pub mod meta;
pub mod node;
pub mod queue;
pub mod runtime;
pub mod segments;
pub mod slots;
pub mod task;
pub mod thread_factory;

#[cfg(test)]
mod pack_checks {
    #[test]
    fn build_each_scheduler_class() {
        crate::modules::scheduler::node::SchedulerNode::build_bytes().expect("node");
        crate::modules::scheduler::task::SchedulerTask::build_bytes().expect("task");
        crate::modules::scheduler::runtime::SchedulerRuntime::build_bytes().expect("runtime");
        crate::modules::scheduler::slots::SchedulerSlots::build_bytes().expect("slots");
        crate::modules::scheduler::queue::SchedulerQueue::build_bytes().expect("queue");
        crate::modules::scheduler::callbacks::SchedulerNodeDone::build_bytes().expect("node_done");
        crate::modules::scheduler::callbacks::SchedulerWorker::build_bytes().expect("worker");
        crate::modules::scheduler::thread_factory::SchedulerThreadFactory::build_bytes()
            .expect("thread_factory");
        crate::modules::scheduler::deps::SchedulerDeps::build_bytes().expect("deps");
        crate::modules::scheduler::layout::SchedulerLayout::build_bytes().expect("layout");
        crate::modules::scheduler::meta::SchedulerStatusMeta::build_bytes().expect("meta");
        crate::modules::scheduler::segments::SchedulerSegmentTable::build_bytes()
            .expect("segment_table");
        crate::modules::scheduler::segments::SchedulerSegments::build_bytes().expect("segments");
        crate::modules::scheduler::graph::SchedulerGraph::build_bytes().expect("graph");
        crate::modules::scheduler::host::SchedulerHost::build_bytes().expect("host");
    }
}
