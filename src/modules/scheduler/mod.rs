//! Optional pure-JVM worldgen DAG scheduler.

pub mod callbacks;
pub mod graph;
pub mod host;
pub mod node;
pub mod queue;
pub mod runtime;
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
        crate::modules::scheduler::graph::SchedulerGraph::build_bytes().expect("graph");
        crate::modules::scheduler::host::SchedulerHost::build_bytes().expect("host");
    }
}
