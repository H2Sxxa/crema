//! Java interface adapters used by the scheduler.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaBiConsumer;
use crate::bindings::mc_scheduler::JRunnable;
use crate::modules::scheduler::graph::SchedulerGraph;
use crate::modules::scheduler::host::SchedulerHost;
use crate::modules::scheduler::node::SchedulerNode;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerNodeDone"), implements = [JavaBiConsumer])]
#[derive(Clone, Copy)]
pub struct SchedulerNodeDone {
    node: SchedulerNode,
}

#[mocha_class_impl]
impl SchedulerNodeDone {
    pub fn new(node: SchedulerNode) -> Self {
        Self { node }
    }

    pub fn accept(&self, value: JvmObject, throwable: JvmObject) {
        SchedulerGraph::on_node_future_done(self.node, value, throwable);
    }
}

#[mocha_class(pkg!("scheduler/SchedulerWorker"), implements = [JRunnable])]
pub struct SchedulerWorker;

#[mocha_class_impl]
impl SchedulerWorker {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&self) {
        SchedulerHost::worker_loop();
    }
}
