//! Daemon worker thread launcher for the scheduler.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaInteger, JavaString, JavaThread};
use crate::modules::scheduler::callbacks::SchedulerWorker;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerThreadFactory"))]
pub struct SchedulerThreadFactory;

#[mocha_class_impl]
impl SchedulerThreadFactory {
    pub fn new() -> Self {
        Self
    }

    pub fn start_workers(count: i32) {
        let base: String = "crema-worldgen-";
        let mut index: i32 = 0;
        while index < count {
            let worker: SchedulerWorker = SchedulerWorker::new();
            let suffix: String = JavaInteger::to_string(index);
            let name: String = JavaString::concat(base, suffix);
            let thread: JavaThread = JavaThread::new(worker, name);
            JavaThread::set_daemon(thread, true);
            JavaThread::start(thread);
            index = index + 1;
        }
    }
}
