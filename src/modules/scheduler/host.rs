//! Global scheduler host: worker pool, priority queue, and runtime registry.

use mocha_jvm::{JvmObject, JvmStatic, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{
    JavaArrayList, JavaCondition, JavaIdentityHashMap, JavaReentrantLock, JavaRuntime, JavaUtilList,
};
use crate::bindings::mc_scheduler::{
    McChunkGenerationTask, McChunkPyramid, McChunkStatus, McGeneratingChunkMap,
};
use crate::config::CremaConfig;
use crate::modules::scheduler::graph::SchedulerGraph;
use crate::modules::scheduler::node::SchedulerNode;
use crate::modules::scheduler::queue::SchedulerQueue;
use crate::modules::scheduler::runtime::SchedulerRuntime;
use crate::modules::scheduler::task::SchedulerTask;
use crate::modules::scheduler::thread_factory::SchedulerThreadFactory;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerHost"))]
pub struct SchedulerHost;

#[mocha_class_impl]
impl SchedulerHost {
    pub const LOCK: JvmStatic<JavaReentrantLock> = JvmStatic::new();
    pub const CONDITION: JvmStatic<JavaCondition> = JvmStatic::new();
    pub const READY: JvmStatic<JavaArrayList> = JvmStatic::new();
    pub const RUNTIMES: JvmStatic<JavaIdentityHashMap> = JvmStatic::new();
    pub const TASKS_BY_JAVA: JvmStatic<JavaIdentityHashMap> = JvmStatic::new();
    pub const NEXT_SEQ: JvmStatic<i64> = JvmStatic::new();
    pub const STARTED: JvmStatic<bool> = JvmStatic::new();
    pub const WAITING_WORKERS: JvmStatic<i32> = JvmStatic::new();

    pub fn ensure_started() -> bool {
        if Self::STARTED.get() {
            return true;
        }
        if !CremaConfig::master_enabled() {
            return false;
        }
        if !CremaConfig::scheduler_boot_enabled() {
            return false;
        }
        if !CremaConfig::dynamic_mixin_enabled() {
            return false;
        }
        let lock_value: JavaReentrantLock = JavaReentrantLock::new();
        Self::LOCK.set(lock_value);
        let condition_value: JavaCondition = JavaReentrantLock::new_condition(lock_value);
        Self::CONDITION.set(condition_value);
        let queue_value: JavaArrayList = JavaArrayList::new();
        Self::READY.set(queue_value);
        let runtime_map: JavaIdentityHashMap = JavaIdentityHashMap::new();
        Self::RUNTIMES.set(runtime_map);
        let task_map: JavaIdentityHashMap = JavaIdentityHashMap::new();
        Self::TASKS_BY_JAVA.set(task_map);
        let mut threads: i32 = CremaConfig::scheduler_threads();
        if threads <= 0 {
            let java_runtime: JavaRuntime = JavaRuntime::get_runtime();
            let cpus: i32 = JavaRuntime::available_processors(java_runtime);
            threads = cpus / 2;
            if threads < 2 {
                threads = 2;
            }
            if threads > 64 {
                threads = 64;
            }
        }
        if threads > 64 {
            threads = 64;
        }
        Self::STARTED.set(true);
        SchedulerThreadFactory::start_workers(threads);
        true
    }

    pub fn is_started() -> bool {
        Self::STARTED.get()
    }

    pub fn lock() {
        let lock_value: JavaReentrantLock = Self::LOCK.get();
        JavaReentrantLock::lock(lock_value);
    }

    pub fn unlock() {
        let lock_value: JavaReentrantLock = Self::LOCK.get();
        JavaReentrantLock::unlock(lock_value);
    }

    pub fn next_sequence() -> i64 {
        let current: i64 = Self::NEXT_SEQ.get();
        Self::NEXT_SEQ.set(current + 1i64);
        current
    }

    pub fn signal_workers_locked() {
        if Self::WAITING_WORKERS.get() > 0 {
            let condition: JavaCondition = Self::CONDITION.get();
            // One signal per ready node is enough; workers re-check the queue
            // before waiting, so no wakeup can be lost while holding the lock.
            JavaCondition::signal(condition);
        }
    }

    pub fn register_task(java_task: McChunkGenerationTask, task_value: SchedulerTask) {
        let map: JavaIdentityHashMap = Self::TASKS_BY_JAVA.get();
        let _old: JvmObject = JavaIdentityHashMap::put(map, java_task, task_value);
    }

    pub fn unregister_task(java_task: McChunkGenerationTask) {
        let map: JavaIdentityHashMap = Self::TASKS_BY_JAVA.get();
        let _old: JvmObject = JavaIdentityHashMap::remove(map, java_task);
    }

    pub fn push_ready_locked(node_value: SchedulerNode) {
        let ready: JavaArrayList = Self::READY.get();
        SchedulerQueue::push(ready, node_value);
    }

    pub fn submit(chunk_map: McGeneratingChunkMap, tasks: JavaUtilList) {
        if !Self::ensure_started() {
            return;
        }
        let count: i32 = JavaUtilList::size(tasks);
        let mut index: i32 = 0;
        while index < count {
            let java_task: McChunkGenerationTask = JavaUtilList::get(tasks, index);
            Self::lock();
            mocha_jvm::try_catch! {
                try {
                    let runtime_value: SchedulerRuntime =
                        Self::get_or_create_runtime_locked(chunk_map);
                    SchedulerGraph::submit_task_locked(runtime_value, java_task);
                } finally {
                    Self::unlock();
                }
            }
            index = index + 1;
        }
    }

    pub fn get_or_create_runtime_locked(chunk_map: McGeneratingChunkMap) -> SchedulerRuntime {
        let runtimes: JavaIdentityHashMap = Self::RUNTIMES.get();
        let existing: SchedulerRuntime = JavaIdentityHashMap::get(runtimes, chunk_map);
        if existing != JvmObject::null() {
            return existing;
        }
        let statuses: JavaUtilList = McChunkStatus::get_status_list();
        let generation_pyramid: McChunkPyramid = McChunkPyramid::generation_pyramid();
        let loading_pyramid: McChunkPyramid = McChunkPyramid::loading_pyramid();
        let runtime_value: SchedulerRuntime =
            SchedulerRuntime::new(chunk_map, statuses, generation_pyramid, loading_pyramid);
        let _old: JvmObject = JavaIdentityHashMap::put(runtimes, chunk_map, runtime_value);
        runtime_value
    }

    pub fn has_work(chunk_map: McGeneratingChunkMap) -> bool {
        if !Self::STARTED.get() {
            return false;
        }
        Self::lock();
        let mut result: bool = false;
        mocha_jvm::try_catch! {
            try {
                let runtimes: JavaIdentityHashMap = Self::RUNTIMES.get();
                let existing: SchedulerRuntime = JavaIdentityHashMap::get(runtimes, chunk_map);
                if existing != JvmObject::null() {
                    if !existing.closed {
                        if existing.active_nodes > 0 || existing.active_tasks > 0 {
                            result = true;
                        }
                    }
                }
            } finally {
                Self::unlock();
            }
        }
        result
    }

    pub fn close_map(chunk_map: McGeneratingChunkMap) {
        if !Self::STARTED.get() {
            return;
        }
        Self::lock();
        mocha_jvm::try_catch! {
            try {
                let runtimes: JavaIdentityHashMap = Self::RUNTIMES.get();
                let existing: SchedulerRuntime = JavaIdentityHashMap::get(runtimes, chunk_map);
                if existing != JvmObject::null() {
                    SchedulerGraph::close_runtime_locked(existing);
                    let _old: JvmObject = JavaIdentityHashMap::remove(runtimes, chunk_map);
                }
            } finally {
                Self::unlock();
            }
        }
    }

    pub fn on_task_cancel(java_task: McChunkGenerationTask) {
        if !Self::STARTED.get() {
            return;
        }
        Self::lock();
        mocha_jvm::try_catch! {
            try {
                let task_map: JavaIdentityHashMap = Self::TASKS_BY_JAVA.get();
                let existing: SchedulerTask = JavaIdentityHashMap::get(task_map, java_task);
                if existing != JvmObject::null() {
                    if !existing.finished {
                        existing.cancelled = true;
                        if existing.pending <= 0 {
                            SchedulerGraph::advance_task_locked(existing);
                        }
                    }
                }
            } finally {
                Self::unlock();
            }
        }
    }

    pub fn worker_loop() {
        let mut active: bool = true;
        while active {
            Self::lock();
            let mut node_value: JvmObject = JvmObject::null();
            mocha_jvm::try_catch! {
                try {
                    node_value = Self::pop_ready_locked();
                    if node_value == JvmObject::null() {
                        let waiting: i32 = Self::WAITING_WORKERS.get();
                        Self::WAITING_WORKERS.set(waiting + 1);
                        let condition: JavaCondition = Self::CONDITION.get();
                        JavaCondition::await_condition(condition);
                        let waiting_after: i32 = Self::WAITING_WORKERS.get();
                        Self::WAITING_WORKERS.set(waiting_after - 1);
                    }
                } finally {
                    Self::unlock();
                }
            }
            if node_value != JvmObject::null() {
                let node: SchedulerNode = node_value.cast::<SchedulerNode>();
                mocha_jvm::try_catch! {
                    try {
                        SchedulerGraph::execute_node(node);
                    } catch (err: JvmObject) {
                        SchedulerGraph::on_node_future_done(node, JvmObject::null(), err);
                    }
                }
            }
        }
    }

    pub fn pop_ready_locked() -> JvmObject {
        let mut result: JvmObject = JvmObject::null();
        let mut done: bool = false;
        let ready: JavaArrayList = Self::READY.get();
        while !done {
            let candidate_obj: JvmObject = SchedulerQueue::pop(ready);
            if candidate_obj == JvmObject::null() {
                done = true;
            } else {
                let candidate: SchedulerNode = candidate_obj.cast::<SchedulerNode>();
                let state: i32 = candidate.state;
                if state == 1 {
                    let runtime_value: SchedulerRuntime = candidate.runtime;
                    if runtime_value.closed {
                        SchedulerGraph::fail_node_locked(candidate);
                    } else {
                        candidate.state = 2;
                        result = candidate_obj;
                        done = true;
                    }
                }
            }
        }
        result
    }
}
