//! Global scheduler host: worker pool, priority queue, and runtime registry.

use mocha_jvm::{JvmObject, JvmStatic, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{
    JavaArrayList, JavaConcurrentLinkedQueue, JavaCondition, JavaIdentityHashMap,
    JavaReentrantLock, JavaRuntime, JavaThreadLocal, JavaUtilList,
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
    pub const READY: JvmStatic<SchedulerQueue> = JvmStatic::new();
    pub const COMPLETIONS: JvmStatic<JavaConcurrentLinkedQueue> = JvmStatic::new();
    pub const RUNTIMES: JvmStatic<JavaIdentityHashMap> = JvmStatic::new();
    pub const TASKS_BY_JAVA: JvmStatic<JavaIdentityHashMap> = JvmStatic::new();
    pub const NEXT_SEQ: JvmStatic<i64> = JvmStatic::new();
    pub const STARTED: JvmStatic<bool> = JvmStatic::new();
    pub const WAITING_WORKERS: JvmStatic<i32> = JvmStatic::new();
    pub const PENDING_SIGNAL: JvmStatic<bool> = JvmStatic::new();
    pub const BATCH_COMPLETIONS: JvmStatic<JavaThreadLocal> = JvmStatic::new();
    pub const WORKER_COUNT: JvmStatic<i32> = JvmStatic::new();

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
        let queue_value: SchedulerQueue = SchedulerQueue::new();
        Self::READY.set(queue_value);
        let completions_value: JavaConcurrentLinkedQueue = JavaConcurrentLinkedQueue::new();
        Self::COMPLETIONS.set(completions_value);
        let runtime_map: JavaIdentityHashMap = JavaIdentityHashMap::new();
        Self::RUNTIMES.set(runtime_map);
        let task_map: JavaIdentityHashMap = JavaIdentityHashMap::new();
        Self::TASKS_BY_JAVA.set(task_map);
        Self::PENDING_SIGNAL.set(false);
        let batch_completions: JavaThreadLocal = JavaThreadLocal::new();
        Self::BATCH_COMPLETIONS.set(batch_completions);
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
        Self::WORKER_COUNT.set(threads);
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
        mocha_jvm::try_catch! {
            try {
                Self::drain_completions_locked();
                Self::signal_workers_pending_locked();
            } finally {
                JavaReentrantLock::unlock(lock_value);
            }
        }
        Self::try_drain_completions();
    }

    pub fn complete_node_async(node_value: SchedulerNode, success: bool) {
        node_value.completion_success = success;
        // Workers executing a ready batch collect synchronous completions in a
        // thread-local list and commit them under one lock acquisition after
        // the batch. Async completions from other threads still use the shared
        // lock-free queue so a sleeping pool is always woken promptly.
        let thread_local: JavaThreadLocal = Self::BATCH_COMPLETIONS.get();
        let local_obj: JvmObject = JavaThreadLocal::get(thread_local);
        if local_obj != JvmObject::null() {
            let local: JavaArrayList = local_obj.cast::<JavaArrayList>();
            let _added: bool = JavaArrayList::add(local, node_value);
            return;
        }
        let queue: JavaConcurrentLinkedQueue = Self::COMPLETIONS.get();
        let _offered: bool = JavaConcurrentLinkedQueue::offer(queue, node_value);
        Self::try_drain_completions();
    }

    pub fn begin_worker_thread() -> JavaArrayList {
        let local: JavaArrayList = JavaArrayList::new();
        let thread_local: JavaThreadLocal = Self::BATCH_COMPLETIONS.get();
        JavaThreadLocal::set(thread_local, local);
        local
    }

    pub fn end_worker_thread() {
        let thread_local: JavaThreadLocal = Self::BATCH_COMPLETIONS.get();
        JavaThreadLocal::remove(thread_local);
    }

    pub fn execute_nodes(batch: JavaArrayList, count: i32) {
        let mut index: i32 = 0;
        while index < count {
            let node_obj: JvmObject = JavaArrayList::get(batch, index);
            let node: SchedulerNode = node_obj.cast::<SchedulerNode>();
            mocha_jvm::try_catch! {
                try {
                    SchedulerGraph::execute_node(node);
                } catch (err: JvmObject) {
                    SchedulerGraph::on_node_future_done(node, JvmObject::null(), err);
                }
            }
            index = index + 1;
            // Micro-step probes benefit from flushing a whole worker batch at
            // once, but real worldgen steps can be milliseconds long. When
            // other workers are already parked, release the completed node
            // immediately so its dependents can start without waiting for the
            // rest of this batch.
            if index < count && Self::waiting_workers_hint() > 0 && Self::has_local_completions() {
                Self::flush_local_completions();
            }
        }
    }

    pub fn waiting_workers_hint() -> i32 {
        Self::WAITING_WORKERS.get()
    }

    pub fn has_local_completions() -> bool {
        let thread_local: JavaThreadLocal = Self::BATCH_COMPLETIONS.get();
        let local_obj: JvmObject = JavaThreadLocal::get(thread_local);
        if local_obj == JvmObject::null() {
            return false;
        }
        let local: JavaArrayList = local_obj.cast::<JavaArrayList>();
        JavaArrayList::size(local) > 0
    }

    pub fn flush_local_completions() {
        if !Self::has_local_completions() {
            return;
        }
        Self::lock();
        mocha_jvm::try_catch! {
            try {
                Self::flush_local_completions_locked();
            } finally {
                Self::unlock();
            }
        }
    }

    pub fn flush_local_completions_locked() {
        let thread_local: JavaThreadLocal = Self::BATCH_COMPLETIONS.get();
        let local_obj: JvmObject = JavaThreadLocal::get(thread_local);
        if local_obj == JvmObject::null() {
            return;
        }
        let local: JavaArrayList = local_obj.cast::<JavaArrayList>();
        let count: i32 = JavaArrayList::size(local);
        if count <= 0 {
            return;
        }
        Self::drain_completions_locked();
        let mut index: i32 = 0;
        while index < count {
            let node_obj: JvmObject = JavaArrayList::get(local, index);
            let node: SchedulerNode = node_obj.cast::<SchedulerNode>();
            let success: bool = node.completion_success;
            SchedulerGraph::complete_node_locked(node, success);
            index = index + 1;
        }
        JavaArrayList::clear(local);
    }

    pub fn has_pending_completions() -> bool {
        let queue: JavaConcurrentLinkedQueue = Self::COMPLETIONS.get();
        !JavaConcurrentLinkedQueue::is_empty(queue)
    }

    pub fn try_drain_completions() {
        let mut running: bool = true;
        while running {
            if Self::has_pending_completions() {
                let lock_value: JavaReentrantLock = Self::LOCK.get();
                let acquired: bool = JavaReentrantLock::try_lock(lock_value);
                if !acquired {
                    // A worker may be holding the lock between its last
                    // completion drain and Condition.await. Returning on a
                    // failed tryLock would strand the queued completion and
                    // leave every worker parked forever, so wait for the lock
                    // and drain under it.
                    JavaReentrantLock::lock(lock_value);
                }
                mocha_jvm::try_catch! {
                    try {
                        Self::drain_completions_locked();
                        Self::signal_workers_pending_locked();
                    } finally {
                        JavaReentrantLock::unlock(lock_value);
                    }
                }
            } else {
                running = false;
            }
        }
    }

    pub fn drain_completions_locked() {
        let queue: JavaConcurrentLinkedQueue = Self::COMPLETIONS.get();
        let mut running: bool = true;
        while running {
            let popped: JvmObject = JavaConcurrentLinkedQueue::poll(queue);
            if popped == JvmObject::null() {
                running = false;
            } else {
                let node_value: SchedulerNode = popped.cast::<SchedulerNode>();
                let success: bool = node_value.completion_success;
                SchedulerGraph::complete_node_locked(node_value, success);
            }
        }
    }

    pub fn next_sequence() -> i64 {
        let current: i64 = Self::NEXT_SEQ.get();
        Self::NEXT_SEQ.set(current + 1i64);
        current
    }

    pub fn signal_workers_locked() {
        if Self::WAITING_WORKERS.get() > 0 {
            // Defer wakeups to the end of the lock hold. Enqueueing a whole
            // layer or draining a completion batch then wakes workers once
            // instead of signaling once per ready node.
            Self::PENDING_SIGNAL.set(true);
        }
    }

    pub fn signal_workers_pending_locked() {
        if !Self::PENDING_SIGNAL.get() {
            return;
        }
        Self::PENDING_SIGNAL.set(false);
        let waiting: i32 = Self::WAITING_WORKERS.get();
        if waiting <= 0 {
            return;
        }
        let ready: SchedulerQueue = Self::READY.get();
        let ready_count: i32 = SchedulerQueue::size(ready);
        if ready_count <= 0 {
            return;
        }
        let mut wake: i32 = waiting;
        if ready_count < wake {
            wake = ready_count;
        }
        let condition: JavaCondition = Self::CONDITION.get();
        let mut index: i32 = 0;
        while index < wake {
            JavaCondition::signal(condition);
            index = index + 1;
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
        let ready: SchedulerQueue = Self::READY.get();
        SchedulerQueue::push(ready, node_value);
    }

    pub fn submit(chunk_map: McGeneratingChunkMap, tasks: JavaUtilList) {
        if !Self::ensure_started() {
            return;
        }
        let count: i32 = JavaUtilList::size(tasks);
        let mut index: i32 = 0;
        while index < count {
            Self::lock();
            mocha_jvm::try_catch! {
                try {
                    let runtime_value: SchedulerRuntime =
                        Self::get_or_create_runtime_locked(chunk_map);
                    let mut in_batch: i32 = 0;
                    let mut batch_open: bool = true;
                    while batch_open {
                        if index >= count {
                            batch_open = false;
                        } else if in_batch >= 16 {
                            batch_open = false;
                        } else {
                            let java_task: McChunkGenerationTask =
                                JavaUtilList::get(tasks, index);
                            SchedulerGraph::submit_task_locked(runtime_value, java_task);
                            index = index + 1;
                            in_batch = in_batch + 1;
                        }
                    }
                } finally {
                    Self::unlock();
                }
            }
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
        let batch: JavaArrayList = JavaArrayList::new();
        Self::begin_worker_thread();
        while active {
            JavaArrayList::clear(batch);
            Self::lock();
            let mut count: i32 = 0;
            mocha_jvm::try_catch! {
                try {
                    Self::flush_local_completions_locked();
                    count = Self::pop_ready_batch_locked(batch, 8);
                    if count == 0 {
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
            if count > 0 {
                Self::execute_nodes(batch, count);
            }
        }
    }

    pub fn pop_ready_batch_locked(batch: JavaArrayList, limit: i32) -> i32 {
        Self::drain_completions_locked();
        let ready: SchedulerQueue = Self::READY.get();
        let ready_size: i32 = SchedulerQueue::size(ready);
        let workers: i32 = Self::WORKER_COUNT.get();
        let mut effective_limit: i32 = limit;
        if workers > 1 && ready_size <= limit {
            effective_limit = (ready_size + workers - 1) / workers;
            if effective_limit < 1 {
                effective_limit = 1;
            }
            if effective_limit > limit {
                effective_limit = limit;
            }
        }
        let mut count: i32 = 0;
        let mut running: bool = true;
        while running && count < effective_limit {
            let node_obj: JvmObject = Self::pop_ready_no_drain_locked();
            if node_obj == JvmObject::null() {
                running = false;
            } else {
                let _added: bool = JavaArrayList::add(batch, node_obj);
                count = count + 1;
            }
        }
        count
    }

    pub fn pop_ready_locked() -> JvmObject {
        Self::drain_completions_locked();
        Self::pop_ready_no_drain_locked()
    }

    pub fn pop_ready_no_drain_locked() -> JvmObject {
        let mut result: JvmObject = JvmObject::null();
        let mut done: bool = false;
        let ready: SchedulerQueue = Self::READY.get();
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
