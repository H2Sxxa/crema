//! Binary heap priority queue for ready scheduler nodes.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaArrays, JavaCollections, JavaUtilList};
use crate::modules::scheduler::node::SchedulerNode;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerQueue"))]
#[derive(Clone, Copy)]
pub struct SchedulerQueue {
    pub items: Array<JvmObject>,
    pub size: i32,
    pub capacity: i32,
}

#[mocha_class_impl]
impl SchedulerQueue {
    pub fn new() -> Self {
        let empty: Array<JvmObject> = JavaUtilList::to_array(JavaCollections::empty_list());
        let capacity: i32 = 1024;
        let items: Array<JvmObject> = JavaArrays::copy_of_objects(empty, capacity);
        Self {
            items,
            size: 0,
            capacity,
        }
    }

    pub fn size(queue: SchedulerQueue) -> i32 {
        queue.size
    }

    pub fn is_empty(queue: SchedulerQueue) -> bool {
        queue.size <= 0
    }

    pub fn less(a: SchedulerNode, b: SchedulerNode) -> bool {
        if a.priority != b.priority {
            return a.priority < b.priority;
        }
        if a.origin_task != b.origin_task {
            return a.origin_task < b.origin_task;
        }
        if a.status_index != b.status_index {
            return a.status_index > b.status_index;
        }
        a.sequence < b.sequence
    }

    pub fn push(queue: SchedulerQueue, value: SchedulerNode) {
        let appended: i32 = queue.size;
        let mut items: Array<JvmObject> = queue.items;
        let capacity: i32 = queue.capacity;
        if appended >= capacity {
            let mut next_capacity: i32 = capacity * 2;
            if next_capacity <= 0 {
                next_capacity = 16;
            }
            items = JavaArrays::copy_of_objects(items, next_capacity);
            queue.items = items;
            queue.capacity = next_capacity;
        }
        let mut index: i32 = appended;
        let value_priority: i32 = value.priority;
        let value_origin: i64 = value.origin_task;
        let value_status: i32 = value.status_index;
        let value_sequence: i64 = value.sequence;
        // 4-ary heap: the ready queue is push-heavy, and one quarter-depth
        // sift-up halves the parent comparisons on large layers.
        while index > 0 {
            let parent: i32 = (index - 1) / 4;
            let parent_value: SchedulerNode = items[parent].cast::<SchedulerNode>();
            let mut before: bool = false;
            if value_priority != parent_value.priority {
                before = value_priority < parent_value.priority;
            } else if value_origin != parent_value.origin_task {
                before = value_origin < parent_value.origin_task;
            } else if value_status != parent_value.status_index {
                before = value_status > parent_value.status_index;
            } else {
                before = value_sequence < parent_value.sequence;
            }
            if !before {
                break;
            }
            items[index] = parent_value;
            index = parent;
        }
        items[index] = value;
        queue.size = appended + 1;
    }

    pub fn pop(queue: SchedulerQueue) -> JvmObject {
        let size: i32 = queue.size;
        if size <= 0 {
            return JvmObject::null();
        }
        let items: Array<JvmObject> = queue.items;
        let top: JvmObject = items[0];
        let last_obj: JvmObject = items[size - 1];
        items[size - 1] = JvmObject::null();
        if size == 1 {
            queue.size = 0;
            return top;
        }
        let last: SchedulerNode = last_obj.cast::<SchedulerNode>();
        let last_priority: i32 = last.priority;
        let last_origin: i64 = last.origin_task;
        let last_status: i32 = last.status_index;
        let last_sequence: i64 = last.sequence;
        let remaining: i32 = size - 1;
        let mut index: i32 = 0;
        // Hole sift-down over four children per level.
        loop {
            let first_child: i32 = index * 4 + 1;
            if first_child >= remaining {
                break;
            }
            let mut smallest: i32 = first_child;
            let first_value: SchedulerNode = items[first_child].cast::<SchedulerNode>();
            let mut smallest_value: SchedulerNode = first_value;
            let mut smallest_priority: i32 = first_value.priority;
            let mut smallest_origin: i64 = first_value.origin_task;
            let mut smallest_status: i32 = first_value.status_index;
            let mut smallest_sequence: i64 = first_value.sequence;
            let mut child: i32 = first_child + 1;
            let child_end: i32 = first_child + 4;
            while child < child_end && child < remaining {
                let child_value: SchedulerNode = items[child].cast::<SchedulerNode>();
                let mut child_before: bool = false;
                if child_value.priority != smallest_priority {
                    child_before = child_value.priority < smallest_priority;
                } else if child_value.origin_task != smallest_origin {
                    child_before = child_value.origin_task < smallest_origin;
                } else if child_value.status_index != smallest_status {
                    child_before = child_value.status_index > smallest_status;
                } else {
                    child_before = child_value.sequence < smallest_sequence;
                }
                if child_before {
                    smallest = child;
                    smallest_value = child_value;
                    smallest_priority = child_value.priority;
                    smallest_origin = child_value.origin_task;
                    smallest_status = child_value.status_index;
                    smallest_sequence = child_value.sequence;
                }
                child = child + 1;
            }
            let mut smallest_before_last: bool = false;
            if smallest_priority != last_priority {
                smallest_before_last = smallest_priority < last_priority;
            } else if smallest_origin != last_origin {
                smallest_before_last = smallest_origin < last_origin;
            } else if smallest_status != last_status {
                smallest_before_last = smallest_status > last_status;
            } else {
                smallest_before_last = smallest_sequence < last_sequence;
            }
            if !smallest_before_last {
                break;
            }
            items[index] = smallest_value;
            index = smallest;
        }
        items[index] = last;
        queue.size = remaining;
        top
    }
}
