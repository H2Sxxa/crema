//! Binary heap priority queue for ready scheduler nodes.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaArrayList;
use crate::modules::scheduler::node::SchedulerNode;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerQueue"))]
pub struct SchedulerQueue;

#[mocha_class_impl]
impl SchedulerQueue {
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

    pub fn push(items: JavaArrayList, value: SchedulerNode) {
        let appended: i32 = JavaArrayList::size(items);
        let mut index: i32 = appended;
        let _added: bool = JavaArrayList::add(items, value);
        // Bubble the hole upward and write the value once at its final index.
        while index > 0 {
            let parent: i32 = (index - 1) / 2;
            let parent_value: SchedulerNode = JavaArrayList::get(items, parent);
            if !less(value, parent_value) {
                break;
            }
            let _moved: JvmObject = JavaArrayList::set(items, index, parent_value);
            index = parent;
        }
        if index != appended {
            let _stored: JvmObject = JavaArrayList::set(items, index, value);
        }
    }

    pub fn pop(items: JavaArrayList) -> JvmObject {
        let size: i32 = JavaArrayList::size(items);
        if size <= 0 {
            return JvmObject::null();
        }
        let top: JvmObject = JavaArrayList::get(items, 0);
        let last_obj: JvmObject = JavaArrayList::remove(items, size - 1);
        if size == 1 {
            return top;
        }
        let last: SchedulerNode = last_obj.cast::<SchedulerNode>();
        let remaining: i32 = size - 1;
        let mut index: i32 = 0;
        // Standard hole sift-down: move the smaller child up and only write the
        // removed tail element when its final position is known.
        loop {
            let left: i32 = index * 2 + 1;
            if left >= remaining {
                break;
            }
            let right: i32 = left + 1;
            let left_value: SchedulerNode = JavaArrayList::get(items, left);
            let mut smallest: i32 = left;
            let mut smallest_value: SchedulerNode = left_value;
            if right < remaining {
                let right_value: SchedulerNode = JavaArrayList::get(items, right);
                if less(right_value, left_value) {
                    smallest = right;
                    smallest_value = right_value;
                }
            }
            if !less(smallest_value, last) {
                break;
            }
            let _moved: JvmObject = JavaArrayList::set(items, index, smallest_value);
            index = smallest;
        }
        let _stored: JvmObject = JavaArrayList::set(items, index, last);
        top
    }
}
