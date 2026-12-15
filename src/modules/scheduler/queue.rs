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
        let mut index: i32 = JavaArrayList::size(items);
        let _added: bool = JavaArrayList::add(items, value);
        while index > 0 {
            let parent: i32 = (index - 1) / 2;
            let parent_value: SchedulerNode = JavaArrayList::get(items, parent);
            if !less(value, parent_value) {
                break;
            }
            JavaArrayList::set(items, index, parent_value);
            JavaArrayList::set(items, parent, value);
            index = parent;
        }
    }

    pub fn pop(items: JavaArrayList) -> JvmObject {
        let size: i32 = JavaArrayList::size(items);
        if size <= 0 {
            return JvmObject::null();
        }
        let top: JvmObject = JavaArrayList::get(items, 0);
        let last: JvmObject = JavaArrayList::remove(items, size - 1);
        if size == 1 {
            return top;
        }
        JavaArrayList::set(items, 0, last);
        let mut index: i32 = 0;
        loop {
            let left: i32 = index * 2 + 1;
            let right: i32 = left + 1;
            let mut smallest: i32 = index;
            let current_size: i32 = JavaArrayList::size(items);
            if left < current_size {
                let current_value: SchedulerNode = JavaArrayList::get(items, smallest);
                let left_value: SchedulerNode = JavaArrayList::get(items, left);
                if less(left_value, current_value) {
                    smallest = left;
                }
            }
            if right < current_size {
                let current_value: SchedulerNode = JavaArrayList::get(items, smallest);
                let right_value: SchedulerNode = JavaArrayList::get(items, right);
                if less(right_value, current_value) {
                    smallest = right;
                }
            }
            if smallest == index {
                break;
            }
            let a: JvmObject = JavaArrayList::get(items, index);
            let b: JvmObject = JavaArrayList::get(items, smallest);
            JavaArrayList::set(items, index, b);
            JavaArrayList::set(items, smallest, a);
            index = smallest;
        }
        top
    }
}
