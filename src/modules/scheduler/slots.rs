//! Fixed status-slot table for one chunk holder.
//!
//! Minecraft 26.3 has ten chunk statuses (`EMPTY` through `FULL`), and 26.4
//! adds `SPAWN` for eleven. Keeping them as typed fields avoids one `ArrayList`
//! allocation per holder and removes list growth from DAG expansion.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::modules::scheduler::node::SchedulerNode;
use crate::package::*;

#[mocha_class(pkg!("scheduler/SchedulerSlots"))]
#[derive(Clone, Copy)]
pub struct SchedulerSlots {
    slot0: SchedulerNode,
    slot1: SchedulerNode,
    slot2: SchedulerNode,
    slot3: SchedulerNode,
    slot4: SchedulerNode,
    slot5: SchedulerNode,
    slot6: SchedulerNode,
    slot7: SchedulerNode,
    slot8: SchedulerNode,
    slot9: SchedulerNode,
    slot10: SchedulerNode,
}

#[mocha_class_impl]
impl SchedulerSlots {
    pub fn new() -> Self {
        let empty: SchedulerNode = JvmObject::null().cast::<SchedulerNode>();
        Self {
            slot0: empty,
            slot1: empty,
            slot2: empty,
            slot3: empty,
            slot4: empty,
            slot5: empty,
            slot6: empty,
            slot7: empty,
            slot8: empty,
            slot9: empty,
            slot10: empty,
        }
    }

    pub fn get(slots: SchedulerSlots, index: i32) -> SchedulerNode {
        // `index` is a ChunkStatus index in 0..=10 for the supported Minecraft
        // versions. An out-of-range index cannot be stored and reads as empty.
        if index == 0 {
            return slots.slot0;
        }
        if index == 1 {
            return slots.slot1;
        }
        if index == 2 {
            return slots.slot2;
        }
        if index == 3 {
            return slots.slot3;
        }
        if index == 4 {
            return slots.slot4;
        }
        if index == 5 {
            return slots.slot5;
        }
        if index == 6 {
            return slots.slot6;
        }
        if index == 7 {
            return slots.slot7;
        }
        if index == 8 {
            return slots.slot8;
        }
        if index == 9 {
            return slots.slot9;
        }
        if index == 10 {
            return slots.slot10;
        }
        JvmObject::null().cast::<SchedulerNode>()
    }

    pub fn set(slots: SchedulerSlots, index: i32, node: SchedulerNode) {
        if index == 0 {
            slots.slot0 = node;
        } else if index == 1 {
            slots.slot1 = node;
        } else if index == 2 {
            slots.slot2 = node;
        } else if index == 3 {
            slots.slot3 = node;
        } else if index == 4 {
            slots.slot4 = node;
        } else if index == 5 {
            slots.slot5 = node;
        } else if index == 6 {
            slots.slot6 = node;
        } else if index == 7 {
            slots.slot7 = node;
        } else if index == 8 {
            slots.slot8 = node;
        } else if index == 9 {
            slots.slot9 = node;
        } else if index == 10 {
            slots.slot10 = node;
        }
    }

    pub fn clear(slots: SchedulerSlots, index: i32) {
        let empty: SchedulerNode = JvmObject::null().cast::<SchedulerNode>();
        Self::set(slots, index, empty);
    }
}
