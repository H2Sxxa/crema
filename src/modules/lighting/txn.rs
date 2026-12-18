//! Batched light-engine/storage commands replayed in one JVM call.

use mocha_jvm::mocha_txn;

use crate::bindings::mc::{McLayerLightSectionStorage, McLightEngine};
use crate::package::*;

#[mocha_txn(class = pkg!("engine/CremaLightEngineTxn"), receiver = McLightEngine)]
pub trait LightEngineTxn {
    #[rename("crema$enqueueIncrease")]
    fn enqueue_increase(&mut self, block_pos: i64, entry: i64);
}

#[mocha_txn(class = pkg!("engine/CremaLightStorageTxn"), receiver = McLayerLightSectionStorage)]
pub trait LightStorageTxn {
    #[rename("crema$markSectionAffected")]
    fn mark_section_affected(&mut self, section_pos: i64);
}
