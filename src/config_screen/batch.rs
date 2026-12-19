//! Batched GUI draw-command replay for the native config screen.
//!
//! Native code records typed draw commands and commits them across a single JNI
//! boundary. The generated replay class dispatches to the 26.x `fill` / text
//! methods without returning to native code per operation.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{NativeError, mocha_txn};

use crate::bindings::mc_gui::{Mc26GuiGraphicsExtractor, MojmapComponent, MojmapFont};
use crate::package::*;

#[mocha_txn(class = pkg!("config/CremaGuiTxnMc26"), receiver = Mc26GuiGraphicsExtractor)]
pub trait Mc26GuiTxn {
    fn fill(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: i32);

    #[rename("text")]
    fn text_left(&mut self, font: MojmapFont, text: MojmapComponent, x: i32, y: i32, color: i32);

    #[rename("centeredText")]
    fn text_centered(
        &mut self,
        font: MojmapFont,
        text: MojmapComponent,
        center_x: i32,
        y: i32,
        color: i32,
    );
}

pub(crate) struct GuiBatch<'local> {
    font: JObject<'local>,
    txn: Mc26GuiTxn,
}

impl<'local> GuiBatch<'local> {
    pub(crate) fn new(font: JObject<'local>) -> Self {
        Self {
            font,
            txn: Mc26GuiTxn::with_capacity(2048, 32),
        }
    }

    pub(crate) fn font(&self) -> &JObject<'local> {
        &self.font
    }

    pub(crate) fn fill(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, argb: u32) {
        let color = argb as i32;
        self.txn.fill(x1, y1, x2, y2, color);
    }

    pub(crate) fn text_left(&mut self, text: &JObject<'_>, x: i32, y: i32, argb: u32) {
        let color = argb as i32;
        let Self { font, txn } = self;
        txn.text_left(font, text, x, y, color);
    }

    pub(crate) fn text_centered(&mut self, text: &JObject<'_>, center_x: i32, y: i32, argb: u32) {
        let color = argb as i32;
        let Self { font, txn } = self;
        txn.text_centered(font, text, center_x, y, color);
    }

    pub(crate) fn flush(
        mut self,
        env: &mut JNIEnv<'_>,
        graphics: &JObject<'_>,
    ) -> Result<(), NativeError> {
        self.txn.commit(env, graphics)
    }
}
