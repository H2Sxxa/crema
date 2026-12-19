//! Batched GUI draw-command replay for the native config screen.
//!
//! Native code records typed draw commands and commits them across a single JNI
//! boundary. Each mapping gets its own generated replay class; the JVM loop
//! dispatches to the active mapping's `fill` / text methods without returning to
//! native code per operation.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{NativeError, mocha_txn};

use crate::bindings::mc_gui::{
    FabricDrawContext, FabricFont, FabricText, GUI_FABRIC_121, GUI_MC26, Mc26GuiGraphicsExtractor,
    MojmapComponent, MojmapFont, MojmapGuiGraphics,
};
use crate::package::*;

#[mocha_txn(class = pkg!("config/CremaGuiTxnFabric"), receiver = FabricDrawContext)]
pub trait FabricGuiTxn {
    fn fill(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: i32);

    #[rename("method_27535")]
    fn text_left(&mut self, font: FabricFont, text: FabricText, x: i32, y: i32, color: i32) -> i32;

    #[rename("method_27534")]
    fn text_centered(
        &mut self,
        font: FabricFont,
        text: FabricText,
        center_x: i32,
        y: i32,
        color: i32,
    );
}

#[mocha_txn(class = pkg!("config/CremaGuiTxnMojmap"), receiver = MojmapGuiGraphics)]
pub trait MojmapGuiTxn {
    fn fill(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: i32);

    #[rename("drawString")]
    fn text_left(
        &mut self,
        font: MojmapFont,
        text: MojmapComponent,
        x: i32,
        y: i32,
        color: i32,
    ) -> i32;

    #[rename("drawCenteredString")]
    fn text_centered(
        &mut self,
        font: MojmapFont,
        text: MojmapComponent,
        center_x: i32,
        y: i32,
        color: i32,
    );
}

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

enum GuiTxn {
    Fabric(FabricGuiTxn),
    Mojmap(MojmapGuiTxn),
    Mc26(Mc26GuiTxn),
}

pub(crate) struct GuiBatch<'local> {
    font: JObject<'local>,
    txn: GuiTxn,
}

impl<'local> GuiBatch<'local> {
    pub(crate) fn new(gui_kind: i32, font: JObject<'local>) -> Self {
        let txn = match gui_kind {
            GUI_FABRIC_121 => GuiTxn::Fabric(FabricGuiTxn::with_capacity(2048, 32)),
            GUI_MC26 => GuiTxn::Mc26(Mc26GuiTxn::with_capacity(2048, 32)),
            _ => GuiTxn::Mojmap(MojmapGuiTxn::with_capacity(2048, 32)),
        };
        Self { font, txn }
    }

    pub(crate) fn font(&self) -> &JObject<'local> {
        &self.font
    }

    pub(crate) fn fill(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, argb: u32) {
        let color = argb as i32;
        match &mut self.txn {
            GuiTxn::Fabric(txn) => txn.fill(x1, y1, x2, y2, color),
            GuiTxn::Mojmap(txn) => txn.fill(x1, y1, x2, y2, color),
            GuiTxn::Mc26(txn) => txn.fill(x1, y1, x2, y2, color),
        }
    }

    pub(crate) fn text_left(&mut self, text: &JObject<'_>, x: i32, y: i32, argb: u32) {
        let color = argb as i32;
        let Self { font, txn } = self;
        match txn {
            GuiTxn::Fabric(txn) => txn.text_left(font, text, x, y, color),
            GuiTxn::Mojmap(txn) => txn.text_left(font, text, x, y, color),
            GuiTxn::Mc26(txn) => txn.text_left(font, text, x, y, color),
        }
    }

    pub(crate) fn text_centered(&mut self, text: &JObject<'_>, center_x: i32, y: i32, argb: u32) {
        let color = argb as i32;
        let Self { font, txn } = self;
        match txn {
            GuiTxn::Fabric(txn) => txn.text_centered(font, text, center_x, y, color),
            GuiTxn::Mojmap(txn) => txn.text_centered(font, text, center_x, y, color),
            GuiTxn::Mc26(txn) => txn.text_centered(font, text, center_x, y, color),
        }
    }

    pub(crate) fn flush(
        self,
        env: &mut JNIEnv<'_>,
        graphics: &JObject<'_>,
    ) -> Result<(), NativeError> {
        match self.txn {
            GuiTxn::Fabric(mut txn) => txn.commit(env, graphics),
            GuiTxn::Mojmap(mut txn) => txn.commit(env, graphics),
            GuiTxn::Mc26(mut txn) => txn.commit(env, graphics),
        }
    }
}
