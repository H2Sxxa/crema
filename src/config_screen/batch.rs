//! Batched GUI draw-command replay for the native config screen.
//!
//! Native code records compact `int` draw commands and `Component` references,
//! then invokes a single JVM method per frame. The JVM loop dispatches to the
//! active mapping's `fill` / text methods without returning to native code.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{JvmObject, NativeError, mocha_bind, mocha_class};

use crate::bindings::mc_gui::GuiMapping;
use crate::package::{pkg, root};

const OP_STRIDE: usize = 8;

const OP_FILL: i32 = 0;
const OP_TEXT_LEFT: i32 = 1;
const OP_TEXT_CENTERED: i32 = 2;

// Command layout:
// [kind, color, x1, y1, x2, y2, textIndex, reserved]
#[mocha_class(pkg!("config/CremaGuiBatch"))]
pub mod gui_batch {
    use crate::bindings::mc_gui::{
        FabricDrawContext, FabricFont, FabricText, Mc26GuiGraphicsExtractor, MojmapComponent,
        MojmapFont, MojmapGuiGraphics,
    };
    use mocha_jvm::{Array, Object};

    #[rename("OPS")]
    static mut OPS: Array<i32> = null;
    #[rename("TEXTS")]
    static mut TEXTS: Array<Object> = null;

    pub fn replay(
        graphics: Object,
        font: Object,
        ops: Array<i32>,
        texts: Array<Object>,
        gui_kind: i32,
        op_count: i32,
    ) {
        OPS = ops;
        TEXTS = texts;

        let mut cursor: i32 = 0;
        // `cursor` indexes the flat int array; each operation occupies OP_STRIDE ints.
        let op_end: i32 = op_count * 8;
        while cursor < op_end {
            let kind: i32 = OPS[cursor];
            if kind == 0 {
                if gui_kind == 0 {
                    invoke_virtual(
                        graphics as FabricDrawContext,
                        "net/minecraft/class_332",
                        "method_25294",
                        "(IIIII)V",
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 4],
                        OPS[cursor + 5],
                        OPS[cursor + 1],
                    );
                } else if gui_kind == 1 {
                    invoke_virtual(
                        graphics as MojmapGuiGraphics,
                        "net/minecraft/client/gui/GuiGraphics",
                        "fill",
                        "(IIIII)V",
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 4],
                        OPS[cursor + 5],
                        OPS[cursor + 1],
                    );
                } else {
                    invoke_virtual(
                        graphics as Mc26GuiGraphicsExtractor,
                        "net/minecraft/client/gui/GuiGraphicsExtractor",
                        "fill",
                        "(IIIII)V",
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 4],
                        OPS[cursor + 5],
                        OPS[cursor + 1],
                    );
                }
            } else if kind == 1 {
                let text: Object = TEXTS[OPS[cursor + 6]];
                if gui_kind == 0 {
                    invoke_virtual(
                        graphics as FabricDrawContext,
                        "net/minecraft/class_332",
                        "method_27535",
                        "(Lnet/minecraft/class_327;Lnet/minecraft/class_2561;III)I",
                        font as FabricFont,
                        text as FabricText,
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 1],
                    );
                } else if gui_kind == 1 {
                    invoke_virtual(
                        graphics as MojmapGuiGraphics,
                        "net/minecraft/client/gui/GuiGraphics",
                        "drawString",
                        "(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)I",
                        font as MojmapFont,
                        text as MojmapComponent,
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 1],
                    );
                } else {
                    invoke_virtual(
                        graphics as Mc26GuiGraphicsExtractor,
                        "net/minecraft/client/gui/GuiGraphicsExtractor",
                        "text",
                        "(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)V",
                        font as MojmapFont,
                        text as MojmapComponent,
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 1],
                    );
                }
            } else if kind == 2 {
                let text: Object = TEXTS[OPS[cursor + 6]];
                if gui_kind == 0 {
                    invoke_virtual(
                        graphics as FabricDrawContext,
                        "net/minecraft/class_332",
                        "method_27534",
                        "(Lnet/minecraft/class_327;Lnet/minecraft/class_2561;III)V",
                        font as FabricFont,
                        text as FabricText,
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 1],
                    );
                } else if gui_kind == 1 {
                    invoke_virtual(
                        graphics as MojmapGuiGraphics,
                        "net/minecraft/client/gui/GuiGraphics",
                        "drawCenteredString",
                        "(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)V",
                        font as MojmapFont,
                        text as MojmapComponent,
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 1],
                    );
                } else {
                    invoke_virtual(
                        graphics as Mc26GuiGraphicsExtractor,
                        "net/minecraft/client/gui/GuiGraphicsExtractor",
                        "centeredText",
                        "(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)V",
                        font as MojmapFont,
                        text as MojmapComponent,
                        OPS[cursor + 2],
                        OPS[cursor + 3],
                        OPS[cursor + 1],
                    );
                }
            }
            cursor += 8;
        }
    }
}

#[mocha_bind("io/github/h2sxxa/crema/config/CremaGuiBatch")]
trait GuiBatchBinding {
    fn replay(
        graphics: Object,
        font: Object,
        ops: Array<i32>,
        texts: Array<Object>,
        gui_kind: i32,
        op_count: i32,
    );
}

pub(crate) struct GuiBatch {
    ops: Vec<i32>,
    texts: Vec<JvmObject>,
}

impl GuiBatch {
    pub(crate) fn new() -> Self {
        Self {
            ops: Vec::with_capacity(128),
            texts: Vec::with_capacity(32),
        }
    }

    pub(crate) fn fill(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, argb: u32) {
        self.ops
            .extend_from_slice(&[OP_FILL, argb as i32, x1, y1, x2, y2, 0, 0]);
    }

    pub(crate) fn text_left(&mut self, text: JObject<'_>, x: i32, y: i32, argb: u32) {
        let text_index = self.texts.len() as i32;
        self.texts.push(JvmObject::from_local(text));
        self.ops
            .extend_from_slice(&[OP_TEXT_LEFT, argb as i32, x, y, 0, 0, text_index, 0]);
    }

    pub(crate) fn text_centered(&mut self, text: JObject<'_>, center_x: i32, y: i32, argb: u32) {
        let text_index = self.texts.len() as i32;
        self.texts.push(JvmObject::from_local(text));
        self.ops.extend_from_slice(&[
            OP_TEXT_CENTERED,
            argb as i32,
            center_x,
            y,
            0,
            0,
            text_index,
            0,
        ]);
    }

    pub(crate) fn flush(
        self,
        env: &mut JNIEnv<'_>,
        gui: &GuiMapping,
        graphics: &JObject<'_>,
        font: &JObject<'_>,
        gui_kind: i32,
    ) -> Result<(), NativeError> {
        let op_count = (self.ops.len() / OP_STRIDE) as i32;
        if op_count == 0 {
            return Ok(());
        }

        let ops = env.new_int_array(self.ops.len() as i32)?;
        env.set_int_array_region(&ops, 0, &self.ops)?;
        let texts =
            env.new_object_array(self.texts.len() as i32, gui.text_class, JObject::null())?;
        for (text_index, text) in self.texts.iter().enumerate() {
            text.with_jobject(|obj| env.set_object_array_element(&texts, text_index as i32, obj))?;
        }

        GuiBatchBinding::replay(env, graphics, font, &ops, &texts, gui_kind, op_count)
    }
}
