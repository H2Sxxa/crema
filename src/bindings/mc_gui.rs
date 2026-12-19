//! Typed Minecraft GUI bindings parameterized by mapping namespace
//! (Fabric Intermediary 1.21.1 vs NeoForge / MC 26.x Mojmap).

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JClass, JObject, JString, JValue};
use mocha_jvm::{CachedClass, CachedMethodId, NativeError, mocha_bind};

use super::jdk::{self, JavaObject};

use crate::package::*;

// ---------------------------------------------------------------------------
// Declarative Minecraft GUI class bindings (`#[mocha_bind]`)
// ---------------------------------------------------------------------------

#[mocha_bind("net/minecraft/class_437")]
pub trait FabricScreen {}

#[mocha_bind(interface = "net/minecraft/class_2561")]
pub trait FabricText {}

#[mocha_bind("net/minecraft/class_327")]
pub trait FabricFont {}

#[mocha_bind("net/minecraft/class_332")]
pub trait FabricDrawContext {}

#[mocha_bind("net/minecraft/class_9779")]
pub trait FabricRenderTickCounter {}

#[mocha_bind("net/minecraft/client/gui/screens/Screen")]
pub trait MojmapScreen {}

#[mocha_bind(interface = "net/minecraft/network/chat/Component")]
pub trait MojmapComponent {}

#[mocha_bind("net/minecraft/client/gui/GuiGraphics")]
pub trait MojmapGuiGraphics {}

#[mocha_bind(interface = "net/minecraft/client/DeltaTracker")]
pub trait MojmapDeltaTracker {}

#[mocha_bind("net/minecraft/client/gui/Font")]
pub trait MojmapFont {}

#[mocha_bind("net/minecraft/client/gui/GuiGraphicsExtractor")]
pub trait Mc26GuiGraphicsExtractor {
    fn fill(&self, x1: i32, y1: i32, x2: i32, y2: i32, color: i32);

    #[rename("text")]
    fn draw_text(&self, font: MojmapFont, text: MojmapComponent, x: i32, y: i32, color: i32);
}

/// Explicit GUI mapping variant (0 = Fabric 1.21.x, 1 = Mojmap 1.21.x, 2 = MC 26.x).
pub const GUI_FABRIC_121: i32 = 0;
pub const GUI_MOJMAP_121: i32 = 1;
pub const GUI_MC26: i32 = 2;

/// Screen-space rectangle for Minecraft GUI widgets.
#[derive(Clone, Copy, Debug)]
pub struct UiRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl UiRect {
    #[inline(always)]
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }
}

/// Mapping-agnostic symbol table for Minecraft's client GUI classes.
#[derive(Clone, Copy)]
pub struct GuiMapping {
    pub generated_screen: &'static str,
    pub probe_class: &'static str,
    pub screen_class: &'static str,
    pub screen_desc: &'static str,
    pub text_class: &'static str,
    pub text_desc: &'static str,
    pub mutable_text_desc: &'static str,
    pub text_literal: &'static str,
    pub text_get_string: &'static str,
    pub font_width_string: &'static str,
    pub translatable_no_args: &'static str,
    pub translatable_args: &'static str,
    pub init_method: &'static str,
    pub close_method: &'static str,
    pub render_method: &'static str,
    pub render_desc: &'static str,
    pub graphics_fill: &'static str,
    pub graphics_draw_centered: &'static str,
    pub graphics_draw_centered_desc: &'static str,
    pub graphics_draw_left: &'static str,
    pub graphics_draw_left_desc: &'static str,
    pub font_field: &'static str,
    pub font_desc: &'static str,
    pub add_widget_method: &'static str,
    pub add_widget_desc: &'static str,
    pub width_field: &'static str,
    pub height_field: &'static str,
    pub client_field: &'static str,
    pub client_class: &'static str,
    pub client_desc: &'static str,
    pub client_get_instance: &'static str,
    pub client_set_screen: &'static str,
    pub client_screen_field: &'static str,
    pub client_font_field: &'static str,
    pub button_class: &'static str,
    pub button_desc: &'static str,
    pub button_builder_method: &'static str,
    pub button_builder_desc: &'static str,
    pub button_press_iface: &'static str,
    pub builder_bounds_method: &'static str,
    pub builder_bounds_desc: &'static str,
    pub builder_build_method: &'static str,
    pub button_set_message: &'static str,
    pub tooltip_class: &'static str,
    pub tooltip_of_method: &'static str,
    pub tooltip_of_desc: &'static str,
    pub widget_set_tooltip: &'static str,
    pub widget_set_tooltip_desc: &'static str,
    pub widget_set_y_method: &'static str,
    pub widget_set_height_method: &'static str,
    pub widget_visible_field: &'static str,
    pub kind: i32,
}

pub const FABRIC_GUI: GuiMapping = GuiMapping {
    generated_screen: pkg!("fabric/CremaFabricConfigScreen"),
    probe_class: "net/minecraft/class_4185$class_7840",
    screen_class: "net/minecraft/class_437",
    screen_desc: "Lnet/minecraft/class_437;",
    text_class: "net/minecraft/class_2561",
    text_desc: "Lnet/minecraft/class_2561;",
    mutable_text_desc: "Lnet/minecraft/class_5250;",
    text_literal: "method_43470",
    text_get_string: "method_10851",
    font_width_string: "method_1727",
    translatable_no_args: "method_43471",
    translatable_args: "method_43469",
    init_method: "method_25426",
    close_method: "method_25419",
    render_method: "method_25394",
    render_desc: "(Lnet/minecraft/class_332;IIF)V",
    graphics_fill: "method_25294",
    graphics_draw_centered: "method_27534",
    graphics_draw_centered_desc: "(Lnet/minecraft/class_327;Lnet/minecraft/class_2561;III)V",
    graphics_draw_left: "method_27535",
    graphics_draw_left_desc: "(Lnet/minecraft/class_327;Lnet/minecraft/class_2561;III)I",
    font_field: "field_22793",
    font_desc: "Lnet/minecraft/class_327;",
    add_widget_method: "method_37063",
    add_widget_desc: "(Lnet/minecraft/class_364;)Lnet/minecraft/class_364;",
    width_field: "field_22789",
    height_field: "field_22790",
    client_field: "field_22787",
    client_class: "net/minecraft/class_310",
    client_desc: "Lnet/minecraft/class_310;",
    client_get_instance: "method_1551",
    client_set_screen: "method_1507",
    client_screen_field: "field_1755",
    client_font_field: "field_1772",
    button_class: "net/minecraft/class_4185",
    button_desc: "Lnet/minecraft/class_4185;",
    button_builder_method: "method_46430",
    button_builder_desc: "(Lnet/minecraft/class_2561;Lnet/minecraft/class_4185$class_4241;)Lnet/minecraft/class_4185$class_7840;",
    button_press_iface: "net.minecraft.class_4185$class_4241",
    builder_bounds_method: "method_46434",
    builder_bounds_desc: "(IIII)Lnet/minecraft/class_4185$class_7840;",
    builder_build_method: "method_46431",
    button_set_message: "method_25355",
    tooltip_class: "net/minecraft/class_7919",
    tooltip_of_method: "method_47407",
    tooltip_of_desc: "(Lnet/minecraft/class_2561;)Lnet/minecraft/class_7919;",
    widget_set_tooltip: "method_47400",
    widget_set_tooltip_desc: "(Lnet/minecraft/class_7919;)V",
    widget_set_y_method: "method_46419",
    widget_set_height_method: "method_46421",
    widget_visible_field: "field_22764",
    kind: GUI_FABRIC_121,
};

pub const MOJMAP_GUI: GuiMapping = GuiMapping {
    generated_screen: pkg!("neoforge/CremaMojmapConfigScreen"),
    probe_class: "net/minecraft/client/gui/components/Button$Builder",
    screen_class: "net/minecraft/client/gui/screens/Screen",
    screen_desc: "Lnet/minecraft/client/gui/screens/Screen;",
    text_class: "net/minecraft/network/chat/Component",
    text_desc: "Lnet/minecraft/network/chat/Component;",
    mutable_text_desc: "Lnet/minecraft/network/chat/MutableComponent;",
    text_literal: "literal",
    text_get_string: "getString",
    font_width_string: "width",
    translatable_no_args: "translatable",
    translatable_args: "translatable",
    init_method: "init",
    close_method: "onClose",
    render_method: "render",
    render_desc: "(Lnet/minecraft/client/gui/GuiGraphics;IIF)V",
    graphics_fill: "fill",
    graphics_draw_centered: "drawCenteredString",
    graphics_draw_centered_desc: "(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)V",
    graphics_draw_left: "drawString",
    graphics_draw_left_desc: "(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)I",
    font_field: "font",
    font_desc: "Lnet/minecraft/client/gui/Font;",
    add_widget_method: "addRenderableWidget",
    add_widget_desc: "(Lnet/minecraft/client/gui/components/events/GuiEventListener;)Lnet/minecraft/client/gui/components/events/GuiEventListener;",
    width_field: "width",
    height_field: "height",
    client_field: "minecraft",
    client_class: "net/minecraft/client/Minecraft",
    client_desc: "Lnet/minecraft/client/Minecraft;",
    client_get_instance: "getInstance",
    client_set_screen: "setScreen",
    client_screen_field: "screen",
    client_font_field: "font",
    button_class: "net/minecraft/client/gui/components/Button",
    button_desc: "Lnet/minecraft/client/gui/components/Button;",
    button_builder_method: "builder",
    button_builder_desc: "(Lnet/minecraft/network/chat/Component;Lnet/minecraft/client/gui/components/Button$OnPress;)Lnet/minecraft/client/gui/components/Button$Builder;",
    button_press_iface: "net.minecraft.client.gui.components.Button$OnPress",
    builder_bounds_method: "bounds",
    builder_bounds_desc: "(IIII)Lnet/minecraft/client/gui/components/Button$Builder;",
    builder_build_method: "build",
    button_set_message: "setMessage",
    tooltip_class: "net/minecraft/client/gui/components/Tooltip",
    tooltip_of_method: "create",
    tooltip_of_desc: "(Lnet/minecraft/network/chat/Component;)Lnet/minecraft/client/gui/components/Tooltip;",
    widget_set_tooltip: "setTooltip",
    widget_set_tooltip_desc: "(Lnet/minecraft/client/gui/components/Tooltip;)V",
    widget_set_y_method: "setY",
    widget_set_height_method: "setHeight",
    widget_visible_field: "visible",
    kind: GUI_MOJMAP_121,
};

pub const MC26_GUI: GuiMapping = GuiMapping {
    generated_screen: pkg!("mc26/CremaMc26ConfigScreen"),
    probe_class: "net/minecraft/client/gui/GuiGraphicsExtractor",
    render_method: "extractRenderState",
    render_desc: "(Lnet/minecraft/client/gui/GuiGraphicsExtractor;IIF)V",
    graphics_draw_centered: "centeredText",
    graphics_draw_left: "text",
    graphics_draw_left_desc: "(Lnet/minecraft/client/gui/Font;Lnet/minecraft/network/chat/Component;III)V",
    client_set_screen: "setScreenAndShow",
    kind: GUI_MC26,
    ..MOJMAP_GUI
};

struct SuperCallIds {
    class: CachedClass,
    init: CachedMethodId,
    render: CachedMethodId,
}

impl SuperCallIds {
    const fn new() -> Self {
        Self {
            class: CachedClass::new(),
            init: CachedMethodId::new(),
            render: CachedMethodId::new(),
        }
    }
}

static FABRIC_SUPER_IDS: SuperCallIds = SuperCallIds::new();
static MOJMAP_SUPER_IDS: SuperCallIds = SuperCallIds::new();
static MC26_SUPER_IDS: SuperCallIds = SuperCallIds::new();

impl GuiMapping {
    pub fn by_kind(kind: i32) -> &'static Self {
        match kind {
            GUI_MC26 => &MC26_GUI,
            GUI_MOJMAP_121 => &MOJMAP_GUI,
            _ => &FABRIC_GUI,
        }
    }

    pub fn translatable<'local>(
        &self,
        env: &mut JNIEnv<'local>,
        key: &str,
    ) -> Result<JObject<'local>, NativeError> {
        let jkey = env.new_string(key)?;
        let desc = format!("(Ljava/lang/String;){}", self.mutable_text_desc);
        Ok(env
            .call_static_method(
                self.text_class,
                self.translatable_no_args,
                &desc,
                &[JValue::Object(&jkey)],
            )?
            .l()?)
    }

    pub fn literal<'local>(
        &self,
        env: &mut JNIEnv<'local>,
        value: &str,
    ) -> Result<JObject<'local>, NativeError> {
        let jvalue = env.new_string(value)?;
        let desc = format!("(Ljava/lang/String;){}", self.mutable_text_desc);
        Ok(env
            .call_static_method(
                self.text_class,
                self.text_literal,
                &desc,
                &[JValue::Object(&jvalue)],
            )?
            .l()?)
    }

    pub fn text_string(
        &self,
        env: &mut JNIEnv<'_>,
        text: &JObject<'_>,
    ) -> Result<String, NativeError> {
        let jstr = env
            .call_method(text, self.text_get_string, "()Ljava/lang/String;", &[])?
            .l()?;
        let jstr = JString::from(jstr);
        Ok(env.get_string(&jstr)?.into())
    }

    pub fn string_width(
        &self,
        env: &mut JNIEnv<'_>,
        font: &JObject<'_>,
        text: &str,
    ) -> Result<i32, NativeError> {
        let jstr = env.new_string(text)?;
        Ok(env
            .call_method(
                font,
                self.font_width_string,
                "(Ljava/lang/String;)I",
                &[JValue::Object(&jstr)],
            )?
            .i()?)
    }

    pub fn translatable_args<'local>(
        &self,
        env: &mut JNIEnv<'local>,
        key: &str,
        args: &[&JObject<'local>],
    ) -> Result<JObject<'local>, NativeError> {
        let jkey = env.new_string(key)?;
        let obj_cls = JavaObject::jclass(env)?;
        let arr = env.new_object_array(args.len() as i32, obj_cls, JObject::null())?;
        for (i, arg) in args.iter().enumerate() {
            env.set_object_array_element(&arr, i as i32, *arg)?;
        }
        let desc = format!(
            "(Ljava/lang/String;[Ljava/lang/Object;){}",
            self.mutable_text_desc
        );
        Ok(env
            .call_static_method(
                self.text_class,
                self.translatable_args,
                &desc,
                &[JValue::Object(&jkey), JValue::Object(&arr)],
            )?
            .l()?)
    }

    pub fn fill_rect(
        &self,
        env: &mut JNIEnv<'_>,
        graphics: &JObject<'_>,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        argb: u32,
    ) -> Result<(), NativeError> {
        env.call_method(
            graphics,
            self.graphics_fill,
            "(IIIII)V",
            &[
                JValue::Int(x1),
                JValue::Int(y1),
                JValue::Int(x2),
                JValue::Int(y2),
                JValue::Int(argb as i32),
            ],
        )?;
        Ok(())
    }

    pub fn draw_centered_text(
        &self,
        env: &mut JNIEnv<'_>,
        graphics: &JObject<'_>,
        font: &JObject<'_>,
        text: &JObject<'_>,
        center_x: i32,
        y: i32,
        argb: u32,
    ) -> Result<(), NativeError> {
        env.call_method(
            graphics,
            self.graphics_draw_centered,
            self.graphics_draw_centered_desc,
            &[
                JValue::Object(font),
                JValue::Object(text),
                JValue::Int(center_x),
                JValue::Int(y),
                JValue::Int(argb as i32),
            ],
        )?;
        Ok(())
    }

    pub fn build_and_add_button<'local>(
        &self,
        env: &mut JNIEnv<'local>,
        screen: &JObject<'_>,
        press_proxy: &JObject<'_>,
        text: &JObject<'_>,
        tooltip_key: Option<&str>,
        rect: UiRect,
    ) -> Result<JObject<'local>, NativeError> {
        let builder = env
            .call_static_method(
                self.button_class,
                self.button_builder_method,
                self.button_builder_desc,
                &[JValue::Object(text), JValue::Object(press_proxy)],
            )?
            .l()?;
        let builder = env
            .call_method(
                &builder,
                self.builder_bounds_method,
                self.builder_bounds_desc,
                &[
                    JValue::Int(rect.x),
                    JValue::Int(rect.y),
                    JValue::Int(rect.w),
                    JValue::Int(rect.h),
                ],
            )?
            .l()?;
        let build_desc = format!("(){}", self.button_desc);
        let button = env
            .call_method(&builder, self.builder_build_method, &build_desc, &[])?
            .l()?;

        if let Some(tip_key) = tooltip_key {
            let tip_text = self.translatable(env, tip_key)?;
            if let Ok(tip_val) = env.call_static_method(
                self.tooltip_class,
                self.tooltip_of_method,
                self.tooltip_of_desc,
                &[JValue::Object(&tip_text)],
            ) && let Ok(tip_obj) = tip_val.l()
            {
                let _ = env.call_method(
                    &button,
                    self.widget_set_tooltip,
                    self.widget_set_tooltip_desc,
                    &[JValue::Object(&tip_obj)],
                );
            }
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
        }

        let _ = env
            .call_method(
                screen,
                self.add_widget_method,
                self.add_widget_desc,
                &[JValue::Object(&button)],
            )?
            .l()?;
        Ok(button)
    }

    pub fn set_button_message(
        &self,
        env: &mut JNIEnv<'_>,
        button: &JObject<'_>,
        text: &JObject<'_>,
    ) -> Result<(), NativeError> {
        let desc = format!("({})V", self.text_desc);
        env.call_method(
            button,
            self.button_set_message,
            &desc,
            &[JValue::Object(text)],
        )?;
        Ok(())
    }

    pub fn draw_left_text(
        &self,
        env: &mut JNIEnv<'_>,
        graphics: &JObject<'_>,
        font: &JObject<'_>,
        text: &JObject<'_>,
        x: i32,
        y: i32,
        color: u32,
    ) -> Result<(), NativeError> {
        let _ = env.call_method(
            graphics,
            self.graphics_draw_left,
            self.graphics_draw_left_desc,
            &[
                JValue::Object(font),
                JValue::Object(text),
                JValue::Int(x),
                JValue::Int(y),
                JValue::Int(color as i32),
            ],
        )?;
        Ok(())
    }

    pub fn set_widget_bounds_and_visible(
        &self,
        env: &mut JNIEnv<'_>,
        widget: &JObject<'_>,
        y: i32,
        height: i32,
        visible: bool,
    ) -> Result<(), NativeError> {
        let _ = env.call_method(widget, self.widget_set_y_method, "(I)V", &[JValue::Int(y)]);
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        let _ = env.call_method(
            widget,
            self.widget_set_height_method,
            "(I)V",
            &[JValue::Int(height.max(1))],
        );
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        let _ = env.set_field(
            widget,
            self.widget_visible_field,
            "Z",
            JValue::Bool(visible as u8),
        );
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        Ok(())
    }

    pub fn screen_dimensions(
        &self,
        env: &mut JNIEnv<'_>,
        screen: &JObject<'_>,
    ) -> Result<(i32, i32), NativeError> {
        let w = env.get_field(screen, self.width_field, "I")?.i()?;
        let h = env.get_field(screen, self.height_field, "I")?.i()?;
        Ok((w, h))
    }

    pub fn screen_font<'local>(
        &self,
        env: &mut JNIEnv<'local>,
        screen: &JObject<'_>,
    ) -> Result<JObject<'local>, NativeError> {
        Ok(env
            .get_field(screen, self.font_field, self.font_desc)?
            .l()?)
    }

    pub fn client_font<'local>(
        &self,
        env: &mut JNIEnv<'local>,
    ) -> Result<JObject<'local>, NativeError> {
        let client = self.get_minecraft_client(env)?;
        if client.is_null() {
            return Ok(JObject::null());
        }
        if let Ok(val) = env.get_field(&client, self.client_font_field, self.font_desc)
            && let Ok(font) = val.l()
            && !font.is_null()
        {
            return Ok(font);
        }
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        // Fallback: call `client.gui.getFont()` on Mojmap / MC 26.x if `client.font` changed.
        if let Ok(gui_val) = env.get_field(&client, "gui", "Lnet/minecraft/client/gui/Gui;")
            && let Ok(gui_obj) = gui_val.l()
            && !gui_obj.is_null()
        {
            let desc = format!("(){}", self.font_desc);
            if let Ok(f_val) = env.call_method(&gui_obj, "getFont", &desc, &[])
                && let Ok(font) = f_val.l()
            {
                return Ok(font);
            }
        }
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        Ok(JObject::null())
    }

    pub fn call_super_init(
        &self,
        env: &mut JNIEnv<'_>,
        screen: &JObject<'_>,
    ) -> Result<(), NativeError> {
        let ids = self.super_call_ids();
        let class = ids.class.get(env, self.screen_class)?;
        let super_cls: &JClass<'_> = class.as_obj().into();
        let mid = ids
            .init
            .get_instance(env, super_cls, self.init_method, "()V")?;
        let raw_env = env.get_raw();
        // SAFETY: `raw_env`, `screen`, `super_cls`, and `mid` are valid JNI handles for `void init()`.
        unsafe {
            let f = (**raw_env)
                .CallNonvirtualVoidMethodA
                .ok_or_else(|| NativeError::runtime("CallNonvirtualVoidMethodA unavailable"))?;
            f(
                raw_env,
                screen.as_raw(),
                super_cls.as_raw(),
                mid.into_raw(),
                std::ptr::null(),
            );
        }
        Ok(())
    }

    pub fn call_super_render(
        &self,
        env: &mut JNIEnv<'_>,
        screen: &JObject<'_>,
        graphics: &JObject<'_>,
        mouse_x: i32,
        mouse_y: i32,
        delta: f32,
    ) -> Result<(), NativeError> {
        let ids = self.super_call_ids();
        let class = ids.class.get(env, self.screen_class)?;
        let super_cls: &JClass<'_> = class.as_obj().into();
        let mid = ids
            .render
            .get_instance(env, super_cls, self.render_method, self.render_desc)?;
        let args = [
            mocha_jvm::jni::sys::jvalue {
                l: graphics.as_raw(),
            },
            mocha_jvm::jni::sys::jvalue { i: mouse_x },
            mocha_jvm::jni::sys::jvalue { i: mouse_y },
            mocha_jvm::jni::sys::jvalue { f: delta },
        ];
        let raw_env = env.get_raw();
        // SAFETY: `args` matches `(Graphics, I, I, F)V` on `super_cls`.
        unsafe {
            let f = (**raw_env)
                .CallNonvirtualVoidMethodA
                .ok_or_else(|| NativeError::runtime("CallNonvirtualVoidMethodA unavailable"))?;
            f(
                raw_env,
                screen.as_raw(),
                super_cls.as_raw(),
                mid.into_raw(),
                args.as_ptr(),
            );
        }
        Ok(())
    }

    fn super_call_ids(&self) -> &'static SuperCallIds {
        match self.kind {
            GUI_FABRIC_121 => &FABRIC_SUPER_IDS,
            GUI_MC26 => &MC26_SUPER_IDS,
            _ => &MOJMAP_SUPER_IDS,
        }
    }

    pub fn get_minecraft_client<'local>(
        &self,
        env: &mut JNIEnv<'local>,
    ) -> Result<JObject<'local>, NativeError> {
        let inst_desc = format!("(){}", self.client_desc);
        Ok(env
            .call_static_method(self.client_class, self.client_get_instance, &inst_desc, &[])?
            .l()?)
    }

    pub fn set_client_screen(
        &self,
        env: &mut JNIEnv<'_>,
        target_screen: &JObject<'_>,
    ) -> Result<(), NativeError> {
        let client = self.get_minecraft_client(env)?;
        if client.is_null() {
            eprintln!("[crema] set_client_screen: Minecraft client instance is null");
            return Ok(());
        }
        let set_desc = format!("({})V", self.screen_desc);
        if let Err(err) = env.call_method(
            &client,
            self.client_set_screen,
            &set_desc,
            &[JValue::Object(target_screen)],
        ) {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_describe();
                let _ = env.exception_clear();
            }
            eprintln!(
                "[crema] set_client_screen({}, {}) failed: {err}; scanning Screen setter...",
                self.client_set_screen, set_desc
            );
            // Fallback: find any public method on Minecraft taking a single Screen param.
            let cls = env.get_object_class(&client)?;
            let methods_obj = env
                .call_method(&cls, "getMethods", "()[Ljava/lang/reflect/Method;", &[])?
                .l()?;
            let methods = mocha_jvm::jni::objects::JObjectArray::from(methods_obj);
            let len = env.get_array_length(&methods)?;
            let screen_bin = self.screen_class.replace('/', ".");
            for i in 0..len {
                let m = env.get_object_array_element(&methods, i)?;
                let pcount = env.call_method(&m, "getParameterCount", "()I", &[])?.i()?;
                if pcount != 1 {
                    continue;
                }
                let ptypes_obj = env
                    .call_method(&m, "getParameterTypes", "()[Ljava/lang/Class;", &[])?
                    .l()?;
                let ptypes = mocha_jvm::jni::objects::JObjectArray::from(ptypes_obj);
                let p0 = env.get_object_array_element(&ptypes, 0)?;
                let p0_name_obj = env
                    .call_method(&p0, "getName", "()Ljava/lang/String;", &[])?
                    .l()?;
                let p0_name: String = env
                    .get_string(&mocha_jvm::jni::objects::JString::from(p0_name_obj))?
                    .into();
                if p0_name == screen_bin {
                    let obj_cls = JavaObject::jclass(env)?;
                    let call_args = env.new_object_array(1, obj_cls, target_screen)?;
                    env.call_method(
                        &m,
                        "invoke",
                        "(Ljava/lang/Object;[Ljava/lang/Object;)Ljava/lang/Object;",
                        &[JValue::Object(&client), JValue::Object(&call_args)],
                    )?;
                    return Ok(());
                }
            }
            return Err(err.into());
        }
        Ok(())
    }

    pub fn close_to_parent(
        &self,
        env: &mut JNIEnv<'_>,
        parent: Option<&GlobalRef>,
    ) -> Result<(), NativeError> {
        let null_obj = JObject::null();
        let parent_obj = match parent {
            Some(g) => g.as_obj(),
            None => &null_obj,
        };
        self.set_client_screen(env, parent_obj)
    }

    pub fn reopen_current_screen(
        &self,
        env: &mut JNIEnv<'_>,
        parent: Option<&GlobalRef>,
    ) -> Result<(), NativeError> {
        let null_obj = JObject::null();
        let parent_obj = match parent {
            Some(g) => g.as_obj(),
            None => &null_obj,
        };
        if let Some(fresh) = self.try_instantiate_screen(env, parent_obj) {
            self.set_client_screen(env, &fresh)?;
        }
        Ok(())
    }

    pub fn try_instantiate_screen<'local>(
        &self,
        env: &mut JNIEnv<'local>,
        parent: &JObject<'_>,
    ) -> Option<JObject<'local>> {
        if !jdk::class_exists(env, self.probe_class) {
            return None;
        }
        let Ok(title) = self.translatable(env, "crema.config.title") else {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            return None;
        };
        let ctor_desc = format!("({}{})V", self.text_desc, self.screen_desc);
        match env.new_object(
            self.generated_screen,
            &ctor_desc,
            &[JValue::Object(&title), JValue::Object(parent)],
        ) {
            Ok(screen) => Some(screen),
            Err(_) => {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                None
            }
        }
    }
}
