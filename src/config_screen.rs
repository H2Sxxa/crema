//! Declarative native in-game Minecraft Config Screens (Fabric Intermediary &
//! NeoForge / MC 26.x Mojmap).
//!
//! Zero hand-written `ClassBuilder` / `CodeBuilder` / `RegistryNode`: both
//! `Screen` subclasses are authored purely with `#[mocha_jvm_class]` and
//! `#[super_args(1)]`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject};
use mocha_jvm::{JvmObject, NativeContext, NativeError, Object, mocha_jvm_class, mocha_native};

use crate::bindings::jdk::{self, JInvocationHandler, JMethod};
use crate::bindings::mc_gui::{
    FABRIC_GUI, FabricDrawContext, FabricScreen, FabricText, GUI_FABRIC_121, GUI_MC26,
    GUI_MOJMAP_121, GuiMapping, MC26_GUI, MOJMAP_GUI, Mc26GuiGraphicsExtractor, MojmapComponent,
    MojmapGuiGraphics, MojmapScreen,
};
use crate::config::{CremaConfig, get_module_enabled, reset_config, set_module_enabled};
use crate::{stats, versions};

const BUTTON_PROXY_HANDLER: &str = "dev/crema/config/CremaButtonPressHandler";

// ---------------------------------------------------------------------------
// Declarative `Screen` subclasses (`#[mocha_jvm_class]`)
// ---------------------------------------------------------------------------

#[mocha_jvm_class("dev/crema/fabric/CremaFabricConfigScreen", extends = FabricScreen)]
pub mod fabric_config_screen {
    #[super_args(1)]
    pub fn new(_title: super::FabricText, parent: super::FabricScreen) {
        super::register_screen_parent(this, parent);
    }

    #[allow(non_snake_case)]
    pub fn method_25426(&self) {
        super::on_screen_init(self, 0);
    }

    #[allow(non_snake_case)]
    pub fn method_25394(
        &self,
        graphics: super::FabricDrawContext,
        mouse_x: i32,
        mouse_y: i32,
        delta: f32,
    ) {
        super::on_screen_render(self, graphics, mouse_x, mouse_y, delta, 0);
    }

    #[allow(non_snake_case)]
    pub fn method_25419(&self) {
        super::on_screen_close(self, 0);
    }
}

#[mocha_jvm_class("dev/crema/neoforge/CremaMojmapConfigScreen", extends = MojmapScreen)]
pub mod mojmap_config_screen {
    #[super_args(1)]
    pub fn new(_title: super::MojmapComponent, parent: super::MojmapScreen) {
        super::register_screen_parent(this, parent);
    }

    pub fn init(&self) {
        super::on_screen_init(self, 1);
    }

    pub fn render(
        &self,
        graphics: super::MojmapGuiGraphics,
        mouse_x: i32,
        mouse_y: i32,
        delta: f32,
    ) {
        super::on_screen_render(self, graphics, mouse_x, mouse_y, delta, 1);
    }

    #[allow(non_snake_case)]
    pub fn onClose(&self) {
        super::on_screen_close(self, 1);
    }
}

#[mocha_jvm_class("dev/crema/mc26/CremaMc26ConfigScreen", extends = MojmapScreen)]
pub mod mc26_config_screen {
    #[super_args(1)]
    pub fn new(_title: super::MojmapComponent, parent: super::MojmapScreen) {
        super::register_screen_parent(this, parent);
    }

    pub fn init(&self) {
        super::on_screen_init(self, 2);
    }

    #[allow(non_snake_case)]
    pub fn extractRenderState(
        &self,
        graphics: super::Mc26GuiGraphicsExtractor,
        mouse_x: i32,
        mouse_y: i32,
        delta: f32,
    ) {
        super::on_screen_render(self, graphics, mouse_x, mouse_y, delta, 2);
    }

    #[allow(non_snake_case)]
    pub fn onClose(&self) {
        super::on_screen_close(self, 2);
    }
}

#[mocha_jvm_class("dev/crema/config/CremaButtonPressHandler", implements = [JInvocationHandler])]
pub mod button_press_handler {
    pub fn new() {}

    #[allow(non_snake_case)]
    pub fn invoke(
        &self,
        _proxy: super::Object,
        method: super::JMethod,
        args: mocha_jvm::Array<super::Object>,
    ) -> super::Object {
        super::on_button_proxy_invoke(method, args)
    }
}

// ---------------------------------------------------------------------------
// Screen parent tracking & button click dispatch
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ButtonAction {
    ToggleModule {
        key: &'static str,
        lang_key: &'static str,
        gui_kind: i32,
    },
    ResetDefaults { gui_kind: i32 },
    Done { gui_kind: i32 },
}

struct ToggleButtonRef {
    button: GlobalRef,
    key: &'static str,
    lang_key: &'static str,
}

static ACTIVE_PARENT: OnceLock<Mutex<Option<GlobalRef>>> = OnceLock::new();
static BUTTON_ACTIONS: OnceLock<Mutex<HashMap<i32, ButtonAction>>> = OnceLock::new();
static TOGGLE_BUTTONS: OnceLock<Mutex<Vec<ToggleButtonRef>>> = OnceLock::new();

fn active_parent_slot() -> &'static Mutex<Option<GlobalRef>> {
    ACTIVE_PARENT.get_or_init(|| Mutex::new(None))
}

fn action_map() -> &'static Mutex<HashMap<i32, ButtonAction>> {
    BUTTON_ACTIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn toggle_buttons() -> &'static Mutex<Vec<ToggleButtonRef>> {
    TOGGLE_BUTTONS.get_or_init(|| Mutex::new(Vec::new()))
}

const CORE_BUTTONS: &[(&str, &str, &str)] = &[
    ("master", "crema.config.module.master", "crema.config.tooltip.master"),
    (
        "hud_overlay",
        "crema.config.module.hud_overlay",
        "crema.config.tooltip.hud_overlay",
    ),
    (
        "dynamic_mixin",
        "crema.config.module.dynamic_mixin",
        "crema.config.tooltip.dynamic_mixin",
    ),
];

const MODULE_BUTTONS: &[(&str, &str, &str)] = &[
    ("noise", "crema.config.module.noise", "crema.config.tooltip.noise"),
    ("lighting", "crema.config.module.lighting", "crema.config.tooltip.lighting"),
    ("collision", "crema.config.module.collision", "crema.config.tooltip.collision"),
    ("compression", "crema.config.module.compression", "crema.config.tooltip.compression"),
    ("bitstorage", "crema.config.module.bitstorage", "crema.config.tooltip.bitstorage"),
    ("meshing", "crema.config.module.meshing", "crema.config.tooltip.meshing"),
];

fn toggle_text<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
    lang_key: &str,
    key: &str,
) -> Result<JObject<'local>, NativeError> {
    let name = gui.translatable(env, lang_key)?;
    let state = gui.translatable(
        env,
        if get_module_enabled(key.to_string()) {
            "crema.config.on"
        } else {
            "crema.config.off"
        },
    )?;
    gui.translatable_args(env, "crema.config.option", &[&name, &state])
}

fn stats_text<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
) -> Result<JObject<'local>, NativeError> {
    let total: JObject<'_> = env.new_string(stats::total_native_calls().to_string())?.into();
    let noise_calls: JObject<'_> = env.new_string(stats::noise_calls().to_string())?.into();
    let bs_calls: JObject<'_> = env.new_string(stats::bitstorage_calls().to_string())?.into();
    let bs_entries: JObject<'_> = env.new_string(stats::format_bitstorage_entries())?.into();
    let comp_calls: JObject<'_> = env.new_string(stats::compression_calls().to_string())?.into();
    gui.translatable_args(
        env,
        "crema.config.stats",
        &[&total, &noise_calls, &bs_calls, &bs_entries, &comp_calls],
    )
}

fn env_text<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
) -> Result<JObject<'local>, NativeError> {
    let (mc_ver, profile, mapping) = match versions::active_version() {
        Some(info) => (info.version.raw.as_str(), info.profile_id, info.mapping.as_str()),
        None => ("unknown", "generic", "auto"),
    };
    let v: JObject<'_> = env.new_string(mc_ver)?.into();
    let p: JObject<'_> = env.new_string(profile)?.into();
    let m: JObject<'_> = env.new_string(mapping)?.into();
    gui.translatable_args(env, "crema.config.env", &[&v, &p, &m])
}

#[allow(clippy::too_many_arguments)]
fn register_button(
    env: &mut JNIEnv<'_>,
    gui: &GuiMapping,
    screen: &JObject<'_>,
    press_proxy: &JObject<'_>,
    text: &JObject<'_>,
    tooltip_key: Option<&str>,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    action: ButtonAction,
) -> Result<(), NativeError> {
    let button =
        gui.build_and_add_button(env, screen, press_proxy, text, tooltip_key, x, y, w, h)?;
    let hash = jdk::identity_hash_code(env, &button)?;
    if let Ok(mut map) = action_map().lock() {
        map.insert(hash, action);
    }
    if let ButtonAction::ToggleModule { key, lang_key, .. } = action {
        let global = env.new_global_ref(&button)?;
        if let Ok(mut list) = toggle_buttons().lock() {
            list.push(ToggleButtonRef {
                button: global,
                key,
                lang_key,
            });
        }
    }
    Ok(())
}

#[mocha_native(class = "dev/crema/config/CremaConfigScreenBridge")]
pub fn register_screen_parent(
    ctx: &mut NativeContext,
    _screen_obj: JvmObject,
    parent_obj: JvmObject,
) -> Result<(), NativeError> {
    let env = ctx.env()?;
    parent_obj.with_jobject(|parent| {
        let global = if parent.is_null() {
            None
        } else {
            Some(env.new_global_ref(parent)?)
        };
        if let Ok(mut slot) = active_parent_slot().lock() {
            *slot = global;
        }
        Ok::<_, NativeError>(())
    })
}

#[mocha_native(class = "dev/crema/config/CremaConfigScreenBridge")]
pub fn on_screen_init(
    ctx: &mut NativeContext,
    screen_obj: JvmObject,
    gui_kind: i32,
) -> Result<(), NativeError> {
    let gui = GuiMapping::by_kind(gui_kind);
    let mut env = ctx.env()?;
    if let Ok(mut map) = action_map().lock() {
        map.clear();
    }
    if let Ok(mut list) = toggle_buttons().lock() {
        list.clear();
    }

    screen_obj.with_jobject(|screen| {
        gui.call_super_init(&mut env, screen)?;

        let (width, height) = gui.screen_dimensions(&mut env, screen)?;
        let cx = width / 2;
        let press_proxy =
            jdk::new_proxy_instance(&mut env, gui.button_press_iface, BUTTON_PROXY_HANDLER)?;

        for (i, &(key, lang_key, tip_key)) in CORE_BUTTONS.iter().enumerate() {
            let x = (cx - 160) + (i as i32) * 108;
            let text = toggle_text(&mut env, gui, lang_key, key)?;
            register_button(
                &mut env,
                gui,
                screen,
                &press_proxy,
                &text,
                Some(tip_key),
                x,
                84,
                104,
                20,
                ButtonAction::ToggleModule { key, lang_key, gui_kind },
            )?;
        }

        let mod_start_y = 124;
        for (i, &(key, lang_key, tip_key)) in MODULE_BUTTONS.iter().enumerate() {
            let x = if i % 2 == 0 { cx - 160 } else { cx + 4 };
            let y = mod_start_y + (i as i32 / 2) * 24;
            let text = toggle_text(&mut env, gui, lang_key, key)?;
            register_button(
                &mut env,
                gui,
                screen,
                &press_proxy,
                &text,
                Some(tip_key),
                x,
                y,
                156,
                20,
                ButtonAction::ToggleModule { key, lang_key, gui_kind },
            )?;
        }

        let bottom_y = (height - 32).max(mod_start_y + 3 * 24 + 14);
        let reset_text = gui.translatable(&mut env, "crema.config.reset")?;
        register_button(
            &mut env,
            gui,
            screen,
            &press_proxy,
            &reset_text,
            Some("crema.config.tooltip.reset"),
            cx - 160,
            bottom_y,
            156,
            20,
            ButtonAction::ResetDefaults { gui_kind },
        )?;
        let done_text = gui.translatable(&mut env, "crema.config.done")?;
        register_button(
            &mut env,
            gui,
            screen,
            &press_proxy,
            &done_text,
            None,
            cx + 4,
            bottom_y,
            156,
            20,
            ButtonAction::Done { gui_kind },
        )?;

        Ok::<_, NativeError>(())
    })
}

#[mocha_native(class = "dev/crema/config/CremaConfigScreenBridge")]
pub fn on_screen_render(
    ctx: &mut NativeContext,
    screen_obj: JvmObject,
    graphics_obj: JvmObject,
    mouse_x: i32,
    mouse_y: i32,
    delta: f32,
    gui_kind: i32,
) -> Result<(), NativeError> {
    let gui = GuiMapping::by_kind(gui_kind);
    let mut env = ctx.env()?;

    screen_obj.with_jobject(|screen| {
        graphics_obj.with_jobject(|graphics| {
            gui.call_super_render(&mut env, screen, graphics, mouse_x, mouse_y, delta)?;

            let (width, height) = gui.screen_dimensions(&mut env, screen)?;
            let font = gui.screen_font(&mut env, screen)?;
            if font.is_null() {
                return Ok::<_, NativeError>(());
            }

            let cx = width / 2;
            let (x1, x2, y1, y2) = (cx - 166, cx + 166, 10, 62);

            gui.fill_rect(&mut env, graphics, x1, y1, x2, y2, 0xD412_151C)?;
            gui.fill_rect(&mut env, graphics, x1, y1, x2, y1 + 2, 0xFFF9_7316)?;
            gui.fill_rect(&mut env, graphics, x1, y2 - 1, x2, y2, 0x8833_4155)?;
            gui.fill_rect(&mut env, graphics, x1, y1 + 2, x1 + 1, y2, 0x6633_4155)?;
            gui.fill_rect(&mut env, graphics, x2 - 1, y1 + 2, x2, y2, 0x6633_4155)?;

            let title = gui.translatable(&mut env, "crema.config.title")?;
            gui.draw_centered_text(&mut env, graphics, &font, &title, cx, 18, 0xFFFF_FFFF)?;

            let env_line = env_text(&mut env, gui)?;
            gui.draw_centered_text(&mut env, graphics, &font, &env_line, cx, 32, 0xFF94_A3B8)?;

            let stats_line = stats_text(&mut env, gui)?;
            gui.draw_centered_text(&mut env, graphics, &font, &stats_line, cx, 46, 0xFF4A_DE80)?;

            let core_hdr = gui.translatable(&mut env, "crema.config.section.core")?;
            gui.draw_centered_text(&mut env, graphics, &font, &core_hdr, cx, 71, 0xFFE2_E8F0)?;

            let mod_hdr = gui.translatable(&mut env, "crema.config.section.modules")?;
            gui.draw_centered_text(&mut env, graphics, &font, &mod_hdr, cx, 111, 0xFFE2_E8F0)?;

            let div_y = (height - 40).max(200);
            gui.fill_rect(&mut env, graphics, x1, div_y, x2, div_y + 1, 0x5547_5569)?;
            Ok(())
        })
    })
}

static HUD_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Renders the compact live performance HUD overlay in the top-left corner while playing.
#[mocha_native(class = "dev/crema/config/CremaConfigScreenBridge")]
pub fn on_hud_render(
    ctx: &mut NativeContext,
    graphics_obj: JvmObject,
    gui_kind: i32,
) -> Result<(), NativeError> {
    if !CremaConfig::master_enabled() || !CremaConfig::hud_overlay_enabled() {
        return Ok(());
    }
    let gui = GuiMapping::by_kind(gui_kind);
    let mut env = ctx.env()?;
    let res = graphics_obj.with_jobject(|graphics| {
        if graphics.is_null() {
            return Ok::<_, NativeError>(());
        }
        let font = gui.client_font(&mut env)?;
        if font.is_null() {
            return Ok(());
        }

        if !HUD_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[crema] HUD overlay rendering active (gui_kind={gui_kind})");
        }

        let (x1, y1, x2, y2) = (6, 6, 222, 34);
        let cx = (x1 + x2) / 2;

        // Compact dark translucent pill with caramel-orange left accent bar
        gui.fill_rect(&mut env, graphics, x1, y1, x2, y2, 0xC410_131A)?;
        gui.fill_rect(&mut env, graphics, x1, y1, x1 + 2, y2, 0xFFF9_7316)?;
        gui.fill_rect(&mut env, graphics, x1 + 2, y1, x2, y1 + 1, 0x5533_4155)?;
        gui.fill_rect(&mut env, graphics, x1 + 2, y2 - 1, x2, y2, 0x5533_4155)?;

        let ver_str = versions::active_version()
            .map(|v| v.version.raw.as_str())
            .unwrap_or("MC");
        let ver_obj: JObject<'_> = env.new_string(ver_str)?.into();
        let total_obj: JObject<'_> = env.new_string(stats::total_native_calls().to_string())?.into();
        let line1 = gui.translatable_args(&mut env, "crema.hud.title", &[&ver_obj, &total_obj])?;
        gui.draw_centered_text(&mut env, graphics, &font, &line1, cx, y1 + 4, 0xFFFF_FFFF)?;

        let noise_calls: JObject<'_> = env.new_string(stats::noise_calls().to_string())?.into();
        let bs_calls: JObject<'_> = env.new_string(stats::bitstorage_calls().to_string())?.into();
        let comp_calls: JObject<'_> = env.new_string(stats::compression_calls().to_string())?.into();
        let line2 = gui.translatable_args(
            &mut env,
            "crema.hud.detail",
            &[&noise_calls, &bs_calls, &comp_calls],
        )?;
        gui.draw_centered_text(&mut env, graphics, &font, &line2, cx, y1 + 16, 0xFFCB_D5E1)?;

        Ok(())
    });
    if let Err(err) = res {
        eprintln!("[crema] HUD overlay error: {}", err.message());
    }
    Ok(())
}

#[mocha_native(class = "dev/crema/config/CremaConfigScreenBridge")]
pub fn on_screen_close(
    ctx: &mut NativeContext,
    _screen_obj: JvmObject,
    gui_kind: i32,
) -> Result<(), NativeError> {
    let gui = GuiMapping::by_kind(gui_kind);
    let mut env = ctx.env()?;
    if let Ok(mut list) = toggle_buttons().lock() {
        list.clear();
    }
    let parent = active_parent_slot().lock().ok().and_then(|mut s| s.take());
    gui.close_to_parent(&mut env, parent.as_ref())
}

#[mocha_native(class = "dev/crema/config/CremaConfigScreenBridge")]
pub fn on_button_proxy_invoke(
    ctx: &mut NativeContext,
    method: JvmObject,
    args: JvmObject,
) -> Result<JvmObject, NativeError> {
    let mut env = ctx.env()?;
    if let Some(res) =
        jdk::try_handle_object_method(&mut env, &method, "CremaButtonPressAction", 0x4352_4254)?
    {
        return Ok(res);
    }

    let button = jdk::get_arg_element(&mut env, &args, 0, false)?;
    if button.is_null() {
        return Ok(JvmObject::null());
    }

    let hash = jdk::identity_hash_code(&mut env, &button)?;
    let action = action_map().lock().ok().and_then(|m| m.get(&hash).copied());

    match action {
        Some(ButtonAction::ToggleModule { key, lang_key, gui_kind }) => {
            let gui = GuiMapping::by_kind(gui_kind);
            let next = !get_module_enabled(key.to_string());
            set_module_enabled(key.to_string(), next);
            let text = toggle_text(&mut env, gui, lang_key, key)?;
            gui.set_button_message(&mut env, &button, &text)?;
        }
        Some(ButtonAction::ResetDefaults { gui_kind }) => {
            let gui = GuiMapping::by_kind(gui_kind);
            reset_config();
            if let Ok(list) = toggle_buttons().lock() {
                for entry in list.iter() {
                    let text = toggle_text(&mut env, gui, entry.lang_key, entry.key)?;
                    gui.set_button_message(&mut env, entry.button.as_obj(), &text)?;
                }
            }
        }
        Some(ButtonAction::Done { gui_kind }) => {
            let gui = GuiMapping::by_kind(gui_kind);
            let parent = active_parent_slot().lock().ok().and_then(|s| s.clone());
            if let Err(err) = gui.close_to_parent(&mut env, parent.as_ref()) {
                eprintln!("[crema] Done button close failed: {}", err.message());
            } else {
                if let Ok(mut list) = toggle_buttons().lock() {
                    list.clear();
                }
                if let Ok(mut s) = active_parent_slot().lock() {
                    *s = None;
                }
            }
        }
        None => {
            eprintln!("[crema] button click ignored: unknown identityHashCode={hash}");
        }
    }

    let _ = (CremaConfig::master_enabled(), GUI_FABRIC_121, GUI_MOJMAP_121, GUI_MC26);
    Ok(JvmObject::null())
}

pub fn try_create_in_game_screen<'local>(
    env: &mut JNIEnv<'local>,
    parent: &JObject<'_>,
) -> Option<JObject<'local>> {
    // 1. MC 26.x (`GuiGraphicsExtractor`) first, then Fabric 1.21.x, then Mojmap 1.21.x.
    MC26_GUI
        .try_instantiate_screen(env, parent)
        .or_else(|| FABRIC_GUI.try_instantiate_screen(env, parent))
        .or_else(|| MOJMAP_GUI.try_instantiate_screen(env, parent))
}
