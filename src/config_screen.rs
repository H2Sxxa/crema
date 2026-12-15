//! Declarative native in-game Minecraft Config Screens (Fabric Intermediary &
//! NeoForge / MC 26.x Mojmap) and compact vertical live HUD overlay.
//!
//! Zero hand-written `ClassBuilder` / `CodeBuilder` / `RegistryNode`: all
//! `Screen` subclasses are authored purely with `#[mocha_class]` and
//! `#[super_args(1)]`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject};
use mocha_jvm::{
    Array, JvmObject, JvmStatic, NativeContext, NativeError, mocha_bind, mocha_class,
    mocha_class_impl, mocha_native,
};

use crate::bindings::jdk::{self, JInvocationHandler, JMethod, JavaSystem};
use crate::bindings::mc_gui::{
    FABRIC_GUI, FabricDrawContext, FabricScreen, FabricText, GUI_FABRIC_121, GUI_MC26,
    GUI_MOJMAP_121, GuiMapping, MC26_GUI, MOJMAP_GUI, Mc26GuiGraphicsExtractor, MojmapComponent,
    MojmapFont, MojmapGuiGraphics, MojmapScreen, UiRect,
};
use crate::config::{CremaConfig, get_module_enabled, reset_config, set_module_enabled};
use crate::package::*;
use crate::{stats, versions};

mod batch;

use batch::GuiBatch;

const BUTTON_PROXY_HANDLER: &str = pkg!("config/CremaButtonPressHandler");
const CONFIG_SCREEN_BRIDGE: &str = pkg!("config/CremaConfigScreenBridge");

// ---------------------------------------------------------------------------
// Layout constants (single-column vanilla-style scrollable options list)
// ---------------------------------------------------------------------------
const LIST_WIDTH: i32 = 310;
const HEADER_HEIGHT: i32 = 54;
const FOOTER_HEIGHT: i32 = 34;
const SECTION_HEIGHT: i32 = 16;
const ROW_HEIGHT: i32 = 24;
const ROW_STRIDE: i32 = 28;
const TOGGLE_BTN_W: i32 = 68;
const TOGGLE_BTN_H: i32 = 20;
const SCROLL_STEP_PX: i32 = 20;

// ---------------------------------------------------------------------------
// Declarative `Screen` subclasses (`#[mocha_class]`)
// ---------------------------------------------------------------------------

#[mocha_class(pkg!("fabric/CremaFabricConfigScreen"), extends = FabricScreen)]
pub struct FabricConfigScreen;

#[mocha_class_impl]
impl FabricConfigScreen {
    #[super_args(1)]
    pub fn new(_title: FabricText, parent: FabricScreen) -> Self {
        crate::config_screen::register_screen_parent(parent);
        Self
    }

    #[rename("method_25426")]
    pub fn init(&self) {
        crate::config_screen::on_screen_init(self, 0);
    }

    #[rename("method_25394")]
    pub fn render(&self, graphics: FabricDrawContext, mouse_x: i32, mouse_y: i32, delta: f32) {
        crate::config_screen::on_screen_render(self, graphics, mouse_x, mouse_y, delta, 0);
    }

    #[rename("method_25401")]
    pub fn mouse_scrolled(
        &self,
        _mouse_x: f64,
        _mouse_y: f64,
        _scroll_x: f64,
        scroll_y: f64,
    ) -> bool {
        crate::config_screen::on_screen_scroll(scroll_y)
    }

    #[rename("method_25419")]
    pub fn on_close(&self) {
        crate::config_screen::on_screen_close(self, 0);
    }
}

#[mocha_class(pkg!("neoforge/CremaMojmapConfigScreen"), extends = MojmapScreen)]
pub struct MojmapConfigScreen;

#[mocha_class_impl]
impl MojmapConfigScreen {
    #[super_args(1)]
    pub fn new(_title: MojmapComponent, parent: MojmapScreen) -> Self {
        crate::config_screen::register_screen_parent(parent);
        Self
    }

    pub fn init(&self) {
        crate::config_screen::on_screen_init(self, 1);
    }

    pub fn render(&self, graphics: MojmapGuiGraphics, mouse_x: i32, mouse_y: i32, delta: f32) {
        crate::config_screen::on_screen_render(self, graphics, mouse_x, mouse_y, delta, 1);
    }

    #[rename("mouseScrolled")]
    pub fn mouse_scrolled(
        &self,
        _mouse_x: f64,
        _mouse_y: f64,
        _scroll_x: f64,
        scroll_y: f64,
    ) -> bool {
        crate::config_screen::on_screen_scroll(scroll_y)
    }

    #[rename("onClose")]
    pub fn on_close(&self) {
        crate::config_screen::on_screen_close(self, 1);
    }
}

#[mocha_class(pkg!("mc26/CremaMc26ConfigScreen"), extends = MojmapScreen)]
pub struct Mc26ConfigScreen;

#[mocha_class_impl]
impl Mc26ConfigScreen {
    #[super_args(1)]
    pub fn new(_title: MojmapComponent, parent: MojmapScreen) -> Self {
        crate::config_screen::register_screen_parent(parent);
        Self
    }

    pub fn init(&self) {
        crate::config_screen::on_screen_init(self, 2);
    }

    #[rename("extractRenderState")]
    pub fn extract_render_state(
        &self,
        graphics: Mc26GuiGraphicsExtractor,
        mouse_x: i32,
        mouse_y: i32,
        delta: f32,
    ) {
        crate::config_screen::on_screen_render(self, graphics, mouse_x, mouse_y, delta, 2);
    }

    #[rename("mouseScrolled")]
    pub fn mouse_scrolled(
        &self,
        _mouse_x: f64,
        _mouse_y: f64,
        _scroll_x: f64,
        scroll_y: f64,
    ) -> bool {
        crate::config_screen::on_screen_scroll(scroll_y)
    }

    #[rename("onClose")]
    pub fn on_close(&self) {
        crate::config_screen::on_screen_close(self, 2);
    }
}

#[mocha_class(BUTTON_PROXY_HANDLER, implements = [JInvocationHandler])]
pub struct ButtonPressHandler;

#[mocha_class_impl]
impl ButtonPressHandler {
    pub fn new() -> Self {
        Self
    }

    pub fn invoke(&self, _proxy: JvmObject, method: JMethod, args: Array<JvmObject>) -> JvmObject {
        crate::config_screen::on_button_proxy_invoke(method, args)
    }
}

// ---------------------------------------------------------------------------
// Zero-JNI-per-frame JVM HUD Overlay (MC 26.x)
// ---------------------------------------------------------------------------

#[mocha_class(pkg!("config/CremaHudOverlay"))]
pub struct CremaHudOverlay;

#[mocha_class_impl]
impl CremaHudOverlay {
    #[rename("nextRefreshMs")]
    pub const NEXT_REFRESH_MS: JvmStatic<i64> = JvmStatic::new();
    #[rename("font")]
    pub const FONT: JvmStatic<MojmapFont> = JvmStatic::new();
    #[rename("hdr")]
    pub const HDR: JvmStatic<MojmapComponent> = JvmStatic::new();
    #[rename("r0")]
    pub const R0: JvmStatic<MojmapComponent> = JvmStatic::new();
    #[rename("r1")]
    pub const R1: JvmStatic<MojmapComponent> = JvmStatic::new();
    #[rename("r2")]
    pub const R2: JvmStatic<MojmapComponent> = JvmStatic::new();
    #[rename("r3")]
    pub const R3: JvmStatic<MojmapComponent> = JvmStatic::new();
    #[rename("r4")]
    pub const R4: JvmStatic<MojmapComponent> = JvmStatic::new();

    pub fn render_mc26(graphics: Mc26GuiGraphicsExtractor) {
        let now: i64 = JavaSystem::current_time_millis();
        let font_check: MojmapFont = Self::FONT.get();
        if font_check == JvmObject::null() {
            crate::config_screen::refresh_hud_state_object(2);
            Self::NEXT_REFRESH_MS.set(now + 1000i64);
        } else if now >= Self::NEXT_REFRESH_MS.get() {
            crate::config_screen::refresh_hud_state_object(2);
            Self::NEXT_REFRESH_MS.set(now + 1000i64);
        }
        let font: MojmapFont = Self::FONT.get();
        if font == JvmObject::null() {
            return;
        }
        Mc26GuiGraphicsExtractor::fill(graphics, 6, 6, 138, 78, -1005579494);
        Mc26GuiGraphicsExtractor::fill(graphics, 6, 6, 8, 78, -429290);
        Mc26GuiGraphicsExtractor::draw_text(graphics, font, Self::HDR.get(), 12, 10, -1);
        Mc26GuiGraphicsExtractor::draw_text(graphics, font, Self::R0.get(), 12, 25, -3418655);
        Mc26GuiGraphicsExtractor::draw_text(graphics, font, Self::R1.get(), 12, 35, -3418655);
        Mc26GuiGraphicsExtractor::draw_text(graphics, font, Self::R2.get(), 12, 45, -3418655);
        Mc26GuiGraphicsExtractor::draw_text(graphics, font, Self::R3.get(), 12, 55, -3418655);
        Mc26GuiGraphicsExtractor::draw_text(graphics, font, Self::R4.get(), 12, 65, -3418655);
    }
}

// ---------------------------------------------------------------------------
// Screen state, scroll tracking & button click dispatch
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ButtonAction {
    ToggleModule { key: &'static str, gui_kind: i32 },
    ResetDefaults { gui_kind: i32 },
    Done { gui_kind: i32 },
}

struct ToggleButtonRef {
    button: GlobalRef,
    key: &'static str,
    content_y: i32,
}

static ACTIVE_PARENT: OnceLock<Mutex<Option<GlobalRef>>> = OnceLock::new();
static BUTTON_ACTIONS: OnceLock<Mutex<HashMap<i32, ButtonAction>>> = OnceLock::new();
static TOGGLE_BUTTONS: OnceLock<Mutex<Vec<ToggleButtonRef>>> = OnceLock::new();
static SCROLL_OFFSET: AtomicI32 = AtomicI32::new(0);
static MAX_SCROLL: AtomicI32 = AtomicI32::new(0);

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
    (
        "master",
        "crema.config.module.master",
        "crema.config.tooltip.master",
    ),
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
    (
        "scheduler",
        "crema.config.module.scheduler",
        "crema.config.tooltip.scheduler",
    ),
];

const MODULE_BUTTONS: &[(&str, &str, &str)] = &[
    (
        "noise",
        "crema.config.module.noise",
        "crema.config.tooltip.noise",
    ),
    (
        "biome",
        "crema.config.module.biome",
        "crema.config.tooltip.biome",
    ),
    (
        "lighting",
        "crema.config.module.lighting",
        "crema.config.tooltip.lighting",
    ),
    (
        "compression",
        "crema.config.module.compression",
        "crema.config.tooltip.compression",
    ),
    (
        "bitstorage",
        "crema.config.module.bitstorage",
        "crema.config.tooltip.bitstorage",
    ),
    (
        "meshing",
        "crema.config.module.meshing",
        "crema.config.tooltip.meshing",
    ),
    (
        "occlusion",
        "crema.config.module.occlusion",
        "crema.config.tooltip.occlusion",
    ),
];

/// Returns `(core_hdr_y, core_start_y, mod_hdr_y, mod_start_y, total_content_height)`.
fn compute_list_layout() -> (i32, i32, i32, i32, i32) {
    let core_hdr_y = 6;
    let core_start_y = core_hdr_y + SECTION_HEIGHT;
    let mod_hdr_y = core_start_y + (CORE_BUTTONS.len() as i32) * ROW_STRIDE + 6;
    let mod_start_y = mod_hdr_y + SECTION_HEIGHT;
    let total_h = mod_start_y + (MODULE_BUTTONS.len() as i32) * ROW_STRIDE + 8;
    (core_hdr_y, core_start_y, mod_hdr_y, mod_start_y, total_h)
}

fn state_badge_text<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
    key: &str,
) -> Result<JObject<'local>, NativeError> {
    gui.translatable(
        env,
        if get_module_enabled(key.to_string()) {
            "crema.config.on"
        } else {
            "crema.config.off"
        },
    )
}

fn stats_text<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
) -> Result<JObject<'local>, NativeError> {
    let total: JObject<'_> = env
        .new_string(stats::format_compact(stats::total_native_calls()))?
        .into();
    let noise: JObject<'_> = env
        .new_string(stats::format_compact(stats::noise_calls()))?
        .into();
    let light: JObject<'_> = env
        .new_string(stats::format_compact(stats::lighting_calls()))?
        .into();
    let comp: JObject<'_> = env
        .new_string(stats::format_compact(stats::compression_calls()))?
        .into();
    let bits: JObject<'_> = env
        .new_string(stats::format_compact(stats::bitstorage_calls()))?
        .into();
    let mesh: JObject<'_> = env
        .new_string(stats::format_compact(stats::meshing_calls()))?
        .into();
    gui.translatable_args(
        env,
        "crema.config.stats",
        &[&total, &noise, &light, &comp, &bits, &mesh],
    )
}

fn env_text<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
) -> Result<JObject<'local>, NativeError> {
    let (mc_ver, profile, mapping) = match versions::active_version() {
        Some(info) => (
            info.version.raw.as_str(),
            info.profile_id,
            info.mapping.as_str(),
        ),
        None => ("unknown", "generic", "auto"),
    };
    let v: JObject<'_> = env.new_string(mc_ver)?.into();
    let p: JObject<'_> = env.new_string(profile)?.into();
    let m: JObject<'_> = env.new_string(mapping)?.into();
    gui.translatable_args(env, "crema.config.env", &[&v, &p, &m])
}

struct ButtonSpec<'a> {
    text: &'a JObject<'a>,
    tooltip_key: Option<&'static str>,
    rect: UiRect,
    action: ButtonAction,
    tile_meta: Option<(&'static str, &'static str, i32)>,
}

fn register_button(
    env: &mut JNIEnv<'_>,
    gui: &GuiMapping,
    screen: &JObject<'_>,
    press_proxy: &JObject<'_>,
    spec: ButtonSpec<'_>,
) -> Result<(), NativeError> {
    let button = gui.build_and_add_button(
        env,
        screen,
        press_proxy,
        spec.text,
        spec.tooltip_key,
        spec.rect,
    )?;
    let hash = jdk::identity_hash_code(env, &button)?;
    if let Ok(mut map) = action_map().lock() {
        map.insert(hash, spec.action);
    }
    if let Some((key, _lang_key, content_y)) = spec.tile_meta {
        let global = env.new_global_ref(&button)?;
        if let Ok(mut list) = toggle_buttons().lock() {
            list.push(ToggleButtonRef {
                button: global,
                key,
                content_y,
            });
        }
    }
    Ok(())
}

fn sync_scrolled_buttons(env: &mut JNIEnv<'_>, gui: &GuiMapping, list_top: i32, list_bottom: i32) {
    let scroll = SCROLL_OFFSET.load(Ordering::Relaxed);
    if let Ok(list) = toggle_buttons().lock() {
        for entry in list.iter() {
            let row_y = list_top + entry.content_y - scroll;
            let btn_y = row_y + (ROW_HEIGHT - TOGGLE_BTN_H) / 2;
            let visible = row_y >= list_top && (row_y + ROW_HEIGHT) <= list_bottom;
            let _ = gui.set_widget_y_and_visible(env, entry.button.as_obj(), btn_y, visible);
        }
    }
}

#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
pub fn register_screen_parent(
    ctx: &mut NativeContext,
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

#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
pub fn on_screen_scroll(scroll_y: f64) -> bool {
    let max_scroll = MAX_SCROLL.load(Ordering::Relaxed);
    if max_scroll <= 0 {
        return false;
    }
    let delta = if scroll_y > 0.0 {
        -SCROLL_STEP_PX
    } else if scroll_y < 0.0 {
        SCROLL_STEP_PX
    } else {
        0
    };
    if delta == 0 {
        return false;
    }
    let cur = SCROLL_OFFSET.load(Ordering::Relaxed);
    let next = (cur + delta).clamp(0, max_scroll);
    SCROLL_OFFSET.store(next, Ordering::Relaxed);
    true
}

#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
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
    SCROLL_OFFSET.store(0, Ordering::Relaxed);

    screen_obj.with_jobject(|screen| {
        gui.call_super_init(&mut env, screen)?;

        let (width, height) = gui.screen_dimensions(&mut env, screen)?;
        let cx = width / 2;
        let x2 = cx + LIST_WIDTH / 2;
        let btn_x = x2 - TOGGLE_BTN_W - 4;
        let list_top = HEADER_HEIGHT + 4;
        let list_bottom = (height - FOOTER_HEIGHT - 4).max(list_top + ROW_HEIGHT);
        let (_, core_start_y, _, mod_start_y, total_h) = compute_list_layout();
        let max_scroll = (total_h - (list_bottom - list_top)).max(0);
        MAX_SCROLL.store(max_scroll, Ordering::Relaxed);

        let press_proxy =
            jdk::new_proxy_instance(&mut env, gui.button_press_iface, BUTTON_PROXY_HANDLER)?;

        for (i, &(key, lang_key, tip_key)) in CORE_BUTTONS.iter().enumerate() {
            let content_y = core_start_y + (i as i32) * ROW_STRIDE;
            let row_y = list_top + content_y;
            let text = state_badge_text(&mut env, gui, key)?;
            register_button(
                &mut env,
                gui,
                screen,
                &press_proxy,
                ButtonSpec {
                    text: &text,
                    tooltip_key: Some(tip_key),
                    rect: UiRect::new(
                        btn_x,
                        row_y + (ROW_HEIGHT - TOGGLE_BTN_H) / 2,
                        TOGGLE_BTN_W,
                        TOGGLE_BTN_H,
                    ),
                    action: ButtonAction::ToggleModule { key, gui_kind },
                    tile_meta: Some((key, lang_key, content_y)),
                },
            )?;
        }

        for (i, &(key, lang_key, tip_key)) in MODULE_BUTTONS.iter().enumerate() {
            let content_y = mod_start_y + (i as i32) * ROW_STRIDE;
            let row_y = list_top + content_y;
            let text = state_badge_text(&mut env, gui, key)?;
            register_button(
                &mut env,
                gui,
                screen,
                &press_proxy,
                ButtonSpec {
                    text: &text,
                    tooltip_key: Some(tip_key),
                    rect: UiRect::new(
                        btn_x,
                        row_y + (ROW_HEIGHT - TOGGLE_BTN_H) / 2,
                        TOGGLE_BTN_W,
                        TOGGLE_BTN_H,
                    ),
                    action: ButtonAction::ToggleModule { key, gui_kind },
                    tile_meta: Some((key, lang_key, content_y)),
                },
            )?;
        }

        // Sync initial button visibility in case the window is short.
        sync_scrolled_buttons(&mut env, gui, list_top, list_bottom);

        // Fixed footer buttons (Reset Defaults + Done)
        let footer_btn_y = height - FOOTER_HEIGHT + (FOOTER_HEIGHT - 20) / 2;
        let half_w = (LIST_WIDTH - 8) / 2;
        let reset_text = gui.translatable(&mut env, "crema.config.reset")?;
        register_button(
            &mut env,
            gui,
            screen,
            &press_proxy,
            ButtonSpec {
                text: &reset_text,
                tooltip_key: Some("crema.config.tooltip.reset"),
                rect: UiRect::new(cx - LIST_WIDTH / 2, footer_btn_y, half_w, 20),
                action: ButtonAction::ResetDefaults { gui_kind },
                tile_meta: None,
            },
        )?;
        let done_text = gui.translatable(&mut env, "crema.config.done")?;
        register_button(
            &mut env,
            gui,
            screen,
            &press_proxy,
            ButtonSpec {
                text: &done_text,
                tooltip_key: None,
                rect: UiRect::new(cx + 4, footer_btn_y, half_w, 20),
                action: ButtonAction::Done { gui_kind },
                tile_meta: None,
            },
        )?;

        Ok::<_, NativeError>(())
    })
}

#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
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
            let (width, height) = gui.screen_dimensions(&mut env, screen)?;
            let list_top = HEADER_HEIGHT + 4;
            let list_bottom = (height - FOOTER_HEIGHT - 4).max(list_top + ROW_HEIGHT);
            let (core_hdr_y, core_start_y, mod_hdr_y, mod_start_y, total_h) = compute_list_layout();
            let view_h = list_bottom - list_top;
            let max_scroll = (total_h - view_h).max(0);
            MAX_SCROLL.store(max_scroll, Ordering::Relaxed);
            let scroll = SCROLL_OFFSET.load(Ordering::Relaxed).clamp(0, max_scroll);
            SCROLL_OFFSET.store(scroll, Ordering::Relaxed);

            // Sync button Y positions & visibility BEFORE super.render draws them.
            sync_scrolled_buttons(&mut env, gui, list_top, list_bottom);

            gui.call_super_render(&mut env, screen, graphics, mouse_x, mouse_y, delta)?;

            let font = gui.screen_font(&mut env, screen)?;
            if font.is_null() {
                return Ok::<_, NativeError>(());
            }

            let mut batch = GuiBatch::new(gui_kind, font);
            let cx = width / 2;
            let x1 = cx - LIST_WIDTH / 2;
            let x2 = cx + LIST_WIDTH / 2;
            let left_tile_x2 = x2 - TOGGLE_BTN_W - 8;

            // --- Fixed Header Bar ---
            batch.fill(0, 0, width, HEADER_HEIGHT, 0xCC0D_1017);
            batch.fill(0, 0, width, 2, 0xFFF9_7316);
            batch.fill(0, HEADER_HEIGHT - 1, width, HEADER_HEIGHT, 0x8833_4155);

            let title = gui.translatable(&mut env, "crema.config.title")?;
            batch.text_centered(&title, cx, 9, 0xFFFF_FFFF);

            let env_line = env_text(&mut env, gui)?;
            batch.text_centered(&env_line, cx, 23, 0xFF94_A3B8);

            let stats_line = stats_text(&mut env, gui)?;
            batch.text_centered(&stats_line, cx, 37, 0xFF4A_DE80);

            // --- Scrollable Section Headers ---
            let draw_section = |env: &mut JNIEnv<'_>,
                                batch: &mut GuiBatch,
                                content_y: i32,
                                key: &str|
             -> Result<(), NativeError> {
                let y = list_top + content_y - scroll;
                if y >= list_top && y + 10 <= list_bottom {
                    let hdr = gui.translatable(env, key)?;
                    batch.text_left(&hdr, x1 + 4, y + 3, 0xFFF5_9E0B);
                    batch.fill(x1 + 4, y + 13, x2 - 4, y + 14, 0x4447_5569);
                }
                Ok(())
            };
            draw_section(
                &mut env,
                &mut batch,
                core_hdr_y,
                "crema.config.section.core",
            )?;
            draw_section(
                &mut env,
                &mut batch,
                mod_hdr_y,
                "crema.config.section.modules",
            )?;

            // --- Scrollable Single-Column Tiles (left card + label; right button drawn by super) ---
            let draw_tile = |env: &mut JNIEnv<'_>,
                             batch: &mut GuiBatch,
                             content_y: i32,
                             key: &str,
                             lang_key: &str|
             -> Result<(), NativeError> {
                let row_y = list_top + content_y - scroll;
                if row_y < list_top || row_y + ROW_HEIGHT > list_bottom {
                    return Ok(());
                }
                let enabled = get_module_enabled(key.to_string());
                let hovered = mouse_x >= x1
                    && mouse_x <= x2
                    && mouse_y >= row_y
                    && mouse_y <= row_y + ROW_HEIGHT;
                let bg = if hovered { 0xB81E_2533 } else { 0x9913_1822 };
                let accent = if enabled { 0xFF22_C55E } else { 0xFF64_748B };

                batch.fill(x1, row_y, left_tile_x2, row_y + ROW_HEIGHT, bg);
                batch.fill(x1, row_y, x1 + 2, row_y + ROW_HEIGHT, accent);
                batch.fill(
                    x1 + 2,
                    row_y + ROW_HEIGHT - 1,
                    left_tile_x2,
                    row_y + ROW_HEIGHT,
                    0x3333_4155,
                );

                let label = gui.translatable(env, lang_key)?;
                let label_color = if enabled { 0xFFF1_F5F9 } else { 0xFF94_A3B8 };
                batch.text_left(&label, x1 + 10, row_y + 8, label_color);
                Ok(())
            };

            for (i, &(key, lang_key, _)) in CORE_BUTTONS.iter().enumerate() {
                draw_tile(
                    &mut env,
                    &mut batch,
                    core_start_y + (i as i32) * ROW_STRIDE,
                    key,
                    lang_key,
                )?;
            }
            for (i, &(key, lang_key, _)) in MODULE_BUTTONS.iter().enumerate() {
                draw_tile(
                    &mut env,
                    &mut batch,
                    mod_start_y + (i as i32) * ROW_STRIDE,
                    key,
                    lang_key,
                )?;
            }

            // --- Slim Scrollbar (only when content overflows viewport) ---
            if max_scroll > 0 && view_h > 16 {
                let sb_x1 = x2 + 6;
                let sb_x2 = sb_x1 + 3;
                batch.fill(sb_x1, list_top, sb_x2, list_bottom, 0x551E_293B);
                let thumb_h = ((view_h * view_h) / total_h.max(1)).clamp(20, view_h);
                let thumb_y = list_top + ((view_h - thumb_h) * scroll) / max_scroll.max(1);
                batch.fill(sb_x1, thumb_y, sb_x2, thumb_y + thumb_h, 0xCCF9_7316);
            }

            // --- Fixed Footer Divider ---
            let footer_top = height - FOOTER_HEIGHT;
            batch.fill(0, footer_top, width, footer_top + 1, 0x8833_4155);

            batch.flush(&mut env, graphics)?;
            Ok(())
        })
    })
}

static HUD_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct HudRenderCache {
    gui_kind: i32,
    last_refresh: std::time::Instant,
    font: GlobalRef,
    header: GlobalRef,
    rows: Vec<GlobalRef>,
}

static HUD_CACHE: OnceLock<Mutex<Option<HudRenderCache>>> = OnceLock::new();

fn hud_cache() -> &'static Mutex<Option<HudRenderCache>> {
    HUD_CACHE.get_or_init(|| Mutex::new(None))
}

fn build_hud_cache(
    env: &mut JNIEnv<'_>,
    gui: &GuiMapping,
    gui_kind: i32,
) -> Result<Option<HudRenderCache>, NativeError> {
    let font_local = gui.client_font(env)?;
    if font_local.is_null() {
        return Ok(None);
    }
    let font = env.new_global_ref(&font_local)?;

    let ver_str = versions::active_version()
        .map(|v| v.version.raw.as_str())
        .unwrap_or("MC");
    let ver_obj: JObject<'_> = env.new_string(ver_str)?.into();
    let total_obj: JObject<'_> = env
        .new_string(stats::format_compact(stats::total_native_calls()))?
        .into();
    let hdr_local = gui.translatable_args(env, "crema.hud.title", &[&ver_obj, &total_obj])?;
    let header = env.new_global_ref(&hdr_local)?;

    let mut rows = Vec::with_capacity(5);
    let bs_ent: JObject<'_> = env.new_string(stats::format_bitstorage_entries())?.into();
    let bs_calls: JObject<'_> = env
        .new_string(stats::format_compact(stats::bitstorage_calls()))?
        .into();
    let r0 = gui.translatable_args(env, "crema.hud.row.bitstorage", &[&bs_ent, &bs_calls])?;
    rows.push(env.new_global_ref(&r0)?);

    let row_specs: [(&str, i64); 4] = [
        ("crema.hud.row.noise", stats::noise_calls()),
        ("crema.hud.row.lighting", stats::lighting_calls()),
        ("crema.hud.row.compression", stats::compression_calls()),
        ("crema.hud.row.meshing", stats::meshing_calls()),
    ];
    for (key, count) in row_specs {
        let val: JObject<'_> = env.new_string(stats::format_compact(count))?.into();
        let line = gui.translatable_args(env, key, &[&val])?;
        rows.push(env.new_global_ref(&line)?);
    }

    Ok(Some(HudRenderCache {
        gui_kind,
        last_refresh: std::time::Instant::now(),
        font,
        header,
        rows,
    }))
}

#[mocha_bind("io/github/h2sxxa/crema/config/CremaHudOverlay")]
trait HudOverlayFields {
    #[field("font", setter)]
    fn set_font(val: crate::bindings::mc_gui::MojmapFont);
    #[field("hdr", setter)]
    fn set_hdr(val: crate::bindings::mc_gui::MojmapComponent);
    #[field("r0", setter)]
    fn set_r0(val: crate::bindings::mc_gui::MojmapComponent);
    #[field("r1", setter)]
    fn set_r1(val: crate::bindings::mc_gui::MojmapComponent);
    #[field("r2", setter)]
    fn set_r2(val: crate::bindings::mc_gui::MojmapComponent);
    #[field("r3", setter)]
    fn set_r3(val: crate::bindings::mc_gui::MojmapComponent);
    #[field("r4", setter)]
    fn set_r4(val: crate::bindings::mc_gui::MojmapComponent);
}

/// Refreshes the static fields of `io.github.h2sxxa.crema.config.CremaHudOverlay` for the
/// zero-JNI-per-frame JVM HUD overlay, invoked at most once per second (1 Hz).
#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
pub fn refresh_hud_state_object(ctx: &mut NativeContext, gui_kind: i32) -> Result<(), NativeError> {
    let gui = GuiMapping::by_kind(gui_kind);
    let mut env = ctx.env()?;

    let font = gui.client_font(&mut env)?;
    if font.is_null() {
        return Ok(());
    }

    if !HUD_LOGGED.swap(true, Ordering::Relaxed) {
        eprintln!("[crema] zero-JNI JVM HUD overlay active (gui_kind={gui_kind})");
    }

    let ver_str = versions::active_version()
        .map(|v| v.version.raw.as_str())
        .unwrap_or("MC");
    let ver_obj: JObject<'_> = env.new_string(ver_str)?.into();
    let total_obj: JObject<'_> = env
        .new_string(stats::format_compact(stats::total_native_calls()))?
        .into();
    let header = gui.translatable_args(&mut env, "crema.hud.title", &[&ver_obj, &total_obj])?;
    HudOverlayFields::set_hdr(&mut env, &header)?;

    let bs_ent: JObject<'_> = env.new_string(stats::format_bitstorage_entries())?.into();
    let bs_calls: JObject<'_> = env
        .new_string(stats::format_compact(stats::bitstorage_calls()))?
        .into();
    let r0 = gui.translatable_args(&mut env, "crema.hud.row.bitstorage", &[&bs_ent, &bs_calls])?;
    HudOverlayFields::set_r0(&mut env, &r0)?;

    fn fmt_row<'a>(
        env: &mut JNIEnv<'a>,
        gui: &GuiMapping,
        key: &str,
        count: i64,
    ) -> Result<JObject<'a>, NativeError> {
        let val: JObject<'_> = env.new_string(stats::format_compact(count))?.into();
        gui.translatable_args(env, key, &[&val])
    }
    let r1 = fmt_row(&mut env, gui, "crema.hud.row.noise", stats::noise_calls())?;
    HudOverlayFields::set_r1(&mut env, &r1)?;
    let r2 = fmt_row(
        &mut env,
        gui,
        "crema.hud.row.lighting",
        stats::lighting_calls(),
    )?;
    HudOverlayFields::set_r2(&mut env, &r2)?;
    let r3 = fmt_row(
        &mut env,
        gui,
        "crema.hud.row.compression",
        stats::compression_calls(),
    )?;
    HudOverlayFields::set_r3(&mut env, &r3)?;
    let r4 = fmt_row(
        &mut env,
        gui,
        "crema.hud.row.meshing",
        stats::meshing_calls(),
    )?;
    HudOverlayFields::set_r4(&mut env, &r4)?;

    // Publish `font` last so `CremaHudOverlay` never sees null lines when `font != null`.
    HudOverlayFields::set_font(&mut env, &font)?;
    Ok(())
}

/// Renders the compact vertical live performance HUD card in the top-left corner.
///
/// Disabled by default (`hud_overlay_enabled = false`). Text `Component`s and `Font`
/// are cached as `GlobalRef`s and refreshed once per second (1 Hz) so steady-state
/// rendering performs zero Java `String` / `Component` allocations per frame.
#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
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

        if !HUD_LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!("[crema] HUD overlay rendering active (gui_kind={gui_kind})");
        }

        let mut guard = match hud_cache().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let needs_refresh = match guard.as_ref() {
            Some(c) => {
                c.gui_kind != gui_kind
                    || c.last_refresh.elapsed() >= std::time::Duration::from_secs(1)
            }
            None => true,
        };
        if needs_refresh {
            *guard = build_hud_cache(&mut env, gui, gui_kind)?;
        }
        let Some(cache) = guard.as_ref() else {
            return Ok(());
        };

        let (x1, y1, x2, y2) = (6, 6, 138, 88);
        gui.fill_rect(&mut env, graphics, x1, y1, x2, y2, 0xC410_131A)?;
        gui.fill_rect(&mut env, graphics, x1, y1, x1 + 2, y2, 0xFFF9_7316)?;

        let font = cache.font.as_obj();
        gui.draw_left_text(
            &mut env,
            graphics,
            font,
            cache.header.as_obj(),
            x1 + 6,
            y1 + 4,
            0xFFFF_FFFF,
        )?;
        for (idx, line) in cache.rows.iter().enumerate() {
            let ry = y1 + 19 + (idx as i32) * 10;
            gui.draw_left_text(
                &mut env,
                graphics,
                font,
                line.as_obj(),
                x1 + 6,
                ry,
                0xFFCB_D5E1,
            )?;
        }

        Ok(())
    });
    if let Err(err) = res {
        eprintln!("[crema] HUD overlay error: {}", err.message());
    }
    Ok(())
}

#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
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
    SCROLL_OFFSET.store(0, Ordering::Relaxed);
    let parent = active_parent_slot().lock().ok().and_then(|mut s| s.take());
    gui.close_to_parent(&mut env, parent.as_ref())
}

#[mocha_native(class = CONFIG_SCREEN_BRIDGE)]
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
        Some(ButtonAction::ToggleModule { key, gui_kind }) => {
            let gui = GuiMapping::by_kind(gui_kind);
            let next = !get_module_enabled(key.to_string());
            set_module_enabled(key.to_string(), next);
            let text = state_badge_text(&mut env, gui, key)?;
            gui.set_button_message(&mut env, &button, &text)?;
        }
        Some(ButtonAction::ResetDefaults { gui_kind }) => {
            let gui = GuiMapping::by_kind(gui_kind);
            reset_config();
            if let Ok(list) = toggle_buttons().lock() {
                for entry in list.iter() {
                    let text = state_badge_text(&mut env, gui, entry.key)?;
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

    let _ = (
        CremaConfig::master_enabled(),
        GUI_FABRIC_121,
        GUI_MOJMAP_121,
        GUI_MC26,
    );
    Ok(JvmObject::null())
}

pub fn try_create_in_game_screen<'local>(
    env: &mut JNIEnv<'local>,
    parent: &JObject<'_>,
) -> Option<JObject<'local>> {
    MC26_GUI
        .try_instantiate_screen(env, parent)
        .or_else(|| FABRIC_GUI.try_instantiate_screen(env, parent))
        .or_else(|| MOJMAP_GUI.try_instantiate_screen(env, parent))
}
