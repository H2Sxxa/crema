//! Declarative native in-game Minecraft Config Screens (Fabric Intermediary &
//! NeoForge / MC 26.x Mojmap).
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
    Array, JvmObject, NativeContext, NativeError, mocha_class, mocha_class_impl, mocha_native,
};

use crate::bindings::jdk::{self, JInvocationHandler, JMethod};
use crate::bindings::mc_gui::{
    FABRIC_GUI, FabricDrawContext, FabricScreen, FabricText, GUI_FABRIC_121, GUI_MC26,
    GUI_MOJMAP_121, GuiMapping, MC26_GUI, MOJMAP_GUI, Mc26GuiGraphicsExtractor, MojmapComponent,
    MojmapGuiGraphics, MojmapScreen, UiRect,
};
use crate::config::{
    CremaConfig, get_module_enabled, reset_config, set_module_enabled, set_ui_theme_dark,
};
use crate::package::*;
use crate::{stats, versions};

mod batch;
mod layout;
mod m3;
mod motion;
mod view;

use layout::{
    CATEGORIES, DIAGNOSTICS_PAGE, Layout, NAV_COUNT, NAV_ITEM_HEIGHT, NAV_ITEM_STRIDE,
    ROW_CARD_HEIGHT, ROW_STRIDE, compute_layout, content_height, nav_title_key, sidebar_max_scroll,
};

const BUTTON_PROXY_HANDLER: &str = pkg!("config/CremaButtonPressHandler");
const CONFIG_SCREEN_BRIDGE: &str = pkg!("config/CremaConfigScreenBridge");
const SCROLL_STEP_PX: i32 = 28;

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
        mouse_x: f64,
        mouse_y: f64,
        _scroll_x: f64,
        scroll_y: f64,
    ) -> bool {
        crate::config_screen::on_screen_scroll(mouse_x, mouse_y, scroll_y)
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
        mouse_x: f64,
        mouse_y: f64,
        _scroll_x: f64,
        scroll_y: f64,
    ) -> bool {
        crate::config_screen::on_screen_scroll(mouse_x, mouse_y, scroll_y)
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
        mouse_x: f64,
        mouse_y: f64,
        _scroll_x: f64,
        scroll_y: f64,
    ) -> bool {
        crate::config_screen::on_screen_scroll(mouse_x, mouse_y, scroll_y)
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
// Screen state, scroll tracking & button click dispatch
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ButtonAction {
    ToggleModule {
        key: &'static str,
        anim_id: usize,
        gui_kind: i32,
    },
    SelectPage {
        page: i32,
    },
    ResetDefaults {
        gui_kind: i32,
    },
    Done {
        gui_kind: i32,
    },
    ToggleTheme,
}

struct ToggleButtonRef {
    button: GlobalRef,
    key: &'static str,
    category: i32,
    content_y: i32,
}

struct NavButtonRef {
    button: GlobalRef,
    index: i32,
}

static ACTIVE_PARENT: OnceLock<Mutex<Option<GlobalRef>>> = OnceLock::new();
static BUTTON_ACTIONS: OnceLock<Mutex<HashMap<i32, ButtonAction>>> = OnceLock::new();
static TOGGLE_BUTTONS: OnceLock<Mutex<Vec<ToggleButtonRef>>> = OnceLock::new();
static NAV_BUTTONS: OnceLock<Mutex<Vec<NavButtonRef>>> = OnceLock::new();
static RESET_BUTTON: OnceLock<Mutex<Option<GlobalRef>>> = OnceLock::new();
static SCROLL_TARGET: AtomicI32 = AtomicI32::new(0);
static MAX_SCROLL: AtomicI32 = AtomicI32::new(0);
static SIDEBAR_SCROLL_TARGET: AtomicI32 = AtomicI32::new(0);
static SIDEBAR_MAX_SCROLL: AtomicI32 = AtomicI32::new(0);
static SIDEBAR_WIDTH: AtomicI32 = AtomicI32::new(0);
static ACTIVE_PAGE: AtomicI32 = AtomicI32::new(0);

fn active_parent_slot() -> &'static Mutex<Option<GlobalRef>> {
    ACTIVE_PARENT.get_or_init(|| Mutex::new(None))
}

fn action_map() -> &'static Mutex<HashMap<i32, ButtonAction>> {
    BUTTON_ACTIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn toggle_buttons() -> &'static Mutex<Vec<ToggleButtonRef>> {
    TOGGLE_BUTTONS.get_or_init(|| Mutex::new(Vec::new()))
}

fn nav_buttons() -> &'static Mutex<Vec<NavButtonRef>> {
    NAV_BUTTONS.get_or_init(|| Mutex::new(Vec::new()))
}

fn reset_button_slot() -> &'static Mutex<Option<GlobalRef>> {
    RESET_BUTTON.get_or_init(|| Mutex::new(None))
}

fn active_page() -> i32 {
    ACTIVE_PAGE
        .load(Ordering::Relaxed)
        .clamp(0, DIAGNOSTICS_PAGE)
}

fn update_max_scroll(layout: &Layout, content_h: i32) -> i32 {
    let view_h = layout.list_bottom - layout.list_top;
    let max_scroll = (content_h - view_h).max(0);
    MAX_SCROLL.store(max_scroll, Ordering::Relaxed);
    let target = SCROLL_TARGET.load(Ordering::Relaxed);
    if target > max_scroll {
        SCROLL_TARGET.store(max_scroll, Ordering::Relaxed);
    }
    max_scroll
}

fn update_sidebar_scroll(layout: &Layout) -> i32 {
    let max_scroll = sidebar_max_scroll(layout);
    SIDEBAR_MAX_SCROLL.store(max_scroll, Ordering::Relaxed);
    let target = SIDEBAR_SCROLL_TARGET.load(Ordering::Relaxed);
    if target > max_scroll {
        SIDEBAR_SCROLL_TARGET.store(max_scroll, Ordering::Relaxed);
    }
    max_scroll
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

fn text_obj<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
    value: &str,
) -> Result<JObject<'local>, NativeError> {
    gui.literal(env, value)
}

pub(crate) fn diagnostics_sections<'local>(
    env: &mut JNIEnv<'local>,
    gui: &GuiMapping,
) -> Result<Vec<(&'static str, Vec<(JObject<'local>, JObject<'local>)>)>, NativeError> {
    let (mc_ver, profile, mapping) = match versions::active_version() {
        Some(info) => (
            info.version.raw.as_str(),
            info.profile_id,
            info.mapping.as_str(),
        ),
        None => ("unknown", "generic", "auto"),
    };

    let environment = vec![
        (
            gui.translatable(env, "crema.config.diagnostics.mc_version")?,
            text_obj(env, gui, mc_ver)?,
        ),
        (
            gui.translatable(env, "crema.config.diagnostics.profile")?,
            text_obj(env, gui, profile)?,
        ),
        (
            gui.translatable(env, "crema.config.diagnostics.mapping")?,
            text_obj(env, gui, mapping)?,
        ),
    ];

    let counters = [
        (
            "crema.config.diagnostics.total",
            stats::format_compact(stats::total_native_calls()),
        ),
        (
            "crema.config.diagnostics.noise",
            stats::format_compact(stats::noise_calls()),
        ),
        (
            "crema.config.diagnostics.lighting",
            stats::format_compact(stats::lighting_calls()),
        ),
        (
            "crema.config.diagnostics.compression",
            stats::format_compact(stats::compression_calls()),
        ),
        (
            "crema.config.diagnostics.bitstorage",
            stats::format_compact(stats::bitstorage_calls()),
        ),
        (
            "crema.config.diagnostics.meshing",
            stats::format_compact(stats::meshing_calls()),
        ),
    ];
    let mut calls = Vec::with_capacity(counters.len());
    for (label_key, value) in counters {
        calls.push((
            gui.translatable(env, label_key)?,
            text_obj(env, gui, &value)?,
        ));
    }

    Ok(vec![
        ("crema.config.diagnostics.environment", environment),
        ("crema.config.diagnostics.calls", calls),
    ])
}

enum ButtonMeta {
    None,
    Reset,
    Nav {
        index: i32,
    },
    Card {
        key: &'static str,
        category: i32,
        content_y: i32,
    },
}

struct ButtonSpec<'a> {
    text: &'a JObject<'a>,
    tooltip_key: Option<&'static str>,
    rect: UiRect,
    action: ButtonAction,
    meta: ButtonMeta,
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
    match spec.meta {
        ButtonMeta::None => {}
        ButtonMeta::Reset => {
            let global = env.new_global_ref(&button)?;
            if let Ok(mut slot) = reset_button_slot().lock() {
                *slot = Some(global);
            }
        }
        ButtonMeta::Nav { index } => {
            let global = env.new_global_ref(&button)?;
            if let Ok(mut list) = nav_buttons().lock() {
                list.push(NavButtonRef {
                    button: global,
                    index,
                });
            }
        }
        ButtonMeta::Card {
            key,
            category,
            content_y,
        } => {
            let global = env.new_global_ref(&button)?;
            if let Ok(mut list) = toggle_buttons().lock() {
                list.push(ToggleButtonRef {
                    button: global,
                    key,
                    category,
                    content_y,
                });
            }
        }
    }
    Ok(())
}

fn visible_span(y: i32, height: i32, top: i32, bottom: i32) -> Option<(i32, i32)> {
    let clipped_top = y.max(top);
    let clipped_bottom = (y + height).min(bottom);
    (clipped_bottom > clipped_top).then_some((clipped_top, clipped_bottom - clipped_top))
}

fn sync_scrolled_buttons(env: &mut JNIEnv<'_>, gui: &GuiMapping, layout: &Layout, scroll: i32) {
    let active = active_page();
    if let Ok(list) = toggle_buttons().lock() {
        for entry in list.iter() {
            let row_y = layout.list_top + entry.content_y - scroll;
            let span = (entry.category == active)
                .then(|| visible_span(row_y, ROW_CARD_HEIGHT, layout.list_top, layout.list_bottom))
                .flatten();
            let (y, height, visible) = match span {
                Some((y, height)) => (y, height, true),
                None => (row_y, 1, false),
            };
            let _ = gui.set_widget_bounds_and_visible(
                env,
                entry.button.as_obj(),
                y,
                height,
                visible,
            );
        }
    }
}

fn sync_reset_button(
    env: &mut JNIEnv<'_>,
    gui: &GuiMapping,
    layout: &Layout,
    visible: bool,
) {
    if let Ok(slot) = reset_button_slot().lock()
        && let Some(button) = slot.as_ref()
    {
        let _ = gui.set_widget_bounds_and_visible(
            env,
            button.as_obj(),
            layout.reset_rect.y,
            layout.reset_rect.h,
            visible,
        );
    }
}

fn sync_nav_buttons(env: &mut JNIEnv<'_>, gui: &GuiMapping, layout: &Layout, scroll: i32) {
    if let Ok(list) = nav_buttons().lock() {
        for entry in list.iter() {
            let item_y = layout.nav_y + entry.index * NAV_ITEM_STRIDE - scroll;
            let (y, height, visible) =
                match visible_span(item_y, NAV_ITEM_HEIGHT, layout.nav_y, layout.nav_bottom) {
                    Some((y, height)) => (y, height, true),
                    None => (item_y, 1, false),
                };
            let _ = gui.set_widget_bounds_and_visible(
                env,
                entry.button.as_obj(),
                y,
                height,
                visible,
            );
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
pub fn on_screen_scroll(mouse_x: f64, _mouse_y: f64, scroll_y: f64) -> bool {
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

    let sidebar_w = SIDEBAR_WIDTH.load(Ordering::Relaxed);
    let sidebar_max = SIDEBAR_MAX_SCROLL.load(Ordering::Relaxed);
    if sidebar_max > 0 && mouse_x < sidebar_w as f64 {
        let cur = SIDEBAR_SCROLL_TARGET.load(Ordering::Relaxed);
        let next = (cur + delta).clamp(0, sidebar_max);
        SIDEBAR_SCROLL_TARGET.store(next, Ordering::Relaxed);
        return true;
    }

    let max_scroll = MAX_SCROLL.load(Ordering::Relaxed);
    if max_scroll <= 0 {
        return false;
    }
    let cur = SCROLL_TARGET.load(Ordering::Relaxed);
    let mut next = (cur + delta).clamp(0, max_scroll);
    if next >= max_scroll - 2 {
        next = max_scroll;
    } else if next <= 2 {
        next = 0;
    }
    SCROLL_TARGET.store(next, Ordering::Relaxed);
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
    if let Ok(mut list) = nav_buttons().lock() {
        list.clear();
    }
    if let Ok(mut slot) = reset_button_slot().lock() {
        *slot = None;
    }
    SCROLL_TARGET.store(0, Ordering::Relaxed);
    SIDEBAR_SCROLL_TARGET.store(0, Ordering::Relaxed);
    SIDEBAR_MAX_SCROLL.store(0, Ordering::Relaxed);
    ACTIVE_PAGE.store(0, Ordering::Relaxed);

    screen_obj.with_jobject(|screen| {
        gui.call_super_init(&mut env, screen)?;

        let (width, height) = gui.screen_dimensions(&mut env, screen)?;
        let layout = compute_layout(width, height);
        SIDEBAR_WIDTH.store(layout.sidebar.w, Ordering::Relaxed);
        update_sidebar_scroll(&layout);
        update_max_scroll(&layout, content_height(CATEGORIES[0].items));

        {
            let mut motion_state = motion::lock();
            motion_state.reset((layout.nav_y + NAV_ITEM_HEIGHT / 2) as f32);
            motion_state
                .theme_pos
                .snap(if CremaConfig::ui_dark_enabled() {
                    0.0
                } else {
                    1.0
                });
            for category in CATEGORIES {
                for item in category.items {
                    motion_state
                        .snap_switch(item.anim_id, get_module_enabled(item.key.to_string()));
                }
            }
        }

        let press_proxy =
            jdk::new_proxy_instance(&mut env, gui.button_press_iface, BUTTON_PROXY_HANDLER)?;

        // Register pinned controls first so clipped cards or nav items can
        // never steal clicks from the footer and theme toggle.
        let reset_text = gui.translatable(&mut env, "crema.config.reset")?;
        register_button(
            &mut env,
            gui,
            screen,
            &press_proxy,
            ButtonSpec {
                text: &reset_text,
                tooltip_key: Some("crema.config.tooltip.reset"),
                rect: layout.reset_rect,
                action: ButtonAction::ResetDefaults { gui_kind },
                meta: ButtonMeta::Reset,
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
                rect: layout.done_rect,
                action: ButtonAction::Done { gui_kind },
                meta: ButtonMeta::None,
            },
        )?;
        let theme_text = gui.translatable(&mut env, "crema.config.theme")?;
        register_button(
            &mut env,
            gui,
            screen,
            &press_proxy,
            ButtonSpec {
                text: &theme_text,
                tooltip_key: Some("crema.config.tooltip.theme"),
                rect: layout.theme_rect,
                action: ButtonAction::ToggleTheme,
                meta: ButtonMeta::None,
            },
        )?;

        for i in 0..NAV_COUNT {
            let label = gui.translatable(&mut env, nav_title_key(i))?;
            register_button(
                &mut env,
                gui,
                screen,
                &press_proxy,
                ButtonSpec {
                    text: &label,
                    tooltip_key: None,
                    rect: UiRect::new(
                        layout.nav_x,
                        layout.nav_y + (i as i32) * NAV_ITEM_STRIDE,
                        layout.nav_w,
                        NAV_ITEM_HEIGHT,
                    ),
                    action: ButtonAction::SelectPage { page: i as i32 },
                    meta: ButtonMeta::Nav { index: i as i32 },
                },
            )?;
        }

        for (category_idx, category) in CATEGORIES.iter().enumerate() {
            for (item_idx, item) in category.items.iter().enumerate() {
                let content_y = (item_idx as i32) * ROW_STRIDE;
                let row_y = layout.list_top + content_y;
                let text = state_badge_text(&mut env, gui, item.key)?;
                register_button(
                    &mut env,
                    gui,
                    screen,
                    &press_proxy,
                    ButtonSpec {
                        text: &text,
                        tooltip_key: Some(item.tooltip_key),
                        rect: UiRect::new(layout.row_x, row_y, layout.row_w, ROW_CARD_HEIGHT),
                        action: ButtonAction::ToggleModule {
                            key: item.key,
                            anim_id: item.anim_id,
                            gui_kind,
                        },
                        meta: ButtonMeta::Card {
                            key: item.key,
                            category: category_idx as i32,
                            content_y,
                        },
                    },
                )?;
            }
        }

        sync_scrolled_buttons(&mut env, gui, &layout, 0);
        sync_nav_buttons(&mut env, gui, &layout, 0);
        sync_reset_button(&mut env, gui, &layout, true);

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
            let layout = compute_layout(width, height);
            SIDEBAR_WIDTH.store(layout.sidebar.w, Ordering::Relaxed);
            let sidebar_max = update_sidebar_scroll(&layout);
            let active = active_page();
            let diagnostics = active == DIAGNOSTICS_PAGE;
            let (items, category_title_key) = if diagnostics {
                (&[][..], "crema.config.diagnostics.title")
            } else {
                let category = &CATEGORIES[active as usize];
                (category.items, category.title_key)
            };
            let content_h = if diagnostics {
                view::diagnostics_content_height()
            } else {
                content_height(items)
            };
            let max_scroll = update_max_scroll(&layout, content_h);

            let scroll_target = SCROLL_TARGET.load(Ordering::Relaxed).clamp(0, max_scroll);
            SCROLL_TARGET.store(scroll_target, Ordering::Relaxed);
            let sidebar_target = SIDEBAR_SCROLL_TARGET
                .load(Ordering::Relaxed)
                .clamp(0, sidebar_max);
            SIDEBAR_SCROLL_TARGET.store(sidebar_target, Ordering::Relaxed);

            let mut motion_state = motion::lock();
            let (scroll_px, sidebar_scroll_px) = view::prepare(
                &mut motion_state,
                &layout,
                active,
                items,
                mouse_x,
                mouse_y,
                scroll_target as f32,
                max_scroll,
                sidebar_target as f32,
                sidebar_max,
                CremaConfig::ui_dark_enabled(),
            );

            sync_scrolled_buttons(&mut env, gui, &layout, scroll_px);
            sync_nav_buttons(&mut env, gui, &layout, sidebar_scroll_px);
            sync_reset_button(&mut env, gui, &layout, !diagnostics);
            gui.call_super_render(&mut env, screen, graphics, mouse_x, mouse_y, delta)?;

            let font = gui.screen_font(&mut env, screen)?;
            if font.is_null() {
                return Ok::<_, NativeError>(());
            }

            let frame = view::ViewFrame {
                gui: &gui,
                gui_kind,
                width,
                height,
                layout: &layout,
                active,
                items,
                category_title_key,
                max_scroll,
                sidebar_max_scroll: sidebar_max,
                diagnostics,
                content_height: content_h,
            };
            view::draw(&mut env, font, graphics, &frame, &motion_state)?;
            Ok(())
        })
    })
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
    if let Ok(mut list) = nav_buttons().lock() {
        list.clear();
    }
    if let Ok(mut slot) = reset_button_slot().lock() {
        *slot = None;
    }
    SCROLL_TARGET.store(0, Ordering::Relaxed);
    SIDEBAR_SCROLL_TARGET.store(0, Ordering::Relaxed);
    SIDEBAR_MAX_SCROLL.store(0, Ordering::Relaxed);
    SIDEBAR_WIDTH.store(0, Ordering::Relaxed);
    ACTIVE_PAGE.store(0, Ordering::Relaxed);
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
        Some(ButtonAction::ToggleModule {
            key,
            anim_id,
            gui_kind,
        }) => {
            let gui = GuiMapping::by_kind(gui_kind);
            let next = !get_module_enabled(key.to_string());
            set_module_enabled(key.to_string(), next);
            let text = state_badge_text(&mut env, gui, key)?;
            gui.set_button_message(&mut env, &button, &text)?;
            motion::press_card(anim_id);
        }
        Some(ButtonAction::SelectPage { page }) => {
            ACTIVE_PAGE.store(page, Ordering::Relaxed);
            SCROLL_TARGET.store(0, Ordering::Relaxed);
            motion::press_nav(page);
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
            motion::press_reset();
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
        Some(ButtonAction::ToggleTheme) => {
            set_ui_theme_dark(!CremaConfig::ui_dark_enabled());
            motion::press_theme();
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
