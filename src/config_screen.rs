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
use crate::config::{CremaConfig, get_module_enabled, reset_config, set_module_enabled};
use crate::package::*;
use crate::{stats, versions};

mod batch;
mod layout;
mod m3;
mod motion;
mod view;

use layout::{
    CATEGORIES, ConfigItem, Layout, NAV_ITEM_HEIGHT, NAV_ITEM_STRIDE, ROW_CARD_HEIGHT, ROW_STRIDE,
    compute_layout, content_height,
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
// Screen state, scroll tracking & button click dispatch
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ButtonAction {
    ToggleModule {
        key: &'static str,
        anim_id: usize,
        gui_kind: i32,
    },
    SelectCategory {
        category: i32,
    },
    ResetDefaults {
        gui_kind: i32,
    },
    Done {
        gui_kind: i32,
    },
}

struct ToggleButtonRef {
    button: GlobalRef,
    key: &'static str,
    category: i32,
    content_y: i32,
}

static ACTIVE_PARENT: OnceLock<Mutex<Option<GlobalRef>>> = OnceLock::new();
static BUTTON_ACTIONS: OnceLock<Mutex<HashMap<i32, ButtonAction>>> = OnceLock::new();
static TOGGLE_BUTTONS: OnceLock<Mutex<Vec<ToggleButtonRef>>> = OnceLock::new();
static SCROLL_TARGET: AtomicI32 = AtomicI32::new(0);
static MAX_SCROLL: AtomicI32 = AtomicI32::new(0);
static ACTIVE_CATEGORY: AtomicI32 = AtomicI32::new(0);

fn active_parent_slot() -> &'static Mutex<Option<GlobalRef>> {
    ACTIVE_PARENT.get_or_init(|| Mutex::new(None))
}

fn action_map() -> &'static Mutex<HashMap<i32, ButtonAction>> {
    BUTTON_ACTIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn toggle_buttons() -> &'static Mutex<Vec<ToggleButtonRef>> {
    TOGGLE_BUTTONS.get_or_init(|| Mutex::new(Vec::new()))
}

fn active_category() -> i32 {
    ACTIVE_CATEGORY
        .load(Ordering::Relaxed)
        .clamp(0, CATEGORIES.len() as i32 - 1)
}

fn update_max_scroll(layout: &Layout, items: &[ConfigItem]) -> i32 {
    let view_h = layout.list_bottom - layout.list_top;
    let max_scroll = (content_height(items) - view_h).max(0);
    MAX_SCROLL.store(max_scroll, Ordering::Relaxed);
    let target = SCROLL_TARGET.load(Ordering::Relaxed);
    if target > max_scroll {
        SCROLL_TARGET.store(max_scroll, Ordering::Relaxed);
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
    tile_meta: Option<(&'static str, i32, i32)>,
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
    if let Some((key, category, content_y)) = spec.tile_meta {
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
    Ok(())
}

fn sync_scrolled_buttons(env: &mut JNIEnv<'_>, gui: &GuiMapping, layout: &Layout, scroll: i32) {
    let active = active_category();
    if let Ok(list) = toggle_buttons().lock() {
        for entry in list.iter() {
            let row_y = layout.list_top + entry.content_y - scroll;
            let visible = entry.category == active
                && row_y >= layout.list_top
                && row_y + ROW_CARD_HEIGHT <= layout.list_bottom;
            let _ = gui.set_widget_y_and_visible(env, entry.button.as_obj(), row_y, visible);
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
    SCROLL_TARGET.store(0, Ordering::Relaxed);
    ACTIVE_CATEGORY.store(0, Ordering::Relaxed);

    screen_obj.with_jobject(|screen| {
        gui.call_super_init(&mut env, screen)?;

        let (width, height) = gui.screen_dimensions(&mut env, screen)?;
        let layout = compute_layout(width, height);
        update_max_scroll(&layout, CATEGORIES[0].items);

        {
            let mut motion_state = motion::lock();
            motion_state.reset((layout.nav_y + NAV_ITEM_HEIGHT / 2) as f32);
            for category in CATEGORIES {
                for item in category.items {
                    motion_state
                        .snap_switch(item.anim_id, get_module_enabled(item.key.to_string()));
                }
            }
        }

        let press_proxy =
            jdk::new_proxy_instance(&mut env, gui.button_press_iface, BUTTON_PROXY_HANDLER)?;

        for (i, category) in CATEGORIES.iter().enumerate() {
            let label = gui.translatable(&mut env, category.title_key)?;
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
                    action: ButtonAction::SelectCategory { category: i as i32 },
                    tile_meta: None,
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
                        tile_meta: Some((item.key, category_idx as i32, content_y)),
                    },
                )?;
            }
        }

        sync_scrolled_buttons(&mut env, gui, &layout, 0);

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
                rect: layout.done_rect,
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
            let layout = compute_layout(width, height);
            let active = active_category();
            let category = &CATEGORIES[active as usize];
            let items = category.items;
            let max_scroll = update_max_scroll(&layout, items);

            let scroll_target = SCROLL_TARGET.load(Ordering::Relaxed).clamp(0, max_scroll);
            SCROLL_TARGET.store(scroll_target, Ordering::Relaxed);

            let mut motion_state = motion::lock();
            let scroll_px = view::prepare(
                &mut motion_state,
                &layout,
                active,
                items,
                mouse_x,
                mouse_y,
                scroll_target as f32,
                max_scroll,
            );

            sync_scrolled_buttons(&mut env, gui, &layout, scroll_px);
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
                category_title_key: category.title_key,
                max_scroll,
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
    SCROLL_TARGET.store(0, Ordering::Relaxed);
    ACTIVE_CATEGORY.store(0, Ordering::Relaxed);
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
        Some(ButtonAction::SelectCategory { category }) => {
            ACTIVE_CATEGORY.store(category, Ordering::Relaxed);
            SCROLL_TARGET.store(0, Ordering::Relaxed);
            motion::press_nav(category);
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
