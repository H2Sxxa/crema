//! Animated split-pane rendering for the native config screen.

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;

use super::batch::GuiBatch;
use super::layout::{
    CATEGORIES, ConfigItem, Layout, NAV_ITEM_HEIGHT, NAV_ITEM_STRIDE, ROW_CARD_HEIGHT, ROW_STRIDE,
    content_height,
};
use super::m3;
use super::motion::{self, UiMotion};
use super::{env_text, state_badge_text, stats_text};
use crate::bindings::mc_gui::{GuiMapping, UiRect};
use crate::config::get_module_enabled;

const SCROLL_SPRING_STIFFNESS: f32 = 220.0;
const SCROLL_SPRING_DAMPING: f32 = 28.0;

pub(crate) struct ViewFrame<'a> {
    pub gui: &'a GuiMapping,
    pub gui_kind: i32,
    pub width: i32,
    pub height: i32,
    pub layout: &'a Layout,
    pub active: i32,
    pub items: &'a [ConfigItem],
    pub category_title_key: &'a str,
    pub max_scroll: i32,
}

pub(crate) fn prepare(
    motion_state: &mut UiMotion,
    layout: &Layout,
    active: i32,
    items: &[ConfigItem],
    mouse_x: i32,
    mouse_y: i32,
    scroll_target: f32,
    max_scroll: i32,
) -> i32 {
    let dt = motion_state.tick();
    if motion_state.last_category != active {
        motion_state.last_category = active;
        motion_state.category_time = 0.0;
    } else {
        motion_state.category_time += dt;
    }
    motion_state.reveal = (motion_state.reveal + dt / 0.35).min(1.0);
    motion_state.advance_press(dt);

    motion_state.scroll.set_target(scroll_target);
    motion_state
        .scroll
        .update(dt, SCROLL_SPRING_STIFFNESS, SCROLL_SPRING_DAMPING);
    if motion_state.scroll.value < 0.0 {
        motion_state.scroll.value = 0.0;
        motion_state.scroll.velocity = 0.0;
    } else if motion_state.scroll.value > max_scroll as f32 {
        motion_state.scroll.value = max_scroll as f32;
        motion_state.scroll.velocity = 0.0;
    }
    let scroll_px = motion_state.scroll.value.round() as i32;

    let nav_pill_target = (layout.nav_y + active * NAV_ITEM_STRIDE + NAV_ITEM_HEIGHT / 2) as f32;
    motion_state.nav_pill_y.set_target(nav_pill_target);
    motion_state.nav_pill_y.update(dt, 300.0, 28.0);

    for (i, _) in CATEGORIES.iter().enumerate() {
        let rect = UiRect::new(
            layout.nav_x,
            layout.nav_y + (i as i32) * NAV_ITEM_STRIDE,
            layout.nav_w,
            NAV_ITEM_HEIGHT,
        );
        let target = if m3::contains(rect, mouse_x, mouse_y) {
            1.0
        } else {
            0.0
        };
        motion_state.nav_hover[i].set_target(target);
        motion_state.nav_hover[i].update(dt, 320.0, 34.0);
    }

    for spring in &mut motion_state.item_hover {
        spring.set_target(0.0);
    }
    for category in CATEGORIES {
        for item in category.items {
            let target = if get_module_enabled(item.key.to_string()) {
                1.0
            } else {
                0.0
            };
            motion_state.switch_pos[item.anim_id].set_target(target);
        }
    }
    for (i, item) in items.iter().enumerate() {
        let slide = motion::slide_offset(motion_state.category_time, i as f32 * 0.035, 0.22, 14.0);
        let row_y = layout.list_top + (i as i32) * ROW_STRIDE - scroll_px;
        if row_y >= layout.list_top && row_y + ROW_CARD_HEIGHT <= layout.list_bottom {
            let rect = UiRect::new(layout.row_x + slide, row_y, layout.row_w, ROW_CARD_HEIGHT);
            if m3::contains(rect, mouse_x, mouse_y) {
                motion_state.item_hover[item.anim_id].set_target(1.0);
            }
        }
    }
    for spring in &mut motion_state.item_hover {
        spring.update(dt, 320.0, 34.0);
    }
    for spring in &mut motion_state.switch_pos {
        spring.update(dt, 420.0, 30.0);
    }

    let reset_target = if m3::contains(layout.reset_rect, mouse_x, mouse_y) {
        1.0
    } else {
        0.0
    };
    motion_state.reset_hover.set_target(reset_target);
    motion_state.reset_hover.update(dt, 320.0, 34.0);
    let done_target = if m3::contains(layout.done_rect, mouse_x, mouse_y) {
        1.0
    } else {
        0.0
    };
    motion_state.done_hover.set_target(done_target);
    motion_state.done_hover.update(dt, 320.0, 34.0);

    scroll_px
}

pub(crate) fn draw<'local>(
    env: &mut JNIEnv<'local>,
    font: JObject<'local>,
    graphics: &JObject<'_>,
    frame: &ViewFrame<'_>,
    motion_state: &UiMotion,
) -> Result<(), NativeError> {
    let gui = frame.gui;
    let layout = frame.layout;
    let mut batch = GuiBatch::new(frame.gui_kind, font);

    batch.fill(0, 0, frame.width, frame.height, m3::SURFACE);
    batch.fill(
        0,
        0,
        layout.sidebar.w,
        frame.height,
        m3::SURFACE_CONTAINER_LOW,
    );
    if layout.divider_x >= 0 {
        batch.fill(
            layout.divider_x,
            0,
            layout.divider_x + 1,
            frame.height,
            m3::OUTLINE_VARIANT,
        );
    }

    let nav_title = gui.translatable(env, "crema.config.nav.title")?;
    batch.text_left(&nav_title, layout.nav_x + 14, 20, m3::PRIMARY);
    let nav_subtitle = gui.translatable(env, "crema.config.nav.subtitle")?;
    batch.text_left(&nav_subtitle, layout.nav_x + 14, 36, m3::ON_SURFACE_VARIANT);
    batch.fill(
        layout.nav_x + 4,
        52,
        layout.nav_x + layout.nav_w - 4,
        53,
        m3::OUTLINE_VARIANT,
    );

    let nav_slide = |index: usize| -> i32 {
        let local = ((motion_state.reveal - index as f32 * 0.055) / 0.5).clamp(0.0, 1.0);
        ((1.0 - motion::ease_out_cubic(local)) * -12.0).round() as i32
    };

    for (i, _) in CATEGORIES.iter().enumerate() {
        if i as i32 == frame.active {
            continue;
        }
        let hover = motion_state.nav_hover[i].value.clamp(0.0, 1.0);
        if hover > 0.01 {
            let fill = m3::mix_color(m3::SURFACE_CONTAINER_LOW, m3::SURFACE_CONTAINER_HIGH, hover);
            m3::fill_rounded(
                &mut batch,
                layout.nav_x + nav_slide(i),
                layout.nav_y + (i as i32) * NAV_ITEM_STRIDE,
                layout.nav_w,
                NAV_ITEM_HEIGHT,
                m3::RADIUS,
                fill,
            );
        }
    }

    let active_hover = motion_state.nav_hover[frame.active as usize]
        .value
        .clamp(0.0, 1.0);
    let pill_fill = m3::mix_color(m3::SECONDARY_CONTAINER, m3::ON_SURFACE, active_hover * 0.08);
    let pill_center = motion_state.nav_pill_y.value.round() as i32;
    let pill_x = layout.nav_x + nav_slide(frame.active as usize);
    m3::fill_rounded(
        &mut batch,
        pill_x,
        pill_center - NAV_ITEM_HEIGHT / 2,
        layout.nav_w,
        NAV_ITEM_HEIGHT,
        m3::RADIUS,
        pill_fill,
    );

    for (i, nav_category) in CATEGORIES.iter().enumerate() {
        let slide = nav_slide(i);
        let x = layout.nav_x + slide;
        let y = layout.nav_y + (i as i32) * NAV_ITEM_STRIDE;
        let is_active = i as i32 == frame.active;
        let hover = motion_state.nav_hover[i].value.clamp(0.0, 1.0);
        let press = motion_state.nav_press(i);
        if press > 0.01 {
            m3::fill_rounded(
                &mut batch,
                x,
                y,
                layout.nav_w,
                NAV_ITEM_HEIGHT,
                m3::RADIUS,
                m3::with_alpha(m3::PRIMARY, press * 0.14),
            );
        }

        let icon_color = if is_active {
            m3::PRIMARY
        } else {
            m3::mix_color(m3::OUTLINE, m3::ON_SURFACE_VARIANT, hover)
        };
        m3::draw_nav_icon(
            &mut batch,
            i,
            x + 14,
            y + (NAV_ITEM_HEIGHT - 8) / 2,
            icon_color,
        );
        let label = gui.translatable(env, nav_category.title_key)?;
        let text_color = if is_active {
            m3::ON_SECONDARY_CONTAINER
        } else {
            m3::mix_color(m3::ON_SURFACE_VARIANT, m3::ON_SURFACE, hover)
        };
        batch.text_left(&label, x + 26, y + (NAV_ITEM_HEIGHT - 8) / 2, text_color);
    }

    let scroll_px = motion_state.scroll.value.round() as i32;
    for (i, item) in frame.items.iter().enumerate() {
        let row_y = layout.list_top + (i as i32) * ROW_STRIDE - scroll_px;
        if row_y >= layout.list_bottom || row_y + ROW_CARD_HEIGHT <= layout.list_top {
            continue;
        }
        let slide = motion::slide_offset(motion_state.category_time, i as f32 * 0.035, 0.22, 14.0);
        let rect = UiRect::new(layout.row_x + slide, row_y, layout.row_w, ROW_CARD_HEIGHT);
        let hover = motion_state.item_hover[item.anim_id].value.clamp(0.0, 1.0);
        let press = motion_state.card_press(item.anim_id);
        let enabled = get_module_enabled(item.key.to_string());

        let fill = m3::mix_color(m3::SURFACE_CONTAINER, m3::SURFACE_CONTAINER_HIGH, hover);
        m3::fill_rounded(&mut batch, rect.x, rect.y, rect.w, rect.h, m3::RADIUS, fill);
        if press > 0.01 {
            m3::fill_rounded(
                &mut batch,
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                m3::RADIUS,
                m3::with_alpha(m3::PRIMARY, press * 0.12),
            );
        }

        let label = gui.translatable(env, item.label_key)?;
        let label_color = if enabled {
            m3::ON_SURFACE
        } else {
            m3::mix_color(m3::ON_SURFACE_VARIANT, m3::ON_SURFACE, hover * 0.55)
        };
        batch.text_left(&label, rect.x + 14, rect.y + 5, label_color);
        let badge = state_badge_text(env, gui, item.key)?;
        let badge_color = if enabled {
            m3::PRIMARY
        } else {
            m3::mix_color(m3::OUTLINE, m3::ON_SURFACE_VARIANT, hover)
        };
        batch.text_left(&badge, rect.x + 14, rect.y + 21, badge_color);

        let switch_x = rect.x + rect.w - 14 - m3::SWITCH_W;
        let switch_y = rect.y + ROW_CARD_HEIGHT - 5 - m3::SWITCH_H;
        m3::draw_switch(
            &mut batch,
            switch_x,
            switch_y,
            motion_state.switch_pos[item.anim_id].value,
            hover,
        );
    }

    // Clip partially scrolled cards with opaque chrome bands; `fill` has no
    // cross-version scissor primitive, so repainting the header/footer edges
    // over them gives exact clipping without any mapping-specific binding.
    batch.fill(
        layout.sidebar.w,
        0,
        frame.width,
        layout.list_top,
        m3::SURFACE,
    );
    batch.fill(
        layout.sidebar.w,
        layout.list_bottom,
        frame.width,
        frame.height,
        m3::SURFACE,
    );

    let title_slide = motion::slide_offset(motion_state.category_time, 0.0, 0.18, 10.0);
    let env_slide = motion::slide_offset(motion_state.category_time, 0.025, 0.18, 10.0);
    let stats_slide = motion::slide_offset(motion_state.category_time, 0.05, 0.18, 10.0);
    let title = gui.translatable(env, frame.category_title_key)?;
    batch.text_left(&title, layout.column_x + title_slide, 14, m3::ON_SURFACE);
    let env_line = env_text(env, gui)?;
    batch.text_left(
        &env_line,
        layout.column_x + env_slide,
        31,
        m3::ON_SURFACE_VARIANT,
    );
    let stats_line = stats_text(env, gui)?;
    batch.text_left(&stats_line, layout.column_x + stats_slide, 46, m3::PRIMARY);
    batch.fill(
        layout.column_x,
        layout.header_divider_y,
        layout.column_x + layout.column_w,
        layout.header_divider_y + 1,
        m3::OUTLINE_VARIANT,
    );

    let view_h = layout.list_bottom - layout.list_top;
    let total_h = content_height(frame.items);
    if frame.max_scroll > 0 && view_h > 16 {
        let scrollbar_x = layout.column_x + layout.column_w + 6;
        m3::fill_rounded(
            &mut batch,
            scrollbar_x,
            layout.list_top,
            3,
            view_h,
            1,
            m3::OUTLINE_VARIANT,
        );
        let thumb_h = ((view_h * view_h) / total_h.max(1)).clamp(24, view_h);
        let ratio = (motion_state.scroll.value / frame.max_scroll as f32).clamp(0.0, 1.0);
        let thumb_y = layout.list_top + (((view_h - thumb_h) as f32) * ratio).round() as i32;
        m3::fill_rounded(&mut batch, scrollbar_x, thumb_y, 3, thumb_h, 1, m3::PRIMARY);
    }

    batch.fill(
        layout.column_x,
        layout.footer_divider_y,
        layout.column_x + layout.column_w,
        layout.footer_divider_y + 1,
        m3::OUTLINE_VARIANT,
    );
    let reset_text = gui.translatable(env, "crema.config.reset")?;
    m3::draw_button(
        &mut batch,
        layout.reset_rect,
        &reset_text,
        false,
        motion_state.reset_hover.value,
        motion_state.reset_press(),
    );
    let done_text = gui.translatable(env, "crema.config.done")?;
    m3::draw_button(
        &mut batch,
        layout.done_rect,
        &done_text,
        true,
        motion_state.done_hover.value,
        0.0,
    );
    m3::fill_rounded(
        &mut batch,
        layout.divider_x - 1,
        pill_center - 9,
        3,
        18,
        1,
        m3::PRIMARY,
    );

    batch.flush(env, graphics)?;
    Ok(())
}
