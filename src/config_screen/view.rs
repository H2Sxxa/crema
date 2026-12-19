//! Animated split-pane rendering for the native config screen.

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;

use super::batch::GuiBatch;
use super::layout::{
    CATEGORIES, ConfigItem, Layout, NAV_COUNT, NAV_ITEM_HEIGHT, NAV_ITEM_STRIDE, ROW_CARD_HEIGHT,
    ROW_STRIDE, nav_title_key,
};
use super::m3;
use super::motion::{self, UiMotion};
use super::{diagnostics_sections, state_badge_text};
use crate::bindings::mc_gui::{GuiMapping, UiRect};
use crate::config::get_module_enabled;

const SCROLL_SPRING_STIFFNESS: f32 = 220.0;
const SCROLL_SPRING_DAMPING: f32 = 28.0;
const DIAG_SECTION_HEADER_H: i32 = 20;
const DIAG_ROW_HEIGHT: i32 = 26;
const DIAG_ROW_STRIDE: i32 = 30;
const DIAG_SECTION_GAP: i32 = 8;
const DIAG_ENV_ROWS: i32 = 3;
const DIAG_CALL_ROWS: i32 = 6;

pub(crate) fn diagnostics_content_height() -> i32 {
    (DIAG_SECTION_HEADER_H + DIAG_ENV_ROWS * DIAG_ROW_STRIDE - (DIAG_ROW_STRIDE - DIAG_ROW_HEIGHT))
        + DIAG_SECTION_GAP
        + (DIAG_SECTION_HEADER_H
            + DIAG_CALL_ROWS * DIAG_ROW_STRIDE
            - (DIAG_ROW_STRIDE - DIAG_ROW_HEIGHT))
}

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
    pub sidebar_max_scroll: i32,
    pub diagnostics: bool,
    pub content_height: i32,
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
    sidebar_scroll_target: f32,
    sidebar_max_scroll: i32,
    dark: bool,
) -> (i32, i32) {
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

    motion_state.sidebar_scroll.set_target(sidebar_scroll_target);
    motion_state
        .sidebar_scroll
        .update(dt, SCROLL_SPRING_STIFFNESS, SCROLL_SPRING_DAMPING);
    if motion_state.sidebar_scroll.value < 0.0 {
        motion_state.sidebar_scroll.value = 0.0;
        motion_state.sidebar_scroll.velocity = 0.0;
    } else if motion_state.sidebar_scroll.value > sidebar_max_scroll as f32 {
        motion_state.sidebar_scroll.value = sidebar_max_scroll as f32;
        motion_state.sidebar_scroll.velocity = 0.0;
    }
    let sidebar_scroll_px = motion_state.sidebar_scroll.value.round() as i32;

    let nav_pill_target = (layout.nav_y + active * NAV_ITEM_STRIDE + NAV_ITEM_HEIGHT / 2
        - sidebar_scroll_px) as f32;
    motion_state.nav_pill_y.set_target(nav_pill_target);
    motion_state.nav_pill_y.update(dt, 300.0, 28.0);

    for i in 0..NAV_COUNT {
        let item_y = layout.nav_y + (i as i32) * NAV_ITEM_STRIDE - sidebar_scroll_px;
        let visible = item_y + NAV_ITEM_HEIGHT > layout.nav_y && item_y < layout.nav_bottom;
        let rect = UiRect::new(
            layout.nav_x,
            item_y,
            layout.nav_w,
            NAV_ITEM_HEIGHT,
        );
        let target = if visible && m3::contains(rect, mouse_x, mouse_y) {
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
    let theme_target = if m3::contains(layout.theme_rect, mouse_x, mouse_y) {
        1.0
    } else {
        0.0
    };
    motion_state.theme_hover.set_target(theme_target);
    motion_state.theme_hover.update(dt, 320.0, 34.0);
    motion_state
        .theme_pos
        .set_target(if dark { 0.0 } else { 1.0 });
    motion_state.theme_pos.update(dt, 260.0, 30.0);

    (scroll_px, sidebar_scroll_px)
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
    let palette = m3::Palette::mix(
        m3::Palette::dark(),
        m3::Palette::light(),
        motion_state.theme_pos.value.clamp(0.0, 1.0),
    );

    batch.fill(0, 0, frame.width, frame.height, palette.surface);
    batch.fill(
        0,
        0,
        layout.sidebar.w,
        frame.height,
        palette.surface_container_low,
    );
    let sidebar_scroll_px = motion_state.sidebar_scroll.value.round() as i32;

    let nav_slide = |index: usize| -> i32 {
        let local = ((motion_state.reveal - index as f32 * 0.055) / 0.5).clamp(0.0, 1.0);
        ((1.0 - motion::ease_out_cubic(local)) * -12.0).round() as i32
    };

    for i in 0..NAV_COUNT {
        if i as i32 == frame.active {
            continue;
        }
        let hover = motion_state.nav_hover[i].value.clamp(0.0, 1.0);
        if hover > 0.01 {
            let fill = m3::mix_color(
                palette.surface_container_low,
                palette.surface_container_high,
                hover,
            );
            m3::fill_rounded(
                &mut batch,
                layout.nav_x + nav_slide(i),
                layout.nav_y + (i as i32) * NAV_ITEM_STRIDE - sidebar_scroll_px,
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
    let pill_fill = m3::mix_color(
        palette.secondary_container,
        palette.on_surface,
        active_hover * 0.08,
    );
    let pill_center = motion_state.nav_pill_y.value.round() as i32;
    let pill_x = layout.nav_x + nav_slide(frame.active as usize);
    m3::fill_bordered(
        &mut batch,
        pill_x,
        pill_center - NAV_ITEM_HEIGHT / 2,
        layout.nav_w,
        NAV_ITEM_HEIGHT,
        m3::RADIUS,
        pill_fill,
        palette.border,
    );

    for i in 0..NAV_COUNT {
        let slide = nav_slide(i);
        let x = layout.nav_x + slide;
        let y = layout.nav_y + (i as i32) * NAV_ITEM_STRIDE - sidebar_scroll_px;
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
                m3::with_alpha(palette.primary, press * 0.14),
            );
        }

        let icon_color = if is_active {
            palette.primary
        } else {
            m3::mix_color(palette.outline, palette.on_surface_variant, hover)
        };
        m3::draw_nav_icon(
            &mut batch,
            i,
            x + 14,
            y + (NAV_ITEM_HEIGHT - 8) / 2,
            icon_color,
        );
        let label = gui.translatable(env, nav_title_key(i))?;
        let text_color = if is_active {
            palette.on_secondary_container
        } else {
            m3::mix_color(palette.on_surface_variant, palette.on_surface, hover)
        };
        batch.text_left(&label, x + 26, y + (NAV_ITEM_HEIGHT - 8) / 2, text_color);
    }

    // Repaint sidebar chrome over scrolled nav items to clip them at the
    // header and the pinned theme row without a mapping-specific scissor.
    batch.fill(
        0,
        0,
        layout.sidebar.w,
        layout.nav_y,
        palette.surface_container_low,
    );
    batch.fill(
        0,
        layout.nav_bottom,
        layout.sidebar.w,
        frame.height,
        palette.surface_container_low,
    );
    if layout.divider_x >= 0 {
        batch.fill(
            layout.divider_x,
            0,
            layout.divider_x + 1,
            frame.height,
            palette.outline_variant,
        );
    }

    let nav_title = gui.translatable(env, "crema.config.nav.title")?;
    batch.text_left(&nav_title, layout.nav_x + 14, 20, palette.primary);
    let nav_subtitle = gui.translatable(env, "crema.config.nav.subtitle")?;
    batch.text_left(
        &nav_subtitle,
        layout.nav_x + 14,
        36,
        palette.on_surface_variant,
    );
    batch.fill(
        layout.nav_x + 4,
        52,
        layout.nav_x + layout.nav_w - 4,
        53,
        palette.outline_variant,
    );

    let sidebar_view_h = layout.nav_bottom - layout.nav_y;
    if frame.sidebar_max_scroll > 0 && sidebar_view_h > 16 {
        let sidebar_bar_x = layout.nav_x + layout.nav_w + 3;
        m3::fill_rounded(
            &mut batch,
            sidebar_bar_x,
            layout.nav_y,
            3,
            sidebar_view_h,
            1,
            palette.outline_variant,
        );
        let content_h = NAV_COUNT as i32 * NAV_ITEM_STRIDE - (NAV_ITEM_STRIDE - NAV_ITEM_HEIGHT);
        let thumb_h = ((sidebar_view_h * sidebar_view_h) / content_h.max(1))
            .clamp(18, sidebar_view_h);
        let ratio = (motion_state.sidebar_scroll.value / frame.sidebar_max_scroll as f32)
            .clamp(0.0, 1.0);
        let thumb_y =
            layout.nav_y + (((sidebar_view_h - thumb_h) as f32) * ratio).round() as i32;
        m3::fill_rounded(
            &mut batch,
            sidebar_bar_x,
            thumb_y,
            3,
            thumb_h,
            1,
            palette.primary,
        );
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

        let fill = m3::mix_color(
            palette.surface_container,
            palette.surface_container_high,
            hover,
        );
        m3::fill_bordered(
            &mut batch,
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            m3::RADIUS,
            fill,
            palette.border,
        );
        if press > 0.01 {
            m3::fill_rounded(
                &mut batch,
                rect.x + m3::BORDER_WIDTH,
                rect.y + m3::BORDER_WIDTH,
                rect.w - m3::BORDER_WIDTH * 2,
                rect.h - m3::BORDER_WIDTH * 2,
                (m3::RADIUS - m3::BORDER_WIDTH).max(0),
                m3::with_alpha(palette.primary, press * 0.12),
            );
        }

        let text_top = rect.y + (ROW_CARD_HEIGHT - 24) / 2;
        let label = gui.translatable(env, item.label_key)?;
        let label_color = if enabled {
            palette.on_surface
        } else {
            m3::mix_color(palette.on_surface_variant, palette.on_surface, hover * 0.55)
        };
        batch.text_left(&label, rect.x + 14, text_top, label_color);
        let badge = state_badge_text(env, gui, item.key)?;
        let badge_color = if enabled {
            palette.primary
        } else {
            m3::mix_color(palette.outline, palette.on_surface_variant, hover)
        };
        batch.text_left(&badge, rect.x + 14, text_top + 16, badge_color);

        let switch_x = rect.x + rect.w - 14 - m3::SWITCH_W;
        let switch_y = rect.y + (ROW_CARD_HEIGHT - m3::SWITCH_H) / 2;
        m3::draw_switch(
            &mut batch,
            switch_x,
            switch_y,
            motion_state.switch_pos[item.anim_id].value,
            hover,
            &palette,
        );
    }

    if frame.diagnostics {
        let sections = diagnostics_sections(env, gui)?;
        let mut y = layout.list_top - scroll_px;
        let value_offset = (layout.row_w * 38 / 100).clamp(96, 180);
        for (section_idx, (title_key, rows)) in sections.iter().enumerate() {
            if section_idx > 0 {
                y += DIAG_SECTION_GAP;
            }
            let section_title = gui.translatable(env, *title_key)?;
            batch.text_left(
                &section_title,
                layout.row_x + 4,
                y + 4,
                palette.primary,
            );
            y += DIAG_SECTION_HEADER_H;
            for (label, value) in rows {
                let rect = UiRect::new(layout.row_x, y, layout.row_w, DIAG_ROW_HEIGHT);
                m3::fill_bordered(
                    &mut batch,
                    rect.x,
                    rect.y,
                    rect.w,
                    rect.h,
                    m3::RADIUS,
                    palette.surface_container,
                    palette.border,
                );
                let text_y = y + (DIAG_ROW_HEIGHT - 8) / 2;
                batch.text_left(label, rect.x + 14, text_y, palette.on_surface);
                batch.text_left(
                    value,
                    rect.x + value_offset,
                    text_y,
                    palette.primary,
                );
                y += DIAG_ROW_STRIDE;
            }
            y -= DIAG_ROW_STRIDE - DIAG_ROW_HEIGHT;
        }
    }

    // Clip partially scrolled cards with opaque chrome bands; `fill` has no
    // cross-version scissor primitive, so repainting the header/footer edges
    // over them gives exact clipping without any mapping-specific binding.
    batch.fill(
        layout.sidebar.w,
        0,
        frame.width,
        layout.list_top,
        palette.surface,
    );
    batch.fill(
        layout.sidebar.w,
        layout.list_bottom,
        frame.width,
        frame.height,
        palette.surface,
    );

    let title_slide = motion::slide_offset(motion_state.category_time, 0.0, 0.18, 10.0);
    let title = gui.translatable(env, frame.category_title_key)?;
    batch.text_left(
        &title,
        layout.column_x + title_slide,
        (layout.header_divider_y - 8) / 2,
        palette.on_surface,
    );
    batch.fill(
        layout.column_x,
        layout.header_divider_y,
        layout.column_x + layout.column_w,
        layout.header_divider_y + 1,
        palette.outline_variant,
    );

    let view_h = layout.list_bottom - layout.list_top;
    let total_h = frame.content_height;
    if frame.max_scroll > 0 && view_h > 16 {
        let scrollbar_x = layout.column_x + layout.column_w + 6;
        m3::fill_rounded(
            &mut batch,
            scrollbar_x,
            layout.list_top,
            3,
            view_h,
            1,
            palette.outline_variant,
        );
        let thumb_h = ((view_h * view_h) / total_h.max(1)).clamp(24, view_h);
        let ratio = (motion_state.scroll.value / frame.max_scroll as f32).clamp(0.0, 1.0);
        let thumb_y = layout.list_top + (((view_h - thumb_h) as f32) * ratio).round() as i32;
        m3::fill_rounded(
            &mut batch,
            scrollbar_x,
            thumb_y,
            3,
            thumb_h,
            1,
            palette.primary,
        );
    }

    batch.fill(
        layout.column_x,
        layout.footer_divider_y,
        layout.column_x + layout.column_w,
        layout.footer_divider_y + 1,
        palette.outline_variant,
    );
    if !frame.diagnostics {
        let reset_text = gui.translatable(env, "crema.config.reset")?;
        m3::draw_button(
            &mut batch,
            layout.reset_rect,
            &reset_text,
            false,
            motion_state.reset_hover.value,
            motion_state.reset_press(),
            &palette,
        );
    }
    let done_text = gui.translatable(env, "crema.config.done")?;
    m3::draw_button(
        &mut batch,
        layout.done_rect,
        &done_text,
        true,
        motion_state.done_hover.value,
        0.0,
        &palette,
    );
    m3::fill_rounded(
        &mut batch,
        layout.divider_x - 1,
        pill_center - 9,
        3,
        18,
        1,
        palette.primary,
    );

    // Sidebar theme toggle: label on the left, animated switch on the right.
    let theme_press = motion_state.theme_press();
    let theme_hover = motion_state.theme_hover.value.clamp(0.0, 1.0);
    if theme_hover > 0.01 {
        m3::fill_rounded(
            &mut batch,
            layout.theme_rect.x,
            layout.theme_rect.y,
            layout.theme_rect.w,
            layout.theme_rect.h,
            m3::RADIUS,
            m3::mix_color(
                palette.surface_container_low,
                palette.surface_container,
                theme_hover,
            ),
        );
    }
    if theme_press > 0.01 {
        m3::fill_rounded(
            &mut batch,
            layout.theme_rect.x,
            layout.theme_rect.y,
            layout.theme_rect.w,
            layout.theme_rect.h,
            m3::RADIUS,
            m3::with_alpha(palette.primary, theme_press * 0.14),
        );
    }
    let theme_label = gui.translatable(env, "crema.config.theme")?;
    batch.text_left(
        &theme_label,
        layout.theme_rect.x + 14,
        layout.theme_rect.y + (layout.theme_rect.h - 8) / 2,
        m3::mix_color(palette.on_surface_variant, palette.on_surface, theme_hover),
    );
    m3::draw_switch(
        &mut batch,
        layout.theme_rect.x + layout.theme_rect.w - 10 - m3::SWITCH_W,
        layout.theme_rect.y + (layout.theme_rect.h - m3::SWITCH_H) / 2,
        motion_state.theme_pos.value,
        theme_hover,
        &palette,
    );

    batch.flush(env, graphics)?;
    Ok(())
}
