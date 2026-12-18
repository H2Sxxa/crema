//! Material 3-inspired drawing primitives for the native config screen.
//!
//! Shapes use crisp pixel-grid corners and tonal fills instead of thin outlined
//! borders, matching Minecraft's native pixel-art look at every GUI scale.

use mocha_jvm::jni::objects::JObject;

use super::batch::GuiBatch;
use crate::bindings::mc_gui::UiRect;

pub(crate) const SURFACE: u32 = 0xFF14_1218;
pub(crate) const SURFACE_CONTAINER_LOW: u32 = 0xFF1D_1B20;
pub(crate) const SURFACE_CONTAINER: u32 = 0xFF21_1F26;
pub(crate) const SURFACE_CONTAINER_HIGH: u32 = 0xFF2B_2930;
pub(crate) const SURFACE_CONTAINER_HIGHEST: u32 = 0xFF36_343B;
pub(crate) const ON_SURFACE: u32 = 0xFFE6_E0E9;
pub(crate) const ON_SURFACE_VARIANT: u32 = 0xFFCA_C4D0;
pub(crate) const OUTLINE: u32 = 0xFF93_8F99;
pub(crate) const OUTLINE_VARIANT: u32 = 0xFF49_454F;
pub(crate) const PRIMARY: u32 = 0xFFD0_BCFF;
pub(crate) const PRIMARY_HOVER: u32 = 0xFFE2_D4FF;
pub(crate) const ON_PRIMARY: u32 = 0xFF38_1E72;
pub(crate) const SECONDARY_CONTAINER: u32 = 0xFF4A_4458;
pub(crate) const ON_SECONDARY_CONTAINER: u32 = 0xFFE8_DEF8;

pub(crate) const SWITCH_W: i32 = 44;
pub(crate) const SWITCH_H: i32 = 24;
pub(crate) const RADIUS: i32 = 6;

pub(crate) fn contains(rect: UiRect, x: i32, y: i32) -> bool {
    x >= rect.x && x < rect.x + rect.w && y >= rect.y && y < rect.y + rect.h
}

pub(crate) fn mix_color(from: u32, to: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let channel = |shift: u32| -> u32 {
        let a = ((from >> shift) & 0xFF) as f32;
        let b = ((to >> shift) & 0xFF) as f32;
        (a + (b - a) * t).round().clamp(0.0, 255.0) as u32
    };
    (channel(24) << 24) | (channel(16) << 16) | (channel(8) << 8) | channel(0)
}

pub(crate) fn with_alpha(argb: u32, amount: f32) -> u32 {
    let alpha = ((argb >> 24) & 0xFF) as f32 * amount.clamp(0.0, 1.0);
    let alpha = alpha.round().clamp(0.0, 255.0) as u32;
    (argb & 0x00FF_FFFF) | (alpha << 24)
}

fn corner_inset(radius: i32, row: i32) -> i32 {
    let dy = (radius - row) as f32 - 0.5;
    let r = radius as f32;
    let dx = (r * r - dy * dy).max(0.0).sqrt();
    (r - dx).floor().clamp(0.0, r) as i32
}

/// Rasterize a hard-edged rounded rectangle on the GUI pixel grid.
pub(crate) fn fill_rounded(
    batch: &mut GuiBatch,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    argb: u32,
) {
    if w <= 0 || h <= 0 {
        return;
    }
    let r = radius.min(w / 2).min(h / 2);
    if r <= 0 {
        batch.fill(x, y, x + w, y + h, argb);
        return;
    }

    let mut row = 0;
    while row < r {
        let inset = corner_inset(r, row);
        let mut end = row + 1;
        while end < r && corner_inset(r, end) == inset {
            end += 1;
        }
        batch.fill(x + inset, y + row, x + w - inset, y + end, argb);
        batch.fill(x + inset, y + h - end, x + w - inset, y + h - row, argb);
        row = end;
    }
    batch.fill(x, y + r, x + w, y + h - r, argb);
}

pub(crate) fn draw_switch(batch: &mut GuiBatch, x: i32, y: i32, state: f32, hover: f32) {
    let t = state.clamp(0.0, 1.0);
    let hover = hover.clamp(0.0, 1.0);
    let unchecked_track = mix_color(SURFACE_CONTAINER_HIGHEST, ON_SURFACE_VARIANT, hover * 0.18);
    let checked_track = mix_color(PRIMARY, PRIMARY_HOVER, hover * 0.5);
    let track = mix_color(unchecked_track, checked_track, t);
    fill_rounded(batch, x, y, SWITCH_W, SWITCH_H, 10, track);

    let thumb_size = 18;
    let center_x = x as f32 + 12.0 + 20.0 * t;
    let center_y = y as f32 + SWITCH_H as f32 * 0.5;
    let left = (center_x - thumb_size as f32 * 0.5).round() as i32;
    let top = (center_y - thumb_size as f32 * 0.5).round() as i32;
    let thumb_color = mix_color(
        mix_color(OUTLINE, ON_SURFACE_VARIANT, hover * 0.6),
        ON_PRIMARY,
        t,
    );
    fill_rounded(
        batch,
        left,
        top,
        thumb_size,
        thumb_size,
        thumb_size / 2,
        thumb_color,
    );
}

pub(crate) fn draw_button(
    batch: &mut GuiBatch,
    rect: UiRect,
    text: &JObject<'_>,
    filled: bool,
    hover: f32,
    press: f32,
) {
    let hover = hover.clamp(0.0, 1.0);
    let press = press.clamp(0.0, 1.0);
    let radius = RADIUS;

    if filled {
        let fill = mix_color(PRIMARY, PRIMARY_HOVER, hover);
        fill_rounded(batch, rect.x, rect.y, rect.w, rect.h, radius, fill);
        if press > 0.01 {
            fill_rounded(
                batch,
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                radius,
                with_alpha(ON_PRIMARY, press * 0.16),
            );
        }
        batch.text_centered(
            text,
            rect.x + rect.w / 2,
            rect.y + (rect.h - 8) / 2,
            ON_PRIMARY,
        );
    } else {
        let fill = mix_color(SURFACE_CONTAINER_HIGH, SURFACE_CONTAINER_HIGHEST, hover);
        fill_rounded(batch, rect.x, rect.y, rect.w, rect.h, radius, fill);
        if press > 0.01 {
            fill_rounded(
                batch,
                rect.x,
                rect.y,
                rect.w,
                rect.h,
                radius,
                with_alpha(PRIMARY, press * 0.14),
            );
        }
        batch.text_centered(
            text,
            rect.x + rect.w / 2,
            rect.y + (rect.h - 8) / 2,
            ON_SURFACE,
        );
    }
}

/// Small crisp 8x8 navigation glyphs, drawn as solid pixel blocks.
pub(crate) fn draw_nav_icon(batch: &mut GuiBatch, kind: usize, x: i32, y: i32, color: u32) {
    match kind % 4 {
        0 => {
            batch.fill(x, y, x + 3, y + 3, color);
            batch.fill(x + 5, y, x + 8, y + 3, color);
            batch.fill(x, y + 5, x + 3, y + 8, color);
            batch.fill(x + 5, y + 5, x + 8, y + 8, color);
        }
        1 => {
            batch.fill(x, y + 5, x + 2, y + 8, color);
            batch.fill(x + 3, y + 2, x + 5, y + 8, color);
            batch.fill(x + 6, y + 4, x + 8, y + 8, color);
        }
        2 => {
            batch.fill(x + 2, y + 2, x + 6, y + 6, color);
            batch.fill(x + 3, y, x + 5, y + 2, color);
            batch.fill(x + 3, y + 6, x + 5, y + 8, color);
            batch.fill(x, y + 3, x + 2, y + 5, color);
            batch.fill(x + 6, y + 3, x + 8, y + 5, color);
        }
        _ => {
            batch.fill(x, y, x + 8, y + 2, color);
            batch.fill(x, y + 3, x + 8, y + 5, color);
            batch.fill(x, y + 6, x + 6, y + 8, color);
        }
    }
}
