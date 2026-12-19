//! Material 3-inspired drawing primitives for the native config screen.
//!
//! Shapes use crisp pixel-grid corners, tonal fills, and 1px borders to match
//! Minecraft's native pixel-art look at every GUI scale.

use mocha_jvm::jni::objects::JObject;

use super::batch::GuiBatch;
use crate::bindings::mc_gui::UiRect;

/// Tonal roles derived from the copper-and-espresso palette in `docs/crema.svg`.
///
/// Every color below is one of the SVG's own swatches, so both themes stay
/// pixel-consistent with the Crema icon without introducing off-palette tints.
#[derive(Clone, Copy)]
pub(crate) struct Palette {
    pub surface: u32,
    pub surface_container_low: u32,
    pub surface_container: u32,
    pub surface_container_high: u32,
    pub surface_container_highest: u32,
    pub on_surface: u32,
    pub on_surface_variant: u32,
    pub outline: u32,
    pub outline_variant: u32,
    pub primary: u32,
    pub primary_hover: u32,
    pub on_primary: u32,
    pub secondary_container: u32,
    pub on_secondary_container: u32,
    pub border: u32,
}

impl Palette {
    pub(crate) const fn dark() -> Self {
        Self {
            surface: 0xFF24_140C,
            surface_container_low: 0xFF38_1B0C,
            surface_container: 0xFF59_3018,
            surface_container_high: 0xFF78_3D15,
            surface_container_highest: 0xFF9E_5520,
            on_surface: 0xFFFF_F5CC,
            on_surface_variant: 0xFFF5_CE76,
            outline: 0xFFE0_A23E,
            outline_variant: 0xFF59_3018,
            primary: 0xFFE5_9E35,
            primary_hover: 0xFFF7_D479,
            on_primary: 0xFF24_140C,
            secondary_container: 0xFF78_3D15,
            on_secondary_container: 0xFFFF_FDF2,
            border: 0xFFFF_FDF2,
        }
    }

    pub(crate) const fn light() -> Self {
        Self {
            surface: 0xFFFF_FDF2,
            surface_container_low: 0xFFFF_F5CC,
            surface_container: 0xFFFF_F5CC,
            surface_container_high: 0xFFF7_D479,
            surface_container_highest: 0xFFE0_A23E,
            on_surface: 0xFF24_140C,
            on_surface_variant: 0xFF59_3018,
            outline: 0xFF9E_5520,
            outline_variant: 0xFFE0_A23E,
            primary: 0xFFB5_7428,
            primary_hover: 0xFF9E_5520,
            on_primary: 0xFFFF_FDF2,
            secondary_container: 0xFFF5_CE76,
            on_secondary_container: 0xFF24_140C,
            border: 0xFF59_3018,
        }
    }

    /// Interpolates every role so theme swaps can animate without snapping.
    pub(crate) fn mix(from: Self, to: Self, t: f32) -> Self {
        Self {
            surface: mix_color(from.surface, to.surface, t),
            surface_container_low: mix_color(
                from.surface_container_low,
                to.surface_container_low,
                t,
            ),
            surface_container: mix_color(from.surface_container, to.surface_container, t),
            surface_container_high: mix_color(
                from.surface_container_high,
                to.surface_container_high,
                t,
            ),
            surface_container_highest: mix_color(
                from.surface_container_highest,
                to.surface_container_highest,
                t,
            ),
            on_surface: mix_color(from.on_surface, to.on_surface, t),
            on_surface_variant: mix_color(from.on_surface_variant, to.on_surface_variant, t),
            outline: mix_color(from.outline, to.outline, t),
            outline_variant: mix_color(from.outline_variant, to.outline_variant, t),
            primary: mix_color(from.primary, to.primary, t),
            primary_hover: mix_color(from.primary_hover, to.primary_hover, t),
            on_primary: mix_color(from.on_primary, to.on_primary, t),
            secondary_container: mix_color(from.secondary_container, to.secondary_container, t),
            on_secondary_container: mix_color(
                from.on_secondary_container,
                to.on_secondary_container,
                t,
            ),
            border: mix_color(from.border, to.border, t),
        }
    }
}

pub(crate) const SWITCH_W: i32 = 44;
pub(crate) const SWITCH_H: i32 = 24;
pub(crate) const RADIUS: i32 = 0;
pub(crate) const BORDER_WIDTH: i32 = 1;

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

/// Rasterizes a 1px pixel border around a rounded fill without changing bounds.
pub(crate) fn fill_bordered(
    batch: &mut GuiBatch,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    radius: i32,
    fill: u32,
    border: u32,
) {
    if w <= 2 || h <= 2 {
        fill_rounded(batch, x, y, w, h, radius, fill);
        return;
    }
    fill_rounded(batch, x, y, w, h, radius, border);
    fill_rounded(
        batch,
        x + 1,
        y + 1,
        w - 2,
        h - 2,
        (radius - 1).max(0),
        fill,
    );
}

pub(crate) fn draw_switch(
    batch: &mut GuiBatch,
    x: i32,
    y: i32,
    state: f32,
    hover: f32,
    palette: &Palette,
) {
    let t = state.clamp(0.0, 1.0);
    let hover = hover.clamp(0.0, 1.0);
    let unchecked_track = mix_color(
        palette.surface_container_high,
        palette.on_surface_variant,
        hover * 0.18,
    );
    let checked_track = mix_color(palette.primary, palette.primary_hover, hover * 0.5);
    let track = mix_color(unchecked_track, checked_track, t);
    fill_bordered(
        batch,
        x,
        y,
        SWITCH_W,
        SWITCH_H,
        0,
        track,
        palette.border,
    );

    let thumb_size = 18;
    let center_x = x as f32 + 12.0 + 20.0 * t;
    let center_y = y as f32 + SWITCH_H as f32 * 0.5;
    let left = (center_x - thumb_size as f32 * 0.5).round() as i32;
    let top = (center_y - thumb_size as f32 * 0.5).round() as i32;
    let thumb_color = mix_color(
        mix_color(palette.outline, palette.on_surface_variant, hover * 0.6),
        palette.on_primary,
        t,
    );
    fill_rounded(
        batch,
        left,
        top,
        thumb_size,
        thumb_size,
        0,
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
    palette: &Palette,
) {
    let hover = hover.clamp(0.0, 1.0);
    let press = press.clamp(0.0, 1.0);
    let radius = RADIUS;

    if filled {
        let fill = mix_color(palette.primary, palette.primary_hover, hover);
        fill_bordered(
            batch,
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            radius,
            fill,
            palette.border,
        );
        if press > 0.01 {
            fill_rounded(
                batch,
                rect.x + BORDER_WIDTH,
                rect.y + BORDER_WIDTH,
                rect.w - BORDER_WIDTH * 2,
                rect.h - BORDER_WIDTH * 2,
                (radius - BORDER_WIDTH).max(0),
                with_alpha(palette.on_primary, press * 0.16),
            );
        }
        batch.text_centered(
            text,
            rect.x + rect.w / 2,
            rect.y + (rect.h - 8) / 2,
            palette.on_primary,
        );
    } else {
        let fill = mix_color(
            palette.surface_container_high,
            palette.surface_container_highest,
            hover,
        );
        fill_bordered(
            batch,
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            radius,
            fill,
            palette.border,
        );
        if press > 0.01 {
            fill_rounded(
                batch,
                rect.x + BORDER_WIDTH,
                rect.y + BORDER_WIDTH,
                rect.w - BORDER_WIDTH * 2,
                rect.h - BORDER_WIDTH * 2,
                (radius - BORDER_WIDTH).max(0),
                with_alpha(palette.primary, press * 0.14),
            );
        }
        batch.text_centered(
            text,
            rect.x + rect.w / 2,
            rect.y + (rect.h - 8) / 2,
            palette.on_surface,
        );
    }
}

/// Small crisp 8x8 navigation glyphs, drawn as solid pixel blocks.
pub(crate) fn draw_nav_icon(batch: &mut GuiBatch, kind: usize, x: i32, y: i32, color: u32) {
    match kind % 5 {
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
        3 => {
            batch.fill(x, y, x + 8, y + 2, color);
            batch.fill(x, y + 3, x + 8, y + 5, color);
            batch.fill(x, y + 6, x + 6, y + 8, color);
        }
        _ => {
            batch.fill(x + 3, y, x + 5, y + 2, color);
            batch.fill(x + 3, y + 3, x + 5, y + 8, color);
        }
    }
}

/// Crisp 8x8 sun/moon glyph for the top-right theme button.
pub(crate) fn draw_theme_icon(batch: &mut GuiBatch, x: i32, y: i32, dark: bool, color: u32) {
    if dark {
        batch.fill(x + 3, y, x + 5, y + 1, color);
        batch.fill(x + 1, y + 1, x + 4, y + 2, color);
        batch.fill(x, y + 2, x + 3, y + 3, color);
        batch.fill(x, y + 3, x + 2, y + 5, color);
        batch.fill(x, y + 5, x + 3, y + 6, color);
        batch.fill(x + 1, y + 6, x + 4, y + 7, color);
        batch.fill(x + 3, y + 7, x + 5, y + 8, color);
    } else {
        batch.fill(x + 2, y + 2, x + 6, y + 6, color);
        batch.fill(x + 3, y, x + 5, y + 1, color);
        batch.fill(x + 3, y + 7, x + 5, y + 8, color);
        batch.fill(x, y + 3, x + 1, y + 5, color);
        batch.fill(x + 7, y + 3, x + 8, y + 5, color);
    }
}
