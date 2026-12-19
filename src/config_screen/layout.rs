//! Static content model and responsive split layout for the config screen.

use crate::bindings::mc_gui::UiRect;

pub(crate) const NAV_ITEM_HEIGHT: i32 = 34;
pub(crate) const NAV_ITEM_STRIDE: i32 = 40;
pub(crate) const ROW_CARD_HEIGHT: i32 = 42;
pub(crate) const ROW_CARD_GAP: i32 = 6;
pub(crate) const ROW_STRIDE: i32 = ROW_CARD_HEIGHT + ROW_CARD_GAP;

const SIDEBAR_MIN_WIDTH: i32 = 128;
const SIDEBAR_MAX_WIDTH: i32 = 220;
const CONTENT_MAX_WIDTH: i32 = 620;
const CONTENT_HORIZONTAL_MARGIN: i32 = 32;

#[derive(Clone, Copy)]
pub(crate) struct ConfigItem {
    pub key: &'static str,
    pub label_key: &'static str,
    pub tooltip_key: &'static str,
    pub anim_id: usize,
}

pub(crate) struct CategoryDef {
    pub title_key: &'static str,
    pub items: &'static [ConfigItem],
}

const GENERAL_ITEMS: &[ConfigItem] = &[
    ConfigItem {
        key: "master",
        label_key: "crema.config.module.master",
        tooltip_key: "crema.config.tooltip.master",
        anim_id: 0,
    },
    ConfigItem {
        key: "dynamic_mixin",
        label_key: "crema.config.module.dynamic_mixin",
        tooltip_key: "crema.config.tooltip.dynamic_mixin",
        anim_id: 1,
    },
];

const WORLDGEN_ITEMS: &[ConfigItem] = &[
    ConfigItem {
        key: "noise",
        label_key: "crema.config.module.noise",
        tooltip_key: "crema.config.tooltip.noise",
        anim_id: 2,
    },
    ConfigItem {
        key: "biome",
        label_key: "crema.config.module.biome",
        tooltip_key: "crema.config.tooltip.biome",
        anim_id: 3,
    },
    ConfigItem {
        key: "scheduler",
        label_key: "crema.config.module.scheduler",
        tooltip_key: "crema.config.tooltip.scheduler",
        anim_id: 4,
    },
];

const RENDERING_ITEMS: &[ConfigItem] = &[
    ConfigItem {
        key: "lighting",
        label_key: "crema.config.module.lighting",
        tooltip_key: "crema.config.tooltip.lighting",
        anim_id: 5,
    },
    ConfigItem {
        key: "meshing",
        label_key: "crema.config.module.meshing",
        tooltip_key: "crema.config.tooltip.meshing",
        anim_id: 6,
    },
    ConfigItem {
        key: "occlusion",
        label_key: "crema.config.module.occlusion",
        tooltip_key: "crema.config.tooltip.occlusion",
        anim_id: 7,
    },
];

const STORAGE_ITEMS: &[ConfigItem] = &[
    ConfigItem {
        key: "compression",
        label_key: "crema.config.module.compression",
        tooltip_key: "crema.config.tooltip.compression",
        anim_id: 8,
    },
    ConfigItem {
        key: "bitstorage",
        label_key: "crema.config.module.bitstorage",
        tooltip_key: "crema.config.tooltip.bitstorage",
        anim_id: 9,
    },
];

pub(crate) const CATEGORIES: &[CategoryDef] = &[
    CategoryDef {
        title_key: "crema.config.category.general",
        items: GENERAL_ITEMS,
    },
    CategoryDef {
        title_key: "crema.config.category.worldgen",
        items: WORLDGEN_ITEMS,
    },
    CategoryDef {
        title_key: "crema.config.category.rendering",
        items: RENDERING_ITEMS,
    },
    CategoryDef {
        title_key: "crema.config.category.storage",
        items: STORAGE_ITEMS,
    },
];

pub(crate) const DIAGNOSTICS_PAGE: i32 = CATEGORIES.len() as i32;
pub(crate) const NAV_COUNT: usize = CATEGORIES.len() + 1;

pub(crate) fn nav_title_key(index: usize) -> &'static str {
    CATEGORIES
        .get(index)
        .map(|category| category.title_key)
        .unwrap_or("crema.config.category.diagnostics")
}

pub(crate) fn item_count() -> usize {
    CATEGORIES.iter().map(|c| c.items.len()).sum()
}

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub sidebar: UiRect,
    pub divider_x: i32,
    pub column_x: i32,
    pub column_w: i32,
    pub nav_x: i32,
    pub nav_y: i32,
    pub nav_w: i32,
    pub nav_bottom: i32,
    pub header_divider_y: i32,
    pub list_top: i32,
    pub list_bottom: i32,
    pub footer_divider_y: i32,
    pub row_x: i32,
    pub row_w: i32,
    pub theme_rect: UiRect,
    pub reset_rect: UiRect,
    pub done_rect: UiRect,
}

pub(crate) fn compute_layout(width: i32, height: i32) -> Layout {
    let sidebar_w = ((width * 24) / 100)
        .clamp(SIDEBAR_MIN_WIDTH, SIDEBAR_MAX_WIDTH)
        .min((width * 40) / 100);
    let sidebar = UiRect::new(0, 0, sidebar_w, height);
    let content_w = (width - sidebar_w).max(0);

    let column_w = (content_w - CONTENT_HORIZONTAL_MARGIN)
        .clamp(0, CONTENT_MAX_WIDTH)
        .min(content_w);
    let column_x = sidebar_w + (content_w - column_w) / 2;

    let header_divider_y = 32;
    let list_top = header_divider_y + 8;
    let footer_divider_y = height - 54;
    let list_bottom = (footer_divider_y - 10).max(list_top + ROW_CARD_HEIGHT);

    let btn_w = ((column_w - 10) / 2).clamp(0, 110);
    let btn_y = footer_divider_y + 12;
    let done_rect = UiRect::new(column_x + column_w - btn_w, btn_y, btn_w, 30);
    let reset_rect = UiRect::new(done_rect.x - 10 - btn_w, btn_y, btn_w, 30);
    let nav_y = 62;
    let nav_bottom = (height - 8).max(nav_y);
    let theme_size = 24;
    let theme_rect = UiRect::new(
        (column_x + column_w - theme_size).max(column_x),
        (header_divider_y - theme_size) / 2,
        theme_size,
        theme_size,
    );

    Layout {
        sidebar,
        divider_x: (sidebar_w - 1).max(0),
        column_x,
        column_w,
        nav_x: sidebar.x + 10,
        nav_y,
        nav_w: (sidebar.w - 20).max(0),
        nav_bottom,
        header_divider_y,
        list_top,
        list_bottom,
        footer_divider_y,
        row_x: column_x,
        row_w: column_w,
        theme_rect,
        reset_rect,
        done_rect,
    }
}

pub(crate) fn sidebar_max_scroll(layout: &Layout) -> i32 {
    let content_h = NAV_COUNT as i32 * NAV_ITEM_STRIDE - (NAV_ITEM_STRIDE - NAV_ITEM_HEIGHT);
    (content_h - (layout.nav_bottom - layout.nav_y)).max(0)
}

pub(crate) fn content_height(items: &[ConfigItem]) -> i32 {
    if items.is_empty() {
        0
    } else {
        items.len() as i32 * ROW_STRIDE - ROW_CARD_GAP
    }
}
