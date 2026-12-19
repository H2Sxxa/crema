//! Frame-time animation state for the config screen.
//!
//! All motion is driven by real wall-clock time instead of the screen's
//! partial-tick argument, so animations run at a consistent speed regardless of
//! the active mapping's render signature.

use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use super::layout::{CATEGORIES, item_count};

const PRESS_NAV_BASE: usize = 0;
const PRESS_CARD_BASE: usize = 8;
const PRESS_RESET: usize = 20;
const PRESS_THEME: usize = 21;
const PRESS_CAPACITY: usize = 24;

pub(crate) struct Spring {
    pub value: f32,
    pub velocity: f32,
    pub target: f32,
}

impl Spring {
    fn new(value: f32) -> Self {
        Self {
            value,
            velocity: 0.0,
            target: value,
        }
    }

    pub(crate) fn snap(&mut self, value: f32) {
        self.value = value;
        self.velocity = 0.0;
        self.target = value;
    }

    pub(crate) fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    pub(crate) fn update(&mut self, dt: f32, stiffness: f32, damping: f32) {
        if self.value == self.target && self.velocity == 0.0 {
            return;
        }
        let mut remaining = dt;
        while remaining > 0.0 {
            let step = remaining.min(0.008);
            let accel = (self.target - self.value) * stiffness - self.velocity * damping;
            self.velocity += accel * step;
            self.value += self.velocity * step;
            remaining -= step;
        }
        if (self.target - self.value).abs() < 0.0004 && self.velocity.abs() < 0.0004 {
            self.value = self.target;
            self.velocity = 0.0;
        }
    }
}

pub(crate) struct UiMotion {
    last_frame: Option<Instant>,
    pub(crate) nav_hover: Vec<Spring>,
    pub(crate) nav_pill_y: Spring,
    pub(crate) item_hover: Vec<Spring>,
    pub(crate) switch_pos: Vec<Spring>,
    pub(crate) reset_hover: Spring,
    pub(crate) done_hover: Spring,
    pub(crate) theme_pos: Spring,
    pub(crate) theme_hover: Spring,
    pub(crate) scroll: Spring,
    pub(crate) sidebar_scroll: Spring,
    pub(crate) last_category: i32,
    pub(crate) category_time: f32,
    pub(crate) reveal: f32,
    press: Vec<f32>,
}

impl UiMotion {
    fn new() -> Self {
        let items = item_count();
        Self {
            last_frame: None,
            nav_hover: (0..CATEGORIES.len()).map(|_| Spring::new(0.0)).collect(),
            nav_pill_y: Spring::new(0.0),
            item_hover: (0..items).map(|_| Spring::new(0.0)).collect(),
            switch_pos: (0..items).map(|_| Spring::new(0.0)).collect(),
            reset_hover: Spring::new(0.0),
            done_hover: Spring::new(0.0),
            theme_pos: Spring::new(0.0),
            theme_hover: Spring::new(0.0),
            scroll: Spring::new(0.0),
            sidebar_scroll: Spring::new(0.0),
            last_category: -1,
            category_time: 0.0,
            reveal: 0.0,
            press: vec![0.0; PRESS_CAPACITY],
        }
    }

    pub(crate) fn tick(&mut self) -> f32 {
        let now = Instant::now();
        let dt = self
            .last_frame
            .map(|prev| (now - prev).as_secs_f32().clamp(0.0, 0.05))
            .unwrap_or(0.016);
        self.last_frame = Some(now);
        dt
    }

    pub(crate) fn reset(&mut self, nav_pill_y: f32) {
        self.last_frame = Some(Instant::now());
        for spring in &mut self.nav_hover {
            spring.snap(0.0);
        }
        self.nav_pill_y.snap(nav_pill_y);
        for spring in &mut self.item_hover {
            spring.snap(0.0);
        }
        self.reset_hover.snap(0.0);
        self.done_hover.snap(0.0);
        self.theme_hover.snap(0.0);
        self.scroll.snap(0.0);
        self.sidebar_scroll.snap(0.0);
        self.last_category = -1;
        self.category_time = 0.0;
        self.reveal = 0.0;
        self.press.fill(0.0);
    }

    pub(crate) fn snap_switch(&mut self, item_id: usize, enabled: bool) {
        if let Some(spring) = self.switch_pos.get_mut(item_id) {
            spring.snap(if enabled { 1.0 } else { 0.0 });
        }
    }

    pub(crate) fn advance_press(&mut self, dt: f32) {
        for value in &mut self.press {
            if *value > 0.0 {
                *value = (*value - dt * 4.5).max(0.0);
            }
        }
    }

    fn pulse(&mut self, id: usize) {
        if let Some(value) = self.press.get_mut(id) {
            *value = 1.0;
        }
    }

    pub(crate) fn nav_press(&self, category: usize) -> f32 {
        self.press
            .get(PRESS_NAV_BASE + category)
            .copied()
            .unwrap_or(0.0)
    }

    pub(crate) fn card_press(&self, item_id: usize) -> f32 {
        self.press
            .get(PRESS_CARD_BASE + item_id)
            .copied()
            .unwrap_or(0.0)
    }

    pub(crate) fn reset_press(&self) -> f32 {
        self.press.get(PRESS_RESET).copied().unwrap_or(0.0)
    }

    pub(crate) fn theme_press(&self) -> f32 {
        self.press.get(PRESS_THEME).copied().unwrap_or(0.0)
    }
}

static MOTION: OnceLock<Mutex<UiMotion>> = OnceLock::new();

pub(crate) fn lock() -> MutexGuard<'static, UiMotion> {
    MOTION
        .get_or_init(|| Mutex::new(UiMotion::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn press_nav(category: i32) {
    lock().pulse(PRESS_NAV_BASE + category.max(0) as usize);
}

pub(crate) fn press_card(item_id: usize) {
    lock().pulse(PRESS_CARD_BASE + item_id);
}

pub(crate) fn press_reset() {
    lock().pulse(PRESS_RESET);
}

pub(crate) fn press_theme() {
    lock().pulse(PRESS_THEME);
}

pub(crate) fn ease_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

pub(crate) fn slide_offset(time: f32, delay: f32, duration: f32, distance: f32) -> i32 {
    let local = ((time - delay) / duration.max(0.001)).clamp(0.0, 1.0);
    ((1.0 - ease_out_cubic(local)) * distance).round() as i32
}
