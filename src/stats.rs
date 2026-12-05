//! Zero-JNI off-heap live performance & interception counters.
//!
//! Exposed to JVM bytecode via `dev.crema.core.CremaStats` and displayed inside
//! the in-game `CremaFabricConfigScreen` so players can directly verify that
//! Rust acceleration is actively intercepting Minecraft calls in real time.

use std::sync::atomic::{AtomicI64, Ordering};

use mocha_jvm::mocha_shared;

/// Zero-JNI off-heap counters readable from JVM bytecode or in-game HUD/Config UI.
#[mocha_shared(class = "dev/crema/core/CremaStats")]
pub struct CremaStats {
    pub bitstorage_calls: i64,
    pub bitstorage_entries: i64,
    pub noise_calls: i64,
    pub lighting_calls: i64,
    pub collision_calls: i64,
    pub compression_calls: i64,
    pub meshing_calls: i64,
}

static BITSTORAGE_CALLS: AtomicI64 = AtomicI64::new(0);
static BITSTORAGE_ENTRIES: AtomicI64 = AtomicI64::new(0);
static NOISE_CALLS: AtomicI64 = AtomicI64::new(0);
static LIGHTING_CALLS: AtomicI64 = AtomicI64::new(0);
static COLLISION_CALLS: AtomicI64 = AtomicI64::new(0);
static COMPRESSION_CALLS: AtomicI64 = AtomicI64::new(0);
static MESHING_CALLS: AtomicI64 = AtomicI64::new(0);

#[inline]
pub fn record_bitstorage(entries: usize) {
    let calls = BITSTORAGE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let total = BITSTORAGE_ENTRIES.fetch_add(entries as i64, Ordering::Relaxed) + entries as i64;
    CremaStats::set_bitstorage_calls(calls);
    CremaStats::set_bitstorage_entries(total);
}

#[inline]
pub fn record_noise() {
    let calls = NOISE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    CremaStats::set_noise_calls(calls);
}

#[inline]
pub fn record_lighting() {
    let calls = LIGHTING_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    CremaStats::set_lighting_calls(calls);
}

#[inline]
pub fn record_collision() {
    let calls = COLLISION_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    CremaStats::set_collision_calls(calls);
}

#[inline]
pub fn record_compression() {
    let calls = COMPRESSION_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    CremaStats::set_compression_calls(calls);
}

#[inline]
pub fn record_meshing() {
    let calls = MESHING_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    CremaStats::set_meshing_calls(calls);
}

pub fn total_native_calls() -> i64 {
    BITSTORAGE_CALLS.load(Ordering::Relaxed)
        + NOISE_CALLS.load(Ordering::Relaxed)
        + LIGHTING_CALLS.load(Ordering::Relaxed)
        + COLLISION_CALLS.load(Ordering::Relaxed)
        + COMPRESSION_CALLS.load(Ordering::Relaxed)
        + MESHING_CALLS.load(Ordering::Relaxed)
}

pub fn bitstorage_calls() -> i64 {
    BITSTORAGE_CALLS.load(Ordering::Relaxed)
}

pub fn noise_calls() -> i64 {
    NOISE_CALLS.load(Ordering::Relaxed)
}

pub fn compression_calls() -> i64 {
    COMPRESSION_CALLS.load(Ordering::Relaxed)
}

pub fn format_bitstorage_entries() -> String {
    let entries = BITSTORAGE_ENTRIES.load(Ordering::Relaxed);
    if entries >= 1_000_000 {
        format!("{:.1}M", entries as f64 / 1_000_000.0)
    } else if entries >= 1_000 {
        format!("{:.1}K", entries as f64 / 1_000.0)
    } else {
        entries.to_string()
    }
}
