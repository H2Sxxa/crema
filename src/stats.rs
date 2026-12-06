//! Zero-JNI off-heap live performance & interception counters.
//!
//! Exposed to JVM bytecode via `dev.crema.core.CremaStats` and displayed inside
//! the in-game `CremaFabricConfigScreen` so players can directly verify that
//! Rust acceleration is actively intercepting Minecraft calls in real time.

use std::sync::atomic::{AtomicI64, Ordering};

use mocha_jvm::mocha_shared;

/// Zero-JNI off-heap counters readable from JVM bytecode or in-game HUD/Config UI.
#[mocha_shared(class = crate::package::CORE_STATS)]
pub struct CremaStats {
    pub bitstorage_calls: i64,
    pub bitstorage_entries: i64,
    pub noise_calls: i64,
    pub lighting_calls: i64,
    pub collision_calls: i64,
    pub compression_calls: i64,
    pub meshing_calls: i64,
    pub redstone_calls: i64,
}

static BITSTORAGE_CALLS: AtomicI64 = AtomicI64::new(0);
static BITSTORAGE_ENTRIES: AtomicI64 = AtomicI64::new(0);
static NOISE_CALLS: AtomicI64 = AtomicI64::new(0);
static LIGHTING_CALLS: AtomicI64 = AtomicI64::new(0);
static COLLISION_CALLS: AtomicI64 = AtomicI64::new(0);
static COMPRESSION_CALLS: AtomicI64 = AtomicI64::new(0);
static MESHING_CALLS: AtomicI64 = AtomicI64::new(0);
static REDSTONE_CALLS: AtomicI64 = AtomicI64::new(0);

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

#[inline]
pub fn record_redstone() {
    let calls = REDSTONE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    CremaStats::set_redstone_calls(calls);
}

pub fn total_native_calls() -> i64 {
    BITSTORAGE_CALLS.load(Ordering::Relaxed)
        + NOISE_CALLS.load(Ordering::Relaxed)
        + LIGHTING_CALLS.load(Ordering::Relaxed)
        + COLLISION_CALLS.load(Ordering::Relaxed)
        + COMPRESSION_CALLS.load(Ordering::Relaxed)
        + MESHING_CALLS.load(Ordering::Relaxed)
        + REDSTONE_CALLS.load(Ordering::Relaxed)
}

pub fn bitstorage_calls() -> i64 {
    BITSTORAGE_CALLS.load(Ordering::Relaxed)
}

pub fn bitstorage_entries() -> i64 {
    BITSTORAGE_ENTRIES.load(Ordering::Relaxed)
}

pub fn noise_calls() -> i64 {
    NOISE_CALLS.load(Ordering::Relaxed)
}

pub fn lighting_calls() -> i64 {
    LIGHTING_CALLS.load(Ordering::Relaxed)
}

pub fn collision_calls() -> i64 {
    COLLISION_CALLS.load(Ordering::Relaxed)
}

pub fn compression_calls() -> i64 {
    COMPRESSION_CALLS.load(Ordering::Relaxed)
}

pub fn meshing_calls() -> i64 {
    MESHING_CALLS.load(Ordering::Relaxed)
}

pub fn redstone_calls() -> i64 {
    REDSTONE_CALLS.load(Ordering::Relaxed)
}

/// Formats any counter compactly with `K` / `M` / `B` / `T` suffixes so UI
/// labels and HUD rows stay fixed-width and never overflow.
pub fn format_compact(n: i64) -> String {
    let abs = n.unsigned_abs();
    let sign = if n < 0 { "-" } else { "" };
    if abs >= 1_000_000_000_000 {
        format!("{sign}{:.1}T", abs as f64 / 1_000_000_000_000.0)
    } else if abs >= 1_000_000_000 {
        format!("{sign}{:.1}B", abs as f64 / 1_000_000_000.0)
    } else if abs >= 1_000_000 {
        format!("{sign}{:.1}M", abs as f64 / 1_000_000.0)
    } else if abs >= 1_000 {
        format!("{sign}{:.1}K", abs as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn format_bitstorage_entries() -> String {
    format_compact(bitstorage_entries())
}
