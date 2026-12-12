//! Low-frequency density volume counters and fallback diagnostics.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

static TOTAL_VOLUMES: AtomicUsize = AtomicUsize::new(0);
static NATIVE_VOLUMES: AtomicUsize = AtomicUsize::new(0);
static FALLBACK_VOLUMES: AtomicUsize = AtomicUsize::new(0);
static NATIVE_VOXELS: AtomicU64 = AtomicU64::new(0);
static FALLBACK_VOXELS: AtomicU64 = AtomicU64::new(0);
static COMPILE_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);
static COMPILE_FALLBACKS: AtomicUsize = AtomicUsize::new(0);
static COMPILE_FALLBACK_REASONS: OnceLock<Mutex<Vec<(String, usize)>>> = OnceLock::new();
static FALLBACK_DETAILS: OnceLock<Mutex<Vec<FallbackBucket>>> = OnceLock::new();
static EXCEPTION_LOGS: AtomicUsize = AtomicUsize::new(0);

struct FallbackBucket {
    reason: String,
    count: usize,
    voxels: u64,
    max_voxels: u64,
}

fn compile_fallback_reasons() -> &'static Mutex<Vec<(String, usize)>> {
    COMPILE_FALLBACK_REASONS.get_or_init(|| Mutex::new(Vec::new()))
}

fn fallback_details() -> &'static Mutex<Vec<FallbackBucket>> {
    FALLBACK_DETAILS.get_or_init(|| Mutex::new(Vec::new()))
}

fn enabled() -> bool {
    crate::trace::enabled()
}

#[derive(Clone, Copy)]
pub(super) struct VolumeTrace {
    dims: (i32, i32, i32),
}

impl VolumeTrace {
    pub(super) fn new(size_x: i32, size_y: i32, size_z: i32) -> Self {
        Self {
            dims: (size_x, size_y, size_z),
        }
    }

    pub(super) fn unknown() -> Self {
        Self::new(0, 0, 0)
    }

    pub(super) fn native(&self, voxels: u64) {
        if !enabled() {
            return;
        }
        record_native_volume(voxels);
    }

    pub(super) fn fallback(&self, reason: &str) {
        if !enabled() {
            return;
        }
        record_fallback_volume_shaped(reason, self.dims.0, self.dims.1, self.dims.2);
    }
}

pub(super) fn should_log_exception() -> bool {
    if !enabled() {
        return false;
    }
    EXCEPTION_LOGS.fetch_add(1, Ordering::Relaxed) < 8
}

pub(super) fn record_compile_attempt() {
    if !enabled() {
        return;
    }
    COMPILE_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn record_compile_fallback(reason: &str) {
    if !enabled() {
        return;
    }
    let fallback = COMPILE_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
    let mut buckets = compile_fallback_reasons()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = buckets.iter_mut().find(|(name, _)| name == reason) {
        entry.1 += 1;
    } else {
        buckets.push((reason.to_owned(), 1));
    }
    if fallback <= 8 {
        eprintln!("[crema] DensitySampler DAG fallback #{fallback} (unsupported node: {reason})");
    }
    let attempts = COMPILE_ATTEMPTS.load(Ordering::Relaxed);
    if attempts % 64 == 0 {
        let top = buckets
            .iter()
            .max_by_key(|(_, count)| *count)
            .map(|(name, count)| format!("{name} x{count}"))
            .unwrap_or_else(|| "n/a".to_owned());
        eprintln!(
            "[crema] density DAG compiles: attempts={attempts}, fallback={fallback} ({:.0}%), top={top}",
            (fallback as f64 / attempts as f64) * 100.0,
        );
    }
}

fn record_native_volume(voxels: u64) {
    let total = TOTAL_VOLUMES.fetch_add(1, Ordering::Relaxed) + 1;
    NATIVE_VOLUMES.fetch_add(1, Ordering::Relaxed);
    NATIVE_VOXELS.fetch_add(voxels, Ordering::Relaxed);
    log_periodic(total);
}

fn record_fallback_volume_shaped(reason: &str, size_x: i32, size_y: i32, size_z: i32) {
    let voxels = if size_x > 0 && size_y > 0 && size_z > 0 {
        size_x as u64 * size_y as u64 * size_z as u64
    } else {
        0
    };
    let total = TOTAL_VOLUMES.fetch_add(1, Ordering::Relaxed) + 1;
    let fallback = FALLBACK_VOLUMES.fetch_add(1, Ordering::Relaxed) + 1;
    FALLBACK_VOXELS.fetch_add(voxels, Ordering::Relaxed);
    {
        let mut details = fallback_details()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(bucket) = details.iter_mut().find(|bucket| bucket.reason == reason) {
            bucket.count += 1;
            bucket.voxels = bucket.voxels.saturating_add(voxels);
            bucket.max_voxels = bucket.max_voxels.max(voxels);
        } else {
            details.push(FallbackBucket {
                reason: reason.to_owned(),
                count: 1,
                voxels,
                max_voxels: voxels,
            });
        }
    }
    if fallback <= 16 {
        eprintln!(
            "[crema] density volume fallback #{fallback}: {reason} [{}x{}x{}={} voxels]",
            size_x, size_y, size_z, voxels
        );
    }
    log_periodic(total);
}

fn log_periodic(total: usize) {
    if total % 512 != 0 {
        return;
    }
    let native = NATIVE_VOLUMES.load(Ordering::Relaxed);
    let fallback = FALLBACK_VOLUMES.load(Ordering::Relaxed);
    let native_voxels = NATIVE_VOXELS.load(Ordering::Relaxed);
    let fallback_voxels = FALLBACK_VOXELS.load(Ordering::Relaxed);
    let total_voxels = native_voxels.saturating_add(fallback_voxels);
    let details = fallback_details()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let top_count = details.iter().max_by_key(|bucket| bucket.count);
    let top_voxels = details.iter().max_by_key(|bucket| bucket.voxels);
    let top_count_text = top_count
        .map(|bucket| format!("{} x{}", bucket.reason, bucket.count))
        .unwrap_or_else(|| "n/a".to_owned());
    let top_voxels_text = top_voxels
        .map(|bucket| {
            format!(
                "{} ({} vox, max {})",
                bucket.reason, bucket.voxels, bucket.max_voxels
            )
        })
        .unwrap_or_else(|| "n/a".to_owned());
    eprintln!(
        "[crema] density volumes: native={native} ({native_voxels} vox), fallback={fallback} ({fallback_voxels} vox), calls={:.0}% fallback, voxels={:.1}% fallback",
        (fallback as f64 / total as f64) * 100.0,
        if total_voxels == 0 {
            0.0
        } else {
            (fallback_voxels as f64 / total_voxels as f64) * 100.0
        },
    );
    eprintln!("[crema] density fallback top count: {top_count_text}");
    eprintln!("[crema] density fallback top voxels: {top_voxels_text}");
}
