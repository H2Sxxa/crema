//! Adaptive Rayon thread-pool scheduler that prevents oversubscription with Minecraft's
//! own `Worker-Main-*` threads and reserves CPU cores for the client render / server tick thread.
//!
//! - Tracks concurrent native compute invocations via `ACTIVE_NATIVE_TASKS`.
//! - When `ACTIVE_NATIVE_TASKS == 1` (single-chunk burst / teleport / standalone benchmark) and
//!   `work_items` exceeds the caller's threshold, dispatches onto Crema's bounded Rayon pool.
//! - When `ACTIVE_NATIVE_TASKS >= 2` (Minecraft's own `Worker-Main-*` pool is already saturating
//!   multiple cores across different chunks), executes sequentially on the caller's thread with
//!   L1-hot AVX2+FMA/JIT — zero wake-up jitter, zero thread oversubscription, smoother 1% Low FPS.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::config::CremaConfig;

static ACTIVE_NATIVE_TASKS: AtomicUsize = AtomicUsize::new(0);
static CREMA_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

/// RAII guard tracking how many threads are concurrently inside Crema's native compute kernels.
pub struct ActiveTaskGuard;

impl ActiveTaskGuard {
    #[inline]
    pub fn enter() -> (Self, usize) {
        let active = ACTIVE_NATIVE_TASKS.fetch_add(1, Ordering::AcqRel) + 1;
        (Self, active)
    }
}

impl Drop for ActiveTaskGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_NATIVE_TASKS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Computes the adaptive pool size:
/// - Respects `RAYON_NUM_THREADS` env var (for deterministic 1-core benchmarks).
/// - Respects explicit `config/crema.toml` `worker_threads > 0`.
/// - Otherwise uses half of logical cores clamped to `2..=8`, leaving headroom for the
///   client render thread and Minecraft's server tick / `Worker-Main-*` threads.
fn compute_pool_threads() -> usize {
    if let Ok(env_val) = std::env::var("RAYON_NUM_THREADS")
        && let Ok(n) = env_val.trim().parse::<usize>()
        && n > 0
    {
        return n;
    }
    let cfg = CremaConfig::worker_threads();
    if cfg > 0 {
        return cfg as usize;
    }
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    (logical / 2).clamp(2, 8)
}

/// Returns Crema's dedicated bounded Rayon thread pool.
pub fn crema_pool() -> &'static rayon::ThreadPool {
    CREMA_POOL.get_or_init(|| {
        let threads = compute_pool_threads();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("crema-worker-{i}"))
            .build()
            .unwrap_or_else(|_| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("failed to build fallback 1-thread rayon pool")
            })
    })
}

/// Enters an adaptive native compute scope.
///
/// Returns `(guard, Some(pool))` ONLY if `allow_parallel` is true, the pool has `> 1` threads,
/// and no other thread is concurrently running a native compute kernel (`active == 1`).
/// Otherwise returns `(guard, None)` so the caller executes sequentially on its own thread.
#[inline]
pub fn enter_adaptive(
    allow_parallel: bool,
) -> (ActiveTaskGuard, Option<&'static rayon::ThreadPool>) {
    let (guard, active) = ActiveTaskGuard::enter();
    if allow_parallel && active == 1 {
        let pool = crema_pool();
        if pool.current_num_threads() > 1 {
            return (guard, Some(pool));
        }
    }
    (guard, None)
}
