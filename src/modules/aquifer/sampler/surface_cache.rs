//! Per-aquifer and cross-chunk surface-level caches.

use std::cell::RefCell;

const GLOBAL_SURFACE_CACHE_SIZE: usize = 65536;

/// Direct-mapped surface-level cache.
///
/// Aquifer queries stay inside a small neighbourhood of the chunk, so a flat
/// table avoids the SipHash cost of `HashMap<(i32, i32), i32>` on the hot path.
pub(super) struct SurfaceCache {
    keys: Vec<i64>,
    values: Vec<i32>,
    mask: usize,
}

impl SurfaceCache {
    const EMPTY_KEY: i64 = i64::MIN;

    pub(super) fn new(capacity: usize) -> Self {
        let size = capacity.next_power_of_two();
        Self {
            keys: vec![Self::EMPTY_KEY; size],
            values: vec![0; size],
            mask: size - 1,
        }
    }

    #[inline]
    fn key(x: i32, z: i32) -> i64 {
        ((x as i64) << 32) ^ (z as u32 as i64)
    }

    #[inline]
    fn hash(x: i32, z: i32) -> usize {
        let mut hash = (x as u32)
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add((z as u32).wrapping_mul(0x85EB_CA77));
        hash ^= hash >> 16;
        hash as usize
    }

    #[inline]
    pub(super) fn get(&self, x: i32, z: i32) -> Option<i32> {
        let slot = Self::hash(x, z) & self.mask;
        (self.keys[slot] == Self::key(x, z)).then_some(self.values[slot])
    }

    #[inline]
    pub(super) fn insert(&mut self, x: i32, z: i32, value: i32) {
        let slot = Self::hash(x, z) & self.mask;
        self.keys[slot] = Self::key(x, z);
        self.values[slot] = value;
    }

    fn clear(&mut self) {
        self.keys.fill(Self::EMPTY_KEY);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SurfaceConfig {
    dag_uid: u64,
    seed_lo: i64,
    seed_hi: i64,
}

/// Cross-chunk cache for the surface-level DAG.
///
/// `compile_bound` only returns DAGs that passed `compile_point_kernel`, which
/// rejects blend and beardifier contexts. Such a DAG is a pure function of its
/// noise graph and the positional random seed, so that pair is a complete
/// cache identity even when several chunks share the same quart column.
struct GlobalSurfaceCache {
    config: Option<SurfaceConfig>,
    levels: SurfaceCache,
}

impl GlobalSurfaceCache {
    fn new() -> Self {
        Self {
            config: None,
            levels: SurfaceCache::new(GLOBAL_SURFACE_CACHE_SIZE),
        }
    }

    fn configure(&mut self, config: SurfaceConfig) {
        if self.config != Some(config) {
            self.levels.clear();
            self.config = Some(config);
        }
    }

    #[inline(always)]
    fn get(&self, qx: i32, qz: i32) -> Option<i32> {
        self.levels.get(qx, qz)
    }

    #[inline]
    fn insert(&mut self, qx: i32, qz: i32, value: i32) {
        self.levels.insert(qx, qz, value);
    }
}

thread_local! {
    static GLOBAL_SURFACE_CACHE: RefCell<GlobalSurfaceCache> =
        RefCell::new(GlobalSurfaceCache::new());
}

pub(super) fn configure_global(dag_uid: u64, seed_lo: i64, seed_hi: i64) {
    GLOBAL_SURFACE_CACHE.with(|cache| {
        cache.borrow_mut().configure(SurfaceConfig {
            dag_uid,
            seed_lo,
            seed_hi,
        });
    });
}

#[inline(always)]
pub(super) fn get_global(qx: i32, qz: i32) -> Option<i32> {
    GLOBAL_SURFACE_CACHE.with(|cache| cache.borrow().get(qx, qz))
}

#[inline]
pub(super) fn insert_global(qx: i32, qz: i32, value: i32) {
    GLOBAL_SURFACE_CACHE.with(|cache| cache.borrow_mut().insert(qx, qz, value));
}
