//! Per-`BiomeManager` zoom and quart biome cache.
//!
//! For Crema's point resolver this eagerly builds one dense chunk-region
//! resolver and precomputes the vanilla LCG zoom fiddles, so
//! `BiomeManager#getBiome` replays the exact eight-corner weighted selection in
//! pure JVM bytecode.

use mocha_jvm::jni::objects::{JObject, JValue};
use mocha_jvm::{
    Array, CachedClass, JvmObject, NativeContext, NativeError, mocha_class, mocha_class_impl,
    mocha_native,
};

use crate::bindings::mc::{McBiomeResolver, McHolder};
use crate::modules::biome::ChunkBiomeResolver;
use crate::modules::biome_point::{PointBiomeResolver, PointLeafState};
use crate::package::*;

const ENGINE_BIOME_QUART_CACHE: &str = pkg!("engine/BiomeQuartCache");
static ENGINE_BIOME_QUART_CACHE_CLASS: CachedClass = CachedClass::new();
const BIOME_QUART_CACHE_SIZE: i32 = 4096;
const BIOME_ZOOM_CACHE_CELLS: i32 = 6 * 128 * 6;
const BIOME_ZOOM_CACHE_DOUBLES: i32 = BIOME_ZOOM_CACHE_CELLS * 3;
const BIOME_ZOOM_LCG_MULTIPLIER: i64 = 6_364_136_223_846_793_005;
const BIOME_ZOOM_LCG_INCREMENT: i64 = 1_442_695_040_888_963_407;

/// Per-`BiomeManager` biome lookup cache.
///
/// Queries outside the prepared region (or non-Crema resolvers) fall back to
/// the direct-mapped quart cache and the original `BiomeResolver`.
#[mocha_class(ENGINE_BIOME_QUART_CACHE)]
pub struct BiomeQuartCache {
    resolver: McBiomeResolver,
    region_owner: McBiomeResolver,
    region_resolver: JvmObject,
    region_min_x: i32,
    region_min_y: i32,
    region_min_z: i32,
    region_size_x: i32,
    region_size_y: i32,
    region_size_z: i32,
    leaf_state: PointLeafState,
    keys: Array<i64>,
    values: Array<McHolder>,
    fiddles: Array<f64>,
    zoom_ready: bool,
    prepared: bool,
}

#[mocha_class_impl]
impl BiomeQuartCache {
    pub const CACHE_SIZE: i32 = 4096;
    const ZOOM_MAX_CELLS: i32 = 4608;

    pub fn new(keys: Array<i64>, values: Array<McHolder>, fiddles: Array<f64>) -> Self {
        Self {
            resolver: JvmObject::null().cast::<McBiomeResolver>(),
            region_owner: JvmObject::null().cast::<McBiomeResolver>(),
            region_resolver: JvmObject::null(),
            region_min_x: 0,
            region_min_y: 0,
            region_min_z: 0,
            region_size_x: 0,
            region_size_y: 0,
            region_size_z: 0,
            leaf_state: JvmObject::null().cast::<PointLeafState>(),
            keys,
            values,
            fiddles,
            zoom_ready: false,
            prepared: false,
        }
    }

    pub fn create() -> JvmObject {
        crate::modules::biome_quart::create_biome_quart_cache()
    }

    pub fn needs_prepare(&self) -> bool {
        !self.prepared
    }

    pub fn prepare_region(
        &self,
        resolver: JvmObject,
        seed: i64,
        chunk_x: i32,
        chunk_z: i32,
        min_y: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
    ) {
        let min_x: i32 = ((chunk_x << 4) - 2) >> 2;
        let min_z: i32 = ((chunk_z << 4) - 2) >> 2;
        // Mark prepared even on fallback so a non-Crema resolver never retries per block.
        self.prepared = true;
        self.zoom_ready = false;
        if resolver.is_instance::<PointBiomeResolver>() {
            let point: PointBiomeResolver = resolver.cast::<PointBiomeResolver>();
            let leaf_state_obj: JvmObject = PointBiomeResolver::leaf_state_object(point);
            let cells: i32 = size_x * size_y * size_z;
            let mut region: JvmObject = JvmObject::null();
            if leaf_state_obj == JvmObject::null() {
                region = JvmObject::null();
            } else if cells > 0 && cells <= Self::ZOOM_MAX_CELLS {
                region = PointBiomeResolver::prepare_region(
                    point,
                    min_x,
                    min_y,
                    min_z,
                    size_x,
                    size_y,
                    size_z,
                    seed,
                    self.fiddles,
                );
                if region != JvmObject::null() {
                    self.zoom_ready = true;
                }
            } else {
                region = PointBiomeResolver::create_region_resolver(
                    point, min_x, min_y, min_z, size_x, size_y, size_z,
                );
            }
            if region != JvmObject::null() {
                let resolver_bound: McBiomeResolver = resolver.cast::<McBiomeResolver>();
                self.resolver = resolver_bound;
                self.region_owner = resolver_bound;
                self.region_resolver = region;
                self.region_min_x = min_x;
                self.region_min_y = min_y;
                self.region_min_z = min_z;
                self.region_size_x = size_x;
                self.region_size_y = size_y;
                self.region_size_z = size_z;
                self.leaf_state = leaf_state_obj.cast::<PointLeafState>();
                return;
            }
        }
        self.region_owner = JvmObject::null().cast::<McBiomeResolver>();
        self.region_resolver = JvmObject::null();
        self.region_size_x = 0;
        self.region_size_y = 0;
        self.region_size_z = 0;
        self.zoom_ready = false;
    }

    /// Replays vanilla `BiomeManager#getBiome` eight-corner weighted selection
    /// using precomputed fiddles and the dense region resolver.
    pub fn resolve_zoomed(&self, x: i32, y: i32, z: i32) -> McHolder {
        let null_holder: McHolder = JvmObject::null().cast::<McHolder>();
        if !self.zoom_ready || self.region_resolver == JvmObject::null() {
            return null_holder;
        }
        let jx: i32 = x - 2;
        let jy: i32 = y - 2;
        let jz: i32 = z - 2;
        let qx: i32 = jx >> 2;
        let qy: i32 = jy >> 2;
        let qz: i32 = jz >> 2;
        if qx < self.region_min_x
            || qx + 1 >= self.region_min_x + self.region_size_x
            || qy < self.region_min_y
            || qy + 1 >= self.region_min_y + self.region_size_y
            || qz < self.region_min_z
            || qz + 1 >= self.region_min_z + self.region_size_z
        {
            return null_holder;
        }
        let fx: f64 = (jx & 3) as f64 / 4.0;
        let fy: f64 = (jy & 3) as f64 / 4.0;
        let fz: f64 = (jz & 3) as f64 / 4.0;
        let fxm1: f64 = fx - 1.0;
        let fym1: f64 = fy - 1.0;
        let fzm1: f64 = fz - 1.0;
        let size_x: i32 = self.region_size_x;
        let size_y: i32 = self.region_size_y;
        let stride_y: i32 = 3;
        let stride_x: i32 = size_y * 3;
        let stride_z: i32 = size_x * size_y * 3;
        let base: i32 = ((qz - self.region_min_z) * size_x + (qx - self.region_min_x)) * size_y
            + (qy - self.region_min_y);
        let fiddles_base: i32 = base * 3;
        let fiddles: Array<f64> = self.fiddles;
        let mut best: i32 = 0;
        let mut best_distance: f64 = 64.0;
        let mut i: i32 = 0;
        while i < 8 {
            let mut dx: f64 = fx;
            let mut dy: f64 = fy;
            let mut dz: f64 = fz;
            let mut offset: i32 = fiddles_base;
            if (i & 4) != 0 {
                dx = fxm1;
                offset = offset + stride_x;
            }
            if (i & 2) != 0 {
                dy = fym1;
                offset = offset + stride_y;
            }
            if (i & 1) != 0 {
                dz = fzm1;
                offset = offset + stride_z;
            }
            let f1: f64 = fiddles[offset];
            let f2: f64 = fiddles[offset + 1];
            let f3: f64 = fiddles[offset + 2];
            let dz_term: f64 = dz + f3;
            let dy_term: f64 = dy + f2;
            let dx_term: f64 = dx + f1;
            let distance: f64 = dz_term * dz_term + dy_term * dy_term + dx_term * dx_term;
            if distance < best_distance {
                best_distance = distance;
                best = i;
            }
            i = i + 1;
        }
        let chosen_x: i32 = qx + ((best >> 2) & 1);
        let chosen_y: i32 = qy + ((best >> 1) & 1);
        let chosen_z: i32 = qz + (best & 1);
        let region: ChunkBiomeResolver = self.region_resolver.cast::<ChunkBiomeResolver>();
        let leaf: i32 = region.leaf_index(chosen_x, chosen_y, chosen_z);
        if leaf < 0 {
            return McBiomeResolver::get_noise_biome(
                self.region_owner,
                chosen_x,
                chosen_y,
                chosen_z,
            );
        }
        PointLeafState::set(self.leaf_state, leaf);
        region.get_noise_biome(chosen_x, chosen_y, chosen_z)
    }

    pub fn resolve(&self, resolver: McBiomeResolver, qx: i32, qy: i32, qz: i32) -> McHolder {
        if self.region_resolver != JvmObject::null()
            && self.region_owner == resolver
            && qx >= self.region_min_x
            && qx < self.region_min_x + self.region_size_x
            && qy >= self.region_min_y
            && qy < self.region_min_y + self.region_size_y
            && qz >= self.region_min_z
            && qz < self.region_min_z + self.region_size_z
        {
            let region: ChunkBiomeResolver = self.region_resolver.cast::<ChunkBiomeResolver>();
            let leaf: i32 = region.leaf_index(qx, qy, qz);
            if leaf < 0 {
                return McBiomeResolver::get_noise_biome(resolver, qx, qy, qz);
            }
            PointLeafState::set(self.leaf_state, leaf);
            return region.get_noise_biome(qx, qy, qz);
        }

        if self.resolver != resolver {
            self.resolver = resolver;
            let null_holder: McHolder = JvmObject::null().cast::<McHolder>();
            let mut index: i32 = 0;
            while index < Self::CACHE_SIZE {
                self.values[index] = null_holder;
                index = index + 1;
            }
        }

        let key: i64 = ((qx as i64 & 16777215i64) << 40)
            | ((qz as i64 & 16777215i64) << 16)
            | (qy as i64 & 65535i64);
        let index: i32 = ((key as i32) ^ ((key >> 32) as i32)) & (Self::CACHE_SIZE - 1);
        if self.keys[index] == key {
            let cached: McHolder = self.values[index];
            let null_holder: McHolder = JvmObject::null().cast::<McHolder>();
            if cached != null_holder {
                return cached;
            }
        }

        let value: McHolder = McBiomeResolver::get_noise_biome(resolver, qx, qy, qz);
        self.keys[index] = key;
        self.values[index] = value;
        value
    }
}

#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn create_biome_quart_cache(ctx: &mut NativeContext) -> Result<JvmObject, NativeError> {
    let mut env = ctx.env()?;
    let cache_cls = ENGINE_BIOME_QUART_CACHE_CLASS.get(&mut env, ENGINE_BIOME_QUART_CACHE)?;
    let keys = env.new_long_array(BIOME_QUART_CACHE_SIZE)?;
    let holder_cls = env.find_class("net/minecraft/core/Holder")?;
    let values = env.new_object_array(BIOME_QUART_CACHE_SIZE, holder_cls, JObject::null())?;
    let fiddles = env.new_double_array(BIOME_ZOOM_CACHE_DOUBLES)?;
    let cache = env.new_object(
        cache_cls,
        "([J[Lnet/minecraft/core/Holder;[D)V",
        &[
            JValue::Object(&keys),
            JValue::Object(&values),
            JValue::Object(&fiddles),
        ],
    )?;
    Ok(JvmObject::from_local(cache))
}

pub(crate) fn fill_zoom_fiddles_native(
    fiddles: &mut [f64],
    seed: i64,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
) {
    let next = |state: i64, value: i64| {
        state
            .wrapping_mul(
                state
                    .wrapping_mul(BIOME_ZOOM_LCG_MULTIPLIER)
                    .wrapping_add(BIOME_ZOOM_LCG_INCREMENT),
            )
            .wrapping_add(value)
    };
    let fiddle = |state: i64| {
        let index = (((state >> 24) & 1023) as i32) as f64;
        (index / 1024.0 - 0.5) * 0.9
    };
    let sx = size_x as usize;
    let sy = size_y as usize;
    let sz = size_z as usize;
    for zi in 0..sz {
        let cz = (min_z + zi as i32) as i64;
        for xi in 0..sx {
            let cx = (min_x + xi as i32) as i64;
            for yi in 0..sy {
                let cy = (min_y + yi as i32) as i64;
                let mut state = seed;
                state = next(state, cx);
                state = next(state, cy);
                state = next(state, cz);
                state = next(state, cx);
                state = next(state, cy);
                state = next(state, cz);
                let f1 = fiddle(state);
                state = next(state, seed);
                let f2 = fiddle(state);
                state = next(state, seed);
                let f3 = fiddle(state);
                let base = ((zi * sx + xi) * sy + yi) * 3;
                fiddles[base] = f1;
                fiddles[base + 1] = f2;
                fiddles[base + 2] = f3;
            }
        }
    }
}
