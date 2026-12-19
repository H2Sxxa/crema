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

use crate::bindings::jdk::JavaDouble;
use crate::bindings::mc::McHolder;
use crate::modules::biome::ChunkBiomeResolverCore;
use crate::modules::biome_point::{PointBiomeResolverCore, PointLeafState};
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
    resolver: JvmObject,
    region_owner: JvmObject,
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
}

#[mocha_class_impl]
impl BiomeQuartCache {
    pub const CACHE_SIZE: i32 = 4096;
    const ZOOM_MAX_CELLS: i32 = 4608;

    pub fn new(keys: Array<i64>, values: Array<McHolder>, fiddles: Array<f64>) -> Self {
        Self {
            resolver: JvmObject::null(),
            region_owner: JvmObject::null(),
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
        }
    }

    pub fn create() -> JvmObject {
        crate::modules::biome_quart::create_biome_quart_cache()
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
        self.zoom_ready = false;
        if resolver.is_instance::<PointBiomeResolverCore>() {
            let point: PointBiomeResolverCore = resolver.cast::<PointBiomeResolverCore>();
            let leaf_state_obj: JvmObject = PointBiomeResolverCore::leaf_state_object(point);
            let cells: i32 = size_x * size_y * size_z;
            let mut region: JvmObject = JvmObject::null();
            if leaf_state_obj == JvmObject::null() {
                region = JvmObject::null();
            } else if cells > 0 && cells <= Self::ZOOM_MAX_CELLS {
                region = PointBiomeResolverCore::prepare_region(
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
                region = PointBiomeResolverCore::create_region_resolver(
                    point, min_x, min_y, min_z, size_x, size_y, size_z,
                );
            }
            if region != JvmObject::null() {
                self.resolver = resolver;
                self.region_owner = resolver;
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
        self.region_owner = JvmObject::null();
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
        let fx: f64 = (jx & 3) as f64 * 0.25;
        let fy: f64 = (jy & 3) as f64 * 0.25;
        let fz: f64 = (jz & 3) as f64 * 0.25;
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
        let o0: i32 = fiddles_base;
        let o1: i32 = o0 + stride_z;
        let o2: i32 = o0 + stride_y;
        let o3: i32 = o2 + stride_z;
        let o4: i32 = o0 + stride_x;
        let o5: i32 = o4 + stride_z;
        let o6: i32 = o4 + stride_y;
        let o7: i32 = o6 + stride_z;
        // Fiddles stay in [-0.45, 0.45] and corner offsets in [0, 0.75], so
        // every squared distance is below 64 and corner 0 is a valid initial
        // best. Finite non-negative doubles are ordered by their raw long
        // bits, so `(bits - best_bits) >> 63` is an all-ones mask exactly when
        // `bits < best_bits`; this keeps the strict `<` tie-breaking branchless.
        let t0z: f64 = fz + fiddles[o0 + 2];
        let t0y: f64 = fy + fiddles[o0 + 1];
        let t0x: f64 = fx + fiddles[o0];
        let mut best_bits: i64 =
            JavaDouble::double_to_raw_long_bits((t0z * t0z + t0y * t0y) + t0x * t0x);
        let mut best: i64 = 0;
        let t1z: f64 = fzm1 + fiddles[o1 + 2];
        let t1y: f64 = fy + fiddles[o1 + 1];
        let t1x: f64 = fx + fiddles[o1];
        let bits1: i64 = JavaDouble::double_to_raw_long_bits((t1z * t1z + t1y * t1y) + t1x * t1x);
        let mask1: i64 = (bits1 - best_bits) >> 63;
        best_bits = best_bits ^ ((best_bits ^ bits1) & mask1);
        best = best ^ ((best ^ 1i64) & mask1);
        let t2z: f64 = fz + fiddles[o2 + 2];
        let t2y: f64 = fym1 + fiddles[o2 + 1];
        let t2x: f64 = fx + fiddles[o2];
        let bits2: i64 = JavaDouble::double_to_raw_long_bits((t2z * t2z + t2y * t2y) + t2x * t2x);
        let mask2: i64 = (bits2 - best_bits) >> 63;
        best_bits = best_bits ^ ((best_bits ^ bits2) & mask2);
        best = best ^ ((best ^ 2i64) & mask2);
        let t3z: f64 = fzm1 + fiddles[o3 + 2];
        let t3y: f64 = fym1 + fiddles[o3 + 1];
        let t3x: f64 = fx + fiddles[o3];
        let bits3: i64 = JavaDouble::double_to_raw_long_bits((t3z * t3z + t3y * t3y) + t3x * t3x);
        let mask3: i64 = (bits3 - best_bits) >> 63;
        best_bits = best_bits ^ ((best_bits ^ bits3) & mask3);
        best = best ^ ((best ^ 3i64) & mask3);
        let t4z: f64 = fz + fiddles[o4 + 2];
        let t4y: f64 = fy + fiddles[o4 + 1];
        let t4x: f64 = fxm1 + fiddles[o4];
        let bits4: i64 = JavaDouble::double_to_raw_long_bits((t4z * t4z + t4y * t4y) + t4x * t4x);
        let mask4: i64 = (bits4 - best_bits) >> 63;
        best_bits = best_bits ^ ((best_bits ^ bits4) & mask4);
        best = best ^ ((best ^ 4i64) & mask4);
        let t5z: f64 = fzm1 + fiddles[o5 + 2];
        let t5y: f64 = fy + fiddles[o5 + 1];
        let t5x: f64 = fxm1 + fiddles[o5];
        let bits5: i64 = JavaDouble::double_to_raw_long_bits((t5z * t5z + t5y * t5y) + t5x * t5x);
        let mask5: i64 = (bits5 - best_bits) >> 63;
        best_bits = best_bits ^ ((best_bits ^ bits5) & mask5);
        best = best ^ ((best ^ 5i64) & mask5);
        let t6z: f64 = fz + fiddles[o6 + 2];
        let t6y: f64 = fym1 + fiddles[o6 + 1];
        let t6x: f64 = fxm1 + fiddles[o6];
        let bits6: i64 = JavaDouble::double_to_raw_long_bits((t6z * t6z + t6y * t6y) + t6x * t6x);
        let mask6: i64 = (bits6 - best_bits) >> 63;
        best_bits = best_bits ^ ((best_bits ^ bits6) & mask6);
        best = best ^ ((best ^ 6i64) & mask6);
        let t7z: f64 = fzm1 + fiddles[o7 + 2];
        let t7y: f64 = fym1 + fiddles[o7 + 1];
        let t7x: f64 = fxm1 + fiddles[o7];
        let bits7: i64 = JavaDouble::double_to_raw_long_bits((t7z * t7z + t7y * t7y) + t7x * t7x);
        let mask7: i64 = (bits7 - best_bits) >> 63;
        best = best ^ ((best ^ 7i64) & mask7);
        let best_i: i32 = best as i32;
        let chosen_x: i32 = qx + ((best_i >> 2) & 1);
        let chosen_y: i32 = qy + ((best_i >> 1) & 1);
        let chosen_z: i32 = qz + (best_i & 1);
        let region: ChunkBiomeResolverCore =
            self.region_resolver.cast::<ChunkBiomeResolverCore>();
        let leaf: i32 = region.leaf_index(chosen_x, chosen_y, chosen_z);
        if leaf < 0 {
            let owner: PointBiomeResolverCore =
                self.region_owner.cast::<PointBiomeResolverCore>();
            return PointBiomeResolverCore::get_noise_biome(
                owner,
                chosen_x,
                chosen_y,
                chosen_z,
            );
        }
        PointLeafState::set(self.leaf_state, leaf);
        region.get_noise_biome(chosen_x, chosen_y, chosen_z)
    }

    pub fn resolve(&self, resolver: JvmObject, qx: i32, qy: i32, qz: i32) -> McHolder {
        let null_holder: McHolder = JvmObject::null().cast::<McHolder>();
        if !resolver.is_instance::<PointBiomeResolverCore>() {
            return null_holder;
        }
        if self.region_resolver != JvmObject::null()
            && self.region_owner == resolver
            && qx >= self.region_min_x
            && qx < self.region_min_x + self.region_size_x
            && qy >= self.region_min_y
            && qy < self.region_min_y + self.region_size_y
            && qz >= self.region_min_z
            && qz < self.region_min_z + self.region_size_z
        {
            let region: ChunkBiomeResolverCore =
                self.region_resolver.cast::<ChunkBiomeResolverCore>();
            let leaf: i32 = region.leaf_index(qx, qy, qz);
            if leaf < 0 {
                let point: PointBiomeResolverCore = resolver.cast::<PointBiomeResolverCore>();
                return PointBiomeResolverCore::get_noise_biome(point, qx, qy, qz);
            }
            PointLeafState::set(self.leaf_state, leaf);
            return region.get_noise_biome(qx, qy, qz);
        }

        if self.resolver != resolver {
            if self.resolver != JvmObject::null() {
                let mut index: i32 = 0;
                while index < Self::CACHE_SIZE {
                    self.values[index] = null_holder;
                    index = index + 1;
                }
            }
            self.resolver = resolver;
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

        let point: PointBiomeResolverCore = resolver.cast::<PointBiomeResolverCore>();
        let value: McHolder = PointBiomeResolverCore::get_noise_biome(point, qx, qy, qz);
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
