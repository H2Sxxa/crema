//! Embree-style flat SoA 6D Biome SIMD BVH replacing Java `Climate$RTree` traversal.
//!
//! Compiles MC 26.3's `Climate$ParameterList` (`Climate$RTree`) once per world into a
//! contiguous cache-friendly flat SoA 7D BVH (6 climate parameters + `offset`) paired with
//! a compact `Holder<Biome>[]` palette. On each chunk (`MultiNoiseBiomeSource#createResolverForChunk`),
//! resolves all `size_x * size_y * size_z` (typically 1,536) biome cells in one coarse-boundary
//! AVX2 batch call, returning a pure-JVM `CremaChunkBiomeResolver` with O(1) array lookup
//! (zero `TargetPoint` allocations, zero `RTree` pointer chasing, zero per-query JNI).

use std::cell::RefCell;
use std::sync::{Arc, Once};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JIntArray, JObject, JObjectArray, JValue};
use mocha_jvm::{
    Array, CachedClass, IdentityCache, JvmObject, NativeContext, NativeError, mocha_class,
    mocha_class_impl, mocha_native, with_array_critical, with_array_critical_mut,
};

use crate::bindings::jdk::JavaSystem;
use crate::bindings::mc::{
    McBiomeResolver, McClimateParameter, McClimateParameterList, McClimateRTree,
    McClimateRTreeLeaf, McClimateRTreeNode, McClimateRTreeSubTree, McClimateSampler,
    McDensityBuffer, McDensitySamplerBound, McDensityVolume, McHolder, McMultiNoiseBiomeSource,
};
use crate::config::CremaModule;
use crate::modules::density_vm::{self, CompiledDag};
use crate::package::*;
use crate::stats;

const ENGINE_BIOME_RESOLVER: &str = pkg!("engine/CremaChunkBiomeResolver");
static ENGINE_BIOME_RESOLVER_CLASS: CachedClass = CachedClass::new();
const ENGINE_POINT_BIOME_RESOLVER: &str = pkg!("engine/CremaPointBiomeResolver");
static ENGINE_POINT_BIOME_RESOLVER_CLASS: CachedClass = CachedClass::new();
const ENGINE_BIOME_QUART_CACHE: &str = pkg!("engine/BiomeQuartCache");
static ENGINE_BIOME_QUART_CACHE_CLASS: CachedClass = CachedClass::new();
const BIOME_QUART_CACHE_SIZE: i32 = 4096;
const BIOME_ZOOM_CACHE_CELLS: i32 = 6 * 128 * 6;
const BIOME_ZOOM_CACHE_DOUBLES: i32 = BIOME_ZOOM_CACHE_CELLS * 3;
const BIOME_ZOOM_LCG_MULTIPLIER: i64 = 6_364_136_223_846_793_005;
const BIOME_ZOOM_LCG_INCREMENT: i64 = 1_442_695_040_888_963_407;

/// Declarative pure-JVM `BiomeResolver` backed by `(palette: Holder[], indices: int[])`
/// for O(1) zero-JNI, zero-allocation chunk biome lookup.
#[mocha_class(ENGINE_BIOME_RESOLVER, implements = [McBiomeResolver])]
#[derive(Clone, Copy)]
pub struct ChunkBiomeResolver {
    #[rename("minX")]
    min_x: i32,
    #[rename("minY")]
    min_y: i32,
    #[rename("minZ")]
    min_z: i32,
    #[rename("sizeX")]
    size_x: i32,
    #[rename("sizeY")]
    size_y: i32,
    palette: mocha_jvm::Array<McHolder>,
    indices: mocha_jvm::Array<i32>,
}

#[mocha_class_impl]
impl ChunkBiomeResolver {
    pub fn new(
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_x: i32,
        size_y: i32,
        palette: mocha_jvm::Array<McHolder>,
        indices: mocha_jvm::Array<i32>,
    ) -> Self {
        Self {
            min_x,
            min_y,
            min_z,
            size_x,
            size_y,
            palette,
            indices,
        }
    }

    #[rename("getNoiseBiome")]
    pub fn get_noise_biome(&self, x: i32, y: i32, z: i32) -> McHolder {
        let idx: i32 =
            ((z - self.min_z) * self.size_x + (x - self.min_x)) * self.size_y + (y - self.min_y);
        self.palette[self.indices[idx]]
    }
}

/// Pure-JVM `BiomeResolver` for carvers and other sparse point queries.
///
/// Each query enters native code once: the six climate samplers and the flat
/// BVH are resolved there, with the Java sampler used only as a fallback.
#[mocha_class(ENGINE_POINT_BIOME_RESOLVER, implements = [McBiomeResolver])]
#[derive(Clone, Copy)]
pub struct PointBiomeResolver {
    source: McMultiNoiseBiomeSource,
    sampler: McClimateSampler,
}

#[mocha_class_impl]
impl PointBiomeResolver {
    pub fn new(source: McMultiNoiseBiomeSource, sampler: McClimateSampler) -> Self {
        Self { source, sampler }
    }

    #[rename("crema$createRegionResolver")]
    pub fn create_region_resolver(
        &self,
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
    ) -> JvmObject {
        crate::modules::biome::create_chunk_biome_resolver_object(
            self.source,
            self.sampler,
            min_x,
            min_y,
            min_z,
            size_x,
            size_y,
            size_z,
        )
    }

    #[rename("crema$prepareRegion")]
    pub fn prepare_region(
        &self,
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
        seed: i64,
        fiddles: Array<f64>,
    ) -> JvmObject {
        crate::modules::biome::prepare_point_biome_region_object(
            self.source,
            self.sampler,
            min_x,
            min_y,
            min_z,
            size_x,
            size_y,
            size_z,
            seed,
            fiddles,
        )
    }

    #[rename("getNoiseBiome")]
    pub fn get_noise_biome(&self, x: i32, y: i32, z: i32) -> McHolder {
        crate::modules::biome::resolve_point_biome_object(self.source, self.sampler, x, y, z)
    }
}

/// Per-`BiomeManager` biome lookup cache.
///
/// For Crema's point resolver it eagerly builds one dense chunk-region resolver
/// and precomputes the vanilla LCG zoom fiddles, so `BiomeManager#getBiome`
/// replays the exact eight-corner weighted selection in pure JVM bytecode.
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
            keys,
            values,
            fiddles,
            zoom_ready: false,
            prepared: false,
        }
    }

    pub fn create() -> JvmObject {
        crate::modules::biome::create_biome_quart_cache()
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
            let cells: i32 = size_x * size_y * size_z;
            let mut region: JvmObject = JvmObject::null();
            if cells > 0 && cells <= Self::ZOOM_MAX_CELLS {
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

struct PointClimatePlan {
    source: GlobalRef,
    sampler: GlobalRef,
    bvh: Arc<FlatBiomeBvh>,
    palette: GlobalRef,
    dims: [Arc<CompiledDag>; 6],
}

thread_local! {
    static POINT_CLIMATE_PLAN: RefCell<Option<Arc<PointClimatePlan>>> = const { RefCell::new(None) };
}

static POINT_CLIMATE_FALLBACK: [Once; 6] = [
    Once::new(),
    Once::new(),
    Once::new(),
    Once::new(),
    Once::new(),
    Once::new(),
];

fn build_point_climate_plan(
    env: &mut JNIEnv<'_>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
) -> Result<Option<PointClimatePlan>, NativeError> {
    let param_list = McMultiNoiseBiomeSource::parameters(env, source)?;
    if param_list.is_null() {
        return Ok(None);
    }
    let Some((bvh, palette)) = get_or_compile_biome_bvh(env, &param_list)? else {
        return Ok(None);
    };

    let bounds = [
        McClimateSampler::temperature(env, sampler)?,
        McClimateSampler::humidity(env, sampler)?,
        McClimateSampler::continentalness(env, sampler)?,
        McClimateSampler::erosion(env, sampler)?,
        McClimateSampler::depth(env, sampler)?,
        McClimateSampler::weirdness(env, sampler)?,
    ];
    let mut dims = Vec::with_capacity(6);
    for (index, bound) in bounds.iter().enumerate() {
        let bound_sampler = McDensitySamplerBound::sampler(env, bound)?;
        let context = McDensitySamplerBound::context(env, bound)?;
        let Some(dag) = density_vm::compile_point_kernel(env, &bound_sampler, &context)? else {
            if crate::trace::enabled() {
                POINT_CLIMATE_FALLBACK[index].call_once(|| {
                    eprintln!("[crema] biome point climate dim {index} unavailable");
                });
            }
            return Ok(None);
        };
        dims.push(dag);
    }
    let dims: [Arc<CompiledDag>; 6] = match dims.try_into() {
        Ok(dims) => dims,
        Err(_) => return Ok(None),
    };

    Ok(Some(PointClimatePlan {
        source: env.new_global_ref(source)?,
        sampler: env.new_global_ref(sampler)?,
        bvh,
        palette,
        dims,
    }))
}

fn get_point_climate_plan(
    env: &mut JNIEnv<'_>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
) -> Result<Option<Arc<PointClimatePlan>>, NativeError> {
    if let Some(plan) = POINT_CLIMATE_PLAN.with(|cell| cell.borrow().clone()) {
        if env.is_same_object(plan.source.as_obj(), source)?
            && env.is_same_object(plan.sampler.as_obj(), sampler)?
        {
            return Ok(Some(plan));
        }
    }
    if crate::trace::enabled() {
        eprintln!("[crema] biome point climate plan rebuild");
    }

    let Some(plan) = build_point_climate_plan(env, source, sampler)? else {
        return Ok(None);
    };
    let plan = Arc::new(plan);
    POINT_CLIMATE_PLAN.with(|cell| *cell.borrow_mut() = Some(plan.clone()));
    Ok(Some(plan))
}

fn fallback_point_biome<'local>(
    env: &mut JNIEnv<'local>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
    x: i32,
    y: i32,
    z: i32,
) -> Result<JObject<'local>, NativeError> {
    let target = McClimateSampler::sample(env, sampler, x, y, z)?;
    McMultiNoiseBiomeSource::get_noise_biome(env, source, &target)
}

#[inline]
fn biome_avx2_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Leaf node storing a 7D quantized climate bounding box and its palette index.
#[derive(Clone, Copy, Debug)]
pub struct BiomeLeaf {
    pub min: [i32; 7],
    pub max: [i32; 7],
    pub palette_idx: i32,
}

/// Embree-style flat SoA 8-wide internal BVH node over 7D quantized climate space.
#[derive(Clone, Copy, Debug)]
#[repr(align(32))]
pub struct FlatBvhNode {
    pub child_min: [[i32; 8]; 7],
    pub child_max: [[i32; 8]; 7],
    /// `>= 0`: index into `FlatBiomeBvh::nodes`; `< 0`: `!leaf_idx` into `FlatBiomeBvh::leaves`.
    pub child_ref: [i32; 8],
    pub count: u8,
}

/// Cache-friendly flat SoA 7D BVH matching vanilla `Climate$RTree` exact search & tie-breaking.
pub struct FlatBiomeBvh {
    pub nodes: Vec<FlatBvhNode>,
    pub leaves: Vec<BiomeLeaf>,
    /// `>= 0`: root node index; `< 0`: `!leaf_idx` (single-leaf tree).
    pub root: i32,
}

#[inline(always)]
fn leaf_dist_sq(leaf: &BiomeLeaf, target: &[i32; 7]) -> i64 {
    let mut sum = 0i64;
    for d in 0..7 {
        let t = target[d] as i64;
        let d_hi = t - (leaf.max[d] as i64);
        let d_lo = (leaf.min[d] as i64) - t;
        let axis = d_hi.max(d_lo).max(0);
        sum += axis * axis;
    }
    sum
}

#[inline(always)]
fn node_child_dists_scalar(node: &FlatBvhNode, target: &[i32; 7]) -> [i64; 8] {
    let mut out = [i64::MAX; 8];
    let n = node.count as usize;
    for k in 0..n {
        let mut sum = 0i64;
        for d in 0..7 {
            let t = target[d] as i64;
            let d_hi = t - (node.child_max[d][k] as i64);
            let d_lo = (node.child_min[d][k] as i64) - t;
            let axis = d_hi.max(d_lo).max(0);
            sum += axis * axis;
        }
        out[k] = sum;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn node_child_dists_avx2(node: &FlatBvhNode, target: &[i32; 7]) -> [i64; 8] {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let mut acc_even = zero;
    let mut acc_odd = zero;

    for d in 0..7 {
        let t = _mm256_set1_epi32(target[d]);
        let mn = unsafe { _mm256_loadu_si256(node.child_min[d].as_ptr() as *const __m256i) };
        let mx = unsafe { _mm256_loadu_si256(node.child_max[d].as_ptr() as *const __m256i) };
        let d_lo = _mm256_sub_epi32(mn, t);
        let d_hi = _mm256_sub_epi32(t, mx);
        let ax = _mm256_max_epi32(_mm256_max_epi32(d_lo, d_hi), zero);
        // Exact 32x32 -> 64-bit unsigned/non-negative squaring for even (0,2,4,6) and odd (1,3,5,7) lanes.
        let sq_even = _mm256_mul_epi32(ax, ax);
        let ax_odd = _mm256_srli_epi64(ax, 32);
        let sq_odd = _mm256_mul_epi32(ax_odd, ax_odd);
        acc_even = _mm256_add_epi64(acc_even, sq_even);
        acc_odd = _mm256_add_epi64(acc_odd, sq_odd);
    }

    let mut even = [0i64; 4];
    let mut odd = [0i64; 4];
    unsafe {
        _mm256_storeu_si256(even.as_mut_ptr() as *mut __m256i, acc_even);
        _mm256_storeu_si256(odd.as_mut_ptr() as *mut __m256i, acc_odd);
    }
    [
        even[0], odd[0], even[1], odd[1], even[2], odd[2], even[3], odd[3],
    ]
}

#[inline(always)]
fn quantize_coord(v: f32) -> i32 {
    // Matches `Climate.quantizeCoord(float)`: `(long)(v * 10000.0f)`, clamped to i32.
    let q = (v * 10000.0f32) as i64;
    q.clamp(i32::MIN as i64 / 4, i32::MAX as i64 / 4) as i32
}

/// Borrowed 6D climate slices for one biome-resolution batch.
#[derive(Clone, Copy)]
pub struct ClimateBatch<'a> {
    pub temp: &'a [f32],
    pub hum: &'a [f32],
    pub cont: &'a [f32],
    pub ero: &'a [f32],
    pub depth: &'a [f32],
    pub weird: &'a [f32],
}

impl<'a> ClimateBatch<'a> {
    #[inline(always)]
    pub const fn new(
        temp: &'a [f32],
        hum: &'a [f32],
        cont: &'a [f32],
        ero: &'a [f32],
        depth: &'a [f32],
        weird: &'a [f32],
    ) -> Self {
        Self {
            temp,
            hum,
            cont,
            ero,
            depth,
            weird,
        }
    }
}

impl FlatBiomeBvh {
    /// Searches for the nearest leaf to `target` starting from temporal-coherence seed `last_leaf`,
    /// preserving exact vanilla `Climate$RTree` strict-`<` pruning and child traversal order.
    #[inline]
    pub fn search_point(&self, target: &[i32; 7], last_leaf: &mut usize, use_avx2: bool) -> i32 {
        if self.leaves.is_empty() {
            return 0;
        }
        if self.root < 0 {
            let li = (!self.root) as usize;
            *last_leaf = li;
            return self.leaves[li].palette_idx;
        }

        let mut best_leaf = (*last_leaf).min(self.leaves.len() - 1);
        let mut best_dist = leaf_dist_sq(&self.leaves[best_leaf], target);
        if best_dist == 0 {
            return self.leaves[best_leaf].palette_idx;
        }

        self.search_node(
            self.root as usize,
            target,
            &mut best_leaf,
            &mut best_dist,
            use_avx2,
        );
        *last_leaf = best_leaf;
        self.leaves[best_leaf].palette_idx
    }

    fn search_node(
        &self,
        node_idx: usize,
        target: &[i32; 7],
        best_leaf: &mut usize,
        best_dist: &mut i64,
        use_avx2: bool,
    ) {
        let node = &self.nodes[node_idx];
        let dists = if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                node_child_dists_avx2(node, target)
            }
            #[cfg(not(target_arch = "x86_64"))]
            node_child_dists_scalar(node, target)
        } else {
            node_child_dists_scalar(node, target)
        };

        let n = node.count as usize;
        for k in 0..n {
            let d = dists[k];
            if d < *best_dist {
                let cref = node.child_ref[k];
                if cref < 0 {
                    *best_dist = d;
                    *best_leaf = (!cref) as usize;
                    if d == 0 {
                        return;
                    }
                } else {
                    self.search_node(cref as usize, target, best_leaf, best_dist, use_avx2);
                    if *best_dist == 0 {
                        return;
                    }
                }
            }
        }
    }

    /// Resolves a batch of `count` 6D climate points into biome palette indices.
    pub fn resolve_batch(&self, batch: &ClimateBatch<'_>, out_indices: &mut [i32]) {
        let ClimateBatch {
            temp,
            hum,
            cont,
            ero,
            depth,
            weird,
        } = *batch;
        let n = out_indices
            .len()
            .min(temp.len())
            .min(hum.len())
            .min(cont.len())
            .min(ero.len())
            .min(depth.len())
            .min(weird.len());
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut last_leaf = 0usize;
        for i in 0..n {
            let target = [
                quantize_coord(temp[i]),
                quantize_coord(hum[i]),
                quantize_coord(cont[i]),
                quantize_coord(ero[i]),
                quantize_coord(depth[i]),
                quantize_coord(weird[i]),
                0,
            ];
            out_indices[i] = self.search_point(&target, &mut last_leaf, use_avx2);
        }
    }
}

struct BiomeBatchScratch {
    t: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    e: Vec<f32>,
    d: Vec<f32>,
    w: Vec<f32>,
    indices: Vec<i32>,
}

impl BiomeBatchScratch {
    fn new() -> Self {
        Self {
            t: Vec::with_capacity(2048),
            h: Vec::with_capacity(2048),
            c: Vec::with_capacity(2048),
            e: Vec::with_capacity(2048),
            d: Vec::with_capacity(2048),
            w: Vec::with_capacity(2048),
            indices: Vec::with_capacity(2048),
        }
    }

    fn resize(&mut self, n: usize) {
        if self.t.len() < n {
            self.t.resize(n, 0.0);
            self.h.resize(n, 0.0);
            self.c.resize(n, 0.0);
            self.e.resize(n, 0.0);
            self.d.resize(n, 0.0);
            self.w.resize(n, 0.0);
            self.indices.resize(n, 0);
        }
    }
}

thread_local! {
    static BIOME_SCRATCH: RefCell<BiomeBatchScratch> = RefCell::new(BiomeBatchScratch::new());
}

#[derive(Clone)]
struct BiomeBvhCacheEntry {
    palette_arr_ref: GlobalRef,
    bvh: Arc<FlatBiomeBvh>,
}

static BIOME_BVH_CACHE: IdentityCache<BiomeBvhCacheEntry> = IdentityCache::new(16);

fn read_param_space_7d(
    env: &mut JNIEnv<'_>,
    node_obj: &JObject<'_>,
) -> Result<Option<([i32; 7], [i32; 7])>, NativeError> {
    let ps_obj = McClimateRTreeNode::parameter_space(env, node_obj)?;
    if ps_obj.is_null() {
        return Ok(None);
    }
    let ps_arr = JObjectArray::from(ps_obj);
    let len = env.get_array_length(&ps_arr)?;
    if len != 7 {
        return Ok(None);
    }
    let mut mn = [0i32; 7];
    let mut mx = [0i32; 7];
    const SAFE_LIM: i64 = (i32::MAX / 4) as i64;
    for d in 0..7 {
        let p = env.get_object_array_element(&ps_arr, d as i32)?;
        if p.is_null() {
            return Ok(None);
        }
        let lo = McClimateParameter::min(env, &p)?;
        let hi = McClimateParameter::max(env, &p)?;
        if lo < -SAFE_LIM || lo > SAFE_LIM || hi < -SAFE_LIM || hi > SAFE_LIM {
            return Ok(None);
        }
        mn[d] = lo as i32;
        mx[d] = hi as i32;
    }
    Ok(Some((mn, mx)))
}

struct BvhCompileState {
    nodes: Vec<FlatBvhNode>,
    leaves: Vec<BiomeLeaf>,
    palette: Vec<(i32, GlobalRef)>,
}

impl BvhCompileState {
    fn intern_biome(
        &mut self,
        env: &mut JNIEnv<'_>,
        holder: &JObject<'_>,
    ) -> Result<i32, NativeError> {
        let h = JavaSystem::identity_hash_code(env, holder)?;
        for (idx, (ph, pref)) in self.palette.iter().enumerate() {
            if *ph == h && env.is_same_object(pref.as_obj(), holder)? {
                return Ok(idx as i32);
            }
        }
        let idx = self.palette.len() as i32;
        self.palette.push((h, env.new_global_ref(holder)?));
        Ok(idx)
    }

    fn build_node(
        &mut self,
        env: &mut JNIEnv<'_>,
        node_obj: &JObject<'_>,
    ) -> Result<Option<(i32, [i32; 7], [i32; 7])>, NativeError> {
        let Some((mn, mx)) = read_param_space_7d(env, node_obj)? else {
            return Ok(None);
        };

        if McClimateRTreeLeaf::is_instance(env, node_obj)? {
            let val = McClimateRTreeLeaf::value(env, node_obj)?;
            if val.is_null() {
                return Ok(None);
            }
            let palette_idx = self.intern_biome(env, &val)?;
            let leaf_idx = self.leaves.len() as i32;
            self.leaves.push(BiomeLeaf {
                min: mn,
                max: mx,
                palette_idx,
            });
            return Ok(Some((!leaf_idx, mn, mx)));
        }

        if !McClimateRTreeSubTree::is_instance(env, node_obj)? {
            return Ok(None);
        }
        let children_obj = McClimateRTreeSubTree::children(env, node_obj)?;
        if children_obj.is_null() {
            return Ok(None);
        }
        let children_arr = JObjectArray::from(children_obj);
        let len = env.get_array_length(&children_arr)? as usize;
        if len == 0 {
            return Ok(None);
        }

        let mut built: Vec<(i32, [i32; 7], [i32; 7])> = Vec::with_capacity(len);
        for i in 0..len {
            let child = env.get_object_array_element(&children_arr, i as i32)?;
            if child.is_null() {
                return Ok(None);
            }
            let Some(entry) = self.build_node(env, &child)? else {
                return Ok(None);
            };
            built.push(entry);
        }

        // Pack into flat 8-wide SoA nodes (grouping into chunks of 8 if a mod uses >8 children).
        let pack_chunk = |nodes: &mut Vec<FlatBvhNode>, chunk: &[(i32, [i32; 7], [i32; 7])]| {
            let mut flat = FlatBvhNode {
                child_min: [[0i32; 8]; 7],
                child_max: [[0i32; 8]; 7],
                child_ref: [0i32; 8],
                count: chunk.len() as u8,
            };
            let mut g_min = [i32::MAX; 7];
            let mut g_max = [i32::MIN; 7];
            for (k, &(cref, cmn, cmx)) in chunk.iter().enumerate() {
                flat.child_ref[k] = cref;
                for d in 0..7 {
                    flat.child_min[d][k] = cmn[d];
                    flat.child_max[d][k] = cmx[d];
                    g_min[d] = g_min[d].min(cmn[d]);
                    g_max[d] = g_max[d].max(cmx[d]);
                }
            }
            let idx = nodes.len() as i32;
            nodes.push(flat);
            (idx, g_min, g_max)
        };

        let mut cur = built;
        while cur.len() > 8 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(8));
            for chunk in cur.chunks(8) {
                next.push(pack_chunk(&mut self.nodes, chunk));
            }
            cur = next;
        }
        let (root_idx, _, _) = pack_chunk(&mut self.nodes, &cur);
        Ok(Some((root_idx, mn, mx)))
    }
}

fn get_or_compile_biome_bvh(
    env: &mut JNIEnv<'_>,
    param_list: &JObject<'_>,
) -> Result<Option<(Arc<FlatBiomeBvh>, GlobalRef)>, NativeError> {
    if let Some(entry) = BIOME_BVH_CACHE.get(env, param_list)? {
        return Ok(Some((
            Arc::clone(&entry.bvh),
            entry.palette_arr_ref.clone(),
        )));
    }

    let rtree = McClimateParameterList::index(env, param_list)?;
    if rtree.is_null() {
        return Ok(None);
    }
    let root_node = McClimateRTree::root(env, &rtree)?;
    if root_node.is_null() {
        return Ok(None);
    }

    let mut state = BvhCompileState {
        nodes: Vec::with_capacity(2048),
        leaves: Vec::with_capacity(8192),
        palette: Vec::with_capacity(64),
    };
    let Some((root, _, _)) = state.build_node(env, &root_node)? else {
        return Ok(None);
    };

    let holder_cls = McHolder::jclass(env)?;
    let palette_arr =
        env.new_object_array(state.palette.len() as i32, holder_cls, JObject::null())?;
    for (i, (_, pref)) in state.palette.iter().enumerate() {
        env.set_object_array_element(&palette_arr, i as i32, pref.as_obj())?;
    }
    let palette_arr_ref = env.new_global_ref(&palette_arr)?;

    if crate::trace::enabled() {
        eprintln!(
            "[crema] compiled 6D Biome SIMD BVH: {} leaves, {} flat SoA nodes, {} unique biomes",
            state.leaves.len(),
            state.nodes.len(),
            state.palette.len(),
        );
    }

    let bvh = Arc::new(FlatBiomeBvh {
        nodes: state.nodes,
        leaves: state.leaves,
        root,
    });

    let entry = BIOME_BVH_CACHE.get_or_try_init(env, param_list, |_env, _param_list| {
        Ok(BiomeBvhCacheEntry {
            palette_arr_ref: palette_arr_ref.clone(),
            bvh: Arc::clone(&bvh),
        })
    })?;

    Ok(Some((entry.bvh, entry.palette_arr_ref)))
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

#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn create_point_biome_resolver_object(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Biome.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = source_obj.with_jobject(|source| {
        sampler_obj.with_jobject(|sampler| {
            if source.is_null() || sampler.is_null() {
                return Ok::<_, NativeError>(JObject::null());
            }
            if get_point_climate_plan(&mut env, source, sampler)?.is_none() {
                return Ok(JObject::null());
            }
            let resolver_cls = ENGINE_POINT_BIOME_RESOLVER_CLASS
                .get(&mut env, ENGINE_POINT_BIOME_RESOLVER)?;
            let resolver = env.new_object(
                resolver_cls,
                "(Lnet/minecraft/world/level/biome/MultiNoiseBiomeSource;Lnet/minecraft/world/level/biome/Climate$Sampler;)V",
                &[JValue::Object(source), JValue::Object(sampler)],
            )?;
            Ok(resolver)
        })
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
        Ok(_) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}

fn resolve_point_biome_native<'local>(
    env: &mut JNIEnv<'local>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
    x: i32,
    y: i32,
    z: i32,
) -> Result<Option<JObject<'local>>, NativeError> {
    let Some(plan) = get_point_climate_plan(env, source, sampler)? else {
        return Ok(None);
    };

    let block_x = x << 2;
    let block_y = y << 2;
    let block_z = z << 2;
    let mut values = [0.0f32; 6];
    for (index, dag) in plan.dims.iter().enumerate() {
        let Some(value) = density_vm::eval_compiled_point(dag, block_x, block_y, block_z) else {
            if crate::trace::enabled() {
                POINT_CLIMATE_FALLBACK[index].call_once(|| {
                    eprintln!("[crema] biome point climate dim {index} eval fallback");
                });
            }
            return Ok(None);
        };
        values[index] = value;
    }

    let target = [
        quantize_coord(values[0]),
        quantize_coord(values[1]),
        quantize_coord(values[2]),
        quantize_coord(values[3]),
        quantize_coord(values[4]),
        quantize_coord(values[5]),
        0,
    ];
    let mut last_leaf = 0usize;
    let palette_idx = plan
        .bvh
        .search_point(&target, &mut last_leaf, biome_avx2_enabled());
    let palette_arr = JObjectArray::from(env.new_local_ref(plan.palette.as_obj())?);
    let holder = env.get_object_array_element(&palette_arr, palette_idx)?;
    if holder.is_null() {
        return Ok(None);
    }
    Ok(Some(holder))
}

/// One-boundary point query for the pure-JVM carver `BiomeResolver`.
#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn resolve_point_biome_object(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
    x: i32,
    y: i32,
    z: i32,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Biome.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let resolved = source_obj.with_jobject(|source| {
        sampler_obj.with_jobject(|sampler| {
            if source.is_null() || sampler.is_null() {
                return Ok::<_, NativeError>(JObject::null());
            }
            match resolve_point_biome_native(&mut env, source, sampler, x, y, z) {
                Ok(Some(obj)) => Ok(obj),
                Ok(None) => fallback_point_biome(&mut env, source, sampler, x, y, z),
                Err(_) => {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    fallback_point_biome(&mut env, source, sampler, x, y, z)
                }
            }
        })
    });

    match resolved {
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
        _ => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}

fn create_chunk_biome_resolver_native<'local>(
    env: &mut JNIEnv<'local>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
) -> Result<Option<JObject<'local>>, NativeError> {
    let total = (size_x as usize)
        .saturating_mul(size_y as usize)
        .saturating_mul(size_z as usize);
    let param_list = McMultiNoiseBiomeSource::parameters(env, source)?;
    if param_list.is_null() {
        return Ok(None);
    }
    let Some((bvh, palette_arr_ref)) = get_or_compile_biome_bvh(env, &param_list)? else {
        return Ok(None);
    };

    // Build `DensityVolume(sizeX, sizeY, sizeZ, minX*4, minY*4, minZ*4, 4, 4, 4)`.
    let volume = McDensityVolume::new(
        env,
        size_x,
        size_y,
        size_z,
        min_x << 2,
        min_y << 2,
        min_z << 2,
        4,
        4,
        4,
    )?;

    let buf_t = McDensityBuffer::create_unpooled(env, total as i32)?;
    let buf_h = McDensityBuffer::create_unpooled(env, total as i32)?;
    let buf_c = McDensityBuffer::create_unpooled(env, total as i32)?;
    let buf_e = McDensityBuffer::create_unpooled(env, total as i32)?;
    let buf_d = McDensityBuffer::create_unpooled(env, total as i32)?;
    let buf_w = McDensityBuffer::create_unpooled(env, total as i32)?;

    let s_t = McClimateSampler::temperature(env, sampler)?;
    let s_h = McClimateSampler::humidity(env, sampler)?;
    let s_c = McClimateSampler::continentalness(env, sampler)?;
    let s_e = McClimateSampler::erosion(env, sampler)?;
    let s_d = McClimateSampler::depth(env, sampler)?;
    let s_w = McClimateSampler::weirdness(env, sampler)?;

    McDensitySamplerBound::sample_volume(env, &s_t, &buf_t, &volume)?;
    McDensitySamplerBound::sample_volume(env, &s_h, &buf_h, &volume)?;
    McDensitySamplerBound::sample_volume(env, &s_c, &buf_c, &volume)?;
    McDensitySamplerBound::sample_volume(env, &s_e, &buf_e, &volume)?;
    McDensitySamplerBound::sample_volume(env, &s_d, &buf_d, &volume)?;
    McDensitySamplerBound::sample_volume(env, &s_w, &buf_w, &volume)?;

    let arr_t = McDensityBuffer::values(env, &buf_t)?;
    let arr_h = McDensityBuffer::values(env, &buf_h)?;
    let arr_c = McDensityBuffer::values(env, &buf_c)?;
    let arr_e = McDensityBuffer::values(env, &buf_e)?;
    let arr_d = McDensityBuffer::values(env, &buf_d)?;
    let arr_w = McDensityBuffer::values(env, &buf_w)?;

    // Reuse thread-local scratch buffers (zero Rust heap allocations per chunk)
    // and solve all 6D biome lookups in one AVX2 flat-BVH batch.
    let j_indices: JIntArray<'_> =
        BIOME_SCRATCH.with(|cell| -> Result<JIntArray<'_>, NativeError> {
            let mut sc = cell.borrow_mut();
            sc.resize(total);
            let BiomeBatchScratch {
                t,
                h,
                c,
                e,
                d,
                w,
                indices,
            } = &mut *sc;
            for (arr, dst) in [
                (&arr_t, t.as_mut_slice()),
                (&arr_h, h.as_mut_slice()),
                (&arr_c, c.as_mut_slice()),
                (&arr_e, e.as_mut_slice()),
                (&arr_d, d.as_mut_slice()),
                (&arr_w, w.as_mut_slice()),
            ] {
                with_array_critical::<f32, _>(env, arr, |src| {
                    let n = total.min(src.len());
                    dst[..n].copy_from_slice(&src[..n]);
                })?;
            }
            bvh.resolve_batch(
                &ClimateBatch::new(
                    &t[..total],
                    &h[..total],
                    &c[..total],
                    &e[..total],
                    &d[..total],
                    &w[..total],
                ),
                &mut indices[..total],
            );
            let arr: JIntArray<'_> = env.new_int_array(total as i32)?;
            env.set_int_array_region(&arr, 0, &indices[..total])?;
            Ok(arr)
        })?;

    let resolver_cls = ENGINE_BIOME_RESOLVER_CLASS.get(env, ENGINE_BIOME_RESOLVER)?;
    let resolver = env.new_object(
        resolver_cls,
        "(IIIII[Lnet/minecraft/core/Holder;[I)V",
        &[
            JValue::Int(min_x),
            JValue::Int(min_y),
            JValue::Int(min_z),
            JValue::Int(size_x),
            JValue::Int(size_y),
            JValue::Object(palette_arr_ref.as_obj()),
            JValue::Object(&j_indices),
        ],
    )?;

    stats::record_noise();
    Ok(Some(resolver))
}

fn fill_zoom_fiddles_native(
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

/// Coarse-boundary MC 26.3 Mixin entrypoint for `MultiNoiseBiomeSource#createResolverForChunk`.
///
/// Evaluates the 6 climate `DensityBuffer`s (using MC's `sampleVolume`, accelerated by Crema's
/// `DensityDagMixin`), resolves all chunk biome cells in a single AVX2 flat-BVH batch, and
/// returns a pure-JVM `CremaChunkBiomeResolver` (O(1) array lookup, zero per-query JNI).
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn create_chunk_biome_resolver_object(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Biome.is_enabled() || size_x <= 0 || size_y <= 0 || size_z <= 0 {
        return Ok(JvmObject::null());
    }
    let total = (size_x as usize)
        .saturating_mul(size_y as usize)
        .saturating_mul(size_z as usize);
    if total == 0 || total > 65_536 {
        return Ok(JvmObject::null());
    }

    let mut env = ctx.env()?;
    let res = source_obj.with_jobject(|source| {
        sampler_obj.with_jobject(|sampler| {
            if source.is_null() || sampler.is_null() {
                return Ok::<_, NativeError>(None);
            }
            create_chunk_biome_resolver_native(
                &mut env, source, sampler, min_x, min_y, min_z, size_x, size_y, size_z,
            )
        })
    });

    match res {
        Ok(Some(obj)) => Ok(JvmObject::from_local(obj)),
        Ok(None) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}

/// Builds the dense biome region resolver and precomputes the vanilla zoom fiddles
/// into `fiddles_obj` in one native call.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn prepare_point_biome_region_object(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    zoom_seed: i64,
    fiddles_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Biome.is_enabled() || size_x <= 0 || size_y <= 0 || size_z <= 0 {
        return Ok(JvmObject::null());
    }
    let total = (size_x as usize)
        .saturating_mul(size_y as usize)
        .saturating_mul(size_z as usize);
    if total == 0 || total > 65_536 {
        return Ok(JvmObject::null());
    }

    let mut env = ctx.env()?;
    let res = source_obj.with_jobject(|source| {
        sampler_obj.with_jobject(|sampler| {
            if source.is_null() || sampler.is_null() {
                return Ok::<_, NativeError>(None);
            }
            let Some(region) = create_chunk_biome_resolver_native(
                &mut env, source, sampler, min_x, min_y, min_z, size_x, size_y, size_z,
            )?
            else {
                return Ok(None);
            };
            let mut filled = false;
            let fill = fiddles_obj.with_jobject(|fiddles| {
                with_array_critical_mut::<f64, _>(&mut env, fiddles, |slice| {
                    if slice.len() >= total * 3 {
                        fill_zoom_fiddles_native(
                            slice, zoom_seed, min_x, min_y, min_z, size_x, size_y, size_z,
                        );
                        filled = true;
                    }
                })
            });
            match fill {
                Ok(()) if filled => Ok(Some(region)),
                Ok(()) => Ok(None),
                Err(err) => Err(err),
            }
        })
    });

    match res {
        Ok(Some(obj)) => Ok(JvmObject::from_local(obj)),
        Ok(None) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}
