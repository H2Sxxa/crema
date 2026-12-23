//! Embree-style flat SoA 6D Biome SIMD BVH replacing Java `Climate$RTree` traversal.
//!
//! Compiles MC 26.3's `Climate$ParameterList` (`Climate$RTree`) once per world into a
//! contiguous cache-friendly flat SoA 7D BVH (6 climate parameters + `offset`) paired with
//! a compact `Holder<Biome>[]` palette. On each chunk (`MultiNoiseBiomeSource#createResolverForChunk`),
//! resolves all `size_x * size_y * size_z` (typically 1,536) biome cells in one coarse-boundary
//! AVX2 batch call, returning a pure-JVM `CremaChunkBiomeResolver` with O(1) array lookup
//! (zero `TargetPoint` allocations, zero `RTree` pointer chasing, zero per-query JNI).

use std::cell::RefCell;
use std::sync::{Arc, Mutex, OnceLock};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JIntArray, JObject, JObjectArray, JValue};
use mocha_jvm::{
    CachedClass, IdentityCache, JvmObject, NativeContext, NativeError, mocha_class,
    mocha_class_impl, mocha_native, with_array_critical, with_array_critical_mut,
};

use crate::bindings::jdk::JavaSystem;
use crate::bindings::mc::{
    Mc264BiomeResolver, Mc264NoiseBiomeResolver, McBiomeResolver, McClimateParameter,
    McClimateParameterList, McClimateRTree, McClimateRTreeLeaf, McClimateRTreeNode,
    McClimateRTreeSubTree, McClimateSampler, McDensityBuffer, McDensitySamplerBound,
    McDensityVolume, McHolder, McMultiNoiseBiomeSource,
};
use crate::config::CremaModule;
use crate::package::*;
use crate::stats;

const ENGINE_BIOME_RESOLVER: &str = pkg!("engine/CremaChunkBiomeResolver");
static ENGINE_BIOME_RESOLVER_CLASS: CachedClass = CachedClass::new();
const ENGINE_BIOME_RESOLVER_264: &str = pkg!("engine/CremaChunkBiomeResolver264");
static ENGINE_BIOME_RESOLVER_264_CLASS: CachedClass = CachedClass::new();
const ENGINE_BIOME_RESOLVER_CORE: &str = pkg!("engine/CremaChunkBiomeResolverCore");
const PREPARED_POINT_REGION_CAPACITY: usize = 8;

#[derive(Clone, Copy)]
enum ChunkBiomeResolverFlavor {
    Mc263,
    Mc264,
}

impl ChunkBiomeResolverFlavor {
    #[inline]
    fn active() -> Self {
        match crate::versions::biome_resolver_abi() {
            crate::versions::BiomeResolverAbi::Mc263 => Self::Mc263,
            crate::versions::BiomeResolverAbi::Mc264 => Self::Mc264,
        }
    }

    fn class(self) -> (&'static str, &'static CachedClass) {
        match self {
            Self::Mc263 => (ENGINE_BIOME_RESOLVER, &ENGINE_BIOME_RESOLVER_CLASS),
            Self::Mc264 => (ENGINE_BIOME_RESOLVER_264, &ENGINE_BIOME_RESOLVER_264_CLASS),
        }
    }
}

pub use crate::modules::biome_point::PointBiomeResolver;
pub use crate::modules::biome_quart::BiomeQuartCache;

struct PreparedPointRegion {
    plan_key: u64,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    resolver: GlobalRef,
}

/// Prepared region resolvers own `GlobalRef`s, so they must live in a
/// process-wide cache. Dropping a `GlobalRef` from a TLS destructor calls JNI,
/// which panics once the JNI attach TLS has already been destroyed.
static PREPARED_POINT_REGIONS: OnceLock<Mutex<Vec<PreparedPointRegion>>> = OnceLock::new();

fn prepared_point_regions() -> &'static Mutex<Vec<PreparedPointRegion>> {
    PREPARED_POINT_REGIONS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Version-neutral pure-JVM biome lookup backed by
/// `(palette: Holder[], indices: int[])`. MC 26.4 split `BiomeResolver` into
/// `BiomeResolver` and `NoiseBiomeResolver`; the core exposes both descriptors
/// and the thin subclasses bind the correct interfaces for each game version.
#[mocha_class(ENGINE_BIOME_RESOLVER_CORE)]
#[derive(Clone, Copy)]
pub struct ChunkBiomeResolverCore {
    #[rename("minX")]
    min_x: i32,
    #[rename("minY")]
    min_y: i32,
    #[rename("minZ")]
    min_z: i32,
    #[rename("sizeY")]
    size_y: i32,
    #[rename("xStride")]
    x_stride: i32,
    #[rename("zStride")]
    z_stride: i32,
    palette: mocha_jvm::Array<McHolder>,
    indices: mocha_jvm::Array<i32>,
    leaves: mocha_jvm::Array<i32>,
}

#[mocha_class_impl]
impl ChunkBiomeResolverCore {
    pub fn new(
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_y: i32,
        x_stride: i32,
        z_stride: i32,
        palette: mocha_jvm::Array<McHolder>,
        indices: mocha_jvm::Array<i32>,
        leaves: mocha_jvm::Array<i32>,
    ) -> Self {
        Self {
            min_x,
            min_y,
            min_z,
            size_y,
            x_stride,
            z_stride,
            palette,
            indices,
            leaves,
        }
    }

    #[rename("getNoiseBiome")]
    pub fn get_noise_biome(&self, x: i32, y: i32, z: i32) -> McHolder {
        let idx: i32 = ((x - self.min_x) * self.x_stride + (z - self.min_z) * self.z_stride)
            * self.size_y
            + (y - self.min_y);
        self.palette[self.indices[idx]]
    }

    #[rename("getBiome")]
    pub fn get_biome(&self, x: i32, y: i32, z: i32) -> McHolder {
        let idx: i32 = ((x - self.min_x) * self.x_stride + (z - self.min_z) * self.z_stride)
            * self.size_y
            + (y - self.min_y);
        self.palette[self.indices[idx]]
    }

    #[rename("crema$leafIndex")]
    pub fn leaf_index(&self, x: i32, y: i32, z: i32) -> i32 {
        let idx: i32 = ((x - self.min_x) * self.x_stride + (z - self.min_z) * self.z_stride)
            * self.size_y
            + (y - self.min_y);
        self.leaves[idx]
    }
}

#[mocha_class(ENGINE_BIOME_RESOLVER, extends = ChunkBiomeResolverCore, implements = [McBiomeResolver])]
pub struct ChunkBiomeResolver;

#[mocha_class_impl]
impl ChunkBiomeResolver {
    #[super_args(9)]
    pub fn new(
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_y: i32,
        x_stride: i32,
        z_stride: i32,
        palette: mocha_jvm::Array<McHolder>,
        indices: mocha_jvm::Array<i32>,
        leaves: mocha_jvm::Array<i32>,
    ) -> Self {
        Self
    }
}

#[mocha_class(
    ENGINE_BIOME_RESOLVER_264,
    extends = ChunkBiomeResolverCore,
    implements = [Mc264BiomeResolver, Mc264NoiseBiomeResolver]
)]
pub struct ChunkBiomeResolver264;

#[mocha_class_impl]
impl ChunkBiomeResolver264 {
    #[super_args(9)]
    pub fn new(
        min_x: i32,
        min_y: i32,
        min_z: i32,
        size_y: i32,
        x_stride: i32,
        z_stride: i32,
        palette: mocha_jvm::Array<McHolder>,
        indices: mocha_jvm::Array<i32>,
        leaves: mocha_jvm::Array<i32>,
    ) -> Self {
        Self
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
pub(crate) fn quantize_coord(v: f32) -> i32 {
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
        let (palette_idx, leaf_idx) = self.search_point_leaf(target, last_leaf, use_avx2);
        *last_leaf = leaf_idx;
        palette_idx
    }

    fn search_point_leaf(
        &self,
        target: &[i32; 7],
        last_leaf: &mut usize,
        use_avx2: bool,
    ) -> (i32, usize) {
        if self.leaves.is_empty() {
            return (0, 0);
        }
        if self.root < 0 {
            let li = (!self.root) as usize;
            *last_leaf = li;
            return (self.leaves[li].palette_idx, li);
        }

        let mut best_leaf = *last_leaf;
        let mut best_dist = if best_leaf < self.leaves.len() {
            let distance = leaf_dist_sq(&self.leaves[best_leaf], target);
            if distance == 0 {
                *last_leaf = best_leaf;
                return (self.leaves[best_leaf].palette_idx, best_leaf);
            }
            distance
        } else {
            best_leaf = usize::MAX;
            i64::MAX
        };

        self.search_node(
            self.root as usize,
            target,
            &mut best_leaf,
            &mut best_dist,
            use_avx2,
        );
        if best_leaf == usize::MAX {
            best_leaf = 0;
        }
        *last_leaf = best_leaf;
        (self.leaves[best_leaf].palette_idx, best_leaf)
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
    pub fn resolve_batch(
        &self,
        batch: &ClimateBatch<'_>,
        out_indices: &mut [i32],
        out_leaves: &mut [i32],
    ) {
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
        let n = n.min(out_leaves.len());
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut last_leaf = usize::MAX;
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
            let (palette_idx, leaf_idx) = self.search_point_leaf(&target, &mut last_leaf, use_avx2);
            out_indices[i] = palette_idx;
            out_leaves[i] = leaf_idx as i32;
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
    leaves: Vec<i32>,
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
            leaves: Vec::with_capacity(2048),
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
            self.leaves.resize(n, 0);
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
    // MC 26.4's `Parameter#distance` adds 1 to the upper branch
    // (`target - max + 1`). Fold that into the stored upper bound (`max - 1`)
    // once at compile time so both versions keep the same zero-overhead kernel.
    let upper_shift = crate::versions::climate_distance_metric().upper_bound_shift();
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
        mx[d] = hi as i32 - upper_shift;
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

pub(crate) fn get_or_compile_biome_bvh(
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
    flavor: ChunkBiomeResolverFlavor,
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
    let (j_indices, j_leaves): (JIntArray<'_>, JIntArray<'_>) =
        BIOME_SCRATCH.with(|cell| -> Result<_, NativeError> {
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
                leaves,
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
                &mut leaves[..total],
            );
            let arr: JIntArray<'_> = env.new_int_array(total as i32)?;
            env.set_int_array_region(&arr, 0, &indices[..total])?;
            let leaf_arr: JIntArray<'_> = env.new_int_array(total as i32)?;
            env.set_int_array_region(&leaf_arr, 0, &leaves[..total])?;
            Ok((arr, leaf_arr))
        })?;

    let (class_name, class_cache) = flavor.class();
    let resolver_cls = class_cache.get(env, class_name)?;
    let layout = crate::versions::density_layout();
    let x_stride = layout.column_stride_x(size_z as usize) as i32;
    let z_stride = layout.column_stride_z(size_x as usize) as i32;
    let resolver = env.new_object(
        resolver_cls,
        "(IIIIII[Lnet/minecraft/core/Holder;[I[I)V",
        &[
            JValue::Int(min_x),
            JValue::Int(min_y),
            JValue::Int(min_z),
            JValue::Int(size_y),
            JValue::Int(x_stride),
            JValue::Int(z_stride),
            JValue::Object(palette_arr_ref.as_obj()),
            JValue::Object(&j_indices),
            JValue::Object(&j_leaves),
        ],
    )?;

    stats::record_noise();
    Ok(Some(resolver))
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
    create_chunk_biome_resolver_object_with_flavor(
        ctx,
        source_obj,
        sampler_obj,
        min_x,
        min_y,
        min_z,
        size_x,
        size_y,
        size_z,
        ChunkBiomeResolverFlavor::active(),
    )
}

#[allow(clippy::too_many_arguments)]
#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn create_chunk_biome_resolver_object_264(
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
    create_chunk_biome_resolver_object_with_flavor(
        ctx,
        source_obj,
        sampler_obj,
        min_x,
        min_y,
        min_z,
        size_x,
        size_y,
        size_z,
        ChunkBiomeResolverFlavor::Mc264,
    )
}

#[allow(clippy::too_many_arguments)]
fn create_chunk_biome_resolver_object_with_flavor(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    flavor: ChunkBiomeResolverFlavor,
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
                &mut env, source, sampler, min_x, min_y, min_z, size_x, size_y, size_z, flavor,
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

fn get_prepared_point_region<'local>(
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
    let Some(plan_key) = crate::modules::biome_point::point_plan_key_for(env, source, sampler)?
    else {
        return Ok(None);
    };
    let cached = {
        let regions = prepared_point_regions()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        regions
            .iter()
            .find(|entry| {
                entry.plan_key == plan_key
                    && entry.min_x == min_x
                    && entry.min_y == min_y
                    && entry.min_z == min_z
                    && entry.size_x == size_x
                    && entry.size_y == size_y
                    && entry.size_z == size_z
            })
            .map(|entry| entry.resolver.clone())
    };
    if let Some(resolver) = cached {
        return Ok(Some(env.new_local_ref(resolver.as_obj())?));
    }

    let Some(region) = create_chunk_biome_resolver_native(
        env,
        source,
        sampler,
        min_x,
        min_y,
        min_z,
        size_x,
        size_y,
        size_z,
        ChunkBiomeResolverFlavor::active(),
    )?
    else {
        return Ok(None);
    };
    let resolver = env.new_global_ref(&region)?;
    let evicted = {
        let mut regions = prepared_point_regions()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let evicted = if regions.len() >= PREPARED_POINT_REGION_CAPACITY {
            Some(regions.remove(0))
        } else {
            None
        };
        regions.push(PreparedPointRegion {
            plan_key,
            min_x,
            min_y,
            min_z,
            size_x,
            size_y,
            size_z,
            resolver,
        });
        evicted
    };
    // Drop evicted `GlobalRef`s outside the lock: `DeleteGlobalRef` can hit a
    // JVM safepoint while FFM `critical(true)` readers are running.
    drop(evicted);
    Ok(Some(region))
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
            let Some(region) = get_prepared_point_region(
                &mut env, source, sampler, min_x, min_y, min_z, size_x, size_y, size_z,
            )?
            else {
                return Ok(None);
            };
            let mut filled = false;
            let fill = fiddles_obj.with_jobject(|fiddles| {
                with_array_critical_mut::<f64, _>(&mut env, fiddles, |slice| {
                    if slice.len() >= total * 3 {
                        crate::modules::biome_quart::fill_zoom_fiddles_native(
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
