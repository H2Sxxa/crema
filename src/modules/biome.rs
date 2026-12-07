//! Embree-style flat SoA 6D Biome SIMD BVH replacing Java `Climate$RTree` traversal.
//!
//! Compiles MC 26.3's `Climate$ParameterList` (`Climate$RTree`) once per world into a
//! contiguous cache-friendly flat SoA 7D BVH (6 climate parameters + `offset`) paired with
//! a compact `Holder<Biome>[]` palette. On each chunk (`MultiNoiseBiomeSource#createResolverForChunk`),
//! resolves all `size_x * size_y * size_z` (typically 1,536) biome cells in one coarse-boundary
//! AVX2 batch call, returning a pure-JVM `CremaChunkBiomeResolver` with O(1) array lookup
//! (zero `TargetPoint` allocations, zero `RTree` pointer chasing, zero per-query JNI).

use std::cell::RefCell;
use std::sync::{Arc, OnceLock, RwLock};

use mocha_jvm::jni::objects::{GlobalRef, JIntArray, JObject, JObjectArray, JValue};
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical};

use crate::bindings::jdk::JavaSystem;
use crate::bindings::mc::{
    McClimateParameter, McClimateParameterList, McClimateRTree, McClimateRTreeLeaf,
    McClimateRTreeNode, McClimateRTreeSubTree, McClimateSampler, McDensityBuffer,
    McDensitySamplerBound, McDensityVolume, McMultiNoiseBiomeSource,
};
use crate::config::CremaModule;
use crate::stats;

// Pure-JVM `BiomeResolver` backed by `(palette: Holder[], indices: int[])` for O(1) lookup.
mocha_jvm::__if_pack! {
mod resolver_class {
    use mocha_bytecode::{
        ClassBuilder, CodeBuilder, FieldAccessFlags, FieldSpec, Insn, Instruction,
        MethodAccessFlags, MethodSpec,
    };
    use mocha_jvm::__private::{AutoItem, RegistryNode, submit_registry_node};

    const CLASS_NAME: &str = crate::package::ENGINE_BIOME_RESOLVER;
    const BIOME_RESOLVER_IFACE: &str = "net/minecraft/world/level/biome/BiomeResolver";
    const HOLDER_DESC: &str = "Lnet/minecraft/core/Holder;";
    const HOLDER_ARR_DESC: &str = "[Lnet/minecraft/core/Holder;";

    fn build_chunk_biome_resolver_class() -> ClassBuilder {
        let mut init_code = CodeBuilder::new();
        // super.<init>()
        init_code.aload(0);
        init_code.invoke_special("java/lang/Object", "<init>", "()V");
        // this.minX = arg1 .. this.sizeY = arg5; this.palette = arg6; this.indices = arg7
        for (slot, name, desc) in [
            (1u16, "minX", "I"),
            (2u16, "minY", "I"),
            (3u16, "minZ", "I"),
            (4u16, "sizeX", "I"),
            (5u16, "sizeY", "I"),
        ] {
            init_code.aload(0);
            init_code.iload(slot);
            init_code.put_field(CLASS_NAME, name, desc);
        }
        init_code.aload(0);
        init_code.aload(6);
        init_code.put_field(CLASS_NAME, "palette", HOLDER_ARR_DESC);
        init_code.aload(0);
        init_code.aload(7);
        init_code.put_field(CLASS_NAME, "indices", "[I");
        init_code.return_void();

        // getNoiseBiome(int x, int y, int z) -> Holder:
        //   return palette[indices[((z - minZ) * sizeX + (x - minX)) * sizeY + (y - minY)]];
        let mut get_code = CodeBuilder::new();
        get_code.aload(0);
        get_code.get_field(CLASS_NAME, "palette", HOLDER_ARR_DESC);
        get_code.aload(0);
        get_code.get_field(CLASS_NAME, "indices", "[I");
        // (z - minZ) * sizeX + (x - minX)
        get_code.iload(3);
        get_code.aload(0);
        get_code.get_field(CLASS_NAME, "minZ", "I");
        get_code.emit(Insn::Raw(Instruction::Isub));
        get_code.aload(0);
        get_code.get_field(CLASS_NAME, "sizeX", "I");
        get_code.emit(Insn::Raw(Instruction::Imul));
        get_code.iload(1);
        get_code.aload(0);
        get_code.get_field(CLASS_NAME, "minX", "I");
        get_code.emit(Insn::Raw(Instruction::Isub));
        get_code.emit(Insn::Raw(Instruction::Iadd));
        // * sizeY + (y - minY)
        get_code.aload(0);
        get_code.get_field(CLASS_NAME, "sizeY", "I");
        get_code.emit(Insn::Raw(Instruction::Imul));
        get_code.iload(2);
        get_code.aload(0);
        get_code.get_field(CLASS_NAME, "minY", "I");
        get_code.emit(Insn::Raw(Instruction::Isub));
        get_code.emit(Insn::Raw(Instruction::Iadd));
        // indices[idx] -> palette[p]
        get_code.emit(Insn::Raw(Instruction::Iaload));
        get_code.emit(Insn::Raw(Instruction::Aaload));
        get_code.return_object();

        ClassBuilder::new(CLASS_NAME)
            .interface(BIOME_RESOLVER_IFACE)
            .field(FieldSpec::new("minX", "I", FieldAccessFlags::PRIVATE | FieldAccessFlags::FINAL))
            .field(FieldSpec::new("minY", "I", FieldAccessFlags::PRIVATE | FieldAccessFlags::FINAL))
            .field(FieldSpec::new("minZ", "I", FieldAccessFlags::PRIVATE | FieldAccessFlags::FINAL))
            .field(FieldSpec::new("sizeX", "I", FieldAccessFlags::PRIVATE | FieldAccessFlags::FINAL))
            .field(FieldSpec::new("sizeY", "I", FieldAccessFlags::PRIVATE | FieldAccessFlags::FINAL))
            .field(FieldSpec::new("palette", HOLDER_ARR_DESC, FieldAccessFlags::PRIVATE | FieldAccessFlags::FINAL))
            .field(FieldSpec::new("indices", "[I", FieldAccessFlags::PRIVATE | FieldAccessFlags::FINAL))
            .method(
                MethodSpec::new(
                    "<init>",
                    "(IIIII[Lnet/minecraft/core/Holder;[I)V",
                    MethodAccessFlags::PUBLIC,
                )
                .code(init_code),
            )
            .method(
                MethodSpec::new(
                    "getNoiseBiome",
                    format!("(III){HOLDER_DESC}"),
                    MethodAccessFlags::PUBLIC,
                )
                .code(get_code),
            )
    }

    static RESOLVER_NODE: RegistryNode =
        RegistryNode::new(AutoItem::JvmClass(build_chunk_biome_resolver_class));

    #[used]
    #[cfg_attr(target_os = "windows", unsafe(link_section = ".CRT$XCU"))]
    #[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_init_func"))]
    #[cfg_attr(
        not(any(target_os = "windows", target_os = "macos")),
        unsafe(link_section = ".init_array")
    )]
    static REGISTER_RESOLVER: extern "C" fn() = {
        extern "C" fn init() {
            submit_registry_node(&RESOLVER_NODE);
        }
        init
    };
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
    [even[0], odd[0], even[1], odd[1], even[2], odd[2], even[3], odd[3]]
}

#[inline(always)]
fn quantize_coord(v: f32) -> i32 {
    // Matches `Climate.quantizeCoord(float)`: `(long)(v * 10000.0f)`, clamped to i32.
    let q = (v * 10000.0f32) as i64;
    q.clamp(i32::MIN as i64 / 4, i32::MAX as i64 / 4) as i32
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
    pub fn resolve_batch(
        &self,
        temp: &[f32],
        hum: &[f32],
        cont: &[f32],
        ero: &[f32],
        depth: &[f32],
        weird: &[f32],
        out_indices: &mut [i32],
    ) {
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

struct CachedBiomeBvh {
    id_hash: i32,
    param_list_ref: GlobalRef,
    palette_arr_ref: GlobalRef,
    bvh: Arc<FlatBiomeBvh>,
}

static BIOME_BVH_CACHE: OnceLock<RwLock<Vec<CachedBiomeBvh>>> = OnceLock::new();

fn biome_bvh_cache() -> &'static RwLock<Vec<CachedBiomeBvh>> {
    BIOME_BVH_CACHE.get_or_init(|| RwLock::new(Vec::new()))
}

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
    let id_hash = JavaSystem::identity_hash_code(env, param_list)?;
    {
        let cache = biome_bvh_cache().read().unwrap_or_else(|e| e.into_inner());
        for entry in cache.iter() {
            if entry.id_hash == id_hash && env.is_same_object(entry.param_list_ref.as_obj(), param_list)? {
                return Ok(Some((
                    Arc::clone(&entry.bvh),
                    entry.palette_arr_ref.clone(),
                )));
            }
        }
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

    let holder_cls = env.find_class("net/minecraft/core/Holder")?;
    let palette_arr = env.new_object_array(state.palette.len() as i32, holder_cls, JObject::null())?;
    for (i, (_, pref)) in state.palette.iter().enumerate() {
        env.set_object_array_element(&palette_arr, i as i32, pref.as_obj())?;
    }
    let palette_arr_ref = env.new_global_ref(&palette_arr)?;
    let param_list_ref = env.new_global_ref(param_list)?;

    eprintln!(
        "[crema] compiled 6D Biome SIMD BVH: {} leaves, {} flat SoA nodes, {} unique biomes",
        state.leaves.len(),
        state.nodes.len(),
        state.palette.len(),
    );

    let bvh = Arc::new(FlatBiomeBvh {
        nodes: state.nodes,
        leaves: state.leaves,
        root,
    });

    {
        let mut cache = biome_bvh_cache().write().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 16 {
            cache.remove(0);
        }
        cache.push(CachedBiomeBvh {
            id_hash,
            param_list_ref,
            palette_arr_ref: palette_arr_ref.clone(),
            bvh: Arc::clone(&bvh),
        });
    }

    Ok(Some((bvh, palette_arr_ref)))
}

/// Coarse-boundary MC 26.3 Mixin entrypoint for `MultiNoiseBiomeSource#createResolverForChunk`.
///
/// Evaluates the 6 climate `DensityBuffer`s (using MC's `sampleVolume`, accelerated by Crema's
/// `DensityDagMixin`), resolves all chunk biome cells in a single AVX2 flat-BVH batch, and
/// returns a pure-JVM `CremaChunkBiomeResolver` (O(1) array lookup, zero per-query JNI).
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_BIOME)]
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
    if !CremaModule::Noise.is_enabled() || size_x <= 0 || size_y <= 0 || size_z <= 0 {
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
                return Ok::<_, NativeError>(JObject::null());
            }
            let param_list = McMultiNoiseBiomeSource::parameters(&mut env, source)?;
            if param_list.is_null() {
                return Ok(JObject::null());
            }
            let Some((bvh, palette_arr_ref)) = get_or_compile_biome_bvh(&mut env, &param_list)? else {
                return Ok(JObject::null());
            };

            // Build `DensityVolume(sizeX, sizeY, sizeZ, minX*4, minY*4, minZ*4, 4, 4, 4)`.
            let volume = McDensityVolume::new(
                &mut env,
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

            let buf_t = McDensityBuffer::create_unpooled(&mut env, total as i32)?;
            let buf_h = McDensityBuffer::create_unpooled(&mut env, total as i32)?;
            let buf_c = McDensityBuffer::create_unpooled(&mut env, total as i32)?;
            let buf_e = McDensityBuffer::create_unpooled(&mut env, total as i32)?;
            let buf_d = McDensityBuffer::create_unpooled(&mut env, total as i32)?;
            let buf_w = McDensityBuffer::create_unpooled(&mut env, total as i32)?;

            let s_t = McClimateSampler::temperature(&mut env, sampler)?;
            let s_h = McClimateSampler::humidity(&mut env, sampler)?;
            let s_c = McClimateSampler::continentalness(&mut env, sampler)?;
            let s_e = McClimateSampler::erosion(&mut env, sampler)?;
            let s_d = McClimateSampler::depth(&mut env, sampler)?;
            let s_w = McClimateSampler::weirdness(&mut env, sampler)?;

            McDensitySamplerBound::sample_volume(&mut env, &s_t, &buf_t, &volume)?;
            McDensitySamplerBound::sample_volume(&mut env, &s_h, &buf_h, &volume)?;
            McDensitySamplerBound::sample_volume(&mut env, &s_c, &buf_c, &volume)?;
            McDensitySamplerBound::sample_volume(&mut env, &s_e, &buf_e, &volume)?;
            McDensitySamplerBound::sample_volume(&mut env, &s_d, &buf_d, &volume)?;
            McDensitySamplerBound::sample_volume(&mut env, &s_w, &buf_w, &volume)?;

            let arr_t = McDensityBuffer::values(&mut env, &buf_t)?;
            let arr_h = McDensityBuffer::values(&mut env, &buf_h)?;
            let arr_c = McDensityBuffer::values(&mut env, &buf_c)?;
            let arr_e = McDensityBuffer::values(&mut env, &buf_e)?;
            let arr_d = McDensityBuffer::values(&mut env, &buf_d)?;
            let arr_w = McDensityBuffer::values(&mut env, &buf_w)?;

            // Reuse thread-local scratch buffers (zero Rust heap allocations per chunk)
            // and solve all 1,536 6D biome lookups in one AVX2 flat-BVH batch.
            let j_indices: JIntArray<'_> = BIOME_SCRATCH.with(|cell| -> Result<JIntArray<'_>, NativeError> {
                let mut sc = cell.borrow_mut();
                sc.resize(total);
                let BiomeBatchScratch { t, h, c, e, d, w, indices } = &mut *sc;
                for (arr, dst) in [
                    (&arr_t, t.as_mut_slice()),
                    (&arr_h, h.as_mut_slice()),
                    (&arr_c, c.as_mut_slice()),
                    (&arr_e, e.as_mut_slice()),
                    (&arr_d, d.as_mut_slice()),
                    (&arr_w, w.as_mut_slice()),
                ] {
                    with_array_critical::<f32, _>(&mut env, arr, |src| {
                        let n = total.min(src.len());
                        dst[..n].copy_from_slice(&src[..n]);
                    })?;
                }
                bvh.resolve_batch(
                    &t[..total],
                    &h[..total],
                    &c[..total],
                    &e[..total],
                    &d[..total],
                    &w[..total],
                    &mut indices[..total],
                );
                let arr: JIntArray<'_> = env.new_int_array(total as i32)?;
                env.set_int_array_region(&arr, 0, &indices[..total])?;
                Ok(arr)
            })?;

            let resolver_cls = env.find_class(crate::package::ENGINE_BIOME_RESOLVER)?;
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
            Ok(resolver)
        })
    });

    match res {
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
