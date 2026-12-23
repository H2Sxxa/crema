//! Sparse point biome resolution for carvers and other scalar queries.
//!
//! `MultiNoiseBiomeSource#createUncachedResolver` wraps the same six compiled
//! `DensitySampler`s in a fresh `Climate.Sampler` record on every call. The
//! native plan is therefore keyed by the stable sampler/context identities,
//! while a bounded thread-local cache reuses resolved palette entries across
//! the overlapping chunk neighborhoods queried by `generateCarvers`. JNI
//! references stay in process-wide owners; TLS only holds weak handles and
//! plain indices so thread teardown never deletes a `GlobalRef`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock, Weak};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject, JObjectArray, JValue};
use mocha_jvm::{
    Array, CachedClass, JvmObject, NativeContext, NativeError, mocha_class, mocha_class_impl,
    mocha_native, with_array_critical, with_array_critical_mut,
};

use crate::bindings::jdk::JavaSystem;
use crate::bindings::mc::{
    Mc264BiomeResolver, Mc264NoiseBiomeResolver, McBiomeResolver, McClimateSampler,
    McDensitySamplerBound, McHolder, McMultiNoiseBiomeSource,
};
use crate::config::CremaModule;
use crate::modules::biome::{FlatBiomeBvh, get_or_compile_biome_bvh, quantize_coord};
use crate::modules::density_vm::{self, CompiledDag};
use crate::package::*;

const ENGINE_POINT_BIOME_RESOLVER: &str = pkg!("engine/CremaPointBiomeResolver");
static ENGINE_POINT_BIOME_RESOLVER_CLASS: CachedClass = CachedClass::new();
const ENGINE_POINT_BIOME_RESOLVER_264: &str = pkg!("engine/CremaPointBiomeResolver264");
static ENGINE_POINT_BIOME_RESOLVER_264_CLASS: CachedClass = CachedClass::new();
const ENGINE_POINT_BIOME_RESOLVER_CORE: &str = pkg!("engine/CremaPointBiomeResolverCore");
const ENGINE_POINT_LEAF_STATE: &str = pkg!("engine/CremaPointLeafState");
static ENGINE_POINT_LEAF_STATE_CLASS: CachedClass = CachedClass::new();

#[derive(Clone, Copy)]
enum PointBiomeResolverFlavor {
    Mc263,
    Mc264,
}

impl PointBiomeResolverFlavor {
    #[inline]
    fn active() -> Self {
        match crate::versions::biome_resolver_abi() {
            crate::versions::BiomeResolverAbi::Mc263 => Self::Mc263,
            crate::versions::BiomeResolverAbi::Mc264 => Self::Mc264,
        }
    }

    fn class(self) -> (&'static str, &'static CachedClass) {
        match self {
            Self::Mc263 => (
                ENGINE_POINT_BIOME_RESOLVER,
                &ENGINE_POINT_BIOME_RESOLVER_CLASS,
            ),
            Self::Mc264 => (
                ENGINE_POINT_BIOME_RESOLVER_264,
                &ENGINE_POINT_BIOME_RESOLVER_264_CLASS,
            ),
        }
    }
}

/// Typed JVM view over the single `lastResult` cell shared by a biome source
/// on one thread. Java callers update it without Object-to-array casts.
#[mocha_class(ENGINE_POINT_LEAF_STATE)]
pub struct PointLeafState {
    state: Array<i32>,
}

#[mocha_class_impl]
impl PointLeafState {
    pub fn new(state: Array<i32>) -> Self {
        Self { state }
    }

    #[rename("get")]
    pub fn get(&self) -> i32 {
        self.state[0]
    }

    #[rename("set")]
    pub fn set(&self, leaf: i32) {
        self.state[0] = leaf;
    }
}

/// Version-neutral pure-JVM resolver for carvers and other sparse point queries.
///
/// Each query enters native code once. The six climate DAGs and flat BVH are
/// resolved from a stable plan key, and repeated or overlapping coordinates hit
/// a bounded thread-local palette-index cache. The Java sampler is used only as
/// a fallback when the native plan is unavailable.
#[mocha_class(ENGINE_POINT_BIOME_RESOLVER_CORE)]
#[derive(Clone, Copy)]
pub struct PointBiomeResolverCore {
    source: McMultiNoiseBiomeSource,
    sampler: McClimateSampler,
    plan_key: i64,
}

#[mocha_class_impl]
impl PointBiomeResolverCore {
    pub fn new(source: McMultiNoiseBiomeSource, sampler: McClimateSampler) -> Self {
        Self {
            source,
            sampler,
            plan_key: 0,
        }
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
        if self.plan_key == 0 {
            self.plan_key =
                crate::modules::biome_point::point_biome_plan_key(self.source, self.sampler);
        }
        crate::modules::biome_point::resolve_point_biome_object(
            self.source,
            self.sampler,
            self.plan_key,
            x,
            y,
            z,
        )
    }

    #[rename("getBiome")]
    pub fn get_biome(&self, x: i32, y: i32, z: i32) -> McHolder {
        if self.plan_key == 0 {
            self.plan_key =
                crate::modules::biome_point::point_biome_plan_key(self.source, self.sampler);
        }
        crate::modules::biome_point::resolve_point_biome_object(
            self.source,
            self.sampler,
            self.plan_key,
            x,
            y,
            z,
        )
    }

    #[rename("crema$leafState")]
    pub fn leaf_state_object(&self) -> JvmObject {
        crate::modules::biome_point::point_biome_leaf_state_object(self.source)
    }
}

#[mocha_class(ENGINE_POINT_BIOME_RESOLVER, extends = PointBiomeResolverCore, implements = [McBiomeResolver])]
pub struct PointBiomeResolver;

#[mocha_class_impl]
impl PointBiomeResolver {
    #[super_args(2)]
    pub fn new(source: McMultiNoiseBiomeSource, sampler: McClimateSampler) -> Self {
        Self
    }
}

#[mocha_class(
    ENGINE_POINT_BIOME_RESOLVER_264,
    extends = PointBiomeResolverCore,
    implements = [Mc264BiomeResolver, Mc264NoiseBiomeResolver]
)]
pub struct PointBiomeResolver264;

#[mocha_class_impl]
impl PointBiomeResolver264 {
    #[super_args(2)]
    pub fn new(source: McMultiNoiseBiomeSource, sampler: McClimateSampler) -> Self {
        Self
    }
}

const POINT_CLIMATE_DIMS: usize = 6;
const POINT_CLIMATE_PLAN_CAPACITY: usize = 16;
const POINT_LEAF_STATE_CAPACITY: usize = 64;
const POINT_BIOME_CACHE_SLOTS: usize = 4096;

struct PointClimatePlan {
    source_hash: i32,
    sampler_hashes: [i32; POINT_CLIMATE_DIMS],
    context_hashes: [i32; POINT_CLIMATE_DIMS],
    source: GlobalRef,
    samplers: [GlobalRef; POINT_CLIMATE_DIMS],
    contexts: [GlobalRef; POINT_CLIMATE_DIMS],
    bvh: Arc<FlatBiomeBvh>,
    palette: GlobalRef,
    dims: [Arc<CompiledDag>; POINT_CLIMATE_DIMS],
}

struct PointClimateInputs<'local> {
    source_hash: i32,
    sampler_hashes: [i32; POINT_CLIMATE_DIMS],
    context_hashes: [i32; POINT_CLIMATE_DIMS],
    samplers: Vec<JObject<'local>>,
    contexts: Vec<JObject<'local>>,
}

struct PointClimatePlanSlot {
    key: u64,
    plan: Arc<PointClimatePlan>,
}

struct PointLeafStateSlot {
    source_hash: i32,
    source: GlobalRef,
    array: GlobalRef,
    view: GlobalRef,
}

#[derive(Clone, Copy)]
struct PointBiomeCacheEntry {
    plan_key: u64,
    x: i32,
    y: i32,
    z: i32,
    leaf_idx: i32,
}

impl PointBiomeCacheEntry {
    const EMPTY: Self = Self {
        plan_key: 0,
        x: 0,
        y: 0,
        z: 0,
        leaf_idx: 0,
    };
}

/// Process-wide owners for caches whose entries hold `GlobalRef`s or compiled
/// DAGs (which can own `GlobalRef` context checks). Dropping those from a TLS
/// destructor invokes JNI after the thread attach guard has been destroyed,
/// panicking with `AccessError`.
static POINT_CLIMATE_PLANS: OnceLock<Mutex<Vec<PointClimatePlanSlot>>> = OnceLock::new();
static POINT_LEAF_STATES: OnceLock<Mutex<Vec<Arc<PointLeafStateSlot>>>> = OnceLock::new();

fn point_climate_plans() -> &'static Mutex<Vec<PointClimatePlanSlot>> {
    POINT_CLIMATE_PLANS.get_or_init(|| Mutex::new(Vec::new()))
}

fn point_leaf_states() -> &'static Mutex<Vec<Arc<PointLeafStateSlot>>> {
    POINT_LEAF_STATES.get_or_init(|| Mutex::new(Vec::new()))
}

thread_local! {
    static POINT_CLIMATE_PLAN_HANDLES: RefCell<Vec<(u64, Weak<PointClimatePlan>)>> =
        const { RefCell::new(Vec::new()) };
    static POINT_LEAF_STATE_HANDLES: RefCell<Vec<Weak<PointLeafStateSlot>>> =
        const { RefCell::new(Vec::new()) };
    static POINT_LEAF_STATES_BY_PLAN: RefCell<Vec<(u64, Weak<PointLeafStateSlot>)>> =
        const { RefCell::new(Vec::new()) };
    static POINT_BIOME_CACHE: RefCell<Vec<PointBiomeCacheEntry>> =
        const { RefCell::new(Vec::new()) };
}

static NEXT_POINT_PLAN_KEY: AtomicU64 = AtomicU64::new(1);

static POINT_CLIMATE_FALLBACK: [Once; POINT_CLIMATE_DIMS] = [
    Once::new(),
    Once::new(),
    Once::new(),
    Once::new(),
    Once::new(),
    Once::new(),
];

fn read_point_climate_inputs<'local>(
    env: &mut JNIEnv<'local>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
) -> Result<Option<PointClimateInputs<'local>>, NativeError> {
    let bounds = [
        McClimateSampler::temperature(env, sampler)?,
        McClimateSampler::humidity(env, sampler)?,
        McClimateSampler::continentalness(env, sampler)?,
        McClimateSampler::erosion(env, sampler)?,
        McClimateSampler::depth(env, sampler)?,
        McClimateSampler::weirdness(env, sampler)?,
    ];
    let source_hash = JavaSystem::identity_hash_code(env, source)?;
    let mut samplers = Vec::with_capacity(POINT_CLIMATE_DIMS);
    let mut contexts = Vec::with_capacity(POINT_CLIMATE_DIMS);
    let mut sampler_hashes = [0i32; POINT_CLIMATE_DIMS];
    let mut context_hashes = [0i32; POINT_CLIMATE_DIMS];
    for (index, bound) in bounds.iter().enumerate() {
        let bound_sampler = McDensitySamplerBound::sampler(env, bound)?;
        let context = McDensitySamplerBound::context(env, bound)?;
        if bound_sampler.is_null() || context.is_null() {
            return Ok(None);
        }
        sampler_hashes[index] = JavaSystem::identity_hash_code(env, &bound_sampler)?;
        context_hashes[index] = JavaSystem::identity_hash_code(env, &context)?;
        samplers.push(bound_sampler);
        contexts.push(context);
    }
    Ok(Some(PointClimateInputs {
        source_hash,
        sampler_hashes,
        context_hashes,
        samplers,
        contexts,
    }))
}

fn get_or_create_point_leaf_state(
    env: &mut JNIEnv<'_>,
    source: &JObject<'_>,
    source_hash: i32,
) -> Result<Arc<PointLeafStateSlot>, NativeError> {
    let candidates: Vec<Arc<PointLeafStateSlot>> = POINT_LEAF_STATE_HANDLES.with(|cell| {
        let mut handles = cell.borrow_mut();
        handles.retain(|weak| weak.strong_count() > 0);
        handles.iter().filter_map(Weak::upgrade).collect()
    });
    for slot in candidates {
        if slot.source_hash == source_hash
            && env.is_same_object(slot.source.as_obj(), source)?
        {
            return Ok(slot);
        }
    }

    let state_array = env.new_int_array(1)?;
    env.set_int_array_region(&state_array, 0, &[-1i32])?;
    let view_cls = ENGINE_POINT_LEAF_STATE_CLASS.get(env, ENGINE_POINT_LEAF_STATE)?;
    let view = env.new_object(view_cls, "([I)V", &[JValue::Object(&state_array)])?;
    let source_ref = env.new_global_ref(source)?;
    let array_ref = env.new_global_ref(&state_array)?;
    let view_ref = env.new_global_ref(&view)?;
    let slot = Arc::new(PointLeafStateSlot {
        source_hash,
        source: source_ref,
        array: array_ref.clone(),
        view: view_ref.clone(),
    });
    let evicted = {
        let mut states = point_leaf_states()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let evicted = if states.len() >= POINT_LEAF_STATE_CAPACITY {
            Some(states.remove(0))
        } else {
            None
        };
        states.push(slot.clone());
        evicted
    };
    // Drop evicted `GlobalRef`s outside the lock: `DeleteGlobalRef` can hit a
    // JVM safepoint while FFM `critical(true)` readers are running.
    drop(evicted);
    POINT_LEAF_STATE_HANDLES.with(|cell| {
        let mut handles = cell.borrow_mut();
        handles.retain(|weak| weak.strong_count() > 0);
        handles.push(Arc::downgrade(&slot));
    });
    Ok(slot)
}

fn cached_leaf_state_for_plan(plan_key: u64) -> Option<Arc<PointLeafStateSlot>> {
    if plan_key == 0 {
        return None;
    }
    POINT_LEAF_STATES_BY_PLAN.with(|cell| {
        let mut handles = cell.borrow_mut();
        let mut found = None;
        handles.retain(|(key, weak)| {
            if weak.strong_count() == 0 {
                return false;
            }
            if *key == plan_key && found.is_none() {
                found = weak.upgrade();
            }
            true
        });
        found
    })
}

fn remember_leaf_state_for_plan(plan_key: u64, state: &Arc<PointLeafStateSlot>) {
    if plan_key == 0 {
        return;
    }
    POINT_LEAF_STATES_BY_PLAN.with(|cell| {
        let mut handles = cell.borrow_mut();
        handles.retain(|(key, weak)| *key != plan_key && weak.strong_count() > 0);
        if handles.len() >= POINT_CLIMATE_PLAN_CAPACITY {
            handles.remove(0);
        }
        handles.push((plan_key, Arc::downgrade(state)));
    });
}

fn point_plan_matches(
    env: &mut JNIEnv<'_>,
    plan: &PointClimatePlan,
    source: &JObject<'_>,
    inputs: &PointClimateInputs<'_>,
) -> Result<bool, NativeError> {
    if plan.source_hash != inputs.source_hash
        || plan.sampler_hashes != inputs.sampler_hashes
        || plan.context_hashes != inputs.context_hashes
    {
        return Ok(false);
    }
    if !env.is_same_object(plan.source.as_obj(), source)? {
        return Ok(false);
    }
    for index in 0..POINT_CLIMATE_DIMS {
        if !env.is_same_object(plan.samplers[index].as_obj(), &inputs.samplers[index])? {
            return Ok(false);
        }
        if !env.is_same_object(plan.contexts[index].as_obj(), &inputs.contexts[index])? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn build_point_climate_plan(
    env: &mut JNIEnv<'_>,
    source: &JObject<'_>,
    inputs: &PointClimateInputs<'_>,
) -> Result<Option<PointClimatePlan>, NativeError> {
    let param_list = McMultiNoiseBiomeSource::parameters(env, source)?;
    if param_list.is_null() {
        return Ok(None);
    }
    let Some((bvh, palette)) = get_or_compile_biome_bvh(env, &param_list)? else {
        return Ok(None);
    };

    let mut dims = Vec::with_capacity(POINT_CLIMATE_DIMS);
    for (index, (bound_sampler, context)) in inputs
        .samplers
        .iter()
        .zip(inputs.contexts.iter())
        .enumerate()
    {
        let Some(dag) = density_vm::compile_point_kernel(env, bound_sampler, context)? else {
            if crate::trace::enabled() {
                POINT_CLIMATE_FALLBACK[index].call_once(|| {
                    eprintln!("[crema] biome point climate dim {index} unavailable");
                });
            }
            return Ok(None);
        };
        dims.push(dag);
    }
    let dims: [Arc<CompiledDag>; POINT_CLIMATE_DIMS] = match dims.try_into() {
        Ok(dims) => dims,
        Err(_) => return Ok(None),
    };

    let source_ref = env.new_global_ref(source)?;
    let mut sampler_refs = Vec::with_capacity(POINT_CLIMATE_DIMS);
    let mut context_refs = Vec::with_capacity(POINT_CLIMATE_DIMS);
    for index in 0..POINT_CLIMATE_DIMS {
        sampler_refs.push(env.new_global_ref(&inputs.samplers[index])?);
        context_refs.push(env.new_global_ref(&inputs.contexts[index])?);
    }
    let samplers: [GlobalRef; POINT_CLIMATE_DIMS] = match sampler_refs.try_into() {
        Ok(samplers) => samplers,
        Err(_) => return Ok(None),
    };
    let contexts: [GlobalRef; POINT_CLIMATE_DIMS] = match context_refs.try_into() {
        Ok(contexts) => contexts,
        Err(_) => return Ok(None),
    };
    Ok(Some(PointClimatePlan {
        source_hash: inputs.source_hash,
        sampler_hashes: inputs.sampler_hashes,
        context_hashes: inputs.context_hashes,
        source: source_ref,
        samplers,
        contexts,
        bvh,
        palette,
        dims,
    }))
}

fn remember_point_plan_handle(key: u64, plan: &Arc<PointClimatePlan>) {
    POINT_CLIMATE_PLAN_HANDLES.with(|cell| {
        let mut handles = cell.borrow_mut();
        handles.retain(|(handle_key, weak)| *handle_key != key && weak.strong_count() > 0);
        if handles.len() >= POINT_CLIMATE_PLAN_CAPACITY {
            handles.remove(0);
        }
        handles.push((key, Arc::downgrade(plan)));
    });
}

fn get_or_create_point_plan(
    env: &mut JNIEnv<'_>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
) -> Result<Option<(u64, Arc<PointClimatePlan>)>, NativeError> {
    let Some(inputs) = read_point_climate_inputs(env, source, sampler)? else {
        return Ok(None);
    };
    let candidates: Vec<(u64, Arc<PointClimatePlan>)> = {
        let plans = point_climate_plans()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        plans
            .iter()
            .map(|slot| (slot.key, slot.plan.clone()))
            .collect()
    };
    for (key, plan) in candidates {
        if point_plan_matches(env, &plan, source, &inputs)? {
            remember_point_plan_handle(key, &plan);
            return Ok(Some((key, plan)));
        }
    }
    if crate::trace::enabled() {
        eprintln!("[crema] biome point climate plan build");
    }

    let Some(plan) = build_point_climate_plan(env, source, &inputs)? else {
        return Ok(None);
    };
    let plan = Arc::new(plan);
    let key = NEXT_POINT_PLAN_KEY.fetch_add(1, Ordering::Relaxed);
    let evicted = {
        let mut plans = point_climate_plans()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let evicted = if plans.len() >= POINT_CLIMATE_PLAN_CAPACITY {
            Some(plans.remove(0))
        } else {
            None
        };
        plans.push(PointClimatePlanSlot {
            key,
            plan: plan.clone(),
        });
        evicted
    };
    drop(evicted);
    remember_point_plan_handle(key, &plan);
    Ok(Some((key, plan)))
}

pub(crate) fn point_plan_key_for(
    env: &mut JNIEnv<'_>,
    source: &JObject<'_>,
    sampler: &JObject<'_>,
) -> Result<Option<u64>, NativeError> {
    Ok(get_or_create_point_plan(env, source, sampler)?.map(|(key, _)| key))
}

fn find_point_plan_by_key(key: u64) -> Option<Arc<PointClimatePlan>> {
    if key == 0 {
        return None;
    }
    let from_thread = POINT_CLIMATE_PLAN_HANDLES.with(|cell| {
        let mut handles = cell.borrow_mut();
        let mut found = None;
        handles.retain(|(handle_key, weak)| {
            if weak.strong_count() == 0 {
                return false;
            }
            if *handle_key == key && found.is_none() {
                found = weak.upgrade();
            }
            true
        });
        found
    });
    if from_thread.is_some() {
        return from_thread;
    }
    let plan = {
        let plans = point_climate_plans()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        plans
            .iter()
            .find(|slot| slot.key == key)
            .map(|slot| slot.plan.clone())
    };
    if let Some(plan) = &plan {
        remember_point_plan_handle(key, plan);
    }
    plan
}

fn alias_point_plan(key: u64, plan: Arc<PointClimatePlan>) {
    if key == 0 {
        return;
    }
    let inserted = {
        let mut plans = point_climate_plans()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if plans.iter().any(|slot| slot.key == key) {
            false
        } else {
            let evicted = if plans.len() >= POINT_CLIMATE_PLAN_CAPACITY {
                Some(plans.remove(0))
            } else {
                None
            };
            plans.push(PointClimatePlanSlot {
                key,
                plan: plan.clone(),
            });
            drop(plans);
            drop(evicted);
            true
        }
    };
    if !inserted {
        return;
    }
    remember_point_plan_handle(key, &plan);
    POINT_BIOME_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        for entry in cache.iter_mut() {
            if entry.plan_key == key {
                *entry = PointBiomeCacheEntry::EMPTY;
            }
        }
    });
}

#[inline]
fn point_biome_cache_slot(plan_key: u64, x: i32, y: i32, z: i32) -> usize {
    let mut hash = plan_key;
    hash ^= (x as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    hash ^= (y as u32 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    hash ^= (z as u32 as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    hash ^= hash >> 33;
    (hash as usize) & (POINT_BIOME_CACHE_SLOTS - 1)
}

fn lookup_point_biome(plan_key: u64, x: i32, y: i32, z: i32) -> Option<i32> {
    let slot = point_biome_cache_slot(plan_key, x, y, z);
    POINT_BIOME_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.is_empty() {
            cache.resize(POINT_BIOME_CACHE_SLOTS, PointBiomeCacheEntry::EMPTY);
        }
        let entry = cache[slot];
        if entry.plan_key == plan_key && entry.x == x && entry.y == y && entry.z == z {
            Some(entry.leaf_idx)
        } else {
            None
        }
    })
}

fn store_point_biome(plan_key: u64, x: i32, y: i32, z: i32, leaf_idx: i32) {
    let slot = point_biome_cache_slot(plan_key, x, y, z);
    POINT_BIOME_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.is_empty() {
            cache.resize(POINT_BIOME_CACHE_SLOTS, PointBiomeCacheEntry::EMPTY);
        }
        cache[slot] = PointBiomeCacheEntry {
            plan_key,
            x,
            y,
            z,
            leaf_idx,
        };
    });
}

fn point_biome_holder<'local>(
    env: &mut JNIEnv<'local>,
    plan: &PointClimatePlan,
    palette_idx: i32,
) -> Result<Option<JObject<'local>>, NativeError> {
    let palette_arr = JObjectArray::from(env.new_local_ref(plan.palette.as_obj())?);
    let holder = env.get_object_array_element(&palette_arr, palette_idx)?;
    if holder.is_null() {
        Ok(None)
    } else {
        Ok(Some(holder))
    }
}

fn read_point_leaf<'local>(
    env: &mut JNIEnv<'local>,
    leaf_state: &JObject<'_>,
) -> Result<usize, NativeError> {
    let state = with_array_critical::<i32, _>(env, leaf_state, |array| {
        array.first().copied().unwrap_or(-1)
    })?;
    if state < 0 {
        Ok(usize::MAX)
    } else {
        Ok(state as usize)
    }
}

fn write_point_leaf<'local>(
    env: &mut JNIEnv<'local>,
    leaf_state: &JObject<'_>,
    leaf: usize,
) -> Result<(), NativeError> {
    with_array_critical_mut::<i32, _>(env, leaf_state, |array| {
        if let Some(slot) = array.first_mut() {
            *slot = leaf as i32;
        }
    })?;
    Ok(())
}

fn resolve_point_biome_with_plan<'local>(
    env: &mut JNIEnv<'local>,
    plan: &PointClimatePlan,
    leaf_state: &JObject<'_>,
    cache_key: u64,
    x: i32,
    y: i32,
    z: i32,
) -> Result<Option<JObject<'local>>, NativeError> {
    if cache_key != 0 {
        if let Some(leaf_idx) = lookup_point_biome(cache_key, x, y, z) {
            let leaf = leaf_idx as usize;
            write_point_leaf(env, leaf_state, leaf)?;
            return point_biome_holder(env, plan, plan.bvh.leaves[leaf].palette_idx);
        }
    }

    let block_x = x << 2;
    let block_y = y << 2;
    let block_z = z << 2;
    let mut values = [0.0f32; POINT_CLIMATE_DIMS];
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
    let mut last_leaf = read_point_leaf(env, leaf_state)?;
    let palette_idx = plan
        .bvh
        .search_point(&target, &mut last_leaf, biome_avx2_enabled());
    write_point_leaf(env, leaf_state, last_leaf)?;
    if cache_key != 0 {
        store_point_biome(cache_key, x, y, z, last_leaf as i32);
    }
    point_biome_holder(env, plan, palette_idx)
}

/// Returns the current thread's shared `lastResult` slot for this biome source.
///
/// Vanilla stores `lastResult` in a `ThreadLocal` owned by the source's RTree,
/// so every sampler created from the same source shares one slot per thread.
/// `BiomeQuartCache` keeps the returned array so cached lookups can mirror
/// vanilla updates without entering native code per query.
#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn point_biome_leaf_state_object(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Biome.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = source_obj.with_jobject(|source| {
        if source.is_null() {
            return Ok::<_, NativeError>(JObject::null());
        }
        let source_hash = JavaSystem::identity_hash_code(&mut env, source)?;
        let state = get_or_create_point_leaf_state(&mut env, source, source_hash)?;
        Ok(env.new_local_ref(state.view.as_obj())?)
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

#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn create_point_biome_resolver_object(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    create_point_biome_resolver_object_with_flavor(
        ctx,
        source_obj,
        sampler_obj,
        PointBiomeResolverFlavor::active(),
    )
}

#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn create_point_biome_resolver_object_264(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    create_point_biome_resolver_object_with_flavor(
        ctx,
        source_obj,
        sampler_obj,
        PointBiomeResolverFlavor::Mc264,
    )
}

fn create_point_biome_resolver_object_with_flavor(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
    flavor: PointBiomeResolverFlavor,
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
            let Some((_, _plan)) = get_or_create_point_plan(&mut env, source, sampler)? else {
                return Ok(JObject::null());
            };
            let (class_name, class_cache) = flavor.class();
            let resolver_cls = class_cache.get(&mut env, class_name)?;
            let resolver = env.new_object(
                resolver_cls,
                "(Lnet/minecraft/world/level/biome/MultiNoiseBiomeSource;Lnet/minecraft/world/level/biome/Climate$Sampler;)V",
                &[
                    JValue::Object(source),
                    JValue::Object(sampler),
                ],
            )?;
            Ok(resolver)
        })
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
        Ok(_) => Ok(JvmObject::null()),
        Err(error) => {
            if crate::trace::enabled() {
                let detail = crate::modules::density_vm::describe_pending_exception(&mut env)
                    .unwrap_or_else(|| error.to_string());
                eprintln!("[crema] biome point resolver native fallback: {detail}");
            }
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}

/// Stable identity for the six compiled climate kernels behind a transient
/// `Climate.Sampler` wrapper. The wrapper is rebuilt by every
/// `MultiNoiseBiomeSource#createUncachedResolver` call, while its underlying
/// `DensitySampler` instances stay stable for a given `RandomState`.
#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn point_biome_plan_key(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
) -> Result<i64, NativeError> {
    if !CremaModule::Biome.is_enabled() {
        return Ok(-1);
    }
    let mut env = ctx.env()?;
    let result = source_obj.with_jobject(|source| {
        sampler_obj.with_jobject(|sampler| {
            if source.is_null() || sampler.is_null() {
                return Ok::<_, NativeError>(-1i64);
            }
            match get_or_create_point_plan(&mut env, source, sampler) {
                Ok(Some((key, _))) => Ok(key as i64),
                Ok(None) => Ok(-1),
                Err(error) => {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    if crate::trace::enabled() {
                        eprintln!("[crema] biome point plan key fallback: {error}");
                    }
                    Ok(-1)
                }
            }
        })
    });
    match result {
        Ok(key) => Ok(key),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(-1)
        }
    }
}

/// One-boundary point query for the pure-JVM carver `BiomeResolver`.
#[mocha_native(class = pkg!("engine/BiomeNative"))]
pub fn resolve_point_biome_object(
    ctx: &mut NativeContext,
    source_obj: JvmObject,
    sampler_obj: JvmObject,
    plan_key: i64,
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
            if plan_key < 0 {
                return fallback_point_biome(&mut env, source, sampler, x, y, z);
            }

            let mut cache_key = if plan_key > 0 { plan_key as u64 } else { 0 };
            let mut plan = if cache_key != 0 {
                find_point_plan_by_key(cache_key)
            } else {
                None
            };
            if plan.is_none() {
                match get_or_create_point_plan(&mut env, source, sampler) {
                    Ok(Some((found_key, created))) => {
                        if plan_key > 0 {
                            alias_point_plan(plan_key as u64, created.clone());
                        } else {
                            cache_key = found_key;
                        }
                        plan = Some(created);
                    }
                    Ok(None) => {}
                    Err(error) => {
                        if env.exception_check().unwrap_or(false) {
                            let _ = env.exception_clear();
                        }
                        if crate::trace::enabled() {
                            eprintln!("[crema] biome point plan fallback: {error}");
                        }
                    }
                }
            }
            let Some(plan) = plan else {
                return fallback_point_biome(&mut env, source, sampler, x, y, z);
            };
            let leaf_state = match cached_leaf_state_for_plan(cache_key) {
                Some(state) => state,
                None => match get_or_create_point_leaf_state(
                    &mut env,
                    source,
                    plan.source_hash,
                ) {
                    Ok(state) => {
                        remember_leaf_state_for_plan(cache_key, &state);
                        state
                    }
                    Err(error) => {
                        if env.exception_check().unwrap_or(false) {
                            let _ = env.exception_clear();
                        }
                        if crate::trace::enabled() {
                            eprintln!("[crema] biome point leaf state fallback: {error}");
                        }
                        return fallback_point_biome(&mut env, source, sampler, x, y, z);
                    }
                },
            };
            match resolve_point_biome_with_plan(
                &mut env,
                &plan,
                leaf_state.array.as_obj(),
                cache_key,
                x,
                y,
                z,
            ) {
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
