//! Zero-`unsafe` one-time reflective compiler from MC 26.3 Java `DensitySampler`
//! DAGs into [`CompiledDag`] with a `GlobalRef` process-lifetime cache.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject, JString};

use crate::bindings::jdk::JavaSystem;

use super::ir::{CompiledDag, ContextBoundCheck, DagOp};
use super::telemetry;

mod noise;
mod ops;
mod range;
mod shape;
mod spline;
mod state;

use self::state::DagCompileState;

pub(super) fn jclass_name(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<String, NativeError> {
    let cls = env.get_object_class(obj)?;
    let name_obj = env
        .call_method(&cls, "getName", "()Ljava/lang/String;", &[])?
        .l()?;
    let jstr = JString::from(name_obj);
    let s = env.get_string(&jstr)?;
    Ok(s.to_string_lossy().into_owned())
}

pub(super) fn get_obj_field<'local>(
    env: &mut JNIEnv<'local>,
    obj: &JObject<'_>,
    name: &str,
    desc: &str,
) -> Result<JObject<'local>, NativeError> {
    Ok(env.get_field(obj, name, desc)?.l()?)
}

fn is_zero_constant_sampler(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<bool, NativeError> {
    const CONSTANT_SAMPLER: &str =
        "net.minecraft.world.level.levelgen.densityfunction.generator.ConstantFunction$Sampler";
    if jclass_name(env, obj)? != CONSTANT_SAMPLER {
        return Ok(false);
    }
    Ok(env.get_field(obj, "value", "F")?.f()? == 0.0)
}

pub(super) const DS_DESC: &str =
    "Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;";
pub(super) const NOISE_DESC: &str = "Lnet/minecraft/world/level/levelgen/synth/Noise;";

fn compile_node<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    if node.is_null() {
        state.unsupported_class = Some("null DensitySampler".to_owned());
        return Ok(None);
    }
    if depth > 96 {
        state.unsupported_class = Some(format!("DensitySampler depth limit {depth}"));
        return Ok(None);
    }
    if state.insts.len() >= 1024 {
        state.unsupported_class = Some("DensitySampler instruction limit 1024".to_owned());
        return Ok(None);
    }

    // CSE: reuse SSA register if we already compiled this exact Java object.
    let id_hash = JavaSystem::identity_hash_code(env, node)?;
    for (h, existing, reg) in &state.seen {
        if *h == id_hash && env.is_same_object(existing, node).unwrap_or(false) {
            return Ok(Some(*reg));
        }
    }

    let cname = jclass_name(env, node)?;
    let reg_opt: Option<u16> = match cname.as_str() {
        "net.minecraft.world.level.levelgen.densityfunction.ContextBoundSampler" => {
            let key_obj =
                get_obj_field(env, node, "key", "Lnet/minecraft/util/context/ContextKey;")?;
            let fallback_obj = get_obj_field(env, node, "fallbackSampler", DS_DESC)?;
            if key_obj.is_null() || fallback_obj.is_null() {
                state.unsupported_class = Some("ContextBoundSampler(null key/fallback)".to_owned());
                return Ok(None);
            }
            if super::context::is_beardifier_key(env, &key_obj)?
                && is_zero_constant_sampler(env, &fallback_obj)?
            {
                state.has_beardifier = true;
                return Ok(Some(state.push(DagOp::Beardifier, false)));
            }
            let Some(fallback) = compile_node(env, &fallback_obj, state, depth + 1)? else {
                return Ok(None);
            };
            state.context_checks.push(ContextBoundCheck {
                key: env.new_global_ref(&key_obj)?,
                fallback: env.new_global_ref(&fallback_obj)?,
                fallback_is_zero_constant: is_zero_constant_sampler(env, &fallback_obj)?,
            });
            Some(fallback)
        }
        "net.minecraft.world.level.levelgen.densityfunction.CachingDensitySampler" => {
            let inner = get_obj_field(env, node, "input", DS_DESC)?;
            return compile_node(env, &inner, state, depth + 1);
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.BlendDensityFunction$Sampler" => {
            state.has_blend_density = true;
            let inner = get_obj_field(env, node, "input", DS_DESC)?;
            return compile_node(env, &inner, state, depth + 1);
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.ConstantFunction$Sampler" => {
            shape::compile_constant(env, node, state)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.GradientFunction$ClampedSampler" => {
            shape::compile_gradient_clamped(env, node, state)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$Sampler"
        | "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXzSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXyzSampler" => {
            noise::compile_noise_node(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.ShiftNoiseFunction$ShiftB$1" => {
            noise::compile_shift_b(env, node, state)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.DistanceToPointFunction$Sampler" => {
            shape::compile_distance_to_point(env, node, state)?
        }
        // Unary samplers
        "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$AbsSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SquareSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$CubeSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SqueezeSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$NegateSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SqrtSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$ReciprocalSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SignSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$LogSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$LeakyReLUSampler" => {
            ops::compile_unary(env, node, &cname, state, depth)?
        }
        // Binary (two samplers)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$AddSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$SubSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MulSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MinSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MaxSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$DivSampler" => {
            ops::compile_binary(env, node, &cname, state, depth)?
        }
        // Binary (sampler - const float, or const float - sampler)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstSubSampler" => {
            ops::compile_const_sub(env, node, state, depth)?
        }
        // Binary (sampler + const float)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstAddSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMulSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMinSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMaxSampler" => {
            ops::compile_binary_const(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstDivSampler" => {
            ops::compile_const_div(env, node, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.ClampFunction$Sampler" => {
            ops::compile_clamp(env, node, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$Sampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$ConstFirstSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$ConstSecondSampler" => {
            ops::compile_lerp(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction$Sampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction$ConstSampler" => {
            range::compile_range_choice(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.IntervalSelectFunction$SingleThresholdSampler" => {
            range::compile_single_threshold(env, node, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.IntervalSelectFunction$Sampler" => {
            range::compile_interval_select(env, node, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.PowFunction$Sampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.PowFunction$ConstBaseSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.PowFunction$ConstExponentSampler" => {
            range::compile_pow(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SplineFunction$Sampler" => {
            spline::compile_spline_function(env, node, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.InterpolatedFunction$Sampler" => {
            shape::compile_interpolated(env, node, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.upscale.UpscaleFunction$Sampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.upscale.UpscaleFunction$NearestNeighborSampler" => {
            shape::compile_upscaled(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$XzSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$YSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$XSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$ZSampler" => {
            shape::compile_slice(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.RoundFunction$Sampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.RoundFunction$IntegerMultipleSampler" => {
            shape::compile_round(env, node, &cname, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.FindTopSurfaceFunction$Sampler" => {
            shape::compile_find_top_surface(env, node, state, depth)?
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.EndIslandFunction$Sampler" => {
            shape::compile_end_island(env, node, state)?
        }
        _ => {
            state.unsupported_class = Some(cname);
            None
        }
    };

    if let Some(reg) = reg_opt {
        let local_ref = env.new_local_ref(node)?;
        state.seen.push((id_hash, local_ref, reg));
    }
    Ok(reg_opt)
}

// ---------------------------------------------------------------------------
// GlobalRef Compiled-DAG Cache + MC 26.3 Mixin Entrypoint
// ---------------------------------------------------------------------------

struct CachedDag {
    id_hash: i32,
    sampler_ref: Arc<GlobalRef>,
    dag: Option<Arc<CompiledDag>>,
}

static DAG_CACHE: OnceLock<RwLock<Vec<CachedDag>>> = OnceLock::new();
/// Serializes first-time DAG compilation. Cache hits never take this lock.
///
/// Without it, every worker that misses the same new DAG compiles an identical
/// graph concurrently (and inserts a duplicate cache entry), which shows up as a
/// large `register_density_dag_object` self-time spike during worldgen startup.
static COMPILE_GATE: Mutex<()> = Mutex::new(());
static COMPILED_LOG_COUNT: AtomicUsize = AtomicUsize::new(0);

fn dag_cache() -> &'static RwLock<Vec<CachedDag>> {
    DAG_CACHE.get_or_init(|| RwLock::new(Vec::with_capacity(64)))
}

/// Fast lock-read lookup by `identityHashCode` for 0-JNI Panama FFM dispatch.
///
/// Returns:
/// - `>= 0`: cached DAG slot index (ready for 0-JNI `eval_density_dag_raw`, no blend check needed)
/// - `-1`: cache miss (caller should invoke one-time `register_density_dag_object`)
/// - `-2`: cached unsupported DAG (skip cleanly, 0 JNI)
/// - `-3`: cached DAG requiring a Java context guard (blend or `ContextBoundSampler`)
pub(super) fn lookup_dag_slot_by_hash(id_hash: i32) -> i32 {
    let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
    for (idx, entry) in cache.iter().enumerate() {
        if entry.id_hash == id_hash {
            return match &entry.dag {
                Some(dag) if dag.requires_context_guard() => -3,
                Some(_) => idx as i32,
                None => -2,
            };
        }
    }
    -1
}

/// Looks up a compiled DAG by identity hash in one cache pass.
///
/// Returns the same status codes as [`lookup_dag_slot_by_hash`] plus the
/// `Arc` for a ready slot, so the raw entrypoint can evaluate without a
/// second cache scan.
pub(super) fn lookup_dag_by_hash(id_hash: i32) -> (i32, Option<Arc<CompiledDag>>) {
    let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
    for (idx, entry) in cache.iter().enumerate() {
        if entry.id_hash != id_hash {
            continue;
        }
        return match &entry.dag {
            Some(dag) if dag.requires_context_guard() => (-3, None),
            Some(dag) => (idx as i32, Some(dag.clone())),
            None => (-2, None),
        };
    }
    (-1, None)
}

/// Fetches a compiled DAG by its slot index returned by [`lookup_dag_slot_by_hash`].
pub(super) fn get_dag_by_slot(slot: i32) -> Option<Arc<CompiledDag>> {
    if slot < 0 {
        return None;
    }
    let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
    cache.get(slot as usize).and_then(|e| e.dag.clone())
}

pub(super) fn get_or_compile_dag(
    env: &mut JNIEnv<'_>,
    sampler: &JObject<'_>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    let id_hash = JavaSystem::identity_hash_code(env, sampler)?;
    if let CacheLookup::Hit(dag) = find_cached_dag(env, sampler, id_hash)? {
        return Ok(dag);
    }

    // Single-flight: only one worker compiles a previously unseen DAG. Others
    // block here, then take the re-check below and reuse the cached result.
    let _gate = COMPILE_GATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let CacheLookup::Hit(dag) = find_cached_dag(env, sampler, id_hash)? {
        return Ok(dag);
    }

    // `compile_node` walks fields through a local reference whose lifetime must
    // match `env`; create one only on the cold compilation path.
    let sampler_local = env.new_local_ref(sampler)?;
    compile_and_cache(env, &sampler_local, id_hash)
}

const POINT_DAG_CACHE_SLOTS: usize = 16;

struct PointDagEntry {
    hash: i32,
    sampler: GlobalRef,
    dag: Option<Arc<CompiledDag>>,
}

struct PointDagCache {
    entries: Vec<Option<Arc<PointDagEntry>>>,
}

/// Small direct-mapped cache for the pointwise entrypoint.
///
/// Point sampling often interleaves several samplers (the six climate
/// dimensions are sampled in sequence for every position), so a one-entry
/// cache misses on every single call. Sixteen identity-checked slots keep
/// the whole climate set resident.
///
/// Entries own `GlobalRef`s and compiled DAGs, so the process-wide cache owns
/// the strong `Arc`s. Per-thread TLS only stores `Weak` handles: dropping a
/// `GlobalRef` from a TLS destructor calls JNI after the thread attach guard
/// has been destroyed and panics with `AccessError`.
static POINT_DAG_CACHE: OnceLock<Mutex<PointDagCache>> = OnceLock::new();

fn point_dag_cache() -> &'static Mutex<PointDagCache> {
    POINT_DAG_CACHE.get_or_init(|| {
        Mutex::new(PointDagCache {
            entries: (0..POINT_DAG_CACHE_SLOTS).map(|_| None).collect(),
        })
    })
}

thread_local! {
    static POINT_DAG_HANDLES: RefCell<Vec<(usize, Weak<PointDagEntry>)>> =
        const { RefCell::new(Vec::new()) };
}

fn lookup_thread_point_dag(slot: usize, id_hash: i32) -> Option<Arc<PointDagEntry>> {
    POINT_DAG_HANDLES.with(|cell| {
        let mut handles = cell.borrow_mut();
        let mut found = None;
        handles.retain(|(handle_slot, weak)| {
            if weak.strong_count() == 0 {
                return false;
            }
            if *handle_slot == slot && found.is_none() {
                if let Some(entry) = weak.upgrade() {
                    if entry.hash == id_hash {
                        found = Some(entry);
                    }
                }
            }
            true
        });
        found
    })
}

fn remember_thread_point_dag(slot: usize, entry: &Arc<PointDagEntry>) {
    POINT_DAG_HANDLES.with(|cell| {
        let mut handles = cell.borrow_mut();
        handles.retain(|(handle_slot, weak)| *handle_slot != slot && weak.strong_count() > 0);
        if handles.len() >= POINT_DAG_CACHE_SLOTS {
            handles.remove(0);
        }
        handles.push((slot, Arc::downgrade(entry)));
    });
}

/// Small-cache wrapper around [`get_or_compile_dag`] for per-position evaluation.
///
/// The cached samplers stay alive through `GlobalRef`s, exactly like the
/// process-wide DAG cache, and identity is always revalidated with
/// `IsSameObject`; hash collisions can never select the wrong DAG.
pub(super) fn get_or_compile_dag_cached(
    env: &mut JNIEnv<'_>,
    sampler: &JObject<'_>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    let id_hash = JavaSystem::identity_hash_code(env, sampler)?;
    let slot = (id_hash as u32 as usize) & (POINT_DAG_CACHE_SLOTS - 1);

    if let Some(entry) = lookup_thread_point_dag(slot, id_hash) {
        if env
            .is_same_object(entry.sampler.as_obj(), sampler)
            .unwrap_or(false)
        {
            return Ok(entry.dag.clone());
        }
    }

    let cached = {
        let cache = point_dag_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache.entries[slot].clone()
    };
    if let Some(entry) = cached {
        if entry.hash == id_hash
            && env
                .is_same_object(entry.sampler.as_obj(), sampler)
                .unwrap_or(false)
        {
            remember_thread_point_dag(slot, &entry);
            return Ok(entry.dag.clone());
        }
    }

    let dag = get_or_compile_dag(env, sampler)?;
    if let Ok(sampler_ref) = env.new_global_ref(sampler) {
        let entry = Arc::new(PointDagEntry {
            hash: id_hash,
            sampler: sampler_ref,
            dag: dag.clone(),
        });
        let evicted = {
            let mut cache = point_dag_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cache.entries[slot].replace(entry.clone())
        };
        // Drop evicted `GlobalRef`s outside the lock: `DeleteGlobalRef` can
        // hit a JVM safepoint while FFM `critical(true)` readers are running.
        drop(evicted);
        remember_thread_point_dag(slot, &entry);
    }
    Ok(dag)
}

enum CacheLookup {
    Miss,
    /// A matching sampler was found; `None` is a cached unsupported DAG and
    /// must not be recompiled on every registration.
    Hit(Option<Arc<CompiledDag>>),
}

fn find_cached_dag(
    env: &mut JNIEnv<'_>,
    sampler: &JObject<'_>,
    id_hash: i32,
) -> Result<CacheLookup, NativeError> {
    // Clone matching `GlobalRef` handles (`Arc` refcount bump, zero JNI) and release
    // `DAG_CACHE` before calling `env.is_same_object`, so no JNI call ever blocks on a
    // JVM safepoint while holding `DAG_CACHE`.
    let candidates: Vec<(Arc<GlobalRef>, Option<Arc<CompiledDag>>)> = {
        let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
        cache
            .iter()
            .filter(|entry| entry.id_hash == id_hash)
            .map(|entry| (entry.sampler_ref.clone(), entry.dag.clone()))
            .collect()
    };
    for (sampler_ref, dag) in candidates {
        if env
            .is_same_object(sampler_ref.as_obj(), sampler)
            .unwrap_or(false)
        {
            return Ok(CacheLookup::Hit(dag));
        }
    }
    Ok(CacheLookup::Miss)
}

fn compile_and_cache<'a>(
    env: &mut JNIEnv<'a>,
    sampler: &JObject<'a>,
    id_hash: i32,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    telemetry::record_compile_attempt();
    let mut state = DagCompileState::new();
    let compiled = match compile_node(env, sampler, &mut state, 0)? {
        Some(root) => {
            let root = super::reorder::reorder_for_jit(&mut state.insts, root);
            let hoisted_2d_count = state.insts.iter().filter(|i| i.y_invariant).count();
            let interp_count = state
                .insts
                .iter()
                .filter(|i| matches!(i.op, DagOp::Interpolated { .. }))
                .count();
            let context_checks = Arc::new(std::mem::take(&mut state.context_checks));
            let jit_kernels = super::jit::compile_dag_kernels(&state.insts, root);
            if crate::trace::enabled() {
                let n = COMPILED_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
                if n < 8 {
                    let sampler_class =
                        jclass_name(env, sampler).unwrap_or_else(|_| "unknown".to_owned());
                    eprintln!(
                        "[crema] compiled DensitySampler DAG #{} ({}): {} ops ({} 2D-hoisted, {} interpolated, {} x64-JIT kernels, blend={} beard={} checks={})",
                        n + 1,
                        sampler_class,
                        state.insts.len(),
                        hoisted_2d_count,
                        interp_count,
                        jit_kernels.len(),
                        state.has_blend_density,
                        state.has_beardifier,
                        state.context_checks.len(),
                    );
                }
            }
            Some(Arc::new(CompiledDag {
                uid: super::ir::next_dag_uid(),
                insts: state.insts,
                root,
                has_blend_density: state.has_blend_density,
                has_beardifier: state.has_beardifier,
                context_checks,
                requires_single_y: state.requires_single_y,
                hoisted_2d_count,
                interp_count,
                jit_kernels,
                all_live_steps: std::sync::OnceLock::new(),
                point_supported: std::sync::OnceLock::new(),
            }))
        }
        _ => {
            let reason = state
                .unsupported_class
                .as_deref()
                .unwrap_or("unknown/truncated");
            telemetry::record_compile_fallback(reason);
            None
        }
    };

    if let Ok(sampler_ref) = env.new_global_ref(sampler) {
        let sampler_ref = Arc::new(sampler_ref);
        let evicted = {
            let mut cache = dag_cache().write().unwrap_or_else(|e| e.into_inner());
            let evicted = if cache.len() >= 128 {
                Some(cache.remove(0))
            } else {
                None
            };
            cache.push(CachedDag {
                id_hash,
                sampler_ref,
                dag: compiled.clone(),
            });
            evicted
        };
        // Drop any evicted `GlobalRef` (which calls JNI `DeleteGlobalRef`) strictly
        // outside `DAG_CACHE` to prevent safepoint deadlocks with FFM `critical(true)` readers.
        drop(evicted);
    }
    Ok(compiled)
}
