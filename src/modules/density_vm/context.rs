//! Runtime guards for context-bound density nodes and chunk blending.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JClass, JFieldID, JMethodID, JObject, JString, JValue};
use mocha_jvm::jni::signature::ReturnType;

use crate::modules::beardifier::BeardifierData;

use super::compile::{DS_DESC, get_or_compile_dag, jclass_name};
use super::ir::CompiledDag;

const CONTEXT_DESC: &str = "Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;";
const CONTEXT_KEY_DESC: &str = "Lnet/minecraft/util/context/ContextKey;";
const CONTEXT_LOOKUP_DESC: &str =
    "(Lnet/minecraft/util/context/ContextKey;Ljava/lang/Object;)Ljava/lang/Object;";
const CONTEXT_GET_DESC: &str = "(Lnet/minecraft/util/context/ContextKey;)Ljava/lang/Object;";
const BEARDIFIER_CLASS: &str = "net/minecraft/world/level/levelgen/Beardifier";
const BOUND_CLASS: &str = "net/minecraft/world/level/levelgen/densityfunction/DensitySampler$Bound";
const CONTEXT_CLASS: &str = "net/minecraft/world/level/levelgen/densityfunction/SamplerContext";

struct CachedClass(OnceLock<GlobalRef>);

impl CachedClass {
    const fn new() -> Self {
        Self(OnceLock::new())
    }

    fn get<'a>(&'a self, env: &mut JNIEnv<'_>, name: &str) -> Result<&'a GlobalRef, NativeError> {
        if let Some(class) = self.0.get() {
            return Ok(class);
        }
        let local = env.find_class(name)?;
        let global = env.new_global_ref(&local)?;
        let _ = self.0.set(global);
        self.0
            .get()
            .ok_or_else(|| NativeError::runtime("failed to cache JNI class"))
    }
}

struct CachedField(OnceLock<JFieldID>);

impl CachedField {
    const fn new() -> Self {
        Self(OnceLock::new())
    }

    fn get(
        &self,
        env: &mut JNIEnv<'_>,
        class: &JClass<'_>,
        name: &str,
        desc: &str,
    ) -> Result<JFieldID, NativeError> {
        if let Some(&id) = self.0.get() {
            return Ok(id);
        }
        let id = env.get_field_id(class, name, desc)?;
        let _ = self.0.set(id);
        Ok(id)
    }
}

struct CachedMethod(OnceLock<JMethodID>);

impl CachedMethod {
    const fn new() -> Self {
        Self(OnceLock::new())
    }

    fn get(
        &self,
        env: &mut JNIEnv<'_>,
        class: &JClass<'_>,
        name: &str,
        desc: &str,
    ) -> Result<JMethodID, NativeError> {
        if let Some(&id) = self.0.get() {
            return Ok(id);
        }
        let id = env.get_method_id(class, name, desc)?;
        let _ = self.0.set(id);
        Ok(id)
    }
}

static BOUND_CLASS_CACHE: CachedClass = CachedClass::new();
static BOUND_SAMPLER_FIELD: CachedField = CachedField::new();
static BOUND_CONTEXT_FIELD: CachedField = CachedField::new();
static CONTEXT_CLASS_CACHE: CachedClass = CachedClass::new();
static CONTEXT_GET_METHOD: CachedMethod = CachedMethod::new();

fn bound_sampler<'a>(
    env: &mut JNIEnv<'a>,
    bound: &JObject<'_>,
) -> Result<JObject<'a>, NativeError> {
    let class = BOUND_CLASS_CACHE.get(env, BOUND_CLASS)?;
    let class: &JClass<'_> = class.as_obj().into();
    let id = BOUND_SAMPLER_FIELD.get(env, class, "sampler", DS_DESC)?;
    // SAFETY: `id` was resolved from `DensitySampler$Bound.sampler` with `DS_DESC`.
    Ok(env
        .get_field_unchecked(bound, id, ReturnType::Object)?
        .l()?)
}

fn bound_context<'a>(
    env: &mut JNIEnv<'a>,
    bound: &JObject<'_>,
) -> Result<JObject<'a>, NativeError> {
    let class = BOUND_CLASS_CACHE.get(env, BOUND_CLASS)?;
    let class: &JClass<'_> = class.as_obj().into();
    let id = BOUND_CONTEXT_FIELD.get(env, class, "context", CONTEXT_DESC)?;
    // SAFETY: `id` was resolved from `DensitySampler$Bound.context` with `CONTEXT_DESC`.
    Ok(env
        .get_field_unchecked(bound, id, ReturnType::Object)?
        .l()?)
}

fn context_get_field<'a>(
    env: &mut JNIEnv<'a>,
    context: &JObject<'_>,
    key: &JObject<'_>,
) -> Result<JObject<'a>, NativeError> {
    let class = CONTEXT_CLASS_CACHE.get(env, CONTEXT_CLASS)?;
    let class: &JClass<'_> = class.as_obj().into();
    let id = CONTEXT_GET_METHOD.get(env, class, "getField", CONTEXT_GET_DESC)?;
    let args = [JValue::Object(key).as_jni()];
    // SAFETY: `id` was resolved from `SamplerContext.getField(ContextKey)`.
    Ok(unsafe {
        env.call_method_unchecked(context, id, ReturnType::Object, &args)?
            .l()?
    })
}

fn describe_object(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> String {
    let text = env
        .call_method(obj, "toString", "()Ljava/lang/String;", &[])
        .ok()
        .and_then(|value| value.l().ok())
        .filter(|value| !value.is_null())
        .and_then(|value| {
            let text = JString::from(value);
            env.get_string(&text)
                .ok()
                .map(|text| text.to_string_lossy().into_owned())
        });
    text.unwrap_or_else(|| jclass_name(env, obj).unwrap_or_else(|_| "unknown".to_owned()))
}

fn blender_context_key(env: &mut JNIEnv<'_>) -> Result<Option<GlobalRef>, NativeError> {
    static KEY: OnceLock<GlobalRef> = OnceLock::new();
    if let Some(key) = KEY.get() {
        return Ok(Some(key.clone()));
    }
    let cls = env.find_class("net/minecraft/world/level/levelgen/blending/Blender")?;
    let key = env
        .get_static_field(&cls, "CONTEXT_KEY", CONTEXT_KEY_DESC)?
        .l()?;
    if key.is_null() {
        return Ok(None);
    }
    let key = env.new_global_ref(&key)?;
    let _ = KEY.set(key.clone());
    Ok(Some(key))
}

fn beardifier_context_key(env: &mut JNIEnv<'_>) -> Result<Option<GlobalRef>, NativeError> {
    static KEY: OnceLock<GlobalRef> = OnceLock::new();
    if let Some(key) = KEY.get() {
        return Ok(Some(key.clone()));
    }
    let cls = env.find_class("net/minecraft/world/level/levelgen/Beardifier")?;
    let key = env
        .get_static_field(&cls, "CONTEXT_KEY", CONTEXT_KEY_DESC)?
        .l()?;
    if key.is_null() {
        return Ok(None);
    }
    let key = env.new_global_ref(&key)?;
    let _ = KEY.set(key.clone());
    Ok(Some(key))
}

fn is_beardifier_instance(
    env: &mut JNIEnv<'_>,
    resolved: &JObject<'_>,
) -> Result<bool, NativeError> {
    if resolved.is_null() {
        return Ok(false);
    }
    let cls = env.find_class(BEARDIFIER_CLASS)?;
    Ok(env.is_instance_of(resolved, &cls)?)
}

pub(super) fn is_beardifier_key(
    env: &mut JNIEnv<'_>,
    key: &JObject<'_>,
) -> Result<bool, NativeError> {
    let Some(expected) = beardifier_context_key(env)? else {
        return Ok(false);
    };
    Ok(env.is_same_object(key, expected.as_obj())?)
}

pub(super) enum ContextGuard {
    Native(Option<Arc<BeardifierData>>),
    Fallback(String),
}

struct GuardCacheEntry {
    dag: Weak<CompiledDag>,
    context: GlobalRef,
    beardifier: Option<Arc<BeardifierData>>,
}

/// One `NoiseChunk` samples dozens of volumes through the same context, so a
/// bounded process-wide cache avoids repeating every context lookup and
/// re-reading the beardifier piece list for each volume.
///
/// The caches cannot be thread-local: `GlobalRef`'s destructor calls JNI, which
/// must not run from a TLS destructor at JVM thread shutdown.
static GUARD_CACHE: OnceLock<Mutex<Vec<GuardCacheEntry>>> = OnceLock::new();
static BOUND_CACHE: OnceLock<Mutex<Vec<BoundCacheEntry>>> = OnceLock::new();

const GUARD_CACHE_CAPACITY: usize = 64;
const BOUND_CACHE_CAPACITY: usize = 64;
const BOUND_SEEN_SLOTS: usize = 256;

fn guard_cache() -> &'static Mutex<Vec<GuardCacheEntry>> {
    GUARD_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn bound_cache() -> &'static Mutex<Vec<BoundCacheEntry>> {
    BOUND_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Lock-free ring of recently resolved bound identity hashes.
///
/// Vanilla heightmap generation creates a new `DensitySampler.Bound` for every
/// XZ column, so caching those bounds only churns global refs. Store a native
/// guard only after the same identity hash is seen twice; a reused bound then
/// gets cached on its second volume, while fresh per-column bounds never
/// allocate a global ref. This is a hit-rate hint only, never a correctness
/// dependency: cache hits still verify object identity.
fn bound_seen() -> &'static [AtomicI32] {
    static SEEN: OnceLock<Vec<AtomicI32>> = OnceLock::new();
    SEEN.get_or_init(|| (0..BOUND_SEEN_SLOTS).map(|_| AtomicI32::new(0)).collect())
}

fn remember_bound_hash(hash: i32) -> bool {
    let seen = bound_seen();
    let slot = (hash as u32 as usize) & (BOUND_SEEN_SLOTS - 1);
    seen[slot].swap(hash, Ordering::Relaxed) == hash
}

/// Resolution result for an immutable `DensitySampler$Bound` record.
#[derive(Clone)]
pub(super) enum BoundGuard {
    Native {
        dag: Arc<CompiledDag>,
        beardifier: Option<Arc<BeardifierData>>,
    },
    Fallback(String),
}

struct BoundCacheEntry {
    hash: i32,
    bound: GlobalRef,
    guard: BoundGuard,
}

/// An empty beardifier (null `affectedBox`) contributes zero everywhere, so a
/// generic context check with a constant-zero fallback may stay native. The
/// compiled `BEARDIFIER` node is handled separately by `has_beardifier`, which
/// snapshots non-empty data once per volume.
fn is_empty_beardifier(
    env: &mut JNIEnv<'_>,
    key: &JObject<'_>,
    resolved: &JObject<'_>,
    fallback_is_zero_constant: bool,
) -> Result<bool, NativeError> {
    if !fallback_is_zero_constant {
        return Ok(false);
    }
    let Some(beardifier_key) = beardifier_context_key(env)? else {
        return Ok(false);
    };
    if !env.is_same_object(key, beardifier_key.as_obj())? || resolved.is_null() {
        return Ok(false);
    }
    let cls = env.find_class("net/minecraft/world/level/levelgen/Beardifier")?;
    if !env.is_instance_of(resolved, &cls)? {
        return Ok(false);
    }
    let box_obj = env
        .get_field(
            resolved,
            "affectedBox",
            "Lnet/minecraft/world/level/levelgen/structure/BoundingBox;",
        )?
        .l()?;
    Ok(box_obj.is_null())
}

/// Returns `None` when native evaluation is valid, or a human-readable reason
/// when every context-bound node does not resolve to its compiled fallback or a
/// `BlendDensityFunction` sees an active `Blender`.
pub(super) fn native_guard(
    env: &mut JNIEnv<'_>,
    dag: &Arc<CompiledDag>,
    bound: &JObject<'_>,
) -> Result<ContextGuard, NativeError> {
    if !dag.requires_context_guard() {
        return Ok(ContextGuard::Native(None));
    }
    let context = bound_context(env, bound)?;
    if context.is_null() {
        return Ok(ContextGuard::Fallback("null SamplerContext".to_owned()));
    }
    // The overwhelmingly common vanilla `NoiseChunk` context has a null
    // beardifier and no blender entry. Producing `Native(None)` here is
    // identical to `compute_guard`, but avoids the bounded guard cache's
    // linear identity scan and a global-ref allocation for every fresh
    // `NoiseChunk` (heightmap generation creates one per XZ column).
    if is_null_context(env, dag, &context)? {
        return Ok(ContextGuard::Native(None));
    }
    if let Some(cached) = lookup_cached_guard(env, dag, &context)? {
        return Ok(cached);
    }
    let guard = compute_guard(env, dag, &context)?;
    if !matches!(guard, ContextGuard::Native(None)) {
        store_cached_guard(env, dag, &context, &guard)?;
    }
    Ok(guard)
}

/// Returns true when every context-bound node sees its exact null default.
///
/// `NoiseChunk` stores `null` for `Beardifier.CONTEXT_KEY` when the caller
/// passes no beardifier, and omits `Blender.CONTEXT_KEY` entirely for an empty
/// blender. With no other context checks, native evaluation then reduces every
/// context node to its compiled zero/identity fallback.
fn is_null_context(
    env: &mut JNIEnv<'_>,
    dag: &CompiledDag,
    context: &JObject<'_>,
) -> Result<bool, NativeError> {
    if !dag.context_checks.is_empty() {
        return Ok(false);
    }
    if dag.has_beardifier {
        let Some(key) = beardifier_context_key(env)? else {
            return Ok(false);
        };
        let resolved = context_get_field(env, context, key.as_obj())?;
        if !resolved.is_null() {
            return Ok(false);
        }
    }
    if dag.has_blend_density {
        let Some(key) = blender_context_key(env)? else {
            return Ok(false);
        };
        let resolved = context_get_field(env, context, key.as_obj())?;
        if !resolved.is_null() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Resolves a `DensitySampler$Bound` to its compiled DAG and context guard.
///
/// `Bound` is an immutable record and one `NoiseChunk` reuses the same instance
/// for dozens of volume samples, so caching by identity removes a sampler field
/// read, an identity-hash DAG lookup, and a context guard from every volume.
pub(super) fn resolve_bound_guard(
    env: &mut JNIEnv<'_>,
    bound: &JObject<'_>,
    hash: i32,
) -> Result<BoundGuard, NativeError> {
    if let Some(cached) = lookup_cached_bound(env, bound, hash)? {
        return Ok(cached);
    }
    let guard = compute_bound_guard(env, bound)?;
    if matches!(guard, BoundGuard::Fallback(_)) || remember_bound_hash(hash) {
        store_cached_bound(env, bound, hash, &guard)?;
    }
    Ok(guard)
}

fn lookup_cached_bound(
    env: &mut JNIEnv<'_>,
    bound: &JObject<'_>,
    hash: i32,
) -> Result<Option<BoundGuard>, NativeError> {
    let mut cache = bound_cache().lock().unwrap_or_else(|e| e.into_inner());
    for index in (0..cache.len()).rev() {
        let entry = &cache[index];
        if entry.hash != hash {
            continue;
        }
        if env.is_same_object(bound, entry.bound.as_obj())? {
            let guard = entry.guard.clone();
            let entry = cache.remove(index);
            cache.push(entry);
            return Ok(Some(guard));
        }
    }
    Ok(None)
}

fn store_cached_bound(
    env: &mut JNIEnv<'_>,
    bound: &JObject<'_>,
    hash: i32,
    guard: &BoundGuard,
) -> Result<(), NativeError> {
    let bound = env.new_global_ref(bound)?;
    let mut cache = bound_cache().lock().unwrap_or_else(|e| e.into_inner());
    if cache.len() >= BOUND_CACHE_CAPACITY {
        cache.remove(0);
    }
    cache.push(BoundCacheEntry {
        hash,
        bound,
        guard: guard.clone(),
    });
    Ok(())
}

fn compute_bound_guard(
    env: &mut JNIEnv<'_>,
    bound: &JObject<'_>,
) -> Result<BoundGuard, NativeError> {
    let sampler = bound_sampler(env, bound)?;
    if sampler.is_null() {
        return Ok(BoundGuard::Fallback("null sampler".to_owned()));
    }
    let Some(dag) = get_or_compile_dag(env, &sampler)? else {
        return Ok(BoundGuard::Fallback("DAG compile unavailable".to_owned()));
    };
    match native_guard(env, &dag, bound)? {
        ContextGuard::Native(beardifier) => Ok(BoundGuard::Native { dag, beardifier }),
        ContextGuard::Fallback(reason) => Ok(BoundGuard::Fallback(reason)),
    }
}

fn lookup_cached_guard(
    env: &mut JNIEnv<'_>,
    dag: &Arc<CompiledDag>,
    context: &JObject<'_>,
) -> Result<Option<ContextGuard>, NativeError> {
    let mut cache = guard_cache().lock().unwrap_or_else(|e| e.into_inner());
    for index in (0..cache.len()).rev() {
        let entry = &cache[index];
        let Some(cached_dag) = entry.dag.upgrade() else {
            continue;
        };
        if Arc::ptr_eq(&cached_dag, dag) && env.is_same_object(context, entry.context.as_obj())? {
            let guard = ContextGuard::Native(entry.beardifier.clone());
            let entry = cache.remove(index);
            cache.push(entry);
            return Ok(Some(guard));
        }
    }
    Ok(None)
}

fn store_cached_guard(
    env: &mut JNIEnv<'_>,
    dag: &Arc<CompiledDag>,
    context: &JObject<'_>,
    guard: &ContextGuard,
) -> Result<(), NativeError> {
    let ContextGuard::Native(beardifier) = guard else {
        return Ok(());
    };
    let context = env.new_global_ref(context)?;
    let mut cache = guard_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.retain(|entry| entry.dag.strong_count() > 0);
    if cache.len() >= GUARD_CACHE_CAPACITY {
        cache.remove(0);
    }
    cache.push(GuardCacheEntry {
        dag: Arc::downgrade(dag),
        context,
        beardifier: beardifier.clone(),
    });
    Ok(())
}

fn compute_guard(
    env: &mut JNIEnv<'_>,
    dag: &CompiledDag,
    context: &JObject<'_>,
) -> Result<ContextGuard, NativeError> {
    let mut beardifier = None;
    for check in dag.context_checks.iter() {
        let resolved = env
            .call_method(
                &context,
                "getFieldOrDefault",
                CONTEXT_LOOKUP_DESC,
                &[
                    JValue::Object(check.key.as_obj()),
                    JValue::Object(check.fallback.as_obj()),
                ],
            )?
            .l()?;
        if !env.is_same_object(&resolved, check.fallback.as_obj())? {
            if is_empty_beardifier(
                env,
                check.key.as_obj(),
                &resolved,
                check.fallback_is_zero_constant,
            )? {
                continue;
            }
            let key = describe_object(env, check.key.as_obj());
            let resolved_class =
                jclass_name(env, &resolved).unwrap_or_else(|_| "unknown".to_owned());
            return Ok(ContextGuard::Fallback(format!(
                "context override: {key} -> {resolved_class}"
            )));
        }
    }
    if dag.has_beardifier {
        let Some(key) = beardifier_context_key(env)? else {
            return Ok(ContextGuard::Fallback(
                "missing Beardifier.CONTEXT_KEY".to_owned(),
            ));
        };
        let resolved = context_get_field(env, &context, key.as_obj())?;
        if !is_beardifier_instance(env, &resolved)? {
            if !resolved.is_null() {
                let resolved_class =
                    jclass_name(env, &resolved).unwrap_or_else(|_| "unknown".to_owned());
                return Ok(ContextGuard::Fallback(format!(
                    "beardifier override: {resolved_class}"
                )));
            }
        } else {
            let data = BeardifierData::read(env, &resolved)?;
            if !data.is_zero() {
                beardifier = Some(Arc::new(data));
            }
        }
    }
    if dag.has_blend_density {
        let Some(key) = blender_context_key(env)? else {
            return Ok(ContextGuard::Fallback(
                "missing Blender.CONTEXT_KEY".to_owned(),
            ));
        };
        let resolved = context_get_field(env, &context, key.as_obj())?;
        if !resolved.is_null() {
            let empty = env.call_method(&resolved, "isEmpty", "()Z", &[])?.z()?;
            if !empty {
                return Ok(ContextGuard::Fallback("active Blender".to_owned()));
            }
        }
    }
    Ok(ContextGuard::Native(beardifier))
}
