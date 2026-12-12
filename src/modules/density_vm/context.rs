//! Runtime guards for context-bound density nodes and chunk blending.

use std::cell::RefCell;
use std::sync::{Arc, OnceLock, Weak};

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject, JString, JValue};

use crate::modules::beardifier::BeardifierData;

use super::compile::{get_obj_field, jclass_name};
use super::ir::CompiledDag;

const CONTEXT_DESC: &str = "Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;";
const CONTEXT_KEY_DESC: &str = "Lnet/minecraft/util/context/ContextKey;";
const CONTEXT_LOOKUP_DESC: &str =
    "(Lnet/minecraft/util/context/ContextKey;Ljava/lang/Object;)Ljava/lang/Object;";
const CONTEXT_GET_DESC: &str = "(Lnet/minecraft/util/context/ContextKey;)Ljava/lang/Object;";
const BEARDIFIER_CLASS: &str = "net/minecraft/world/level/levelgen/Beardifier";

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

thread_local! {
    /// One `NoiseChunk` samples dozens of volumes through the same context, so a
    /// per-thread cache avoids repeating every context lookup and re-reading the
    /// beardifier piece list for each volume.
    static GUARD_CACHE: RefCell<Vec<GuardCacheEntry>> = const { RefCell::new(Vec::new()) };
}

const GUARD_CACHE_CAPACITY: usize = 4;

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
    let context = get_obj_field(env, bound, "context", CONTEXT_DESC)?;
    if context.is_null() {
        return Ok(ContextGuard::Fallback("null SamplerContext".to_owned()));
    }
    if let Some(cached) = lookup_cached_guard(env, dag, &context)? {
        return Ok(cached);
    }
    let guard = compute_guard(env, dag, &context)?;
    store_cached_guard(env, dag, &context, &guard)?;
    Ok(guard)
}

fn lookup_cached_guard(
    env: &mut JNIEnv<'_>,
    dag: &Arc<CompiledDag>,
    context: &JObject<'_>,
) -> Result<Option<ContextGuard>, NativeError> {
    GUARD_CACHE.with(|cell| {
        let cache = cell.borrow();
        for entry in cache.iter() {
            let Some(cached_dag) = entry.dag.upgrade() else {
                continue;
            };
            if Arc::ptr_eq(&cached_dag, dag)
                && env.is_same_object(context, entry.context.as_obj())?
            {
                return Ok(Some(ContextGuard::Native(entry.beardifier.clone())));
            }
        }
        Ok(None)
    })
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
    GUARD_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        cache.retain(|entry| entry.dag.strong_count() > 0);
        if cache.len() >= GUARD_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push(GuardCacheEntry {
            dag: Arc::downgrade(dag),
            context,
            beardifier: beardifier.clone(),
        });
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
        let resolved = env
            .call_method(
                &context,
                "getField",
                CONTEXT_GET_DESC,
                &[JValue::Object(key.as_obj())],
            )?
            .l()?;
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
        let resolved = env
            .call_method(
                &context,
                "getField",
                CONTEXT_GET_DESC,
                &[JValue::Object(key.as_obj())],
            )?
            .l()?;
        if !resolved.is_null() {
            let empty = env.call_method(&resolved, "isEmpty", "()Z", &[])?.z()?;
            if !empty {
                return Ok(ContextGuard::Fallback("active Blender".to_owned()));
            }
        }
    }
    Ok(ContextGuard::Native(beardifier))
}
