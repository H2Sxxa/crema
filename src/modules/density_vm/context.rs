//! Runtime guards for context-bound density nodes and chunk blending.

use std::sync::OnceLock;

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JObject, JString, JValue};

use super::compile::{get_obj_field, jclass_name};
use super::ir::CompiledDag;

const CONTEXT_DESC: &str =
    "Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;";
const CONTEXT_KEY_DESC: &str = "Lnet/minecraft/util/context/ContextKey;";
const CONTEXT_LOOKUP_DESC: &str =
    "(Lnet/minecraft/util/context/ContextKey;Ljava/lang/Object;)Ljava/lang/Object;";
const CONTEXT_GET_DESC: &str =
    "(Lnet/minecraft/util/context/ContextKey;)Ljava/lang/Object;";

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
    let key = env.get_static_field(&cls, "CONTEXT_KEY", CONTEXT_KEY_DESC)?.l()?;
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
    let key = env.get_static_field(&cls, "CONTEXT_KEY", CONTEXT_KEY_DESC)?.l()?;
    if key.is_null() {
        return Ok(None);
    }
    let key = env.new_global_ref(&key)?;
    let _ = KEY.set(key.clone());
    Ok(Some(key))
}

/// A beardifier with a null `affectedBox` contributes zero everywhere, so a
/// compiled `BEARDIFIER` context node's constant-zero fallback is equivalent to
/// the resolved sampler. Non-empty beardifiers still require the Java path.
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
pub(super) fn native_guard_reason(
    env: &mut JNIEnv<'_>,
    dag: &CompiledDag,
    bound: &JObject<'_>,
) -> Result<Option<String>, NativeError> {
    if !dag.requires_context_guard() {
        return Ok(None);
    }
    let context = get_obj_field(env, bound, "context", CONTEXT_DESC)?;
    if context.is_null() {
        return Ok(Some("null SamplerContext".to_owned()));
    }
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
            return Ok(Some(format!(
                "context override: {key} -> {resolved_class}"
            )));
        }
    }
    if dag.has_blend_density {
        let Some(key) = blender_context_key(env)? else {
            return Ok(Some("missing Blender.CONTEXT_KEY".to_owned()));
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
                return Ok(Some("active Blender".to_owned()));
            }
        }
    }
    Ok(None)
}
