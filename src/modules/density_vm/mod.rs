//! Whole-DAG native Rust compiler and L1-hot AVX2+FMA+Rayon executor for
//! Minecraft 26.3 `DensitySampler` expression graphs.
//!
//! Organized into:
//! - [`ir`]: flat SSA instruction set and [`CompiledSpline`] representation
//! - [`exec`]: L1-cache-hot column-fused Rayon + 2D-hoisted executor
//! - [`compile`]: zero-`unsafe` reflective Java DAG compiler & `GlobalRef` cache

mod compile;
mod context;
mod exec;
pub mod interval;
pub mod ir;
pub mod jit;
mod point;
mod reorder;
mod scalar;
mod telemetry;

pub(crate) use exec::eval_compiled_dag;
pub use ir::{BinaryOp, CompiledDag, CompiledSpline, DagInst, DagOp, UnaryOp};

use std::sync::Arc;

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JObject, JString};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};

use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::config::CremaModule;
use crate::modules::beardifier::BeardifierData;
use crate::modules::noise::{Vec3, VolumeGrid};
use crate::package::*;
use crate::stats;

const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");

pub(crate) fn describe_pending_exception(env: &mut JNIEnv<'_>) -> Option<String> {
    if !env.exception_check().unwrap_or(false) {
        return None;
    }
    let throwable = env.exception_occurred().ok();
    let _ = env.exception_clear();
    let throwable = throwable?;
    let throwable_obj: &JObject<'_> = throwable.as_ref();
    let class = jclass_name(env, throwable_obj).unwrap_or_else(|_| "unknown exception".to_owned());
    let message = env
        .call_method(throwable_obj, "getMessage", "()Ljava/lang/String;", &[])
        .ok()
        .and_then(|value| value.l().ok())
        .filter(|value| !value.is_null())
        .and_then(|value| {
            let text = JString::from(value);
            env.get_string(&text)
                .ok()
                .map(|text| text.to_string_lossy().into_owned())
        })
        .unwrap_or_default();
    Some(if message.is_empty() {
        class
    } else {
        format!("{class}: {message}")
    })
}

use compile::{
    get_dag_by_slot, get_or_compile_dag, get_or_compile_dag_cached, jclass_name,
    lookup_dag_by_hash, lookup_dag_slot_by_hash,
};
use context::{BoundGuard, ContextGuard, resolve_bound_guard};
use telemetry::{VolumeTrace, should_log_exception};

/// Zero-JNI Panama FFM (standard non-critical downcall) DAG cache lookup.
///
/// Returns `>= 0` (ready slot), `-1` (miss), `-2` (unsupported), or `-3`
/// (Java context guard required).
#[mocha_native(class = ENGINE_NOISE)]
pub fn get_density_dag_slot_raw(id_hash: i32, size_x: i32, size_y: i32, size_z: i32) -> i32 {
    if !CremaModule::Noise.is_enabled() {
        return -2;
    }
    let trace = VolumeTrace::new(size_x, size_y, size_z);
    let slot = lookup_dag_slot_by_hash(id_hash);
    if slot == -2 {
        trace.fallback("cached unsupported DAG");
    }
    slot
}

/// One-time JNI registration on the first chunk using an unseen `DensitySampler` DAG.
#[mocha_native(class = ENGINE_NOISE)]
pub fn register_density_dag_object(
    ctx: &mut NativeContext,
    sampler_obj: JvmObject,
    size_x: i32,
    size_y: i32,
    size_z: i32,
) -> Result<i32, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(-2);
    }
    let mut env = ctx.env()?;
    let trace = VolumeTrace::new(size_x, size_y, size_z);
    let res = sampler_obj.with_jobject(|sampler| {
        if sampler.is_null() {
            return Ok::<_, NativeError>(-2);
        }
        let sampler_local = env.new_local_ref(sampler)?;
        let id_hash =
            crate::bindings::jdk::JavaSystem::identity_hash_code(&mut env, &sampler_local)?;
        let compiled = get_or_compile_dag(&mut env, &sampler_local)?;
        if compiled.is_none() {
            trace.fallback("DAG compile unsupported");
        }
        let slot = lookup_dag_slot_by_hash(id_hash);
        Ok(slot)
    });
    match res {
        Ok(slot) => Ok(slot),
        Err(_) => {
            if should_log_exception() {
                if let Some(detail) = describe_pending_exception(&mut env) {
                    eprintln!("[crema] density DAG register error: {detail}");
                }
            } else if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            trace.fallback("DAG register JNI error");
            Ok(-2)
        }
    }
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) whole-DAG volume evaluator.
///
/// Evaluates the precompiled SSA `CompiledDag` directly into `dst` (`DensityBuffer.values`)
/// with 2D-hoisting, AVX2+FMA, and Rayon column parallelism — 0 JNI, 0 GC.
fn eval_dag_volume(
    dag: &CompiledDag,
    dst: &mut [f32],
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
    trace: &VolumeTrace,
) -> bool {
    if size_x <= 0 || size_y <= 0 || size_z <= 0 {
        trace.fallback("invalid volume dimensions");
        return false;
    }
    if dag.requires_single_y && size_y != 1 {
        trace.fallback("FindTopSurface requires sizeY=1");
        return false;
    }
    let grid = VolumeGrid::new(
        Vec3::new(size_x as usize, size_y as usize, size_z as usize),
        Vec3::new(min_x, min_y, min_z),
        Vec3::new(step_x, step_y, step_z),
    );
    if dst.len() < grid.total() {
        trace.fallback("density buffer too short");
        return false;
    }
    eval_compiled_dag(dag, dst, grid, None);
    stats::record_noise();
    trace.native(grid.total() as u64);
    true
}

#[allow(clippy::too_many_arguments)]
#[mocha_native(class = ENGINE_NOISE)]
pub fn eval_density_dag_raw(
    slot: i32,
    dst: &mut [f32],
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
) -> bool {
    if !CremaModule::Noise.is_enabled() {
        return false;
    }
    let trace = VolumeTrace::new(size_x, size_y, size_z);
    let Some(dag) = get_dag_by_slot(slot) else {
        trace.fallback("DAG slot unavailable");
        return false;
    };
    eval_dag_volume(
        &dag, dst, size_x, size_y, size_z, min_x, min_y, min_z, step_x, step_y, step_z, &trace,
    )
}

/// Single-FFM-entrypoint evaluator: resolves the DAG by identity hash and
/// executes it without a separate slot lookup downcall.
///
/// Returns `0` on success, `-1` on cache miss, `-2` on unsupported/fallback,
/// or `-3` when the DAG requires a Java context guard.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = ENGINE_NOISE)]
pub fn eval_density_dag_raw_by_hash(
    id_hash: i32,
    dst: &mut [f32],
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
) -> i32 {
    if !CremaModule::Noise.is_enabled() {
        return -2;
    }
    let trace = VolumeTrace::new(size_x, size_y, size_z);
    let (status, dag) = lookup_dag_by_hash(id_hash);
    if status < 0 {
        if status == -2 {
            trace.fallback("cached unsupported DAG");
        }
        return status;
    }
    let Some(dag) = dag else {
        return -1;
    };
    if eval_dag_volume(
        &dag, dst, size_x, size_y, size_z, min_x, min_y, min_z, step_x, step_y, step_z, &trace,
    ) {
        0
    } else {
        -2
    }
}

fn resolve_native_guard(
    env: &mut JNIEnv<'_>,
    bound_obj: JvmObject,
    bound_hash: i32,
    trace: &VolumeTrace,
) -> Result<Option<BoundGuard>, NativeError> {
    let mut guard = None;
    bound_obj.with_jobject(|bound| {
        if bound.is_null() {
            trace.fallback("null bound");
            return Ok::<_, NativeError>(());
        }
        guard = Some(resolve_bound_guard(env, bound, bound_hash)?);
        Ok(())
    })?;
    Ok(guard)
}

fn eval_guarded_dag(
    dag: &CompiledDag,
    beardifier: Option<&BeardifierData>,
    dst: &mut [f32],
    grid: VolumeGrid,
    trace: &VolumeTrace,
) -> bool {
    if dst.len() < grid.total() {
        trace.fallback("density buffer too short");
        return false;
    }
    eval_compiled_dag(dag, dst, grid, beardifier);
    stats::record_noise();
    trace.native(grid.total() as u64);
    true
}

fn eval_bound_density_dag_inner(
    ctx: &mut NativeContext,
    bound_obj: JvmObject,
    bound_hash: i32,
    values_obj: JvmObject,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let trace = VolumeTrace::new(size_x, size_y, size_z);
    if size_x <= 0 || size_y <= 0 || size_z <= 0 {
        trace.fallback("invalid volume dimensions");
        return Ok(false);
    }
    let handled = (|| -> Result<bool, NativeError> {
        let Some(guard) = resolve_native_guard(&mut env, bound_obj, bound_hash, &trace)? else {
            return Ok(false);
        };
        let (dag, beardifier) = match guard {
            BoundGuard::Native { dag, beardifier } => (dag, beardifier),
            BoundGuard::Fallback(reason) => {
                trace.fallback(&reason);
                return Ok(false);
            }
        };
        let size_y = size_y as usize;
        if dag.requires_single_y && size_y != 1 {
            trace.fallback("FindTopSurface requires sizeY=1");
            return Ok(false);
        }
        let grid = VolumeGrid::new(
            Vec3::new(size_x as usize, size_y, size_z as usize),
            Vec3::new(min_x, min_y, min_z),
            Vec3::new(step_x, step_y, step_z),
        );
        let evaluated = values_obj.with_jobject(|values| {
            with_array_critical_mut::<f32, _>(&mut env, values, |dst| {
                eval_guarded_dag(&dag, beardifier.as_deref(), dst, grid, &trace)
            })
        })?;
        Ok(evaluated)
    })();

    match handled {
        Ok(v) => Ok(v),
        Err(_) => {
            if should_log_exception() {
                if let Some(detail) = describe_pending_exception(&mut env) {
                    eprintln!("[crema] density entrypoint JNI error: {detail}");
                }
            } else if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            trace.fallback("density entrypoint JNI error");
            Ok(false)
        }
    }
}

/// Guarded volume entrypoint with the output array and volume geometry passed
/// directly by the bytecode mixin, avoiding the per-sample `DensityBuffer` and
/// `DensityVolume` field reads.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = ENGINE_NOISE)]
pub fn eval_bound_density_dag_args(
    ctx: &mut NativeContext,
    bound_obj: JvmObject,
    bound_hash: i32,
    values_obj: JvmObject,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    step_x: i32,
    step_y: i32,
    step_z: i32,
) -> Result<bool, NativeError> {
    eval_bound_density_dag_inner(
        ctx, bound_obj, bound_hash, values_obj, size_x, size_y, size_z, min_x, min_y, min_z,
        step_x, step_y, step_z,
    )
}

/// Real MC 26.3 Mixin entrypoint for `DensitySampler$Bound#sampleVolume(DensityBuffer, DensityVolume)`.
///
/// Compiles the entire Java `DensitySampler` DAG once into a fused SSA register program
/// with 2D-invariant hoisting and executes it in L1-hot Rayon columns in a single call.
#[mocha_native(class = ENGINE_NOISE)]
pub fn eval_bound_density_dag_object(
    ctx: &mut NativeContext,
    bound_obj: JvmObject,
    buffer_obj: JvmObject,
    volume_obj: JvmObject,
) -> Result<bool, NativeError> {
    let (geometry, bound_hash, values_obj) = {
        let mut env = ctx.env()?;
        let mut args = None;
        volume_obj.with_jobject(|vol| {
            if vol.is_null() {
                return Ok::<_, NativeError>(false);
            }
            args = Some((
                McDensityVolume::size_x(&mut env, vol)?,
                McDensityVolume::size_y(&mut env, vol)?,
                McDensityVolume::size_z(&mut env, vol)?,
                McDensityVolume::min_x(&mut env, vol)?,
                McDensityVolume::min_y(&mut env, vol)?,
                McDensityVolume::min_z(&mut env, vol)?,
                McDensityVolume::step_x(&mut env, vol)?,
                McDensityVolume::step_y(&mut env, vol)?,
                McDensityVolume::step_z(&mut env, vol)?,
            ));
            Ok(true)
        })?;
        let Some(geometry) = args else {
            return Ok(false);
        };
        let bound_hash = bound_obj.with_jobject(|bound| {
            if bound.is_null() {
                return Ok::<_, NativeError>(None);
            }
            Ok(Some(crate::bindings::jdk::JavaSystem::identity_hash_code(
                &mut env, bound,
            )?))
        })?;
        let Some(bound_hash) = bound_hash else {
            return Ok(false);
        };
        let values_obj = buffer_obj.with_jobject(|buf| {
            if buf.is_null() {
                return Ok::<_, NativeError>(None);
            }
            Ok(Some(McDensityBuffer::values(&mut env, buf)?))
        })?;
        let Some(values_obj) = values_obj else {
            return Ok(false);
        };
        (geometry, bound_hash, values_obj.into_raw())
    };
    let (sx, sy, sz, min_x, min_y, min_z, step_x, step_y, step_z) = geometry;
    if values_obj.is_null() {
        return Ok(false);
    }
    // SAFETY: `values_obj` is a JNI local reference owned by this native call.
    let values_obj = unsafe { JvmObject::from_raw(values_obj) };
    eval_bound_density_dag_inner(
        ctx, bound_obj, bound_hash, values_obj, sx, sy, sz, min_x, min_y, min_z, step_x, step_y,
        step_z,
    )
}

/// Resolves and guard-checks a pointwise DAG for direct repeated evaluation.
pub(crate) fn compile_point_kernel(
    env: &mut JNIEnv<'_>,
    sampler: &JObject<'_>,
    context: &JObject<'_>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    if sampler.is_null() || context.is_null() {
        return Ok(None);
    }
    let Some(dag) = get_or_compile_dag_cached(env, sampler)? else {
        return Ok(None);
    };
    let ContextGuard::Native(beardifier) = context::native_guard_context(env, &dag, context)?
    else {
        return Ok(None);
    };
    if beardifier.is_some() {
        return Ok(None);
    }
    Ok(Some(dag))
}

pub(crate) fn eval_compiled_point(dag: &CompiledDag, x: i32, y: i32, z: i32) -> Option<f32> {
    point::eval_dag_point_cached(dag, x, y, z)
}

pub(crate) fn eval_density_point(
    env: &mut JNIEnv<'_>,
    sampler: &JObject<'_>,
    context: &JObject<'_>,
    x: i32,
    y: i32,
    z: i32,
) -> Result<Option<f32>, NativeError> {
    let Some(dag) = compile_point_kernel(env, sampler, context)? else {
        return Ok(None);
    };
    Ok(eval_compiled_point(&dag, x, y, z))
}

/// Pointwise `DensitySampler#sampleValue` fast path.
///
/// Returns `NaN` when the caller must fall back to the Java sampler. A real
/// density value that happens to be `NaN` also falls back, which re-computes
/// the same `NaN` in Java, so the sentinel is lossless.
#[mocha_native(class = ENGINE_NOISE)]
pub fn eval_density_sampler_point(
    ctx: &mut NativeContext,
    sampler_obj: JvmObject,
    context_obj: JvmObject,
    x: i32,
    y: i32,
    z: i32,
) -> Result<f32, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(f32::NAN);
    }
    let mut env = ctx.env()?;
    let handled = (|| -> Result<f32, NativeError> {
        let mut value = f32::NAN;
        sampler_obj.with_jobject(|sampler| {
            if sampler.is_null() {
                return Ok::<(), NativeError>(());
            }
            context_obj.with_jobject(|context| {
                if context.is_null() {
                    return Ok::<(), NativeError>(());
                }
                if let Some(evaluated) = eval_density_point(&mut env, sampler, context, x, y, z)? {
                    value = evaluated;
                }
                Ok(())
            })
        })?;
        Ok(value)
    })();

    match handled {
        Ok(value) => Ok(value),
        Err(_) => {
            if should_log_exception() {
                if let Some(detail) = describe_pending_exception(&mut env) {
                    eprintln!("[crema] point density entrypoint JNI error: {detail}");
                }
            } else if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(f32::NAN)
        }
    }
}
