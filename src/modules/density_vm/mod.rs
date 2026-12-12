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
mod scalar;
mod telemetry;

pub(crate) use exec::eval_compiled_dag;
pub use ir::{BinaryOp, CompiledDag, CompiledSpline, DagInst, DagOp, UnaryOp};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JObject, JString};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};

use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::config::CremaModule;
use crate::modules::noise::{Vec3, VolumeGrid};
use crate::package::{pkg, root};
use crate::stats;

const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");

fn describe_pending_exception(env: &mut JNIEnv<'_>) -> Option<String> {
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
    DS_DESC, get_dag_by_slot, get_obj_field, get_or_compile_dag, jclass_name, lookup_dag_by_hash,
    lookup_dag_slot_by_hash,
};
use context::{ContextGuard, native_guard};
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

fn eval_bound_density_dag_inner(
    ctx: &mut NativeContext,
    bound_obj: JvmObject,
    buffer_obj: JvmObject,
    volume_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let mut trace = VolumeTrace::unknown();
    let handled = bound_obj.with_jobject(|bound| {
        buffer_obj.with_jobject(|buf| {
            volume_obj.with_jobject(|vol| {
                if bound.is_null() || buf.is_null() || vol.is_null() {
                    trace.fallback("null bound/buffer/volume");
                    return Ok::<_, NativeError>(false);
                }
                let raw_size_x = McDensityVolume::size_x(&mut env, vol)?;
                let raw_size_y = McDensityVolume::size_y(&mut env, vol)?;
                let raw_size_z = McDensityVolume::size_z(&mut env, vol)?;
                trace = VolumeTrace::new(raw_size_x, raw_size_y, raw_size_z);
                if raw_size_x <= 0 || raw_size_y <= 0 || raw_size_z <= 0 {
                    trace.fallback("invalid volume dimensions");
                    return Ok(false);
                }
                let sampler = get_obj_field(&mut env, bound, "sampler", DS_DESC)?;
                if sampler.is_null() {
                    trace.fallback("null sampler");
                    return Ok(false);
                }
                let Some(dag) = get_or_compile_dag(&mut env, &sampler)? else {
                    trace.fallback("DAG compile unavailable");
                    return Ok(false);
                };

                let beardifier = match native_guard(&mut env, &dag, bound)? {
                    ContextGuard::Native(beardifier) => beardifier,
                    ContextGuard::Fallback(reason) => {
                        trace.fallback(&reason);
                        return Ok(false);
                    }
                };

                let size_x = raw_size_x as usize;
                let size_y = raw_size_y as usize;
                let size_z = raw_size_z as usize;
                if dag.requires_single_y && size_y != 1 {
                    trace.fallback("FindTopSurface requires sizeY=1");
                    return Ok(false);
                }
                let min_x = McDensityVolume::min_x(&mut env, vol)?;
                let min_y = McDensityVolume::min_y(&mut env, vol)?;
                let min_z = McDensityVolume::min_z(&mut env, vol)?;
                let step_x = McDensityVolume::step_x(&mut env, vol)?;
                let step_y = McDensityVolume::step_y(&mut env, vol)?;
                let step_z = McDensityVolume::step_z(&mut env, vol)?;

                let values_obj = McDensityBuffer::values(&mut env, buf)?;
                if values_obj.is_null() {
                    trace.fallback("null density buffer values");
                    return Ok(false);
                }

                let grid = VolumeGrid::new(
                    Vec3::new(size_x, size_y, size_z),
                    Vec3::new(min_x, min_y, min_z),
                    Vec3::new(step_x, step_y, step_z),
                );
                let evaluated = with_array_critical_mut::<f32, _>(&mut env, &values_obj, |dst| {
                    if dst.len() < grid.total() {
                        return false;
                    }
                    eval_compiled_dag(&dag, dst, grid, beardifier.as_deref());
                    true
                })?;
                if !evaluated {
                    trace.fallback("density buffer too short");
                    return Ok(false);
                }

                stats::record_noise();
                trace.native(grid.total() as u64);
                Ok(true)
            })
        })
    });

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
    eval_bound_density_dag_inner(ctx, bound_obj, buffer_obj, volume_obj)
}
