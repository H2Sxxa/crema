//! Native fast paths for `Aquifer$NoiseBasedAquifer`.
//!
//! Vanilla builds a fresh `NoiseChunk` for every heightmap column. The aquifer
//! constructor then calls `maxSurfaceLevel`, which samples the surface-level
//! density function over a small quart grid through a throwaway
//! `DensityVolume`. Replacing that probe with direct point evaluations keeps
//! the exact result while avoiding per-column volume and buffer setup.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::bindings::mc::McDensitySamplerBound;
use crate::bindings::mc_worldgen::McNoiseBasedAquifer;
use crate::config::CremaConfig;
use crate::modules::density_vm;
use crate::package::{pkg, root};

const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");

/// Sentinel for "not handled"; the Java body runs unchanged.
const FALLBACK: i32 = i32::MIN;

fn clear_pending_exception(env: &mut JNIEnv<'_>) {
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
}

fn max_surface_level(
    env: &mut JNIEnv<'_>,
    aquifer: &JObject<'_>,
    x0: i32,
    z0: i32,
    x1: i32,
    z1: i32,
) -> Result<Option<i32>, NativeError> {
    let bound = McNoiseBasedAquifer::surface_level(env, aquifer)?;
    if bound.is_null() {
        return Ok(None);
    }
    let sampler = McDensitySamplerBound::sampler(env, &bound)?;
    let context = McDensitySamplerBound::context(env, &bound)?;
    if sampler.is_null() || context.is_null() {
        return Ok(None);
    }
    let Some(dag) = density_vm::compile_point_kernel(env, &sampler, &context)? else {
        if crate::trace::enabled() {
            eprintln!("[crema] aquifer maxSurfaceLevel: point DAG unavailable");
        }
        return Ok(None);
    };
    if !density_vm::ir::insts_point_evaluable(&dag.insts) {
        if crate::trace::enabled() {
            eprintln!("[crema] aquifer maxSurfaceLevel: DAG is not point-evaluable");
        }
        return Ok(None);
    }

    let q0x = x0 >> 2;
    let q0z = z0 >> 2;
    let q1x = x1 >> 2;
    let q1z = z1 >> 2;
    let mut max = FALLBACK;
    for qz in q0z..=q1z {
        let block_z = qz << 2;
        for qx in q0x..=q1x {
            let block_x = qx << 2;
            let Some(value) = density_vm::eval_compiled_point(&dag, block_x, 0, block_z) else {
                return Ok(None);
            };
            let value = value.floor() as i32;
            if value > max {
                max = value;
            }
        }
    }
    Ok(Some(max))
}

/// Replaces `Aquifer$NoiseBasedAquifer#maxSurfaceLevel(IIII)I`.
///
/// Returns `i32::MIN` when the bound is unsupported or JNI fails, in which
/// case the mixin leaves the vanilla body in place.
#[mocha_native(class = ENGINE_NOISE)]
pub fn aquifer_max_surface_level(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    x0: i32,
    z0: i32,
    x1: i32,
    z1: i32,
) -> Result<i32, NativeError> {
    if !CremaConfig::master_enabled() || !CremaConfig::noise_enabled() {
        return Ok(FALLBACK);
    }
    let mut env = ctx.env()?;
    let result = aquifer_obj.with_jobject(|aquifer| {
        if aquifer.is_null() {
            return Ok::<_, NativeError>(None);
        }
        max_surface_level(&mut env, aquifer, x0, z0, x1, z1)
    });
    match result {
        Ok(Some(value)) => {
            if crate::trace::enabled() {
                use std::sync::Once;
                static ACTIVE: Once = Once::new();
                ACTIVE.call_once(|| {
                    eprintln!("[crema] native aquifer maxSurfaceLevel active");
                });
            }
            Ok(value)
        }
        Ok(None) => Ok(FALLBACK),
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] aquifer maxSurfaceLevel fallback: {error}");
            }
            Ok(FALLBACK)
        }
    }
}
