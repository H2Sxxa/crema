//! Native fast paths for `Aquifer$NoiseBasedAquifer`.
//!
//! Two entry points share one pure-native mirror of the aquifer state:
//! `maxSurfaceLevel` probing (one point DAG pass over the quart grid) and the
//! whole-chunk substance batch used by `NoiseBasedChunkGenerator#doFill`.
//!
//! The batch is the important one: it evaluates every final-density sample
//! through the compiled point DAG, replays `computeSubstance` exactly, and
//! stores the result codes back into the density buffer. The Java fill helper
//! then walks that buffer once with zero JNI per block. Any unsupported state
//! returns a fallback code so the untouched vanilla loop runs instead.

pub mod carver;
pub(crate) mod chunk_plan;
mod fill;
mod heightmap;
pub(crate) mod noise_column;
mod random;
mod sampler;

#[mocha_native(class = pkg!("engine/AquiferFillNative"))]
pub fn fill_blocks_native(
    ctx: &mut NativeContext,
    chunk_obj: JvmObject,
    values_obj: JvmObject,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    default_obj: JvmObject,
) -> Result<i32, NativeError> {
    fill::fill_blocks_impl(
        ctx,
        chunk_obj,
        values_obj,
        min_x,
        min_y,
        min_z,
        size_x,
        size_y,
        size_z,
        default_obj,
    )
}

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, mocha_native, with_array_critical,
    with_array_critical_mut,
};

use crate::bindings::mc::McDensitySamplerBound;
use crate::bindings::mc_worldgen::McNoiseBasedAquifer;
use crate::config::CremaConfig;
use crate::modules::density_vm;
use crate::modules::density_vm::CompiledDag;
use crate::package::*;
use sampler::AquiferSampler;
use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, Once, OnceLock};

const ENGINE_NOISE: &str = pkg!("engine/NoiseNative");

/// Sentinel for "not handled"; the Java body runs unchanged.
const FALLBACK: i32 = i32::MIN;
const BATCH_FALLBACK: i32 = -1;
const BATCH_OK: i32 = 0;

thread_local! {
    static BATCH_DENSITIES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static BATCH_CODES: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

fn trace_fallback(reason: &'static str) {
    if !crate::trace::enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if seen.insert(reason) {
        eprintln!("[crema] aquifer fallback: {reason}");
    }
}

fn trace_active() {
    if !crate::trace::enabled() {
        return;
    }
    static ACTIVE: Once = Once::new();
    ACTIVE.call_once(|| {
        eprintln!("[crema] native aquifer substance batch active");
    });
}

fn clear_pending_exception(env: &mut JNIEnv<'_>) {
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
}

fn compile_bound(
    env: &mut JNIEnv<'_>,
    bound: &JObject<'_>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    if bound.is_null() {
        return Ok(None);
    }
    let sampler = McDensitySamplerBound::sampler(env, bound)?;
    let context = McDensitySamplerBound::context(env, bound)?;
    if sampler.is_null() || context.is_null() {
        return Ok(None);
    }
    density_vm::compile_point_kernel(env, &sampler, &context)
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
    let Some(dag) = compile_bound(env, &bound)? else {
        trace_fallback("maxSurfaceLevel point DAG unavailable");
        return Ok(None);
    };
    if !density_vm::ir::insts_point_evaluable(&dag.insts) {
        trace_fallback("maxSurfaceLevel DAG is not point-evaluable");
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
        Ok(Some(value)) => Ok(value),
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

/// Evaluates `computeSubstance` for every sample of one chunk volume.
///
/// `values` is the scoped final-density buffer (`float[]`). Every sample is
/// replayed into a thread-local scratch buffer first and only committed back
/// as substance codes after the whole volume succeeds, so a mid-volume
/// fallback leaves the caller's densities untouched.
///
/// Returns `0` on success and `-1` when the caller must run the vanilla loop.
#[mocha_native(class = ENGINE_NOISE)]
pub fn aquifer_compute_substance_batch(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
    values_obj: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaConfig::master_enabled() || !CremaConfig::noise_enabled() {
        return Ok(BATCH_FALLBACK);
    }
    if size_x <= 0 || size_y <= 0 || size_z <= 0 {
        return Ok(BATCH_FALLBACK);
    }
    let count = (size_x as i64) * (size_y as i64) * (size_z as i64);
    if count > 4_194_304 {
        trace_fallback("volume too large for the substance batch");
        return Ok(BATCH_FALLBACK);
    }

    let mut env = ctx.env()?;
    let built = aquifer_obj.with_jobject(|aquifer| {
        if aquifer.is_null() {
            return Ok::<_, NativeError>(None);
        }
        AquiferSampler::new(&mut env, aquifer)
    });
    let mut sampler = match built {
        Ok(Some(sampler)) => sampler,
        Ok(None) => return Ok(BATCH_FALLBACK),
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] aquifer batch setup fallback: {error}");
            }
            return Ok(BATCH_FALLBACK);
        }
    };

    let written = values_obj.with_jobject(|values| {
        if values.is_null() {
            return Ok::<_, NativeError>(false);
        }
        // Keep the JVM array pinned only for the short copies; the expensive
        // aquifer replay runs against thread-local Rust buffers so GC is never
        // blocked for the duration of a chunk.
        let copied = with_array_critical::<f32, _>(&mut env, values, |slice| {
            if slice.len() < count as usize {
                return false;
            }
            BATCH_DENSITIES.with(|densities_cell| {
                let mut densities = densities_cell.borrow_mut();
                densities.clear();
                densities.extend_from_slice(&slice[..count as usize]);
            });
            true
        })?;
        if !copied {
            return Ok(false);
        }

        let computed = BATCH_DENSITIES.with(|densities_cell| {
            BATCH_CODES.with(|codes_cell| {
                let densities = densities_cell.borrow();
                let mut codes = codes_cell.borrow_mut();
                codes.clear();
                codes.resize(count as usize, 0);
                let (stride_x, stride_z) = crate::versions::density_layout()
                    .column_strides(size_x as usize, size_z as usize);
                for iz in 0..size_z {
                    let z = min_z + iz;
                    for ix in 0..size_x {
                        let x = min_x + ix;
                        let base = (ix as usize * stride_x + iz as usize * stride_z)
                            * size_y as usize;
                        let end = base + size_y as usize;
                        if sampler
                            .compute_substance_column_codes(
                                x,
                                min_y,
                                z,
                                &densities[base..end],
                                &mut codes[base..end],
                            )
                            .is_err()
                        {
                            return false;
                        }
                    }
                }
                true
            })
        });
        if !computed {
            return Ok(false);
        }

        with_array_critical_mut::<f32, _>(&mut env, values, |slice| {
            BATCH_CODES.with(|codes_cell| {
                let codes = codes_cell.borrow();
                for (dst, code) in slice[..count as usize].iter_mut().zip(codes.iter()) {
                    *dst = *code as f32;
                }
            });
        })?;
        Ok(true)
    });
    match written {
        Ok(true) => {
            trace_active();
            Ok(BATCH_OK)
        }
        Ok(false) => Ok(BATCH_FALLBACK),
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] aquifer batch fallback: {error}");
            }
            Ok(BATCH_FALLBACK)
        }
    }
}
