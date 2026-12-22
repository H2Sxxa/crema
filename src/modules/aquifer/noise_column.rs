//! Minecraft 26.4 `NoiseChunk` column fast path.
//!
//! 26.4 evaluates final density once into `NoiseChunk.densityBuffer`, then
//! builds a `NoiseColumn` with a top-down `findColumnMaxY` pass and a
//! bottom-up `prepareColumn` pass. Both passes run the same native aquifer
//! classifier; only the final `NoiseColumn` write-back is done in JVM
//! bytecode, so there is no per-voxel JNI.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{
    IdentityCache, JvmObject, NativeContext, NativeError, mocha_native, with_array_critical,
};

use super::sampler::AquiferSampler;
use super::{ENGINE_NOISE, FALLBACK, clear_pending_exception, trace_fallback};
use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::bindings::mc_worldgen::Mc264NoiseColumn;
use crate::config::CremaConfig;
use crate::versions::{WorldgenAbi, worldgen_abi};

const OK: i32 = 0;

thread_local! {
    static COLUMN_DENSITIES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static COLUMN_CODES: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// A `NoiseChunk` creates one aquifer and reuses it for every column, so the
/// compiled sampler must outlive one `prepareColumn` call. Caching `None` too
/// prevents unsupported custom aquifers from retrying setup on every column.
static AQUIFER_SAMPLERS: IdentityCache<Arc<Mutex<Option<AquiferSampler>>>> =
    IdentityCache::new(64);

struct ColumnGeometry {
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_x: i32,
    size_y: i32,
    size_z: i32,
}

fn enabled() -> bool {
    CremaConfig::master_enabled()
        && CremaConfig::noise_enabled()
        && worldgen_abi() == WorldgenAbi::Mc264
}

fn read_geometry(
    env: &mut JNIEnv<'_>,
    volume: &JObject<'_>,
) -> Result<Option<ColumnGeometry>, NativeError> {
    if volume.is_null() {
        return Ok(None);
    }
    if McDensityVolume::step_x(env, volume)? != 1
        || McDensityVolume::step_y(env, volume)? != 1
        || McDensityVolume::step_z(env, volume)? != 1
    {
        trace_fallback("26.4 column volume has non-unit step");
        return Ok(None);
    }
    let geometry = ColumnGeometry {
        min_x: McDensityVolume::min_x(env, volume)?,
        min_y: McDensityVolume::min_y(env, volume)?,
        min_z: McDensityVolume::min_z(env, volume)?,
        size_x: McDensityVolume::size_x(env, volume)?,
        size_y: McDensityVolume::size_y(env, volume)?,
        size_z: McDensityVolume::size_z(env, volume)?,
    };
    if geometry.size_x <= 0 || geometry.size_y <= 0 || geometry.size_z <= 0 {
        trace_fallback("26.4 column volume has invalid dimensions");
        return Ok(None);
    }
    Ok(Some(geometry))
}

fn column_base(
    geometry: &ColumnGeometry,
    x_index: i32,
    z_index: i32,
) -> Option<usize> {
    if x_index < 0 || x_index >= geometry.size_x || z_index < 0 || z_index >= geometry.size_z {
        return None;
    }
    let x = x_index as usize;
    let z = z_index as usize;
    x.checked_mul(geometry.size_z as usize)?
        .checked_add(z)?
        .checked_mul(geometry.size_y as usize)
}

fn copy_density_column(
    env: &mut JNIEnv<'_>,
    density_buffer: &JObject<'_>,
    base: usize,
    len: usize,
    dst: &mut Vec<f32>,
) -> Result<bool, NativeError> {
    if len == 0 {
        dst.clear();
        return Ok(true);
    }
    let values = McDensityBuffer::values(env, density_buffer)?;
    if values.is_null() {
        return Ok(false);
    }
    with_array_critical::<f32, _>(env, &values, |slice| {
        let Some(end) = base.checked_add(len) else {
            return false;
        };
        if end > slice.len() {
            return false;
        }
        dst.clear();
        dst.extend_from_slice(&slice[base..end]);
        true
    })
}

pub(super) fn sampler_cell(
    env: &mut JNIEnv<'_>,
    aquifer: &JObject<'_>,
) -> Result<Arc<Mutex<Option<AquiferSampler>>>, NativeError> {
    AQUIFER_SAMPLERS.get_or_try_init(env, aquifer, |env, aquifer| {
        let sampler = AquiferSampler::new(env, aquifer)?;
        Ok(Arc::new(Mutex::new(sampler)))
    })
}

fn find_column_max_y_inner(
    env: &mut JNIEnv<'_>,
    aquifer: &JObject<'_>,
    volume: &JObject<'_>,
    density_buffer: &JObject<'_>,
    x_index: i32,
    z_index: i32,
) -> Result<i32, NativeError> {
    let Some(geometry) = read_geometry(env, volume)? else {
        return Ok(FALLBACK);
    };
    let Some(base) = column_base(&geometry, x_index, z_index) else {
        return Ok(FALLBACK);
    };

    let copied = COLUMN_DENSITIES.with(|cell| {
        let mut densities = cell.borrow_mut();
        copy_density_column(
            env,
            density_buffer,
            base,
            geometry.size_y as usize,
            &mut densities,
        )
    })?;
    if !copied {
        trace_fallback("26.4 column density buffer too short");
        return Ok(FALLBACK);
    }

    let cell = sampler_cell(env, aquifer)?;
    let mut guard = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(sampler) = guard.as_mut() else {
        return Ok(FALLBACK);
    };
    let block_x = geometry.min_x + x_index;
    let block_z = geometry.min_z + z_index;
    let result = COLUMN_DENSITIES.with(|cell| {
        let densities = cell.borrow();
        sampler.find_column_max_y(
            block_x,
            geometry.min_y,
            geometry.size_y,
            block_z,
            &densities,
        )
    });
    drop(guard);
    match result {
        Ok(value) => Ok(value),
        Err(()) => {
            trace_fallback("26.4 findColumnMaxY sampler failed");
            Ok(FALLBACK)
        }
    }
}

fn prepare_column_inner(
    env: &mut JNIEnv<'_>,
    aquifer: &JObject<'_>,
    volume: &JObject<'_>,
    density_buffer: &JObject<'_>,
    column: &JObject<'_>,
    x_index: i32,
    z_index: i32,
    top_index: i32,
    gradient_x: i32,
    gradient_z: i32,
) -> Result<i32, NativeError> {
    let Some(geometry) = read_geometry(env, volume)? else {
        return Ok(FALLBACK);
    };
    let Some(base) = column_base(&geometry, x_index, z_index) else {
        return Ok(FALLBACK);
    };
    if top_index < -1 || top_index >= geometry.size_y {
        trace_fallback("26.4 column top index out of range");
        return Ok(FALLBACK);
    }

    let len = if top_index >= 0 {
        (top_index + 1) as usize
    } else {
        0
    };

    let codes_array = if len == 0 {
        env.new_int_array(0)?
    } else {
        let copied = COLUMN_DENSITIES.with(|cell| {
            let mut densities = cell.borrow_mut();
            copy_density_column(env, density_buffer, base, len, &mut densities)
        })?;
        if !copied {
            trace_fallback("26.4 column density buffer too short");
            return Ok(FALLBACK);
        }

        let cell = sampler_cell(env, aquifer)?;
        let mut guard = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(sampler) = guard.as_mut() else {
            return Ok(FALLBACK);
        };
        let block_x = geometry.min_x + x_index;
        let block_z = geometry.min_z + z_index;
        let computed = COLUMN_DENSITIES.with(|densities_cell| {
            let densities = densities_cell.borrow();
            COLUMN_CODES.with(|codes_cell| {
                let mut codes = codes_cell.borrow_mut();
                codes.clear();
                codes.resize(len, 0);
                sampler
                    .compute_substance_column_codes(
                        block_x,
                        geometry.min_y,
                        block_z,
                        &densities,
                        &mut codes,
                    )
                    .is_ok()
            })
        });
        if !computed {
            trace_fallback("26.4 prepareColumn sampler failed");
            return Ok(FALLBACK);
        }
        drop(guard);

        let codes_array = env.new_int_array(len as i32)?;
        COLUMN_CODES.with(|codes_cell| {
            let codes = codes_cell.borrow();
            env.set_int_array_region(&codes_array, 0, &codes[..len])
        })?;
        codes_array
    };

    Mc264NoiseColumn::crema_apply_column(
        env,
        column,
        &codes_array,
        top_index,
        gradient_x,
        gradient_z,
        geometry.size_y,
    )?;
    Ok(OK)
}

fn fallback_result(
    env: &mut JNIEnv<'_>,
    label: &'static str,
    result: Result<i32, NativeError>,
) -> Result<i32, NativeError> {
    match result {
        Ok(value) => Ok(value),
        Err(error) => {
            clear_pending_exception(env);
            if crate::trace::enabled() {
                eprintln!("[crema] {label}: {error}");
            }
            trace_fallback(label);
            Ok(FALLBACK)
        }
    }
}

/// Replaces the static `NoiseChunk#findColumnMaxY` scan on 26.4.
#[mocha_native(class = ENGINE_NOISE)]
pub fn find_column_max_y_264(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    volume_obj: JvmObject,
    density_buffer_obj: JvmObject,
    x_index: i32,
    z_index: i32,
) -> Result<i32, NativeError> {
    if !enabled() {
        return Ok(FALLBACK);
    }
    let mut env = ctx.env()?;
    let result = aquifer_obj.with_jobject(|aquifer| {
        if aquifer.is_null() {
            return Ok(FALLBACK);
        }
        volume_obj.with_jobject(|volume| {
            if volume.is_null() {
                return Ok(FALLBACK);
            }
            density_buffer_obj.with_jobject(|density_buffer| {
                if density_buffer.is_null() {
                    return Ok(FALLBACK);
                }
                find_column_max_y_inner(
                    &mut env,
                    aquifer,
                    volume,
                    density_buffer,
                    x_index,
                    z_index,
                )
            })
        })
    });
    fallback_result(&mut env, "26.4 findColumnMaxY fallback", result)
}

/// Replaces `NoiseChunk#prepareColumn` on 26.4. The JVM helper performs the
/// bulk `blocks[]` and `fluidUpdates` writes, avoiding per-voxel JNI.
#[mocha_native(class = ENGINE_NOISE)]
pub fn prepare_column_264(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    volume_obj: JvmObject,
    density_buffer_obj: JvmObject,
    column_obj: JvmObject,
    x_index: i32,
    z_index: i32,
    top_index: i32,
    gradient_x: i32,
    gradient_z: i32,
) -> Result<i32, NativeError> {
    if !enabled() {
        return Ok(FALLBACK);
    }
    let mut env = ctx.env()?;
    let result = aquifer_obj.with_jobject(|aquifer| {
        if aquifer.is_null() {
            return Ok(FALLBACK);
        }
        volume_obj.with_jobject(|volume| {
            if volume.is_null() {
                return Ok(FALLBACK);
            }
            density_buffer_obj.with_jobject(|density_buffer| {
                if density_buffer.is_null() {
                    return Ok(FALLBACK);
                }
                column_obj.with_jobject(|column| {
                    if column.is_null() {
                        return Ok(FALLBACK);
                    }
                    prepare_column_inner(
                        &mut env,
                        aquifer,
                        volume,
                        density_buffer,
                        column,
                        x_index,
                        z_index,
                        top_index,
                        gradient_x,
                        gradient_z,
                    )
                })
            })
        })
    });
    fallback_result(&mut env, "26.4 prepareColumn fallback", result)
}

/// Drops the cached sampler when its owning `NoiseChunk` closes.
#[mocha_native(class = ENGINE_NOISE)]
pub fn remove_aquifer_sampler_264(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
) -> Result<(), NativeError> {
    if worldgen_abi() != WorldgenAbi::Mc264 {
        return Ok(());
    }
    let mut env = ctx.env()?;
    let result = aquifer_obj.with_jobject(|aquifer| {
        if aquifer.is_null() {
            return Ok::<_, NativeError>(());
        }
        AQUIFER_SAMPLERS.remove(&mut env, aquifer)?;
        Ok(())
    });
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            clear_pending_exception(&mut env);
            if crate::trace::enabled() {
                eprintln!("[crema] 26.4 aquifer cache cleanup: {error}");
            }
            Ok(())
        }
    }
}
