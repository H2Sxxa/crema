//! Whole-chunk terrain plans for Minecraft 26.4.
//!
//! `ChunkTerrainBuilder#fillChunk` prepares every column in chunk-local X/Z
//! order. This module evaluates all real-density columns in one native call,
//! then lets `NoiseChunk#prepareColumn` copy the precomputed bytes into
//! `NoiseColumn` without another JNI boundary.

use std::cell::RefCell;

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JFloatArray, JIntArray, JObject, JValue};
use mocha_jvm::{
    Array, CachedClass, JvmObject, NativeContext, NativeError, mocha_class, mocha_class_impl,
    mocha_native, with_array_critical,
};

use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::config::CremaModule;
use crate::package::*;

use super::trace_fallback;

const ENGINE_CHUNK_PLAN: &str = pkg!("engine/ChunkColumnPlan");
static CHUNK_PLAN_CLASS: CachedClass = CachedClass::new();
const MAX_COLUMN_HEIGHT: i32 = 4096;

thread_local! {
    static TERRAIN_CODES: RefCell<Vec<i8>> = const { RefCell::new(Vec::new()) };
}

#[mocha_class(pkg!("engine/ChunkColumnPlan"))]
pub struct ChunkColumnPlan {
    terrain_codes: Array<i8>,
    terrain_height: i32,
}

#[mocha_class_impl]
impl ChunkColumnPlan {
    pub fn new(terrain_codes: Array<i8>, terrain_height: i32) -> Self {
        Self {
            terrain_codes,
            terrain_height,
        }
    }

    pub fn terrain_codes(&self) -> Array<i8> {
        self.terrain_codes
    }

    pub fn terrain_height(&self) -> i32 {
        self.terrain_height
    }
}

struct ColumnGeometry {
    min_x: i32,
    min_y: i32,
    min_z: i32,
    size_y: i32,
}

fn read_geometry(
    env: &mut JNIEnv<'_>,
    volume: &JObject<'_>,
) -> Result<Option<ColumnGeometry>, NativeError> {
    if McDensityVolume::step_x(env, volume)? != 1
        || McDensityVolume::step_y(env, volume)? != 1
        || McDensityVolume::step_z(env, volume)? != 1
        || McDensityVolume::size_x(env, volume)? != 16
        || McDensityVolume::size_z(env, volume)? != 16
    {
        trace_fallback("26.4 chunk plan requires a unit-step 16x16 volume");
        return Ok(None);
    }
    let size_y = McDensityVolume::size_y(env, volume)?;
    if size_y <= 0 || size_y > MAX_COLUMN_HEIGHT {
        trace_fallback("26.4 chunk plan has an invalid height");
        return Ok(None);
    }
    Ok(Some(ColumnGeometry {
        min_x: McDensityVolume::min_x(env, volume)?,
        min_y: McDensityVolume::min_y(env, volume)?,
        min_z: McDensityVolume::min_z(env, volume)?,
        size_y,
    }))
}

fn copy_top_indices(env: &mut JNIEnv<'_>, value: &JObject<'_>) -> Result<[i32; 256], NativeError> {
    // SAFETY: `columnMaxYs` is an int[] field supplied by the caller.
    let array = unsafe { JIntArray::from_raw(value.as_raw()) };
    if env.get_array_length(&array)? < 256 {
        return Err(NativeError::from("26.4 column height table is too short"));
    }
    let mut values = [0i32; 256];
    env.get_int_array_region(&array, 0, &mut values)?;
    Ok(values)
}

fn compute_chunk_plan<'local>(
    env: &mut JNIEnv<'local>,
    aquifer: &JObject<'_>,
    volume: &JObject<'_>,
    density_buffer: &JObject<'_>,
    column_max_ys: &JObject<'_>,
) -> Result<Option<JObject<'local>>, NativeError> {
    let Some(geometry) = read_geometry(env, volume)? else {
        return Ok(None);
    };
    let top_indices = copy_top_indices(env, column_max_ys)?;

    let density_values = McDensityBuffer::values(env, density_buffer)?;
    if density_values.is_null() {
        return Ok(None);
    }
    let density_array = unsafe { JFloatArray::from_raw(density_values.as_raw()) };
    let size_y = geometry.size_y as usize;
    let expected_density = 16usize * 16usize * size_y;
    if (env.get_array_length(&density_array)? as usize) < expected_density {
        trace_fallback("26.4 chunk density buffer is too short");
        return Ok(None);
    }

    let cell = super::noise_column::sampler_cell(env, aquifer)?;
    let mut guard = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(sampler) = guard.as_mut() else {
        return Ok(None);
    };

    let terrain_len = 256usize * size_y;
    let computed = with_array_critical::<f32, _>(env, &density_values, |densities| {
        if densities.len() < expected_density {
            return false;
        }
        TERRAIN_CODES.with(|terrain_cell| {
            let mut terrain = terrain_cell.borrow_mut();
            terrain.clear();
            terrain.resize(terrain_len, 0);

            for z in 0..16usize {
                for x in 0..16usize {
                    let top_index = top_indices[x + z * 16];
                    if top_index < -1 || top_index >= size_y as i32 {
                        trace_fallback("26.4 chunk plan top index is out of range");
                        return false;
                    }
                    if top_index < 0 {
                        continue;
                    }
                    let column = x * 16 + z;
                    let column_base = column * size_y;
                    let len = top_index as usize + 1;
                    if sampler
                        .compute_substance_column_bytes(
                            geometry.min_x + x as i32,
                            geometry.min_y,
                            geometry.min_z + z as i32,
                            &densities[column_base..column_base + len],
                            &mut terrain[column_base..column_base + len],
                        )
                        .is_err()
                    {
                        trace_fallback("26.4 chunk plan terrain classification failed");
                        return false;
                    }
                }
            }
            true
        })
    });
    drop(guard);
    if !computed? {
        return Ok(None);
    }

    let terrain_array = env.new_byte_array(terrain_len as i32)?;
    TERRAIN_CODES.with(|cell| env.set_byte_array_region(&terrain_array, 0, &cell.borrow()[..]))?;
    let class = CHUNK_PLAN_CLASS.get(env, ENGINE_CHUNK_PLAN)?;
    let plan = env.new_object(
        class,
        "([BI)V",
        &[JValue::Object(&terrain_array), JValue::Int(geometry.size_y)],
    )?;
    Ok(Some(plan))
}

#[mocha_native(class = pkg!("engine/ChunkColumnPlanNative"))]
pub fn prepare_chunk_plan_264(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    volume_obj: JvmObject,
    density_buffer_obj: JvmObject,
    column_max_ys_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = aquifer_obj.with_jobject(|aquifer| {
        volume_obj.with_jobject(|volume| {
            density_buffer_obj.with_jobject(|density_buffer| {
                column_max_ys_obj.with_jobject(|column_max_ys| {
                    if aquifer.is_null()
                        || volume.is_null()
                        || density_buffer.is_null()
                        || column_max_ys.is_null()
                    {
                        return Ok::<_, NativeError>(None);
                    }
                    compute_chunk_plan(&mut env, aquifer, volume, density_buffer, column_max_ys)
                })
            })
        })
    });
    match result {
        Ok(Some(plan)) => Ok(JvmObject::from_local(plan)),
        Ok(None) => Ok(JvmObject::null()),
        Err(error) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            if crate::trace::enabled() {
                eprintln!("[crema] 26.4 chunk plan fallback: {error}");
            }
            Ok(JvmObject::null())
        }
    }
}
