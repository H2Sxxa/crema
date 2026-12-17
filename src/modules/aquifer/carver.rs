//! Native substance batching for `NoiseBasedChunkGenerator#applyCarvingMask`.
//!
//! The Java helper still owns block-state checks, writes, heightmap updates and
//! `MaterialSystem#topMaterial`; this module only evaluates the aquifer for the
//! carved voxels in the exact `CarvingMask#visit` order. Any unsupported
//! aquifer or invalid mask returns `null`, leaving vanilla untouched.

use mocha_jvm::jni::objects::{JObject, JValue};
use mocha_jvm::{
    Array, CachedClass, JvmObject, NativeContext, NativeError, mocha_class, mocha_class_impl,
    mocha_native, with_array_critical,
};

use crate::bindings::jdk::JavaBitSet;
use crate::bindings::mc::McCarvingMask;
use crate::config::CremaModule;
use crate::package::*;

use super::sampler::{AquiferSampler, SparseState};
use super::trace_fallback;

const ENGINE_CARVER_BATCH: &str = pkg!("engine/CarverBatch");
static CARVER_BATCH_CLASS: CachedClass = CachedClass::new();

const MAX_CARVER_HEIGHT: i32 = 4096;
const MAX_CARVER_BITS: usize = MAX_CARVER_HEIGHT as usize * 256;
// Bit 23 marks the first voxel of a column segment. The JVM replay uses it to
// reset vanilla's per-visitColumn `is_grass` state at the same boundaries.
const FIRST_IN_COLUMN_BIT: i32 = 1 << 23;

#[mocha_class(pkg!("engine/CarverBatch"))]
pub struct CarverBatch {
    data: Array<i32>,
    count: i32,
    min_y: i32,
}

#[mocha_class_impl]
impl CarverBatch {
    pub fn new(data: Array<i32>, count: i32, min_y: i32) -> Self {
        Self { data, count, min_y }
    }

    pub fn data(&self) -> Array<i32> {
        self.data
    }

    pub fn count(&self) -> i32 {
        self.count
    }

    pub fn min_y(&self) -> i32 {
        self.min_y
    }
}

#[inline]
fn next_set_bit(words: &[u64], from: usize, limit: usize) -> usize {
    if from >= limit {
        return limit;
    }
    let mut word_index = from >> 6;
    let mut word = if word_index < words.len() {
        words[word_index] & (!0u64 << (from & 63))
    } else {
        0
    };
    loop {
        if word != 0 {
            let bit = (word_index << 6) + word.trailing_zeros() as usize;
            return bit.min(limit);
        }
        word_index += 1;
        if (word_index << 6) >= limit {
            return limit;
        }
        word = if word_index < words.len() {
            words[word_index]
        } else {
            0
        };
    }
}

#[inline]
fn next_clear_bit(words: &[u64], from: usize, limit: usize) -> usize {
    if from >= limit {
        return limit;
    }
    let mut word_index = from >> 6;
    let offset_mask = !0u64 << (from & 63);
    let mut word = if word_index < words.len() {
        !words[word_index] & offset_mask
    } else {
        offset_mask
    };
    loop {
        if word != 0 {
            let bit = (word_index << 6) + word.trailing_zeros() as usize;
            return bit.min(limit);
        }
        word_index += 1;
        if (word_index << 6) >= limit {
            return limit;
        }
        word = if word_index < words.len() {
            !words[word_index]
        } else {
            !0u64
        };
    }
}

fn compute_native<'local>(
    env: &mut mocha_jvm::jni::JNIEnv<'local>,
    aquifer: &JObject<'_>,
    mask: &JObject<'_>,
    base_x: i32,
    base_z: i32,
) -> Result<Option<JObject<'local>>, NativeError> {
    let min_y = McCarvingMask::min_y(env, mask)?;
    let max_y = McCarvingMask::max_y(env, mask)?;
    let height = max_y - min_y + 1;
    if height <= 0 || height > MAX_CARVER_HEIGHT {
        trace_fallback("unsupported carving mask height");
        return Ok(None);
    }
    let bitset = McCarvingMask::mask(env, mask)?;
    if bitset.is_null() {
        trace_fallback("carving mask bitset is null");
        return Ok(None);
    }
    let words = JavaBitSet::to_long_array(env, &bitset)?;
    if words.is_null() {
        trace_fallback("carving mask bitset words are null");
        return Ok(None);
    }

    let total_bits = (height as usize) * 256;
    if total_bits > MAX_CARVER_BITS {
        trace_fallback("carving mask too large");
        return Ok(None);
    }
    let expected_words = total_bits.div_ceil(64);

    let mut sampler = match AquiferSampler::new(env, aquifer)? {
        Some(sampler) => sampler,
        None => return Ok(None),
    };
    let mut packed = Vec::with_capacity(256);
    let scanned = with_array_critical::<u64, _>(env, &words, |words| {
        if words.len() > expected_words {
            trace_fallback("carving mask bitset is larger than its height");
            return false;
        }
        if total_bits & 63 != 0 && words.len() == expected_words {
            let high_mask = !0u64 << (total_bits & 63);
            if words[words.len() - 1] & high_mask != 0 {
                trace_fallback("carving mask has set bits beyond its height");
                return false;
            }
        }
        let limit = total_bits.min(words.len() * 64);
        let mut state = SparseState::new();
        let mut current_column = usize::MAX;
        let mut bit = next_set_bit(words, 0, limit);
        while bit < limit {
            let run_start = bit;
            let run_end = next_clear_bit(words, run_start, limit) - 1;
            let first_column = run_start / height as usize;
            let last_column = run_end / height as usize;
            for column in first_column..=last_column {
                let column_base = column * height as usize;
                let lo = run_start.saturating_sub(column_base);
                let hi = (run_end - column_base).min(height as usize - 1);
                let x = ((column >> 4) & 15) as i32;
                let z = (column & 15) as i32;
                if column != current_column {
                    state.reset();
                    current_column = column;
                }
                let mut y_offset = hi;
                let mut first_in_column = true;
                loop {
                    let y = min_y + y_offset as i32;
                    let code = match sampler.compute_substance_sparse_point(
                        &mut state,
                        base_x + x,
                        y,
                        base_z + z,
                        0.0,
                    ) {
                        Ok(code) => code,
                        Err(()) => {
                            trace_fallback("sparse aquifer evaluation failed");
                            return false;
                        }
                    };
                    let first = if first_in_column {
                        FIRST_IN_COLUMN_BIT
                    } else {
                        0
                    };
                    // Local x/z, height-relative y, aquifer code, and the
                    // column-segment marker fit in one int.
                    packed.push(first | x | (z << 4) | ((y_offset as i32) << 8) | (code << 20));
                    first_in_column = false;
                    if y_offset == lo {
                        break;
                    }
                    y_offset -= 1;
                }
            }
            bit = next_set_bit(words, run_end + 1, limit);
        }
        true
    });
    match scanned {
        Ok(true) => {}
        Ok(false) => return Ok(None),
        Err(error) => return Err(error),
    }

    let data = env.new_int_array(packed.len() as i32)?;
    if !packed.is_empty() {
        env.set_int_array_region(&data, 0, &packed)?;
    }
    let batch_class = CARVER_BATCH_CLASS.get(env, ENGINE_CARVER_BATCH)?;
    let batch = env.new_object(
        batch_class,
        "([III)V",
        &[
            JValue::Object(&data),
            JValue::Int(packed.len() as i32),
            JValue::Int(min_y),
        ],
    )?;
    Ok(Some(batch))
}

#[mocha_native(class = pkg!("engine/CarverNative"))]
pub fn compute_carver_substance_batch(
    ctx: &mut NativeContext,
    aquifer_obj: JvmObject,
    mask_obj: JvmObject,
    base_x: i32,
    base_z: i32,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = aquifer_obj.with_jobject(|aquifer| {
        mask_obj.with_jobject(|mask| {
            if aquifer.is_null() || mask.is_null() {
                return Ok::<_, NativeError>(None);
            }
            compute_native(&mut env, aquifer, mask, base_x, base_z)
        })
    });
    match result {
        Ok(Some(batch)) => Ok(JvmObject::from_local(batch)),
        Ok(None) => Ok(JvmObject::null()),
        Err(error) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            if crate::trace::enabled() {
                eprintln!("[crema] carver substance batch fallback: {error}");
            }
            Ok(JvmObject::null())
        }
    }
}
