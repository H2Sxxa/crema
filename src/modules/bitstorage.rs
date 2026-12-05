//! SWAR / branch-minimized `SimpleBitStorage` (PalettedContainer) batch unpack & pack.
//!
//! Minecraft 1.16+ packs 4096 block palette indices per 16×16×16 chunk section
//! into `long[]` words without spanning word boundaries (`values_per_long = 64 / bits`).
//! Unpacking in Java performs per-entry division/modulo and bounds checks;
//! Crema specializes hot bit widths (4, 5, 6, 8) and processes whole 64-bit
//! words in tight auto-vectorized loops.

use std::cell::RefCell;
use std::sync::OnceLock;

use mocha_jvm::jni::objects::{JFieldID, JIntArray, JLongArray, JObject, JObjectArray, ReleaseMode};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::jfieldID;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::buffer::{read_i64_ne, with_direct_bytes, with_direct_bytes_mut, write_i32_ne};
use crate::config::CremaModule;
use crate::stats;

thread_local! {
    static WORD_SCRATCH: RefCell<Vec<i64>> = RefCell::new(Vec::with_capacity(1024));
}

/// Unpacks `count` entries of width `bits` (1..=16) from Minecraft 1.16+
/// non-spanning `SimpleBitStorage` `words` into `out`.
pub fn unpack_bit_storage(words: &[u64], bits: u32, count: usize, out: &mut [i32]) {
    assert!((1..=16).contains(&bits));
    assert!(out.len() >= count);

    match bits {
        4 => unpack_fixed::<4, 16>(words, count, out),
        5 => unpack_fixed::<5, 12>(words, count, out),
        6 => unpack_fixed::<6, 10>(words, count, out),
        8 => unpack_fixed::<8, 8>(words, count, out),
        _ => {
            let values_per_word = (64 / bits) as usize;
            let mask = (1u64 << bits) - 1;
            let mut written = 0usize;
            for &word in words {
                let mut w = word;
                let n = values_per_word.min(count - written);
                for slot in &mut out[written..written + n] {
                    *slot = (w & mask) as i32;
                    w >>= bits;
                }
                written += n;
                if written >= count {
                    break;
                }
            }
        }
    }
}

#[inline(always)]
fn unpack_fixed<const BITS: u32, const PER_WORD: usize>(
    words: &[u64],
    count: usize,
    out: &mut [i32],
) {
    let mask = (1u64 << BITS) - 1;
    let full_words = (count / PER_WORD).min(words.len());
    for (wi, &word) in words[..full_words].iter().enumerate() {
        let base = wi * PER_WORD;
        let dst = &mut out[base..base + PER_WORD];
        let mut w = word;
        for slot in dst.iter_mut() {
            *slot = (w & mask) as i32;
            w >>= BITS;
        }
    }
    let written = full_words * PER_WORD;
    if written < count && full_words < words.len() {
        let mut w = words[full_words];
        for slot in &mut out[written..count] {
            *slot = (w & mask) as i32;
            w >>= BITS;
        }
    }
}

/// Zero-copy JNI entrypoint: unpacks `SimpleBitStorage` `i64` words from `in_buf`
/// into `i32` palette indices in `out_buf`.
///
/// Returns number of unpacked entries, or `-1` if the bitstorage module is disabled.
#[mocha_native(class = crate::package::ENGINE_BITSTORAGE)]
pub fn unpack_direct(
    ctx: &mut NativeContext,
    in_buf: JvmObject,
    word_count: i32,
    bits: i32,
    entry_count: i32,
    out_buf: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaModule::BitStorage.is_enabled() {
        return Ok(-1);
    }
    if !(1..=16).contains(&bits) || word_count < 0 || entry_count < 0 {
        return Err(NativeError::java(
            "java/lang/IllegalArgumentException",
            format!("invalid bitstorage params: bits={bits}, word_count={word_count}, entry_count={entry_count}"),
        ));
    }

    let words_len = word_count as usize;
    let count = entry_count as usize;
    let need_in = words_len * 8;
    let need_out = count * 4;

    let env = ctx.env()?;
    with_direct_bytes(&env, &in_buf, |in_bytes| {
        if in_bytes.len() < need_in {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                "input DirectByteBuffer too small for word_count",
            ));
        }
        with_direct_bytes_mut(&env, &out_buf, |out_bytes| {
            if out_bytes.len() < need_out {
                return Err(NativeError::java(
                    "java/lang/IllegalArgumentException",
                    "output DirectByteBuffer too small for entry_count",
                ));
            }
            let (in_pre, in_u64, _) = unsafe { in_bytes[..need_in].align_to::<u64>() };
            let (out_pre, out_i32, _) = unsafe { out_bytes[..need_out].align_to_mut::<i32>() };

            if in_pre.is_empty()
                && in_u64.len() == words_len
                && out_pre.is_empty()
                && out_i32.len() == count
            {
                unpack_bit_storage(in_u64, bits as u32, count, out_i32);
            } else {
                let mut words = Vec::with_capacity(words_len);
                for i in 0..words_len {
                    words.push(read_i64_ne(in_bytes, i) as u64);
                }
                let mut tmp = vec![0i32; count];
                unpack_bit_storage(&words, bits as u32, count, &mut tmp);
                for (i, &v) in tmp.iter().enumerate() {
                    write_i32_ne(out_bytes, i, v);
                }
            }
            stats::record_bitstorage(count);
            Ok(count as i32)
        })
    })
}

/// Cached `jfieldID`s for `PackedIntegerArray` (`SimpleBitStorage`) — eliminates
/// all per-call JNI string field lookups across MC 1.20.x–26.x.
struct PackedArrayFields {
    data_id: jfieldID,
    bits_id: jfieldID,
    size_id: jfieldID,
}

unsafe impl Send for PackedArrayFields {}
unsafe impl Sync for PackedArrayFields {}

static PACKED_FIELDS: OnceLock<Option<PackedArrayFields>> = OnceLock::new();

fn resolve_packed_array_fields(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    packed_obj: &JObject<'_>,
) -> Option<&'static PackedArrayFields> {
    PACKED_FIELDS
        .get_or_init(|| {
            let cls = env.get_object_class(packed_obj).ok()?;
            let fields_obj = env
                .call_method(&cls, "getDeclaredFields", "()[Ljava/lang/reflect/Field;", &[])
                .ok()?
                .l()
                .ok()?;
            let fields = JObjectArray::from(fields_obj);
            let len = env.get_array_length(&fields).ok()?;

            let mut data_field: Option<String> = None;
            let mut int_fields: Vec<(String, i32)> = Vec::new();

            for i in 0..len {
                let field = env.get_object_array_element(&fields, i).ok()?;
                let mods = env.call_method(&field, "getModifiers", "()I", &[]).ok()?.i().ok()?;
                if (mods & 0x0008) != 0 {
                    continue;
                }
                let type_obj = env
                    .call_method(&field, "getType", "()Ljava/lang/Class;", &[])
                    .ok()?
                    .l()
                    .ok()?;
                let type_name_obj = env
                    .call_method(&type_obj, "getName", "()Ljava/lang/String;", &[])
                    .ok()?
                    .l()
                    .ok()?;
                let type_name: String = env
                    .get_string(&mocha_jvm::jni::objects::JString::from(type_name_obj))
                    .ok()?
                    .into();
                let name_obj = env
                    .call_method(&field, "getName", "()Ljava/lang/String;", &[])
                    .ok()?
                    .l()
                    .ok()?;
                let field_name: String = env
                    .get_string(&mocha_jvm::jni::objects::JString::from(name_obj))
                    .ok()?
                    .into();

                if type_name == "[J" && data_field.is_none() {
                    data_field = Some(field_name);
                } else if type_name == "int" {
                    let val = env.get_field(packed_obj, &field_name, "I").ok()?.i().ok()?;
                    int_fields.push((field_name, val));
                }
            }

            let data_field_name = data_field?;
            let bits_field_name = int_fields
                .iter()
                .find(|(_, v)| (1..=16).contains(v))
                .map(|(n, _)| n.clone())?;
            let size_field_name = int_fields
                .iter()
                .find(|(n, v)| n != &bits_field_name && (*v == 4096 || *v == 64 || *v >= 256))
                .or_else(|| int_fields.iter().find(|(n, _)| n != &bits_field_name))
                .map(|(n, _)| n.clone())?;

            let data_id = env.get_field_id(&cls, &data_field_name, "[J").ok()?.into_raw();
            let bits_id = env.get_field_id(&cls, &bits_field_name, "I").ok()?.into_raw();
            let size_id = env.get_field_id(&cls, &size_field_name, "I").ok()?.into_raw();

            eprintln!(
                "[crema] bound PackedIntegerArray jfieldIDs: data={data_field_name} bits={bits_field_name} size={size_field_name}"
            );
            Some(PackedArrayFields {
                data_id,
                bits_id,
                size_id,
            })
        })
        .as_ref()
}

/// Real Minecraft Mixin entrypoint for `PackedIntegerArray.writePaletteIndices(int[] out)`
/// (`SimpleBitStorage.unpack(int[])`).
///
/// Uses cached `jfieldID`s (zero JNI string lookups) and `GetPrimitiveArrayCritical`
/// to unpack directly from Java's `long[]` into Java's `int[]` with SWAR specialization.
#[mocha_native(class = crate::package::ENGINE_BITSTORAGE)]
pub fn unpack_packed_array_object(
    ctx: &mut NativeContext,
    packed_obj: JvmObject,
    out_int_array: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::BitStorage.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = packed_obj.with_jobject(|this_obj| {
        if this_obj.is_null() {
            return Ok::<_, NativeError>(false);
        }
        let Some(fields) = resolve_packed_array_fields(&mut env, this_obj) else {
            return Ok(false);
        };
        // SAFETY: `fields` were resolved from `this_obj`'s exact class.
        let bits = unsafe {
            env.get_field_unchecked(
                this_obj,
                JFieldID::from_raw(fields.bits_id),
                ReturnType::Primitive(Primitive::Int),
            )?
            .i()?
        };
        if !(1..=16).contains(&bits) {
            return Ok(false);
        }
        let size = unsafe {
            env.get_field_unchecked(
                this_obj,
                JFieldID::from_raw(fields.size_id),
                ReturnType::Primitive(Primitive::Int),
            )?
            .i()?
        };
        if size <= 0 {
            return Ok(false);
        }
        let data_obj = unsafe {
            env.get_field_unchecked(
                this_obj,
                JFieldID::from_raw(fields.data_id),
                ReturnType::Array,
            )?
            .l()?
        };
        if data_obj.is_null() {
            return Ok(false);
        }

        out_int_array.with_jobject(|out_obj| {
            if out_obj.is_null() {
                return Ok(false);
            }
            let j_data = JLongArray::from(data_obj);
            let j_out = <&JIntArray>::from(out_obj);

            let word_len = env.get_array_length(&j_data)? as usize;
            let out_len = env.get_array_length(j_out)? as usize;
            let count = (size as usize).min(out_len);

            WORD_SCRATCH.with(|cell| {
                let mut words_buf = cell.borrow_mut();
                words_buf.resize(word_len, 0);
                env.get_long_array_region(&j_data, 0, &mut words_buf)?;

                // SAFETY: `j_out` is a live primitive `int[]`; no JNI calls occur
                // while the critical array lock is held.
                let mut out_elems = unsafe {
                    env.get_array_elements_critical(j_out, ReleaseMode::CopyBack)?
                };
                let words_u64 = unsafe {
                    std::slice::from_raw_parts(words_buf.as_ptr() as *const u64, words_buf.len())
                };
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(out_elems.as_mut_ptr(), out_elems.len())
                };

                unpack_bit_storage(words_u64, bits as u32, count, out_slice);
                drop(out_elems);

                stats::record_bitstorage(count);
                Ok(true)
            })
        })
    })?;

    Ok(handled)
}
