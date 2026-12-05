//! SWAR / branch-minimized `SimpleBitStorage` (PalettedContainer) batch unpack & pack.
//!
//! Minecraft 1.16+ packs 4096 block palette indices per 16×16×16 chunk section
//! into `long[]` words without spanning word boundaries (`values_per_long = 64 / bits`).
//! Unpacking in Java performs per-entry division/modulo and bounds checks;
//! Crema specializes hot bit widths (4, 5, 6, 8) and processes whole 64-bit
//! words in tight auto-vectorized loops.

use std::cell::RefCell;
use std::sync::OnceLock;

use mocha_jvm::jni::objects::{
    GlobalRef, JClass, JFieldID, JIntArray, JLongArray, JMethodID, JObject, JObjectArray,
    JStaticMethodID, JValue, ReleaseMode,
};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::{jfieldID, jmethodID};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::buffer::{read_i64_ne, with_direct_bytes, with_direct_bytes_mut, write_i32_ne};
use crate::config::CremaModule;
use crate::stats;

thread_local! {
    static WORD_SCRATCH: RefCell<Vec<i64>> = RefCell::new(Vec::with_capacity(1024));
    static REENCODE_SCRATCH: RefCell<Vec<i32>> = RefCell::new(Vec::with_capacity(4096));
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

/// Zero-allocation SWAR histogram over `SimpleBitStorage` words for `bits <= 8`.
///
/// Replaces Minecraft's `Int2IntOpenHashMap` + 4,096 virtual `IntConsumer`
/// lambda calls in `PalettedContainer#count` with a ~1.2 µs stack histogram.
pub fn count_bit_storage_histogram(words: &[u64], bits: u32, count: usize, hist: &mut [u32; 256]) {
    debug_assert!((1..=8).contains(&bits));
    hist.fill(0);
    let per_word = (64 / bits) as usize;
    let full_words = (count / per_word).min(words.len());

    match bits {
        4 => {
            for &w in &words[..full_words] {
                hist[(w & 0xF) as usize] += 1;
                hist[((w >> 4) & 0xF) as usize] += 1;
                hist[((w >> 8) & 0xF) as usize] += 1;
                hist[((w >> 12) & 0xF) as usize] += 1;
                hist[((w >> 16) & 0xF) as usize] += 1;
                hist[((w >> 20) & 0xF) as usize] += 1;
                hist[((w >> 24) & 0xF) as usize] += 1;
                hist[((w >> 28) & 0xF) as usize] += 1;
                hist[((w >> 32) & 0xF) as usize] += 1;
                hist[((w >> 36) & 0xF) as usize] += 1;
                hist[((w >> 40) & 0xF) as usize] += 1;
                hist[((w >> 44) & 0xF) as usize] += 1;
                hist[((w >> 48) & 0xF) as usize] += 1;
                hist[((w >> 52) & 0xF) as usize] += 1;
                hist[((w >> 56) & 0xF) as usize] += 1;
                hist[((w >> 60) & 0xF) as usize] += 1;
            }
        }
        5 => {
            for &w in &words[..full_words] {
                hist[(w & 0x1F) as usize] += 1;
                hist[((w >> 5) & 0x1F) as usize] += 1;
                hist[((w >> 10) & 0x1F) as usize] += 1;
                hist[((w >> 15) & 0x1F) as usize] += 1;
                hist[((w >> 20) & 0x1F) as usize] += 1;
                hist[((w >> 25) & 0x1F) as usize] += 1;
                hist[((w >> 30) & 0x1F) as usize] += 1;
                hist[((w >> 35) & 0x1F) as usize] += 1;
                hist[((w >> 40) & 0x1F) as usize] += 1;
                hist[((w >> 45) & 0x1F) as usize] += 1;
                hist[((w >> 50) & 0x1F) as usize] += 1;
                hist[((w >> 55) & 0x1F) as usize] += 1;
            }
        }
        6 => {
            for &w in &words[..full_words] {
                hist[(w & 0x3F) as usize] += 1;
                hist[((w >> 6) & 0x3F) as usize] += 1;
                hist[((w >> 12) & 0x3F) as usize] += 1;
                hist[((w >> 18) & 0x3F) as usize] += 1;
                hist[((w >> 24) & 0x3F) as usize] += 1;
                hist[((w >> 30) & 0x3F) as usize] += 1;
                hist[((w >> 36) & 0x3F) as usize] += 1;
                hist[((w >> 42) & 0x3F) as usize] += 1;
                hist[((w >> 48) & 0x3F) as usize] += 1;
                hist[((w >> 54) & 0x3F) as usize] += 1;
            }
        }
        8 => {
            for &w in &words[..full_words] {
                hist[(w & 0xFF) as usize] += 1;
                hist[((w >> 8) & 0xFF) as usize] += 1;
                hist[((w >> 16) & 0xFF) as usize] += 1;
                hist[((w >> 24) & 0xFF) as usize] += 1;
                hist[((w >> 32) & 0xFF) as usize] += 1;
                hist[((w >> 40) & 0xFF) as usize] += 1;
                hist[((w >> 48) & 0xFF) as usize] += 1;
                hist[((w >> 56) & 0xFF) as usize] += 1;
            }
        }
        _ => {
            let mask = (1u64 << bits) - 1;
            for &w in &words[..full_words] {
                let mut cur = w;
                for _ in 0..per_word {
                    hist[(cur & mask) as usize] += 1;
                    cur >>= bits;
                }
            }
        }
    }

    let consumed = full_words * per_word;
    let rem = count.saturating_sub(consumed);
    if rem > 0 && full_words < words.len() {
        let mask = (1u64 << bits) - 1;
        let mut cur = words[full_words];
        for _ in 0..rem {
            hist[(cur & mask) as usize] += 1;
            cur >>= bits;
        }
    }
}

struct PalettedCountIds {
    container_data: jfieldID,
    data_storage: jfieldID,
    data_palette: jfieldID,
    simple_storage_cls: GlobalRef,
    storage_data: jfieldID,
    storage_bits: jfieldID,
    storage_size: jfieldID,
    palette_get_size: jmethodID,
    palette_value_for: jmethodID,
    consumer_accept: jmethodID,
}

unsafe impl Send for PalettedCountIds {}
unsafe impl Sync for PalettedCountIds {}

static PALETTED_COUNT_IDS: OnceLock<Option<PalettedCountIds>> = OnceLock::new();

fn resolve_paletted_count_ids(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    container: &JObject<'_>,
) -> Option<&'static PalettedCountIds> {
    PALETTED_COUNT_IDS
        .get_or_init(|| {
            let container_cls = env.get_object_class(container).ok()?;
            let container_data = env
                .get_field_id(
                    &container_cls,
                    "data",
                    "Lnet/minecraft/world/level/chunk/PalettedContainer$Data;",
                )
                .ok()?
                .into_raw();

            let data_cls = env
                .find_class("net/minecraft/world/level/chunk/PalettedContainer$Data")
                .ok()?;
            let data_storage = env
                .get_field_id(&data_cls, "storage", "Lnet/minecraft/util/BitStorage;")
                .ok()?
                .into_raw();
            let data_palette = env
                .get_field_id(
                    &data_cls,
                    "palette",
                    "Lnet/minecraft/world/level/chunk/Palette;",
                )
                .ok()?
                .into_raw();

            let simple_local = env.find_class("net/minecraft/util/SimpleBitStorage").ok()?;
            let storage_data = env.get_field_id(&simple_local, "data", "[J").ok()?.into_raw();
            let storage_bits = env.get_field_id(&simple_local, "bits", "I").ok()?.into_raw();
            let storage_size = env.get_field_id(&simple_local, "size", "I").ok()?.into_raw();
            let simple_storage_cls = env.new_global_ref(&simple_local).ok()?;

            let palette_cls = env.find_class("net/minecraft/world/level/chunk/Palette").ok()?;
            let palette_get_size = env
                .get_method_id(&palette_cls, "getSize", "()I")
                .ok()?
                .into_raw();
            let palette_value_for = env
                .get_method_id(&palette_cls, "valueFor", "(I)Ljava/lang/Object;")
                .ok()?
                .into_raw();

            let consumer_cls = env
                .find_class("net/minecraft/world/level/chunk/PalettedContainer$CountConsumer")
                .ok()?;
            let consumer_accept = env
                .get_method_id(&consumer_cls, "accept", "(Ljava/lang/Object;I)V")
                .ok()?
                .into_raw();

            Some(PalettedCountIds {
                container_data,
                data_storage,
                data_palette,
                simple_storage_cls,
                storage_data,
                storage_bits,
                storage_size,
                palette_get_size,
                palette_value_for,
                consumer_accept,
            })
        })
        .as_ref()
}

/// Real Minecraft Mixin entrypoint for `PalettedContainer#count(CountConsumer)`.
///
/// Eliminates `Int2IntOpenHashMap` heap allocation and 4,096 virtual
/// `IntConsumer` calls per chunk section using a stack-allocated SWAR histogram.
#[mocha_native(class = crate::package::ENGINE_BITSTORAGE)]
pub fn count_paletted_container_object(
    ctx: &mut NativeContext,
    container_obj: JvmObject,
    consumer_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::BitStorage.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    container_obj.with_jobject(|container| {
        consumer_obj.with_jobject(|consumer| {
            if container.is_null() || consumer.is_null() {
                return Ok::<_, NativeError>(false);
            }
            let Some(ids) = resolve_paletted_count_ids(&mut env, container) else {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                return Ok(false);
            };

            let data_obj = unsafe {
                env.get_field_unchecked(
                    container,
                    JFieldID::from_raw(ids.container_data),
                    ReturnType::Object,
                )?
                .l()?
            };
            if data_obj.is_null() {
                return Ok(false);
            }
            let storage_obj = unsafe {
                env.get_field_unchecked(
                    &data_obj,
                    JFieldID::from_raw(ids.data_storage),
                    ReturnType::Object,
                )?
                .l()?
            };
            let palette_obj = unsafe {
                env.get_field_unchecked(
                    &data_obj,
                    JFieldID::from_raw(ids.data_palette),
                    ReturnType::Object,
                )?
                .l()?
            };
            if storage_obj.is_null() || palette_obj.is_null() {
                return Ok(false);
            }

            let simple_cls: &JClass<'_> = ids.simple_storage_cls.as_obj().into();
            if !env.is_instance_of(&storage_obj, simple_cls)? {
                // ZeroBitStorage (single-value section) — let vanilla's 1-line fast path handle it.
                return Ok(false);
            }

            let bits = unsafe {
                env.get_field_unchecked(
                    &storage_obj,
                    JFieldID::from_raw(ids.storage_bits),
                    ReturnType::Primitive(Primitive::Int),
                )?
                .i()?
            };
            if !(1..=8).contains(&bits) {
                return Ok(false);
            }
            let size = unsafe {
                env.get_field_unchecked(
                    &storage_obj,
                    JFieldID::from_raw(ids.storage_size),
                    ReturnType::Primitive(Primitive::Int),
                )?
                .i()?
            };
            if size <= 0 {
                return Ok(false);
            }

            let palette_size = unsafe {
                env.call_method_unchecked(
                    &palette_obj,
                    JMethodID::from_raw(ids.palette_get_size),
                    ReturnType::Primitive(Primitive::Int),
                    &[],
                )?
                .i()?
            };
            if palette_size == 1 {
                let val = unsafe {
                    env.call_method_unchecked(
                        &palette_obj,
                        JMethodID::from_raw(ids.palette_value_for),
                        ReturnType::Object,
                        &[JValue::Int(0).as_jni()],
                    )?
                    .l()?
                };
                unsafe {
                    env.call_method_unchecked(
                        consumer,
                        JMethodID::from_raw(ids.consumer_accept),
                        ReturnType::Primitive(Primitive::Void),
                        &[JValue::Object(&val).as_jni(), JValue::Int(size).as_jni()],
                    )?;
                }
                stats::record_bitstorage(size as usize);
                return Ok(true);
            }

            let raw_data_obj = unsafe {
                env.get_field_unchecked(
                    &storage_obj,
                    JFieldID::from_raw(ids.storage_data),
                    ReturnType::Array,
                )?
                .l()?
            };
            if raw_data_obj.is_null() {
                return Ok(false);
            }
            let j_data = JLongArray::from(raw_data_obj);

            let mut hist = [0u32; 256];
            {
                // SAFETY: No JNI calls inside the critical section.
                let elems = unsafe {
                    env.get_array_elements_critical(&j_data, ReleaseMode::NoCopyBack)?
                };
                let words = unsafe {
                    std::slice::from_raw_parts(elems.as_ptr() as *const u64, elems.len())
                };
                count_bit_storage_histogram(words, bits as u32, size as usize, &mut hist);
            }

            let max_bucket = (1usize << bits).min(256);
            for (id, &cnt) in hist.iter().enumerate().take(max_bucket) {
                if cnt > 0 {
                    let val = unsafe {
                        env.call_method_unchecked(
                            &palette_obj,
                            JMethodID::from_raw(ids.palette_value_for),
                            ReturnType::Object,
                            &[JValue::Int(id as i32).as_jni()],
                        )?
                        .l()?
                    };
                    unsafe {
                        env.call_method_unchecked(
                            consumer,
                            JMethodID::from_raw(ids.consumer_accept),
                            ReturnType::Primitive(Primitive::Void),
                            &[
                                JValue::Object(&val).as_jni(),
                                JValue::Int(cnt as i32).as_jni(),
                            ],
                        )?;
                    }
                }
            }

            stats::record_bitstorage(size as usize);
            Ok(true)
        })
    })
}

struct ReencodeIds {
    simple_storage_cls: GlobalRef,
    storage_data: jfieldID,
    storage_bits: jfieldID,
    storage_size: jfieldID,
    palette_value_for: jmethodID,
    palette_id_for: jmethodID,
    no_resize_obj: GlobalRef,
}

unsafe impl Send for ReencodeIds {}
unsafe impl Sync for ReencodeIds {}

static REENCODE_IDS: OnceLock<Option<ReencodeIds>> = OnceLock::new();

fn resolve_reencode_ids(env: &mut mocha_jvm::jni::JNIEnv<'_>) -> Option<&'static ReencodeIds> {
    REENCODE_IDS
        .get_or_init(|| {
            let simple_local = env.find_class("net/minecraft/util/SimpleBitStorage").ok()?;
            let storage_data = env.get_field_id(&simple_local, "data", "[J").ok()?.into_raw();
            let storage_bits = env.get_field_id(&simple_local, "bits", "I").ok()?.into_raw();
            let storage_size = env.get_field_id(&simple_local, "size", "I").ok()?.into_raw();
            let simple_storage_cls = env.new_global_ref(&simple_local).ok()?;

            let palette_cls = env.find_class("net/minecraft/world/level/chunk/Palette").ok()?;
            let palette_value_for = env
                .get_method_id(&palette_cls, "valueFor", "(I)Ljava/lang/Object;")
                .ok()?
                .into_raw();
            let palette_id_for = env
                .get_method_id(
                    &palette_cls,
                    "idFor",
                    "(Ljava/lang/Object;Lnet/minecraft/world/level/chunk/PaletteResize;)I",
                )
                .ok()?
                .into_raw();

            let resize_cls = env
                .find_class("net/minecraft/world/level/chunk/PaletteResize")
                .ok()?;
            let no_resize_mid = env
                .get_static_method_id(
                    &resize_cls,
                    "noResizeExpected",
                    "()Lnet/minecraft/world/level/chunk/PaletteResize;",
                )
                .ok()?;
            let no_resize_local = unsafe {
                env.call_static_method_unchecked(
                    &resize_cls,
                    JStaticMethodID::from(no_resize_mid),
                    ReturnType::Object,
                    &[],
                )
                .ok()?
                .l()
                .ok()?
            };
            if no_resize_local.is_null() {
                return None;
            }
            let no_resize_obj = env.new_global_ref(&no_resize_local).ok()?;

            Some(ReencodeIds {
                simple_storage_cls,
                storage_data,
                storage_bits,
                storage_size,
                palette_value_for,
                palette_id_for,
                no_resize_obj,
            })
        })
        .as_ref()
}

/// Real Minecraft Mixin entrypoint for `PalettedContainer#reencodeContents(BitStorage, Palette, Palette)`.
///
/// Replaces vanilla's `storage.unpack(arr)` + up to 4,096 hash-palette lookups
/// with one SWAR unpack, a deduplicated 256-entry LUT (calling `idFor` at most
/// once per unique block ID), and a branchless in-place remap pass.
#[mocha_native(class = crate::package::ENGINE_BITSTORAGE)]
pub fn reencode_paletted_contents_object(
    ctx: &mut NativeContext,
    storage_obj: JvmObject,
    old_palette_obj: JvmObject,
    new_palette_obj: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::BitStorage.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = storage_obj.with_jobject(|storage| {
        old_palette_obj.with_jobject(|old_pal| {
            new_palette_obj.with_jobject(|new_pal| {
                if storage.is_null() || old_pal.is_null() || new_pal.is_null() {
                    return Ok::<_, NativeError>(JObject::null());
                }
                let Some(ids) = resolve_reencode_ids(&mut env) else {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    return Ok(JObject::null());
                };

                let simple_cls: &JClass<'_> = ids.simple_storage_cls.as_obj().into();
                if !env.is_instance_of(storage, simple_cls)? {
                    return Ok(JObject::null());
                }

                let int_ty = ReturnType::Primitive(Primitive::Int);
                let bits = unsafe {
                    env.get_field_unchecked(
                        storage,
                        JFieldID::from_raw(ids.storage_bits),
                        int_ty.clone(),
                    )?
                    .i()?
                };
                if !(1..=8).contains(&bits) {
                    return Ok(JObject::null());
                }
                let size = unsafe {
                    env.get_field_unchecked(storage, JFieldID::from_raw(ids.storage_size), int_ty)?
                        .i()?
                };
                if size <= 0 {
                    return Ok(JObject::null());
                }
                let size_usize = size as usize;

                let raw_data_obj = unsafe {
                    env.get_field_unchecked(
                        storage,
                        JFieldID::from_raw(ids.storage_data),
                        ReturnType::Array,
                    )?
                    .l()?
                };
                if raw_data_obj.is_null() {
                    return Ok(JObject::null());
                }
                let j_data = JLongArray::from(raw_data_obj);

                REENCODE_SCRATCH.with(|cell| -> Result<JObject<'_>, NativeError> {
                    let mut buf = cell.borrow_mut();
                    buf.resize(size_usize, 0);

                    let mut present = [false; 256];
                    {
                        // SAFETY: No JNI calls inside critical section.
                        let elems = unsafe {
                            env.get_array_elements_critical(&j_data, ReleaseMode::NoCopyBack)?
                        };
                        let words = unsafe {
                            std::slice::from_raw_parts(elems.as_ptr() as *const u64, elems.len())
                        };
                        unpack_bit_storage(words, bits as u32, size_usize, &mut buf[..size_usize]);
                        for &id in &buf[..size_usize] {
                            present[(id as usize) & 255] = true;
                        }
                    }

                    let mut lut = [0i32; 256];
                    let max_bucket = (1usize << bits).min(256);
                    let no_resize = ids.no_resize_obj.as_obj();
                    for id in 0..max_bucket {
                        if present[id] {
                            let val = unsafe {
                                env.call_method_unchecked(
                                    old_pal,
                                    JMethodID::from_raw(ids.palette_value_for),
                                    ReturnType::Object,
                                    &[JValue::Int(id as i32).as_jni()],
                                )?
                                .l()?
                            };
                            let mapped = unsafe {
                                env.call_method_unchecked(
                                    new_pal,
                                    JMethodID::from_raw(ids.palette_id_for),
                                    ReturnType::Primitive(Primitive::Int),
                                    &[
                                        JValue::Object(&val).as_jni(),
                                        JValue::Object(no_resize).as_jni(),
                                    ],
                                )?
                                .i()?
                            };
                            lut[id] = mapped;
                        }
                    }

                    for slot in &mut buf[..size_usize] {
                        *slot = lut[(*slot as usize) & 255];
                    }

                    let out_arr = env.new_int_array(size)?;
                    env.set_int_array_region(&out_arr, 0, &buf[..size_usize])?;
                    stats::record_bitstorage(size_usize);
                    Ok(out_arr.into())
                })
            })
        })
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(unsafe { JvmObject::from_raw(obj.into_raw()) }),
        Ok(_) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}
