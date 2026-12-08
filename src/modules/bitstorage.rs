//! SWAR / branch-minimized `SimpleBitStorage` (PalettedContainer) batch unpack & pack.
//!
//! Minecraft 1.16+ packs 4096 block palette indices per 16×16×16 chunk section
//! into `long[]` words without spanning word boundaries (`values_per_long = 64 / bits`).
//! Unpacking in Java performs per-entry division/modulo and bounds checks;
//! Crema specializes hot bit widths (4, 5, 6, 8) and processes whole 64-bit
//! words in tight auto-vectorized loops.

use std::cell::RefCell;
use std::sync::OnceLock;

use mocha_jvm::jni::objects::{JFieldID, JIntArray, JObject, JObjectArray};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::jfieldID;
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, mocha_native, with_array_critical,
    with_array_critical_mut, with_two_arrays_critical,
};

use crate::bindings::jdk::{JavaCollection, JavaPredicate};
use crate::bindings::mc::{
    McChunkAccess, McCountConsumer, McHeightmap, McLevelChunkSection, McPalette, McPaletteResize,
    McPalettedContainer, McPalettedContainerData, McSimpleBitStorage,
};

use crate::buffer::{read_i64_ne, with_direct_bytes, with_direct_bytes_mut, write_i32_ne};
use crate::config::CremaModule;
use crate::package::{pkg, root};
use crate::stats;

const ENGINE_BITSTORAGE: &str = pkg!("engine/BitStorageNative");

thread_local! {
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
#[mocha_native(class = ENGINE_BITSTORAGE)]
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

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) entrypoint for
/// `SimpleBitStorage#unpack(int[])`.
///
/// On Java 22+ (including MC 26.3 / Java 25), Mocha automatically binds this
/// function via FFM `critical(true)` with zero-copy `MemorySegment.ofArray`
/// pointers and zero JNI crossings. On Java 17–21 it automatically falls back
/// to `GetPrimitiveArrayCritical` JNI.
#[mocha_native(class = ENGINE_BITSTORAGE)]
pub fn unpack_bit_storage_raw(data: &[u64], bits: i32, size: i32, out: &mut [i32]) -> bool {
    if !CremaModule::BitStorage.is_enabled() || !(1..=16).contains(&bits) || size <= 0 {
        return false;
    }
    let count = (size as usize).min(out.len());
    unpack_bit_storage(data, bits as u32, count, out);
    stats::record_bitstorage(count);
    true
}

/// Real Minecraft Mixin entrypoint for `PackedIntegerArray.writePaletteIndices(int[] out)`
/// (`SimpleBitStorage.unpack(int[])`).
///
/// Uses cached `jfieldID`s (zero JNI string lookups) and `GetPrimitiveArrayCritical`
/// to unpack directly from Java's `long[]` into Java's `int[]` with SWAR specialization.
#[mocha_native(class = ENGINE_BITSTORAGE)]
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
            let j_out = <&JIntArray>::from(out_obj);
            let out_len = env.get_array_length(j_out)? as usize;
            let count = (size as usize).min(out_len);

            with_two_arrays_critical::<u64, i32, _>(
                &mut env,
                &data_obj,
                out_obj,
                |words_u64, out_slice| {
                    unpack_bit_storage(words_u64, bits as u32, count, out_slice);
                },
            )?;

            stats::record_bitstorage(count);
            Ok(true)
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

/// Real Minecraft Mixin entrypoint for `PalettedContainer#count(CountConsumer)`.
///
/// Eliminates `Int2IntOpenHashMap` heap allocation and 4,096 virtual
/// `IntConsumer` calls per chunk section using a stack-allocated SWAR histogram
/// and declarative `#[mocha_bind]` cached JNI bindings.
#[mocha_native(class = ENGINE_BITSTORAGE)]
pub fn count_paletted_container_object(
    ctx: &mut NativeContext,
    container_obj: JvmObject,
    consumer_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::BitStorage.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = container_obj.with_jobject(|container| {
        consumer_obj.with_jobject(|consumer| {
            if container.is_null() || consumer.is_null() {
                return Ok::<_, NativeError>(false);
            }
            let data_obj = McPalettedContainer::data(&mut env, container)?;
            if data_obj.is_null() {
                return Ok(false);
            }
            let storage_obj = McPalettedContainerData::storage(&mut env, &data_obj)?;
            let palette_obj = McPalettedContainerData::palette(&mut env, &data_obj)?;
            if storage_obj.is_null() || palette_obj.is_null() {
                return Ok(false);
            }
            if !McSimpleBitStorage::is_instance(&mut env, &storage_obj)? {
                return Ok(false);
            }

            let bits = McSimpleBitStorage::bits(&mut env, &storage_obj)?;
            let size = McSimpleBitStorage::size(&mut env, &storage_obj)?;
            if !(1..=8).contains(&bits) || size <= 0 {
                return Ok(false);
            }

            let palette_size = McPalette::get_size(&mut env, &palette_obj)?;
            if palette_size == 1 {
                let val = McPalette::value_for(&mut env, &palette_obj, 0)?;
                McCountConsumer::accept(&mut env, consumer, &val, size)?;
                stats::record_bitstorage(size as usize);
                return Ok(true);
            }

            let raw_data_obj = McSimpleBitStorage::data(&mut env, &storage_obj)?;
            if raw_data_obj.is_null() {
                return Ok(false);
            }

            let mut hist = [0u32; 256];
            with_array_critical::<u64, _>(&mut env, &raw_data_obj, |words| {
                count_bit_storage_histogram(words, bits as u32, size as usize, &mut hist);
            })?;

            let max_bucket = (1usize << bits).min(256);
            for (id, &cnt) in hist.iter().enumerate().take(max_bucket) {
                if cnt > 0 {
                    let val = McPalette::value_for(&mut env, &palette_obj, id as i32)?;
                    McCountConsumer::accept(&mut env, consumer, &val, cnt as i32)?;
                }
            }

            stats::record_bitstorage(size as usize);
            Ok(true)
        })
    });

    match handled {
        Ok(v) => Ok(v),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(false)
        }
    }
}

/// Real Minecraft Mixin entrypoint for `PalettedContainer#reencodeContents(BitStorage, Palette, Palette)`.
///
/// Replaces vanilla's `storage.unpack(arr)` + up to 4,096 hash-palette lookups
/// with one SWAR unpack, a deduplicated 256-entry LUT, and declarative
/// `#[mocha_bind]` cached JNI bindings.
#[mocha_native(class = ENGINE_BITSTORAGE)]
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
                if !McSimpleBitStorage::is_instance(&mut env, storage)? {
                    return Ok(JObject::null());
                }

                let bits = McSimpleBitStorage::bits(&mut env, storage)?;
                let size = McSimpleBitStorage::size(&mut env, storage)?;
                if !(1..=8).contains(&bits) || size <= 0 {
                    return Ok(JObject::null());
                }
                let size_usize = size as usize;

                let raw_data_obj = McSimpleBitStorage::data(&mut env, storage)?;
                if raw_data_obj.is_null() {
                    return Ok(JObject::null());
                }

                REENCODE_SCRATCH.with(|cell| -> Result<JObject<'_>, NativeError> {
                    let mut buf = cell.borrow_mut();
                    buf.resize(size_usize, 0);

                    let mut present = [false; 256];
                    with_array_critical::<u64, _>(&mut env, &raw_data_obj, |words| {
                        unpack_bit_storage(words, bits as u32, size_usize, &mut buf[..size_usize]);
                        for &id in &buf[..size_usize] {
                            present[(id as usize) & 255] = true;
                        }
                    })?;

                    let mut lut = [0i32; 256];
                    let max_bucket = (1usize << bits).min(256);
                    let no_resize = McPaletteResize::no_resize_expected(&mut env)?;
                    for id in 0..max_bucket {
                        if present[id] {
                            let val = McPalette::value_for(&mut env, old_pal, id as i32)?;
                            lut[id] = McPalette::id_for(&mut env, new_pal, &val, &no_resize)?;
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
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
        Ok(_) => Ok(JvmObject::null()),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(JvmObject::null())
        }
    }
}

/// Real MC 26.3 Mixin entrypoint for `Heightmap#primeHeightmaps(ChunkAccess, Set<Heightmap$Types>)`.
///
/// Resolves all requested heightmaps (up to 8 simultaneously) in a single top-down
/// palette-first SWAR pass — evaluating `Predicate.test` only on the tiny palette
/// (4–15 states per section instead of 4,096 blocks × N heightmaps) and stopping as
/// soon as all columns are resolved.
#[mocha_native(class = ENGINE_BITSTORAGE)]
pub fn prime_heightmaps_object(
    ctx: &mut NativeContext,
    chunk_obj: JvmObject,
    types_set_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::BitStorage.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = chunk_obj.with_jobject(|chunk| {
        types_set_obj.with_jobject(|types_set| {
            if chunk.is_null() || types_set.is_null() {
                return Ok::<_, NativeError>(false);
            }

            let types_arr_obj = JavaCollection::to_array(&mut env, types_set)?;
            if types_arr_obj.is_null() {
                return Ok(false);
            }
            let types_arr = JObjectArray::from(types_arr_obj);
            let num_maps = env.get_array_length(&types_arr)? as usize;
            if num_maps == 0 {
                return Ok(true);
            }
            if num_maps > 8 {
                return Ok(false);
            }

            let min_y = McChunkAccess::get_min_y(&mut env, chunk)?;
            let min_sec_y = McChunkAccess::get_min_section_y(&mut env, chunk)?;
            let sections_obj = McChunkAccess::sections(&mut env, chunk)?;
            if sections_obj.is_null() {
                return Ok(false);
            }
            let sections_arr = JObjectArray::from(sections_obj);
            let sec_count = env.get_array_length(&sections_arr)? as usize;

            let mut preds: Vec<JObject<'_>> = Vec::with_capacity(num_maps);
            let mut hm_datas: Vec<(JObject<'_>, i32)> = Vec::with_capacity(num_maps);
            for m in 0..num_maps {
                let kind = env.get_object_array_element(&types_arr, m as i32)?;
                let hm = McChunkAccess::get_or_create_heightmap_unprimed(&mut env, chunk, &kind)?;
                if hm.is_null() {
                    return Ok(false);
                }
                let pred = McHeightmap::is_opaque(&mut env, &hm)?;
                let data_obj = McHeightmap::data(&mut env, &hm)?;
                if pred.is_null()
                    || data_obj.is_null()
                    || !McSimpleBitStorage::is_instance(&mut env, &data_obj)?
                {
                    return Ok(false);
                }
                let bits = McSimpleBitStorage::bits(&mut env, &data_obj)?;
                let size = McSimpleBitStorage::size(&mut env, &data_obj)?;
                let raw = McSimpleBitStorage::data(&mut env, &data_obj)?;
                if !(1..=16).contains(&bits) || size != 256 || raw.is_null() {
                    return Ok(false);
                }
                preds.push(pred);
                hm_datas.push((raw, bits));
            }

            let mut heights = vec![[min_y; 256]; num_maps];
            let mut resolved = vec![[false; 256]; num_maps];
            let mut remaining = vec![256usize; num_maps];
            let mut total_remaining = num_maps * 256;

            for sec_idx in (0..sec_count).rev() {
                if total_remaining == 0 {
                    break;
                }
                let sec_obj = env.get_object_array_element(&sections_arr, sec_idx as i32)?;
                if sec_obj.is_null() {
                    continue;
                }
                let states_obj = McLevelChunkSection::states(&mut env, &sec_obj)?;
                if states_obj.is_null() {
                    continue;
                }
                let data_obj = McPalettedContainer::data(&mut env, &states_obj)?;
                if data_obj.is_null() {
                    continue;
                }
                let pal_obj = McPalettedContainerData::palette(&mut env, &data_obj)?;
                let storage_obj = McPalettedContainerData::storage(&mut env, &data_obj)?;
                if pal_obj.is_null() || storage_obj.is_null() {
                    continue;
                }

                let pal_size = McPalette::get_size(&mut env, &pal_obj)?;
                if pal_size <= 0 || pal_size > 256 {
                    return Ok(false);
                }

                // Bitmask per palette ID: bit `m` is set iff predicate `m` matches state `pid`.
                let mut pal_mask = [0u8; 256];
                let mut any_match_mask = 0u8;
                for pid in 0..(pal_size as usize) {
                    let st = McPalette::value_for(&mut env, &pal_obj, pid as i32)?;
                    if st.is_null() {
                        continue;
                    }
                    let mut mask_bits = 0u8;
                    for m in 0..num_maps {
                        if remaining[m] > 0 && JavaPredicate::test(&mut env, &preds[m], &st)? {
                            mask_bits |= 1u8 << m;
                        }
                    }
                    pal_mask[pid] = mask_bits;
                    any_match_mask |= mask_bits;
                }
                if any_match_mask == 0 {
                    continue;
                }

                let base_y = (min_sec_y + sec_idx as i32) << 4;

                if !McSimpleBitStorage::is_instance(&mut env, &storage_obj)? {
                    if pal_size == 1 {
                        let bits0 = pal_mask[0];
                        let top_y = base_y + 16;
                        for m in 0..num_maps {
                            if (bits0 & (1u8 << m)) != 0 && remaining[m] > 0 {
                                for col in 0..256 {
                                    if !resolved[m][col] {
                                        heights[m][col] = top_y;
                                        resolved[m][col] = true;
                                    }
                                }
                                total_remaining -= remaining[m];
                                remaining[m] = 0;
                            }
                        }
                    }
                    continue;
                }

                let bits = McSimpleBitStorage::bits(&mut env, &storage_obj)?;
                let size = McSimpleBitStorage::size(&mut env, &storage_obj)?;
                if !(1..=8).contains(&bits) || size != 4096 {
                    return Ok(false);
                }
                let raw_data_obj = McSimpleBitStorage::data(&mut env, &storage_obj)?;
                if raw_data_obj.is_null() {
                    return Ok(false);
                }

                REENCODE_SCRATCH.with(|cell| -> Result<(), NativeError> {
                    let mut unpacked = cell.borrow_mut();
                    unpacked.resize(4096, 0);
                    with_array_critical::<u64, _>(&mut env, &raw_data_obj, |words| {
                        unpack_bit_storage(words, bits as u32, 4096, &mut unpacked);
                    })?;

                    for y in (0..16).rev() {
                        let y_off = y << 8;
                        let hit_y = base_y + (y as i32) + 1;
                        for col in 0..256 {
                            let pid = (unpacked[y_off | col] as usize) & 255;
                            let mut mb = pal_mask[pid];
                            while mb != 0 {
                                let m = mb.trailing_zeros() as usize;
                                mb &= mb - 1;
                                if !resolved[m][col] {
                                    heights[m][col] = hit_y;
                                    resolved[m][col] = true;
                                    remaining[m] -= 1;
                                    total_remaining -= 1;
                                }
                            }
                        }
                        if total_remaining == 0 {
                            break;
                        }
                    }
                    Ok(())
                })?;
            }

            // Pack all resolved heightmaps directly into their `SimpleBitStorage.data` (`long[]`).
            for (m, (raw_arr, hm_bits)) in hm_datas.iter().enumerate() {
                let per_word = (64 / *hm_bits) as usize;
                let mask = (1u64 << *hm_bits) - 1;
                let h_slice = &heights[m];
                with_array_critical_mut::<u64, _>(&mut env, raw_arr, |words| {
                    words.fill(0);
                    for (col, &h) in h_slice.iter().enumerate() {
                        let stored = ((h - min_y).max(0) as u64) & mask;
                        let w = col / per_word;
                        let shift = (col % per_word) * (*hm_bits as usize);
                        if w < words.len() {
                            words[w] |= stored << shift;
                        }
                    }
                })?;
            }

            stats::record_bitstorage(num_maps * 256);
            Ok(true)
        })
    });

    match handled {
        Ok(v) => Ok(v),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(false)
        }
    }
}
