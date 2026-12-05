//! Native Zlib / Deflate chunk & network packet compression via `zlib-rs`.
//!
//! Uses SIMD-accelerated Adler32/CRC32 and fast hash chains in pure Rust
//! (`flate2` + `zlib-rs`), operating directly on `DirectByteBuffer` or raw
//! byte arrays without JVM `Deflater` lock contention or heap churn.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::sync::{Mutex, OnceLock};

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{
    GlobalRef, JByteArray, JClass, JFieldID, JMethodID, JObject, JObjectArray, JStaticMethodID,
    JString, JValue, ReleaseMode,
};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::{jfieldID, jmethodID};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_jvm_class, mocha_native};

use crate::bindings::jdk::JavaByteArrayOutputStream;
use crate::buffer::{with_direct_bytes, with_direct_bytes_mut};
use crate::config::CremaModule;
use crate::stats;

thread_local! {
    static COMP_IN_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(65536));
    static COMP_OUT_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(65536));
}

/// Compresses `input` using Zlib at `level` (0..=9) into `output`.
pub fn zlib_compress_into(input: &[u8], level: u32, output: &mut [u8]) -> Result<usize, String> {
    let mut encoder = ZlibEncoder::new(Vec::with_capacity(input.len() / 2 + 64), Compression::new(level.min(9)));
    encoder.write_all(input).map_err(|e| format!("zlib write failed: {e}"))?;
    let compressed = encoder.finish().map_err(|e| format!("zlib finish failed: {e}"))?;
    if compressed.len() > output.len() {
        return Err(format!(
            "output buffer too small: need {} bytes, got {}",
            compressed.len(),
            output.len()
        ));
    }
    output[..compressed.len()].copy_from_slice(&compressed);
    Ok(compressed.len())
}

/// Decompresses Zlib stream `input` into `output`.
pub fn zlib_decompress_into(input: &[u8], output: &mut [u8]) -> Result<usize, String> {
    let mut decoder = ZlibDecoder::new(input);
    let mut total = 0usize;
    while total < output.len() {
        let n = decoder
            .read(&mut output[total..])
            .map_err(|e| format!("zlib decode failed: {e}"))?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

/// Zero-copy JNI Zlib compression between two `DirectByteBuffer`s.
///
/// Returns compressed byte length, or `-1` if the compression module is disabled.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn compress_zlib_direct(
    ctx: &mut NativeContext,
    in_buf: JvmObject,
    in_len: i32,
    out_buf: JvmObject,
    level: i32,
) -> Result<i32, NativeError> {
    if !CremaModule::Compression.is_enabled() {
        return Ok(-1);
    }
    if in_len < 0 {
        return Err(NativeError::java(
            "java/lang/IllegalArgumentException",
            "in_len must be non-negative",
        ));
    }
    let len = in_len as usize;
    let env = ctx.env()?;
    with_direct_bytes(&env, &in_buf, |in_bytes| {
        if in_bytes.len() < len {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                format!("input buffer shorter than in_len ({len})"),
            ));
        }
        with_direct_bytes_mut(&env, &out_buf, |out_bytes| {
            let written = zlib_compress_into(&in_bytes[..len], level.clamp(0, 9) as u32, out_bytes)
                .map_err(NativeError::runtime)?;
            Ok(written as i32)
        })
    })
}

/// Zero-copy JNI Zlib decompression between two `DirectByteBuffer`s.
///
/// Returns decompressed byte length, or `-1` if the compression module is disabled.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn decompress_zlib_direct(
    ctx: &mut NativeContext,
    in_buf: JvmObject,
    in_len: i32,
    out_buf: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaModule::Compression.is_enabled() {
        return Ok(-1);
    }
    if in_len < 0 {
        return Err(NativeError::java(
            "java/lang/IllegalArgumentException",
            "in_len must be non-negative",
        ));
    }
    let len = in_len as usize;
    let env = ctx.env()?;
    with_direct_bytes(&env, &in_buf, |in_bytes| {
        if in_bytes.len() < len {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                format!("input buffer shorter than in_len ({len})"),
            ));
        }
        with_direct_bytes_mut(&env, &out_buf, |out_bytes| {
            let written = zlib_decompress_into(&in_bytes[..len], out_bytes)
                .map_err(NativeError::runtime)?;
            stats::record_compression();
            Ok(written as i32)
        })
    })
}

struct CachedFieldId(jfieldID);
unsafe impl Send for CachedFieldId {}
unsafe impl Sync for CachedFieldId {}

/// Resolves and caches the `threshold` (`jfieldID`) on `CompressionEncoder` once.
static ENCODER_THRESHOLD_ID: OnceLock<Option<CachedFieldId>> = OnceLock::new();

fn resolve_int_field_id(
    env: &mut JNIEnv<'_>,
    obj: &JObject<'_>,
    cache: &'static OnceLock<Option<CachedFieldId>>,
) -> Option<jfieldID> {
    cache
        .get_or_init(|| {
            let cls = env.get_object_class(obj).ok()?;
            let fields_obj = env
                .call_method(&cls, "getDeclaredFields", "()[Ljava/lang/reflect/Field;", &[])
                .ok()?
                .l()
                .ok()?;
            let fields = JObjectArray::from(fields_obj);
            let len = env.get_array_length(&fields).ok()?;
            for i in 0..len {
                let f = env.get_object_array_element(&fields, i).ok()?;
                let mods = env.call_method(&f, "getModifiers", "()I", &[]).ok()?.i().ok()?;
                if (mods & 0x0008) != 0 {
                    continue;
                }
                let ty = env.call_method(&f, "getType", "()Ljava/lang/Class;", &[]).ok()?.l().ok()?;
                let ty_name_obj = env.call_method(&ty, "getName", "()Ljava/lang/String;", &[]).ok()?.l().ok()?;
                let ty_name: String = env.get_string(&JString::from(ty_name_obj)).ok()?.into();
                if ty_name == "int" {
                    let name_obj = env.call_method(&f, "getName", "()Ljava/lang/String;", &[]).ok()?.l().ok()?;
                    let name: String = env.get_string(&JString::from(name_obj)).ok()?.into();
                    let fid = env.get_field_id(&cls, &name, "I").ok()?.into_raw();
                    return Some(CachedFieldId(fid));
                }
            }
            None
        })
        .as_ref()
        .map(|c| c.0)
}

struct RegionMethodIds {
    get_id: jmethodID,
    read_all_bytes: jmethodID,
    close: jmethodID,
}
unsafe impl Send for RegionMethodIds {}
unsafe impl Sync for RegionMethodIds {}

static REGION_MIDS: OnceLock<Option<RegionMethodIds>> = OnceLock::new();

fn resolve_region_mids(
    env: &mut JNIEnv<'_>,
    ver: &JObject<'_>,
) -> Option<&'static RegionMethodIds> {
    REGION_MIDS
        .get_or_init(|| {
            let ver_cls = env.get_object_class(ver).ok()?;
            let is_cls = env.find_class("java/io/InputStream").ok()?;
            Some(RegionMethodIds {
                get_id: env.get_method_id(&ver_cls, "getId", "()I").ok()?.into_raw(),
                read_all_bytes: env
                    .get_method_id(&is_cls, "readAllBytes", "()[B")
                    .ok()?
                    .into_raw(),
                close: env.get_method_id(&is_cls, "close", "()V").ok()?.into_raw(),
            })
        })
        .as_ref()
}

fn write_varint(buf: &mut Vec<u8>, mut value: i32) {
    let mut v = value as u32;
    loop {
        if (v & !0x7F) == 0 {
            buf.push(v as u8);
            break;
        }
        buf.push(((v & 0x7F) | 0x80) as u8);
        v >>= 7;
    }
    let _ = &mut value;
}

/// Real Minecraft Mixin entrypoint for `CompressionEncoder.encode(ctx, msg, out)`.
///
/// Compresses packets >= threshold with Rust `zlib-rs` SIMD and writes Minecraft's
/// standard `[VarInt(uncompressedLen)][zlib bytes]` framing into the Netty `ByteBuf`.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn encode_netty_packet(
    ctx: &mut NativeContext,
    encoder_obj: JvmObject,
    msg_buf: JvmObject,
    out_buf: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Compression.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    encoder_obj.with_jobject(|encoder| {
        if encoder.is_null() {
            return Ok::<_, NativeError>(false);
        }
        let Some(thresh_id) = resolve_int_field_id(&mut env, encoder, &ENCODER_THRESHOLD_ID) else {
            return Ok(false);
        };
        // SAFETY: `thresh_id` was resolved from `encoder`'s exact class.
        let threshold = unsafe {
            env.get_field_unchecked(
                encoder,
                JFieldID::from_raw(thresh_id),
                ReturnType::Primitive(Primitive::Int),
            )?
            .i()?
        };

        msg_buf.with_jobject(|msg| {
            out_buf.with_jobject(|out| {
                if msg.is_null() || out.is_null() {
                    return Ok(false);
                }
                let readable = env.call_method(msg, "readableBytes", "()I", &[])?.i()?;
                if readable < 0 || readable < threshold {
                    // Let vanilla handle small uncompressed packets directly (zero copy).
                    return Ok(false);
                }
                let len = readable as usize;
                let tmp_arr: JByteArray<'_> = env.new_byte_array(readable)?;
                env.call_method(
                    msg,
                    "readBytes",
                    "([B)Lio/netty/buffer/ByteBuf;",
                    &[JValue::Object(&tmp_arr)],
                )?;

                COMP_IN_SCRATCH.with(|in_cell| {
                    COMP_OUT_SCRATCH.with(|out_cell| {
                        let mut in_bytes = in_cell.borrow_mut();
                        in_bytes.resize(len, 0);
                        let i8_slice = unsafe {
                            std::slice::from_raw_parts_mut(in_bytes.as_mut_ptr() as *mut i8, len)
                        };
                        env.get_byte_array_region(&tmp_arr, 0, i8_slice)?;

                        let mut framed = out_cell.borrow_mut();
                        framed.clear();
                        write_varint(&mut framed, readable);

                        let mut z = ZlibEncoder::new(&mut *framed, Compression::fast());
                        z.write_all(&in_bytes[..len])
                            .map_err(|e| NativeError::runtime(format!("zlib encode: {e}")))?;
                        z.finish()
                            .map_err(|e| NativeError::runtime(format!("zlib finish: {e}")))?;

                        let out_arr = env.byte_array_from_slice(&framed)?;
                        env.call_method(
                            out,
                            "writeBytes",
                            "([B)Lio/netty/buffer/ByteBuf;",
                            &[JValue::Object(&out_arr)],
                        )?;

                        stats::record_compression();
                        Ok(true)
                    })
                })
            })
        })
    })
}

/// Real Minecraft Mixin entrypoint for `RegionFileVersion#wrap(InputStream)`.
///
/// For `VERSION_DEFLATE` (`id == 2`, standard `.mca` chunk storage), reads the
/// compressed chunk bytes, decompresses them with Rust `zlib-rs` SIMD, records
/// [`CremaStats`], and returns a `ByteArrayInputStream` over the decompressed
/// NBT bytes. Returns `null` for non-Deflate formats or when disabled so vanilla
/// handles them untouched.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn decompress_region_input_stream(
    ctx: &mut NativeContext,
    version_obj: JvmObject,
    raw_in: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Compression.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = version_obj.with_jobject(|ver| {
        if ver.is_null() {
            return Ok::<_, NativeError>(JObject::null());
        }
        let Some(mids) = resolve_region_mids(&mut env, ver) else {
            return Ok(JObject::null());
        };
        // SAFETY: `mids` were resolved from `RegionFileVersion` and `java.io.InputStream`.
        let id = unsafe {
            env.call_method_unchecked(
                ver,
                JMethodID::from_raw(mids.get_id),
                ReturnType::Primitive(Primitive::Int),
                &[],
            )?
            .i()?
        };
        // Only intercept VERSION_DEFLATE (id == 2, standard Zlib).
        if id != 2 {
            return Ok(JObject::null());
        }
        raw_in.with_jobject(|in_stream| {
            if in_stream.is_null() {
                return Ok(JObject::null());
            }
            let bytes_obj = unsafe {
                env.call_method_unchecked(
                    in_stream,
                    JMethodID::from_raw(mids.read_all_bytes),
                    ReturnType::Array,
                    &[],
                )?
                .l()?
            };
            let _ = unsafe {
                env.call_method_unchecked(
                    in_stream,
                    JMethodID::from_raw(mids.close),
                    ReturnType::Primitive(Primitive::Void),
                    &[],
                )
            };
            if bytes_obj.is_null() {
                return Ok(JObject::null());
            }
            let jbytes = JByteArray::from(bytes_obj);
            let compressed = env.convert_byte_array(&jbytes)?;

            COMP_OUT_SCRATCH.with(|out_cell| {
                let mut decompressed = out_cell.borrow_mut();
                decompressed.clear();
                let mut decoder = ZlibDecoder::new(compressed.as_slice());
                decoder
                    .read_to_end(&mut decompressed)
                    .map_err(|e| NativeError::runtime(format!("region zlib decode: {e}")))?;

                let out_arr = env.byte_array_from_slice(&decompressed)?;
                let bais = env.new_object(
                    "java/io/ByteArrayInputStream",
                    "([B)V",
                    &[JValue::Object(&out_arr)],
                )?;
                stats::record_compression();
                Ok(bais)
            })
        })
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(unsafe { JvmObject::from_raw(obj.into_raw()) }),
        Ok(_) => Ok(JvmObject::null()),
        Err(err) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            eprintln!("[crema] region zlib fallback to vanilla: {}", err.message());
            Ok(JvmObject::null())
        }
    }
}

/// Pure-JVM `ByteArrayOutputStream` subclass that buffers uncompressed chunk
/// NBT bytes with zero JNI calls per `write()`, then compresses the entire
/// chunk in one `zlib-rs` SIMD pass on `close()`.
#[mocha_jvm_class(crate::package::ENGINE_DEFLATE_STREAM, extends = JavaByteArrayOutputStream)]
pub mod crema_deflate_output_stream {
    #[super_args(1)]
    pub fn new(initial_size: i32) {}

    pub fn close(&self) {
        crate::modules::compression::finish_deflate_stream(self);
    }
}

struct DeflateStreamIds {
    system_cls: GlobalRef,
    identity_hash: jmethodID,
    stream_cls: GlobalRef,
    stream_ctor: jmethodID,
    baos_buf: jfieldID,
    baos_count: jfieldID,
    out_write_bytes: jmethodID,
    out_close: jmethodID,
}

unsafe impl Send for DeflateStreamIds {}
unsafe impl Sync for DeflateStreamIds {}

static DEFLATE_STREAM_IDS: OnceLock<Option<DeflateStreamIds>> = OnceLock::new();

fn resolve_deflate_stream_ids(env: &mut JNIEnv<'_>) -> Option<&'static DeflateStreamIds> {
    DEFLATE_STREAM_IDS
        .get_or_init(|| {
            let sys_cls = env.find_class("java/lang/System").ok()?;
            let identity_hash = env
                .get_static_method_id(&sys_cls, "identityHashCode", "(Ljava/lang/Object;)I")
                .ok()?
                .into_raw();
            let system_cls = env.new_global_ref(&sys_cls).ok()?;

            let s_cls = env.find_class(crate::package::ENGINE_DEFLATE_STREAM).ok()?;
            let stream_ctor = env.get_method_id(&s_cls, "<init>", "(I)V").ok()?.into_raw();
            let stream_cls = env.new_global_ref(&s_cls).ok()?;

            let baos_cls = env.find_class("java/io/ByteArrayOutputStream").ok()?;
            let baos_buf = env.get_field_id(&baos_cls, "buf", "[B").ok()?.into_raw();
            let baos_count = env.get_field_id(&baos_cls, "count", "I").ok()?.into_raw();

            let out_cls = env.find_class("java/io/OutputStream").ok()?;
            let out_write_bytes = env.get_method_id(&out_cls, "write", "([B)V").ok()?.into_raw();
            let out_close = env.get_method_id(&out_cls, "close", "()V").ok()?.into_raw();

            Some(DeflateStreamIds {
                system_cls,
                identity_hash,
                stream_cls,
                stream_ctor,
                baos_buf,
                baos_count,
                out_write_bytes,
                out_close,
            })
        })
        .as_ref()
}

struct ActiveDeflateTarget {
    id_hash: i32,
    stream_ref: GlobalRef,
    target_out: GlobalRef,
}

static ACTIVE_DEFLATE_STREAMS: OnceLock<Mutex<Vec<ActiveDeflateTarget>>> = OnceLock::new();

fn active_deflate_streams() -> &'static Mutex<Vec<ActiveDeflateTarget>> {
    ACTIVE_DEFLATE_STREAMS.get_or_init(|| Mutex::new(Vec::with_capacity(16)))
}

/// Real Minecraft Mixin entrypoint for `RegionFileVersion#wrap(OutputStream)`.
///
/// For `VERSION_DEFLATE` (`id == 2`), returns a `CremaDeflateOutputStream` that
/// buffers chunk writes in JVM memory and compresses them in one `zlib-rs`
/// `Compression::fast()` pass on `close()`.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn compress_region_output_stream(
    ctx: &mut NativeContext,
    version_obj: JvmObject,
    raw_out: JvmObject,
) -> Result<JvmObject, NativeError> {
    if !CremaModule::Compression.is_enabled() {
        return Ok(JvmObject::null());
    }
    let mut env = ctx.env()?;
    let result = version_obj.with_jobject(|ver| {
        if ver.is_null() {
            return Ok::<_, NativeError>(JObject::null());
        }
        let Some(mids) = resolve_region_mids(&mut env, ver) else {
            return Ok(JObject::null());
        };
        let id = unsafe {
            env.call_method_unchecked(
                ver,
                JMethodID::from_raw(mids.get_id),
                ReturnType::Primitive(Primitive::Int),
                &[],
            )?
            .i()?
        };
        if id != 2 {
            return Ok(JObject::null());
        }
        let Some(dids) = resolve_deflate_stream_ids(&mut env) else {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            return Ok(JObject::null());
        };
        raw_out.with_jobject(|out_stream| {
            if out_stream.is_null() {
                return Ok(JObject::null());
            }
            let s_cls: &JClass<'_> = dids.stream_cls.as_obj().into();
            let stream = unsafe {
                env.new_object_unchecked(
                    s_cls,
                    JMethodID::from_raw(dids.stream_ctor),
                    &[JValue::Int(8192).as_jni()],
                )?
            };
            let sys_cls: &JClass<'_> = dids.system_cls.as_obj().into();
            let id_hash = unsafe {
                env.call_static_method_unchecked(
                    sys_cls,
                    JStaticMethodID::from_raw(dids.identity_hash),
                    ReturnType::Primitive(Primitive::Int),
                    &[JValue::Object(&stream).as_jni()],
                )?
                .i()?
            };
            let stream_ref = env.new_global_ref(&stream)?;
            let target_out = env.new_global_ref(out_stream)?;
            {
                let mut active = active_deflate_streams()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                active.push(ActiveDeflateTarget {
                    id_hash,
                    stream_ref,
                    target_out,
                });
            }
            Ok(stream)
        })
    });

    match result {
        Ok(obj) if !obj.is_null() => Ok(unsafe { JvmObject::from_raw(obj.into_raw()) }),
        Ok(_) => Ok(JvmObject::null()),
        Err(err) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            eprintln!("[crema] region deflate wrap fallback: {}", err.message());
            Ok(JvmObject::null())
        }
    }
}

/// Called from `CremaDeflateOutputStream#close()` to compress buffered chunk
/// bytes with `zlib-rs` SIMD level-1, write to the underlying `OutputStream`,
/// and close it.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn finish_deflate_stream(
    ctx: &mut NativeContext,
    stream_obj: JvmObject,
) -> Result<(), NativeError> {
    let mut env = ctx.env()?;
    let Some(dids) = resolve_deflate_stream_ids(&mut env) else {
        return Ok(());
    };
    stream_obj.with_jobject(|stream| {
        if stream.is_null() {
            return Ok::<_, NativeError>(());
        }
        let sys_cls: &JClass<'_> = dids.system_cls.as_obj().into();
        let id_hash = unsafe {
            env.call_static_method_unchecked(
                sys_cls,
                JStaticMethodID::from_raw(dids.identity_hash),
                ReturnType::Primitive(Primitive::Int),
                &[JValue::Object(stream).as_jni()],
            )?
            .i()?
        };

        let target_out = {
            let mut active = active_deflate_streams()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut found = None;
            let mut i = 0;
            while i < active.len() {
                if active[i].id_hash == id_hash
                    && env
                        .is_same_object(active[i].stream_ref.as_obj(), stream)
                        .unwrap_or(false)
                {
                    found = Some(active.swap_remove(i).target_out);
                    break;
                }
                i += 1;
            }
            found
        };

        // Already closed (idempotent `OutputStream.close()`).
        let Some(target_out) = target_out else {
            return Ok(());
        };

        let count = unsafe {
            env.get_field_unchecked(
                stream,
                JFieldID::from_raw(dids.baos_count),
                ReturnType::Primitive(Primitive::Int),
            )?
            .i()?
        };
        let buf_obj = unsafe {
            env.get_field_unchecked(stream, JFieldID::from_raw(dids.baos_buf), ReturnType::Array)?
                .l()?
        };

        if !buf_obj.is_null() && count >= 0 {
            let buf_arr = JByteArray::from(buf_obj);
            let len = count as usize;
            COMP_OUT_SCRATCH.with(|out_cell| -> Result<(), NativeError> {
                let mut compressed = out_cell.borrow_mut();
                compressed.clear();

                {
                    // SAFETY: No JNI calls inside critical section.
                    let elems = unsafe {
                        env.get_array_elements_critical(&buf_arr, ReleaseMode::NoCopyBack)?
                    };
                    let slice = unsafe {
                        std::slice::from_raw_parts(elems.as_ptr() as *const u8, elems.len())
                    };
                    let src = &slice[..len.min(slice.len())];
                    let mut encoder = ZlibEncoder::new(&mut *compressed, Compression::fast());
                    encoder
                        .write_all(src)
                        .map_err(|e| NativeError::runtime(format!("region zlib write: {e}")))?;
                    encoder
                        .finish()
                        .map_err(|e| NativeError::runtime(format!("region zlib finish: {e}")))?;
                }

                let out_arr = env.byte_array_from_slice(&compressed)?;
                let target = target_out.as_obj();
                unsafe {
                    env.call_method_unchecked(
                        target,
                        JMethodID::from_raw(dids.out_write_bytes),
                        ReturnType::Primitive(Primitive::Void),
                        &[JValue::Object(&out_arr).as_jni()],
                    )?;
                }
                Ok(())
            })?;
        }

        let target = target_out.as_obj();
        unsafe {
            env.call_method_unchecked(
                target,
                JMethodID::from_raw(dids.out_close),
                ReturnType::Primitive(Primitive::Void),
                &[],
            )?;
        }
        stats::record_compression();
        Ok(())
    })
}
