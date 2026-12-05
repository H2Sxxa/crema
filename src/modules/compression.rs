//! Native Zlib / Deflate chunk & network packet compression via `zlib-rs`.
//!
//! Uses SIMD-accelerated Adler32/CRC32 and fast hash chains in pure Rust
//! (`flate2` + `zlib-rs`), operating directly on `DirectByteBuffer` or raw
//! byte arrays without JVM `Deflater` lock contention or heap churn.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::sync::OnceLock;

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JByteArray, JObject, JObjectArray, JString, JValue};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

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
#[mocha_native(class = "dev/crema/engine/CompressionNative")]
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
#[mocha_native(class = "dev/crema/engine/CompressionNative")]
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

/// Resolves the `threshold` (`int`) field name on `CompressionEncoder` once via reflection.
static ENCODER_THRESHOLD_FIELD: OnceLock<Option<String>> = OnceLock::new();

fn resolve_int_field(
    env: &mut JNIEnv<'_>,
    obj: &JObject<'_>,
    cache: &'static OnceLock<Option<String>>,
) -> Option<&'static str> {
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
                    return Some(name);
                }
            }
            None
        })
        .as_deref()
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
#[mocha_native(class = "dev/crema/engine/CompressionNative")]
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
        let Some(thresh_field) = resolve_int_field(&mut env, encoder, &ENCODER_THRESHOLD_FIELD) else {
            return Ok(false);
        };
        let threshold = env.get_field(encoder, thresh_field, "I")?.i()?;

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

                        let mut z = ZlibEncoder::new(&mut *framed, Compression::new(6));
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
#[mocha_native(class = "dev/crema/engine/CompressionNative")]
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
        let id = env.call_method(ver, "getId", "()I", &[])?.i()?;
        // Only intercept VERSION_DEFLATE (id == 2, standard Zlib).
        if id != 2 {
            return Ok(JObject::null());
        }
        raw_in.with_jobject(|in_stream| {
            if in_stream.is_null() {
                return Ok(JObject::null());
            }
            let bytes_obj = env.call_method(in_stream, "readAllBytes", "()[B", &[])?.l()?;
            let _ = env.call_method(in_stream, "close", "()V", &[]);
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
