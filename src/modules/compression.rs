//! Native Zlib / Deflate chunk & network packet compression via `zlib-rs`.
//!
//! Uses SIMD-accelerated Adler32/CRC32 and fast hash chains in pure Rust
//! (`flate2` + `zlib-rs`), operating directly on `DirectByteBuffer` or raw
//! byte arrays without JVM `Deflater` lock contention or heap churn.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::sync::{Mutex, OnceLock};

use flate2::{
    Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status,
    read::ZlibDecoder, write::ZlibEncoder,
};
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{
    GlobalRef, JByteArray, JFieldID, JObject, JObjectArray, JString, JValue,
};
use mocha_jvm::jni::signature::{Primitive, ReturnType};
use mocha_jvm::jni::sys::jfieldID;
use mocha_jvm::{
    JvmObject, NativeContext, NativeError, mocha_class, mocha_native, with_array_critical,
};

use crate::bindings::jdk::{
    JavaByteArrayOutputStream, JavaInputStream, JavaOutputStream, JavaSystem,
};
use crate::bindings::mc::McRegionFileVersion;
use crate::buffer::{with_direct_bytes, with_direct_bytes_mut};
use crate::config::CremaModule;
use crate::stats;

thread_local! {
    static COMP_IN_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(65536));
    static COMP_OUT_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(65536));
    static ZLIB_COMPRESS_FAST: RefCell<Compress> = RefCell::new(Compress::new(Compression::fast(), true));
    static ZLIB_DECOMPRESS: RefCell<Decompress> = RefCell::new(Decompress::new(true));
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

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) Zlib compression over `byte[]`.
///
/// Compresses `input[..len]` with `zlib-rs` `Compression::fast()` into `out`.
/// Returns compressed byte length, or `-1` if disabled / `out` too small.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn deflate_zlib_raw(input: &[u8], len: i32, out: &mut [u8]) -> i32 {
    if !CremaModule::Compression.is_enabled() || len < 0 {
        return -1;
    }
    let src = &input[..(len as usize).min(input.len())];
    COMP_OUT_SCRATCH.with(|out_cell| {
        let mut compressed = out_cell.borrow_mut();
        compressed.clear();
        let mut encoder = ZlibEncoder::new(&mut *compressed, Compression::fast());
        if encoder.write_all(src).is_err() || encoder.finish().is_err() {
            return -1;
        }
        if compressed.len() > out.len() {
            return -1;
        }
        out[..compressed.len()].copy_from_slice(&compressed);
        stats::record_compression();
        compressed.len() as i32
    })
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) Zlib decompression over `byte[]`.
///
/// Decompresses `input[..len]` with `zlib-rs` into `out`.
/// Returns decompressed byte length, or `-1` if disabled / corrupt / `out` too small.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn inflate_zlib_raw(input: &[u8], len: i32, out: &mut [u8]) -> i32 {
    if !CremaModule::Compression.is_enabled() || len < 0 {
        return -1;
    }
    let src = &input[..(len as usize).min(input.len())];
    COMP_OUT_SCRATCH.with(|out_cell| {
        let mut decompressed = out_cell.borrow_mut();
        decompressed.clear();
        let mut decoder = ZlibDecoder::new(src);
        if decoder.read_to_end(&mut decompressed).is_err() || decompressed.len() > out.len() {
            return -1;
        }
        out[..decompressed.len()].copy_from_slice(&decompressed);
        stats::record_compression();
        decompressed.len() as i32
    })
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

/// Decompresses Zlib stream `input` directly into `output` (zero intermediate allocation).
pub fn zlib_decompress_exact(input: &[u8], output: &mut [u8]) -> Result<usize, String> {
    ZLIB_DECOMPRESS.with(|cell| {
        let mut dec = cell.borrow_mut();
        dec.reset(true);
        let status = dec
            .decompress(input, output, FlushDecompress::Finish)
            .map_err(|e| format!("zlib decompress failed: {e}"))?;
        match status {
            Status::StreamEnd | Status::Ok => Ok(dec.total_out() as usize),
            Status::BufError => Err("zlib output buffer too small".to_string()),
        }
    })
}

/// Decodes a Minecraft VarInt from `bytes`, returning `(value, bytes_consumed)`.
#[inline]
pub fn read_varint(bytes: &[u8]) -> Option<(i32, usize)> {
    let mut num_read = 0usize;
    let mut result = 0i32;
    while num_read < 5 && num_read < bytes.len() {
        let b = bytes[num_read];
        result |= ((b & 0x7F) as i32) << (7 * num_read);
        num_read += 1;
        if (b & 0x80) == 0 {
            return Some((result, num_read));
        }
    }
    None
}

/// Zero-JNI Panama FFM (standard non-critical downcall) direct-memory Netty packet compressor.
///
/// Writes `[VarInt(in_len)][zlib-rs fast compressed bytes]` directly from `in_addr` into
/// `out_addr` with zero `byte[]` copies, zero `Vec` scratch copies, and zero GC allocations.
/// Uses a non-critical FFM downcall so long Zlib passes never stall JVM safepoints/GC.
/// Returns total bytes written, or `-1` if disabled/invalid/insufficient capacity.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn compress_netty_direct_raw(in_addr: i64, in_len: i32, out_addr: i64, out_cap: i32) -> i32 {
    if !CremaModule::Compression.is_enabled()
        || in_addr == 0
        || out_addr == 0
        || in_len <= 0
        || out_cap < 16
    {
        return -1;
    }
    // SAFETY: Caller (`CompressionMixin`) verified Netty `ByteBuf.hasMemoryAddress()` and
    // `ensureWritable(out_cap)` for `[in_addr..+in_len]` and `[out_addr..+out_cap]`.
    let input = unsafe { std::slice::from_raw_parts(in_addr as *const u8, in_len as usize) };
    let output = unsafe { std::slice::from_raw_parts_mut(out_addr as *mut u8, out_cap as usize) };

    let mut vbuf = [0u8; 5];
    let mut vlen = 0usize;
    let mut v = in_len as u32;
    loop {
        if (v & !0x7F) == 0 {
            vbuf[vlen] = v as u8;
            vlen += 1;
            break;
        }
        vbuf[vlen] = ((v & 0x7F) as u8) | 0x80;
        vlen += 1;
        v >>= 7;
    }
    if vlen >= output.len() {
        return -1;
    }
    output[..vlen].copy_from_slice(&vbuf[..vlen]);

    ZLIB_COMPRESS_FAST.with(|cell| {
        let mut comp = cell.borrow_mut();
        comp.reset();
        match comp.compress(input, &mut output[vlen..], FlushCompress::Finish) {
            Ok(Status::StreamEnd) => {
                stats::record_compression();
                (vlen + comp.total_out() as usize) as i32
            }
            _ => -1,
        }
    })
}

/// Zero-JNI Panama FFM (`critical(false)`) VarInt peek on direct off-heap Netty memory.
///
/// Returns `((varint_len as i64) << 32) | ((value as u32) as i64)`, or `-1` if invalid/disabled.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION, ffm = "critical")]
pub fn peek_varint_direct_raw(in_addr: i64, in_len: i32) -> i64 {
    if !CremaModule::Compression.is_enabled() || in_addr == 0 || in_len <= 0 {
        return -1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(in_addr as *const u8, (in_len as usize).min(5)) };
    match read_varint(bytes) {
        Some((val, len)) => ((len as i64) << 32) | ((val as u32) as i64),
        None => -1,
    }
}

/// Zero-JNI Panama FFM (standard non-critical downcall) direct-memory Netty packet decompressor.
///
/// Decompresses `in_addr[..in_len]` directly into `out_addr[..expected_out_len]` via `zlib-rs`
/// SIMD with zero `byte[]` copies and zero GC. Uses a non-critical FFM downcall so long Zlib
/// passes never stall JVM safepoints/GC. Returns bytes written, or `-1` on mismatch/error.
#[mocha_native(class = crate::package::ENGINE_COMPRESSION)]
pub fn decompress_netty_direct_raw(
    in_addr: i64,
    in_len: i32,
    out_addr: i64,
    expected_out_len: i32,
) -> i32 {
    if !CremaModule::Compression.is_enabled()
        || in_addr == 0
        || out_addr == 0
        || in_len <= 0
        || expected_out_len <= 0
    {
        return -1;
    }
    // SAFETY: Caller (`CompressionDecoderMixin`) verified direct `ByteBuf` addresses and bounds.
    let input = unsafe { std::slice::from_raw_parts(in_addr as *const u8, in_len as usize) };
    let output =
        unsafe { std::slice::from_raw_parts_mut(out_addr as *mut u8, expected_out_len as usize) };
    match zlib_decompress_exact(input, output) {
        Ok(written) if written == expected_out_len as usize => {
            stats::record_compression();
            written as i32
        }
        _ => -1,
    }
}

/// Real Minecraft Mixin entrypoint for `CompressionEncoder.encode(ctx, msg, out)`.
///
/// Uses zero-copy off-heap Netty direct memory (`hasMemoryAddress()` / `memoryAddress()`)
/// whenever available to avoid JVM `byte[]` allocations and GC churn, falling back cleanly
/// to heap arrays for non-direct `ByteBuf`s.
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
                    return Ok(false);
                }
                let len = readable as usize;
                let msg_direct = env.call_method(msg, "hasMemoryAddress", "()Z", &[])?.z()?;
                let out_direct = env.call_method(out, "hasMemoryAddress", "()Z", &[])?.z()?;

                COMP_IN_SCRATCH.with(|in_cell| {
                    COMP_OUT_SCRATCH.with(|out_cell| {
                        let mut framed = out_cell.borrow_mut();
                        framed.clear();
                        write_varint(&mut framed, readable);

                        if msg_direct {
                            let base_addr = env.call_method(msg, "memoryAddress", "()J", &[])?.j()?;
                            let r_idx = env.call_method(msg, "readerIndex", "()I", &[])?.i()?;
                            if base_addr == 0 || r_idx < 0 {
                                return Ok(false);
                            }
                            let ptr = (base_addr as usize).wrapping_add(r_idx as usize) as *const u8;
                            // SAFETY: Netty `ByteBuf` guarantees `[memoryAddress + readerIndex .. + readable]`
                            // is valid off-heap memory for the duration of this call.
                            let src_slice = unsafe { std::slice::from_raw_parts(ptr, len) };
                            let mut z = ZlibEncoder::new(&mut *framed, Compression::fast());
                            z.write_all(src_slice)
                                .map_err(|e| NativeError::runtime(format!("zlib encode: {e}")))?;
                            z.finish()
                                .map_err(|e| NativeError::runtime(format!("zlib finish: {e}")))?;
                            let _ = env.call_method(
                                msg,
                                "skipBytes",
                                "(I)Lio/netty/buffer/ByteBuf;",
                                &[JValue::Int(readable)],
                            )?;
                        } else {
                            let tmp_arr: JByteArray<'_> = env.new_byte_array(readable)?;
                            env.call_method(
                                msg,
                                "readBytes",
                                "([B)Lio/netty/buffer/ByteBuf;",
                                &[JValue::Object(&tmp_arr)],
                            )?;
                            let mut in_bytes = in_cell.borrow_mut();
                            in_bytes.resize(len, 0);
                            let i8_slice = unsafe {
                                std::slice::from_raw_parts_mut(in_bytes.as_mut_ptr() as *mut i8, len)
                            };
                            env.get_byte_array_region(&tmp_arr, 0, i8_slice)?;
                            let mut z = ZlibEncoder::new(&mut *framed, Compression::fast());
                            z.write_all(&in_bytes[..len])
                                .map_err(|e| NativeError::runtime(format!("zlib encode: {e}")))?;
                            z.finish()
                                .map_err(|e| NativeError::runtime(format!("zlib finish: {e}")))?;
                        }

                        if out_direct {
                            let out_len = framed.len() as i32;
                            let _ = env.call_method(
                                out,
                                "ensureWritable",
                                "(I)Lio/netty/buffer/ByteBuf;",
                                &[JValue::Int(out_len)],
                            )?;
                            let out_base = env.call_method(out, "memoryAddress", "()J", &[])?.j()?;
                            let w_idx = env.call_method(out, "writerIndex", "()I", &[])?.i()?;
                            if out_base != 0 && w_idx >= 0 {
                                let dst_ptr =
                                    (out_base as usize).wrapping_add(w_idx as usize) as *mut u8;
                                // SAFETY: `ensureWritable(out_len)` guarantees writable space.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        framed.as_ptr(),
                                        dst_ptr,
                                        framed.len(),
                                    );
                                }
                                let _ = env.call_method(
                                    out,
                                    "writerIndex",
                                    "(I)Lio/netty/buffer/ByteBuf;",
                                    &[JValue::Int(w_idx + out_len)],
                                )?;
                            } else {
                                let out_arr = env.byte_array_from_slice(&framed)?;
                                env.call_method(
                                    out,
                                    "writeBytes",
                                    "([B)Lio/netty/buffer/ByteBuf;",
                                    &[JValue::Object(&out_arr)],
                                )?;
                            }
                        } else {
                            let out_arr = env.byte_array_from_slice(&framed)?;
                            env.call_method(
                                out,
                                "writeBytes",
                                "([B)Lio/netty/buffer/ByteBuf;",
                                &[JValue::Object(&out_arr)],
                            )?;
                        }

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
        let id = McRegionFileVersion::get_id(&mut env, ver)?;
        // Only intercept VERSION_DEFLATE (id == 2, standard Zlib).
        if id != 2 {
            return Ok(JObject::null());
        }
        raw_in.with_jobject(|in_stream| {
            if in_stream.is_null() {
                return Ok(JObject::null());
            }
            let bytes_obj = JavaInputStream::read_all_bytes(&mut env, in_stream)?;
            let _ = JavaInputStream::close(&mut env, in_stream);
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
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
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
#[mocha_class(crate::package::ENGINE_DEFLATE_STREAM, extends = JavaByteArrayOutputStream)]
pub mod crema_deflate_output_stream {
    #[super_args(1)]
    pub fn new(initial_size: i32) {}

    pub fn close(&self) {
        crate::modules::compression::finish_deflate_stream(self);
    }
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
        let id = McRegionFileVersion::get_id(&mut env, ver)?;
        if id != 2 {
            return Ok(JObject::null());
        }
        raw_out.with_jobject(|out_stream| {
            if out_stream.is_null() {
                return Ok(JObject::null());
            }
            let stream = env.new_object(
                crate::package::ENGINE_DEFLATE_STREAM,
                "(I)V",
                &[JValue::Int(8192)],
            )?;
            let id_hash = JavaSystem::identity_hash_code(&mut env, &stream)?;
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
        Ok(obj) if !obj.is_null() => Ok(JvmObject::from_local(obj)),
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
    stream_obj.with_jobject(|stream| {
        if stream.is_null() {
            return Ok::<_, NativeError>(());
        }
        let id_hash = JavaSystem::identity_hash_code(&mut env, stream)?;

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

        let count = JavaByteArrayOutputStream::count(&mut env, stream)?;
        let buf_obj = JavaByteArrayOutputStream::buf(&mut env, stream)?;

        if !buf_obj.is_null() && count >= 0 {
            let len = count as usize;
            COMP_OUT_SCRATCH.with(|out_cell| -> Result<(), NativeError> {
                let mut compressed = out_cell.borrow_mut();
                compressed.clear();

                with_array_critical::<u8, _>(&mut env, &buf_obj, |slice| {
                    let src = &slice[..len.min(slice.len())];
                    let mut encoder = ZlibEncoder::new(&mut *compressed, Compression::fast());
                    encoder
                        .write_all(src)
                        .map_err(|e| NativeError::runtime(format!("region zlib write: {e}")))?;
                    encoder
                        .finish()
                        .map_err(|e| NativeError::runtime(format!("region zlib finish: {e}")))?;
                    Ok::<_, NativeError>(())
                })??;

                let out_arr = env.byte_array_from_slice(&compressed)?;
                let target = target_out.as_obj();
                JavaOutputStream::write(&mut env, target, &out_arr)?;
                Ok(())
            })?;
        }

        let target = target_out.as_obj();
        JavaOutputStream::close(&mut env, target)?;
        stats::record_compression();
        Ok(())
    })
}
