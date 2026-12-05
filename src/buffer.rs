//! Zero-copy `java.nio.ByteBuffer` (DirectByteBuffer) helpers for JNI.
//!
//! Passing `DirectByteBuffer` across JNI avoids heap copies and GC pinning,
//! enabling Rust to read/write native-endian buffers directly in place and
//! feed Vulkan/OpenGL staging buffers with zero extra copies.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JByteBuffer;
use mocha_jvm::{JvmObject, NativeError};

/// Borrows a direct `ByteBuffer` as an immutable byte slice for the duration of `f`.
pub fn with_direct_bytes<R>(
    env: &JNIEnv<'_>,
    buf: &JvmObject,
    f: impl FnOnce(&[u8]) -> Result<R, NativeError>,
) -> Result<R, NativeError> {
    buf.with_jobject(|obj| {
        let jbuf = <&JByteBuffer>::from(obj);
        let ptr = env.get_direct_buffer_address(jbuf).map_err(|e| {
            NativeError::java(
                "java/lang/IllegalArgumentException",
                format!("expected direct ByteBuffer: {e}"),
            )
        })?;
        let cap = env.get_direct_buffer_capacity(jbuf).map_err(|e| {
            NativeError::java(
                "java/lang/IllegalArgumentException",
                format!("failed to query direct ByteBuffer capacity: {e}"),
            )
        })?;
        if ptr.is_null() {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                "ByteBuffer is not direct (null native address)",
            ));
        }
        // SAFETY: JVM guarantees the direct buffer backing memory is valid for
        // `cap` bytes for the duration of the JNI call.
        let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, cap) };
        f(slice)
    })
}

/// Borrows a direct `ByteBuffer` as a mutable byte slice for the duration of `f`.
pub fn with_direct_bytes_mut<R>(
    env: &JNIEnv<'_>,
    buf: &JvmObject,
    f: impl FnOnce(&mut [u8]) -> Result<R, NativeError>,
) -> Result<R, NativeError> {
    buf.with_jobject(|obj| {
        let jbuf = <&JByteBuffer>::from(obj);
        let ptr = env.get_direct_buffer_address(jbuf).map_err(|e| {
            NativeError::java(
                "java/lang/IllegalArgumentException",
                format!("expected direct ByteBuffer: {e}"),
            )
        })?;
        let cap = env.get_direct_buffer_capacity(jbuf).map_err(|e| {
            NativeError::java(
                "java/lang/IllegalArgumentException",
                format!("failed to query direct ByteBuffer capacity: {e}"),
            )
        })?;
        if ptr.is_null() {
            return Err(NativeError::java(
                "java/lang/IllegalArgumentException",
                "ByteBuffer is not direct (null native address)",
            ));
        }
        // SAFETY: Caller has exclusive access to this output buffer during the
        // JNI call and `ptr` is valid for `cap` bytes.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, cap) };
        f(slice)
    })
}

/// Reads a native-endian `f64` at element index `idx` from a byte slice.
#[inline(always)]
pub fn read_f64_ne(bytes: &[u8], idx: usize) -> f64 {
    let off = idx * 8;
    f64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap())
}

/// Writes a native-endian `f64` at element index `idx` into a byte slice.
#[inline(always)]
pub fn write_f64_ne(bytes: &mut [u8], idx: usize, val: f64) {
    let off = idx * 8;
    bytes[off..off + 8].copy_from_slice(&val.to_ne_bytes());
}

/// Reads a native-endian `i64` at element index `idx` from a byte slice.
#[inline(always)]
pub fn read_i64_ne(bytes: &[u8], idx: usize) -> i64 {
    let off = idx * 8;
    i64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap())
}

/// Writes a native-endian `i64` at element index `idx` into a byte slice.
#[inline(always)]
pub fn write_i64_ne(bytes: &mut [u8], idx: usize, val: i64) {
    let off = idx * 8;
    bytes[off..off + 8].copy_from_slice(&val.to_ne_bytes());
}

/// Reads a native-endian `i32` at element index `idx` from a byte slice.
#[inline(always)]
pub fn read_i32_ne(bytes: &[u8], idx: usize) -> i32 {
    let off = idx * 4;
    i32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap())
}

/// Writes a native-endian `i32` at element index `idx` into a byte slice.
#[inline(always)]
pub fn write_i32_ne(bytes: &mut [u8], idx: usize, val: i32) {
    let off = idx * 4;
    bytes[off..off + 4].copy_from_slice(&val.to_ne_bytes());
}
