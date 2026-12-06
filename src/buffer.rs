//! Zero-copy `java.nio.ByteBuffer` (DirectByteBuffer) helpers for JNI.
//!
//! Passing `DirectByteBuffer` across JNI avoids heap copies and GC pinning,
//! enabling Rust to read/write native-endian buffers directly in place and
//! feed Vulkan/OpenGL staging buffers with zero extra copies.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::{JvmObject, NativeError};

/// Borrows a direct `ByteBuffer` as an immutable byte slice for the duration of `f`.
pub fn with_direct_bytes<R>(
    env: &JNIEnv<'_>,
    buf: &JvmObject,
    f: impl FnOnce(&[u8]) -> Result<R, NativeError>,
) -> Result<R, NativeError> {
    buf.with_jobject(|obj| mocha_jvm::with_direct_buffer(env, obj, f)?)
}

/// Borrows a direct `ByteBuffer` as a mutable byte slice for the duration of `f`.
pub fn with_direct_bytes_mut<R>(
    env: &JNIEnv<'_>,
    buf: &JvmObject,
    f: impl FnOnce(&mut [u8]) -> Result<R, NativeError>,
) -> Result<R, NativeError> {
    buf.with_jobject(|obj| mocha_jvm::with_direct_buffer_mut(env, obj, f)?)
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
