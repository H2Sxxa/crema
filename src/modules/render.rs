//! Client Render-Thread native accelerators:
//! 1. **AVX2 8-wide Frustum AABB Culler** (`cull_aabb_frustum_avx2_raw`)
//! 2. **Off-Heap Direct-Pointer `ModelPart#compile` Vertex Writer** (`compile_model_part_object` + `compile_model_part_raw`)
//!
//! Directly targets the #1 (`LevelRenderer` frustum/cull) and #2 (`ModelPart.render` +
//! `BufferBuilder.addVertex`, ~22% of `renderFrame`) CPU bottlenecks measured in
//! live MC 26.3 Spark profiles.

use std::sync::{Arc, OnceLock, RwLock};

use mocha_jvm::jni::objects::{GlobalRef, JObject, JObjectArray, JValue};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::bindings::jdk::{JavaSystem, JavaUtilList};
use crate::bindings::mc::{
    JomlMatrix3f, JomlMatrix4f, JomlVector3fc, McBufferBuilder, McByteBufferBuilder, McModelCube,
    McModelPart, McModelPolygon, McModelVertex, McPose,
};
use crate::config::CremaModule;
use crate::stats;

/// Exact MC 26.3 `BufferBuilder.entityFormat` stride (36 bytes):
/// `pos(3f=12) + abgr(4) + uv0(2f=8) + uv1(4) + uv2(4) + normal(3b+1pad=4)`.
const ENTITY_VERTEX_SIZE: usize = 36;
const MAX_BUFFER_VERTICES: i32 = 16_777_215;

// ---------------------------------------------------------------------------
// 1. AVX2 8-Wide Frustum AABB Culler
// ---------------------------------------------------------------------------

/// Scalar fallback frustum AABB batch culler.
///
/// - `planes`: 6 frustum planes `[nx, ny, nz, d]` (24 floats).
/// - `aabbs`: `count * 6` floats `[minX, minY, minZ, maxX, maxY, maxZ]` relative to camera.
/// - `out_visible`: receives visible indices `0..count`; returns visible count.
pub fn cull_aabb_frustum_scalar(
    planes: &[f32; 24],
    aabbs: &[f32],
    count: usize,
    out_visible: &mut [i32],
) -> usize {
    let mut hits = 0usize;
    let max_out = out_visible.len();
    for i in 0..count {
        let b = i * 6;
        let (min_x, min_y, min_z) = (aabbs[b], aabbs[b + 1], aabbs[b + 2]);
        let (max_x, max_y, max_z) = (aabbs[b + 3], aabbs[b + 4], aabbs[b + 5]);

        let mut visible = true;
        for p in 0..6 {
            let po = p * 4;
            let (nx, ny, nz, d) = (planes[po], planes[po + 1], planes[po + 2], planes[po + 3]);
            let px = if nx >= 0.0 { max_x } else { min_x };
            let py = if ny >= 0.0 { max_y } else { min_y };
            let pz = if nz >= 0.0 { max_z } else { min_z };
            if nx * px + ny * py + nz * pz + d < 0.0 {
                visible = false;
                break;
            }
        }
        if visible && hits < max_out {
            out_visible[hits] = i as i32;
            hits += 1;
        }
    }
    hits
}

/// AVX2+FMA 8-wide SoA frustum AABB batch culler: tests 8 AABBs simultaneously
/// against all 6 frustum planes using `_mm256_fmadd_ps`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cull_aabb_frustum_avx2(
    planes: &[f32; 24],
    aabbs: &[f32],
    count: usize,
    out_visible: &mut [i32],
) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut hits = 0usize;
    let max_out = out_visible.len();
    let zero = _mm256_setzero_ps();

    let mut p_nx = [zero; 6];
    let mut p_ny = [zero; 6];
    let mut p_nz = [zero; 6];
    let mut p_d = [zero; 6];
    let mut p_sx = [zero; 6];
    let mut p_sy = [zero; 6];
    let mut p_sz = [zero; 6];
    for p in 0..6 {
        let po = p * 4;
        p_nx[p] = _mm256_set1_ps(planes[po]);
        p_ny[p] = _mm256_set1_ps(planes[po + 1]);
        p_nz[p] = _mm256_set1_ps(planes[po + 2]);
        p_d[p] = _mm256_set1_ps(planes[po + 3]);
        p_sx[p] = _mm256_cmp_ps(p_nx[p], zero, _CMP_GE_OQ);
        p_sy[p] = _mm256_cmp_ps(p_ny[p], zero, _CMP_GE_OQ);
        p_sz[p] = _mm256_cmp_ps(p_nz[p], zero, _CMP_GE_OQ);
    }

    let mut i = 0usize;
    while i + 8 <= count {
        let mut min_x = [0.0f32; 8];
        let mut min_y = [0.0f32; 8];
        let mut min_z = [0.0f32; 8];
        let mut max_x = [0.0f32; 8];
        let mut max_y = [0.0f32; 8];
        let mut max_z = [0.0f32; 8];
        for k in 0..8 {
            let b = (i + k) * 6;
            min_x[k] = aabbs[b];
            min_y[k] = aabbs[b + 1];
            min_z[k] = aabbs[b + 2];
            max_x[k] = aabbs[b + 3];
            max_y[k] = aabbs[b + 4];
            max_z[k] = aabbs[b + 5];
        }

        // SAFETY: local 8-float arrays are valid for unaligned 256-bit loads.
        let vx_min = unsafe { _mm256_loadu_ps(min_x.as_ptr()) };
        let vy_min = unsafe { _mm256_loadu_ps(min_y.as_ptr()) };
        let vz_min = unsafe { _mm256_loadu_ps(min_z.as_ptr()) };
        let vx_max = unsafe { _mm256_loadu_ps(max_x.as_ptr()) };
        let vy_max = unsafe { _mm256_loadu_ps(max_y.as_ptr()) };
        let vz_max = unsafe { _mm256_loadu_ps(max_z.as_ptr()) };

        let mut inside = _mm256_cmp_ps(zero, zero, _CMP_EQ_OQ); // all 1s
        for p in 0..6 {
            let px = _mm256_blendv_ps(vx_min, vx_max, p_sx[p]);
            let py = _mm256_blendv_ps(vy_min, vy_max, p_sy[p]);
            let pz = _mm256_blendv_ps(vz_min, vz_max, p_sz[p]);
            let dot = _mm256_fmadd_ps(
                p_nx[p],
                px,
                _mm256_fmadd_ps(p_ny[p], py, _mm256_fmadd_ps(p_nz[p], pz, p_d[p])),
            );
            let ok = _mm256_cmp_ps(dot, zero, _CMP_GE_OQ);
            inside = _mm256_and_ps(inside, ok);
        }

        let mut mask = _mm256_movemask_ps(inside) as u32;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if hits < max_out {
                out_visible[hits] = (i + lane) as i32;
                hits += 1;
            }
        }
        i += 8;
    }

    for idx in i..count {
        let b = idx * 6;
        let (min_x, min_y, min_z) = (aabbs[b], aabbs[b + 1], aabbs[b + 2]);
        let (max_x, max_y, max_z) = (aabbs[b + 3], aabbs[b + 4], aabbs[b + 5]);
        let mut visible = true;
        for p in 0..6 {
            let po = p * 4;
            let (nx, ny, nz, d) = (planes[po], planes[po + 1], planes[po + 2], planes[po + 3]);
            let px = if nx >= 0.0 { max_x } else { min_x };
            let py = if ny >= 0.0 { max_y } else { min_y };
            let pz = if nz >= 0.0 { max_z } else { min_z };
            if nx * px + ny * py + nz * pz + d < 0.0 {
                visible = false;
                break;
            }
        }
        if visible && hits < max_out {
            out_visible[hits] = idx as i32;
            hits += 1;
        }
    }

    hits
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) AVX2 8-wide Frustum AABB Culler.
///
/// Returns the number of visible AABBs written into `out_visible`, or `-1` if disabled.
#[mocha_native(class = crate::package::ENGINE_MESHING)]
pub fn cull_aabb_frustum_avx2_raw(
    planes: &[f32],
    aabbs: &[f32],
    count: i32,
    out_visible: &mut [i32],
) -> i32 {
    if !CremaModule::Meshing.is_enabled() || planes.len() < 24 || count <= 0 {
        return -1;
    }
    let n = (count as usize).min(aabbs.len() / 6);
    let mut p24 = [0.0f32; 24];
    p24.copy_from_slice(&planes[..24]);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let hits = if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime check verified AVX2 + FMA.
        unsafe { cull_aabb_frustum_avx2(&p24, aabbs, n, out_visible) }
    } else {
        cull_aabb_frustum_scalar(&p24, aabbs, n, out_visible)
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let hits = cull_aabb_frustum_scalar(&p24, aabbs, n, out_visible);

    stats::record_meshing();
    hits as i32
}

// ---------------------------------------------------------------------------
// 2. Off-Heap Direct-Pointer `ModelPart#compile` Vertex Writer (36B entityFormat)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ModelQuad {
    /// Pre-scaled world coordinates `[x0..x3, y0..y3, z0..z3]` (already divided by 16).
    vx: [f32; 4],
    vy: [f32; 4],
    vz: [f32; 4],
    vu: [f32; 4],
    vv: [f32; 4],
    nx: f32,
    ny: f32,
    nz: f32,
}

struct CompiledModelPart {
    quads: Vec<ModelQuad>,
}

struct CachedModelEntry {
    hash: i32,
    key: GlobalRef,
    compiled: Arc<CompiledModelPart>,
}

static MODEL_PART_CACHE: OnceLock<RwLock<Vec<CachedModelEntry>>> = OnceLock::new();

fn model_cache() -> &'static RwLock<Vec<CachedModelEntry>> {
    MODEL_PART_CACHE.get_or_init(|| RwLock::new(Vec::with_capacity(256)))
}

#[inline(always)]
fn argb_to_abgr(argb: i32) -> u32 {
    let c = argb as u32;
    (c & 0xFF00_FF00) | ((c & 0x0000_00FF) << 16) | ((c & 0x00FF_0000) >> 16)
}

#[inline(always)]
fn normal_to_i8(v: f32) -> u8 {
    (v.clamp(-1.0, 1.0) * 127.0) as i8 as u8
}

/// Transforms all quads of a [`CompiledModelPart`] and writes 36-byte `entityFormat`
/// vertices directly into `dst` (`dst.len() >= quads.len() * 4 * 36`).
#[inline]
fn write_model_quads_entity_format(
    quads: &[ModelQuad],
    pose: &[f32; 12],
    norm: &[f32; 9],
    trusted_normals: bool,
    light: i32,
    overlay: i32,
    color: i32,
    dst: &mut [u8],
) {
    let abgr_bytes = argb_to_abgr(color).to_le_bytes();
    let overlay_bytes = (overlay as u32).to_le_bytes();
    let light_bytes = (light as u32).to_le_bytes();

    let [m00, m01, m02, m10, m11, m12, m20, m21, m22, m30, m31, m32] = *pose;
    let [n00, n01, n02, n10, n11, n12, n20, n21, n22] = *norm;

    let mut off = 0usize;
    for q in quads {
        let mut tnx = n00 * q.nx + n10 * q.ny + n20 * q.nz;
        let mut tny = n01 * q.nx + n11 * q.ny + n21 * q.nz;
        let mut tnz = n02 * q.nx + n12 * q.ny + n22 * q.nz;
        if !trusted_normals {
            let len_sq = tnx * tnx + tny * tny + tnz * tnz;
            if len_sq > 1e-12 {
                let inv = 1.0 / len_sq.sqrt();
                tnx *= inv;
                tny *= inv;
                tnz *= inv;
            }
        }
        let norm_bytes = [normal_to_i8(tnx), normal_to_i8(tny), normal_to_i8(tnz), 0u8];

        for v in 0..4 {
            let x = q.vx[v];
            let y = q.vy[v];
            let z = q.vz[v];
            let rx = m00.mul_add(x, m10.mul_add(y, m20.mul_add(z, m30)));
            let ry = m01.mul_add(x, m11.mul_add(y, m21.mul_add(z, m31)));
            let rz = m02.mul_add(x, m12.mul_add(y, m22.mul_add(z, m32)));

            let slot = &mut dst[off..off + ENTITY_VERTEX_SIZE];
            slot[0..4].copy_from_slice(&rx.to_le_bytes());
            slot[4..8].copy_from_slice(&ry.to_le_bytes());
            slot[8..12].copy_from_slice(&rz.to_le_bytes());
            slot[12..16].copy_from_slice(&abgr_bytes);
            slot[16..20].copy_from_slice(&q.vu[v].to_le_bytes());
            slot[20..24].copy_from_slice(&q.vv[v].to_le_bytes());
            slot[24..28].copy_from_slice(&overlay_bytes);
            slot[28..32].copy_from_slice(&light_bytes);
            slot[32..36].copy_from_slice(&norm_bytes);
            off += ENTITY_VERTEX_SIZE;
        }
    }
}

/// Extracts and caches an immutable `ModelPart`'s quad geometry once.
fn get_or_compile_model_part(
    env: &mut mocha_jvm::jni::JNIEnv<'_>,
    part_obj: &JObject<'_>,
) -> Result<Option<Arc<CompiledModelPart>>, NativeError> {
    let hash = JavaSystem::identity_hash_code(env, part_obj)?;
    if let Ok(guard) = model_cache().read() {
        for entry in guard.iter() {
            if entry.hash == hash && env.is_same_object(entry.key.as_obj(), part_obj)? {
                return Ok(Some(Arc::clone(&entry.compiled)));
            }
        }
    }

    let cubes_list = McModelPart::cubes(env, part_obj)?;
    if cubes_list.is_null() {
        return Ok(None);
    }
    let num_cubes = JavaUtilList::size(env, &cubes_list)?;
    let mut quads = Vec::with_capacity((num_cubes.max(0) as usize) * 6);

    for ci in 0..num_cubes {
        let cube = JavaUtilList::get(env, &cubes_list, ci)?;
        if cube.is_null() {
            continue;
        }
        let polys_obj = McModelCube::polygons(env, &cube)?;
        if polys_obj.is_null() {
            continue;
        }
        let polys_arr = JObjectArray::from(polys_obj);
        let num_polys = env.get_array_length(&polys_arr)?;
        for pi in 0..num_polys {
            let poly = env.get_object_array_element(&polys_arr, pi)?;
            if poly.is_null() {
                continue;
            }
            let verts_obj = McModelPolygon::vertices(env, &poly)?;
            let norm_obj = McModelPolygon::normal(env, &poly)?;
            if verts_obj.is_null() || norm_obj.is_null() {
                continue;
            }
            let verts_arr = JObjectArray::from(verts_obj);
            if env.get_array_length(&verts_arr)? != 4 {
                // Non-quad polygon: fall back to vanilla cleanly.
                return Ok(None);
            }
            let mut vx = [0.0f32; 4];
            let mut vy = [0.0f32; 4];
            let mut vz = [0.0f32; 4];
            let mut vu = [0.0f32; 4];
            let mut vv = [0.0f32; 4];
            for vi in 0..4i32 {
                let v = env.get_object_array_element(&verts_arr, vi)?;
                if v.is_null() {
                    return Ok(None);
                }
                let idx = vi as usize;
                vx[idx] = McModelVertex::world_x(env, &v)?;
                vy[idx] = McModelVertex::world_y(env, &v)?;
                vz[idx] = McModelVertex::world_z(env, &v)?;
                vu[idx] = McModelVertex::u(env, &v)?;
                vv[idx] = McModelVertex::v(env, &v)?;
            }
            let nx = JomlVector3fc::x(env, &norm_obj)?;
            let ny = JomlVector3fc::y(env, &norm_obj)?;
            let nz = JomlVector3fc::z(env, &norm_obj)?;
            quads.push(ModelQuad {
                vx,
                vy,
                vz,
                vu,
                vv,
                nx,
                ny,
                nz,
            });
        }
    }

    let compiled = Arc::new(CompiledModelPart { quads });
    let key = env.new_global_ref(part_obj)?;
    if let Ok(mut guard) = model_cache().write() {
        if guard.len() >= 4096 {
            guard.clear();
        }
        guard.push(CachedModelEntry {
            hash,
            key,
            compiled: Arc::clone(&compiled),
        });
    }
    Ok(Some(compiled))
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) cache lookup for a compiled `ModelPart`.
///
/// Returns vertex count (`>= 0`) if already cached, or `-1` on first-frame miss.
#[mocha_native(class = crate::package::ENGINE_MESHING)]
pub fn get_model_vert_count_raw(id_hash: i32) -> i32 {
    if !CremaModule::Meshing.is_enabled() {
        return -1;
    }
    if let Ok(guard) = model_cache().read() {
        for entry in guard.iter() {
            if entry.hash == id_hash {
                return (entry.compiled.quads.len() * 4) as i32;
            }
        }
    }
    -1
}

/// One-time JNI registration on the first render of an unseen `ModelPart`.
///
/// Extracts immutable cube/polygon/vertex geometry into `MODEL_PART_CACHE` and returns
/// the total vertex count (`>= 0`), or `-1` if unsupported.
#[mocha_native(class = crate::package::ENGINE_MESHING)]
pub fn register_model_part_object(
    ctx: &mut NativeContext,
    part_obj: JvmObject,
) -> Result<i32, NativeError> {
    if !CremaModule::Meshing.is_enabled() {
        return Ok(-1);
    }
    let mut env = ctx.env()?;
    let res = part_obj.with_jobject(|part| {
        if part.is_null() {
            return Ok::<_, NativeError>(-1);
        }
        match get_or_compile_model_part(&mut env, part)? {
            Some(c) => Ok((c.quads.len() * 4) as i32),
            None => Ok(-1),
        }
    });
    match res {
        Ok(v) => Ok(v),
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            Ok(-1)
        }
    }
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) direct off-heap `ModelPart` vertex writer.
///
/// Transforms all cached quads of `id_hash` with FMA and writes exact 36-byte `entityFormat`
/// vertices straight into the LWJGL off-heap pointer `dst_ptr` reserved by `BufferBuilder.crema$reserveEntity`.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_MESHING)]
pub fn write_model_part_raw(
    id_hash: i32,
    m00: f32,
    m01: f32,
    m02: f32,
    m10: f32,
    m11: f32,
    m12: f32,
    m20: f32,
    m21: f32,
    m22: f32,
    m30: f32,
    m31: f32,
    m32: f32,
    n00: f32,
    n01: f32,
    n02: f32,
    n10: f32,
    n11: f32,
    n12: f32,
    n20: f32,
    n21: f32,
    n22: f32,
    trusted_normals: bool,
    light: i32,
    overlay: i32,
    color: i32,
    dst_ptr: i64,
) -> bool {
    if !CremaModule::Meshing.is_enabled() || dst_ptr == 0 {
        return false;
    }
    let compiled = {
        let Ok(guard) = model_cache().read() else {
            return false;
        };
        guard
            .iter()
            .find(|e| e.hash == id_hash)
            .map(|e| Arc::clone(&e.compiled))
    };
    let Some(compiled) = compiled else {
        return false;
    };
    let byte_len = compiled.quads.len() * 4 * ENTITY_VERTEX_SIZE;
    if byte_len == 0 {
        return true;
    }

    let pose_mat = [m00, m01, m02, m10, m11, m12, m20, m21, m22, m30, m31, m32];
    let norm_mat = [n00, n01, n02, n10, n11, n12, n20, n21, n22];

    // SAFETY: `dst_ptr` was reserved for `compiled.quads.len() * 4 * 36` bytes by
    // `BufferBuilder.crema$reserveEntity` on the render thread.
    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, byte_len) };
    write_model_quads_entity_format(
        &compiled.quads,
        &pose_mat,
        &norm_mat,
        trusted_normals,
        light,
        overlay,
        color,
        dst_slice,
    );
    stats::record_meshing();
    true
}

/// Real MC 26.3 Mixin entrypoint for `ModelPart#compile(PoseStack$Pose, VertexConsumer, int, int, int)`.
///
/// When `consumer` is a `BufferBuilder` in 36-byte `entityFormat`, reserves the exact
/// off-heap byte range via `ByteBufferBuilder#reserve(n * 36)` and writes all transformed
/// vertices directly into native LWJGL memory in one pass—eliminating all per-vertex
/// `Vector3f` transforms and `BufferBuilder#addVertex` calls.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_MESHING)]
pub fn compile_model_part_object(
    ctx: &mut NativeContext,
    part_obj: JvmObject,
    pose_obj: JvmObject,
    consumer_obj: JvmObject,
    light: i32,
    overlay: i32,
    color: i32,
) -> Result<bool, NativeError> {
    if !CremaModule::Meshing.is_enabled() {
        return Ok(false);
    }

    let mut env = ctx.env()?;
    let handled = part_obj.with_jobject(|part| {
        pose_obj.with_jobject(|pose| {
            consumer_obj.with_jobject(|consumer| {
                if part.is_null() || pose.is_null() || consumer.is_null() {
                    return Ok::<_, NativeError>(false);
                }
                if !McBufferBuilder::is_instance(&mut env, consumer)? {
                    return Ok(false);
                }
                if !McBufferBuilder::entity_format(&mut env, consumer)?
                    || McBufferBuilder::vertex_size(&mut env, consumer)? != ENTITY_VERTEX_SIZE as i32
                    || !McBufferBuilder::building(&mut env, consumer)?
                    || McBufferBuilder::elements_to_fill(&mut env, consumer)? != 0
                {
                    return Ok(false);
                }

                let Some(compiled) = get_or_compile_model_part(&mut env, part)? else {
                    return Ok(false);
                };
                if compiled.quads.is_empty() {
                    return Ok(true);
                }

                // Skip tiny 1-quad parts if needed? Even 1 cube = 6 quads = 24 vertices (864 bytes),
                // well worth batching into a single `reserve()` + native write!
                let num_verts = (compiled.quads.len() * 4) as i32;
                let cur_verts = McBufferBuilder::vertices(&mut env, consumer)?;
                if cur_verts + num_verts >= MAX_BUFFER_VERTICES {
                    return Ok(false);
                }

                let pose_mat_obj = McPose::pose(&mut env, pose)?;
                let norm_mat_obj = McPose::normal(&mut env, pose)?;
                let trusted = McPose::trusted_normals(&mut env, pose)?;
                if pose_mat_obj.is_null() || norm_mat_obj.is_null() {
                    return Ok(false);
                }

                let pose_mat = [
                    JomlMatrix4f::m00(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m01(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m02(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m10(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m11(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m12(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m20(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m21(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m22(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m30(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m31(&mut env, &pose_mat_obj)?,
                    JomlMatrix4f::m32(&mut env, &pose_mat_obj)?,
                ];
                let norm_mat = [
                    JomlMatrix3f::m00(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m01(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m02(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m10(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m11(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m12(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m20(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m21(&mut env, &norm_mat_obj)?,
                    JomlMatrix3f::m22(&mut env, &norm_mat_obj)?,
                ];

                let bb_builder = McBufferBuilder::buffer(&mut env, consumer)?;
                if bb_builder.is_null() {
                    return Ok(false);
                }
                let byte_len = (num_verts as usize) * ENTITY_VERTEX_SIZE;
                let dst_ptr = McByteBufferBuilder::reserve(&mut env, &bb_builder, byte_len as i32)?;
                if dst_ptr == 0 {
                    return Ok(false);
                }

                // SAFETY: `ByteBufferBuilder.reserve(byte_len)` guarantees a valid, exclusively
                // owned off-heap LWJGL memory range of `byte_len` bytes on the render thread.
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, byte_len) };
                write_model_quads_entity_format(
                    &compiled.quads,
                    &pose_mat,
                    &norm_mat,
                    trusted,
                    light,
                    overlay,
                    color,
                    dst_slice,
                );

                // Sync `BufferBuilder` cursor fields (`vertices`, `vertexPointer`, `elementsToFill`).
                env.set_field(consumer, "vertices", "I", JValue::Int(cur_verts + num_verts))?;
                let last_vert_ptr = dst_ptr + ((num_verts - 1) as i64) * (ENTITY_VERTEX_SIZE as i64);
                env.set_field(consumer, "vertexPointer", "J", JValue::Long(last_vert_ptr))?;

                stats::record_meshing();
                Ok(true)
            })
        })
    });

    match handled {
        Ok(v) => Ok(v),
        Err(err) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            static LOGGED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[crema] modelpart compile fallback: {}", err.message());
            }
            Ok(false)
        }
    }
}
