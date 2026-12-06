//! Whole-DAG native Rust compiler and L1-hot AVX2+FMA+Rayon executor for
//! Minecraft 26.3 `DensitySampler` expression graphs.
//!
//! Organized into:
//! - [`ir`]: flat SSA instruction set and [`CompiledSpline`] representation
//! - [`exec`]: L1-cache-hot column-fused Rayon + 2D-hoisted executor
//! - [`compile`]: zero-`unsafe` reflective Java DAG compiler & `GlobalRef` cache

mod compile;
mod exec;
pub mod ir;

pub use exec::eval_compiled_dag;
pub use ir::{BinaryOp, CompiledDag, CompiledSpline, DagInst, DagOp, UnaryOp};

use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native, with_array_critical_mut};

use crate::bindings::mc::{McDensityBuffer, McDensityVolume};
use crate::config::CremaModule;
use crate::modules::noise::{Vec3, VolumeGrid};
use crate::stats;

use compile::{DS_DESC, get_obj_field, get_or_compile_dag};

/// Real MC 26.3 Mixin entrypoint for `DensitySampler$Bound#sampleVolume(DensityBuffer, DensityVolume)`.
///
/// Compiles the entire Java `DensitySampler` DAG once into a fused SSA register program
/// with 2D-invariant hoisting and executes it in L1-hot Rayon columns in a single call.
#[mocha_native(class = crate::package::ENGINE_NOISE)]
pub fn eval_bound_density_dag_object(
    ctx: &mut NativeContext,
    bound_obj: JvmObject,
    buffer_obj: JvmObject,
    volume_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Noise.is_enabled() {
        return Ok(false);
    }
    let mut env = ctx.env()?;
    let handled = bound_obj.with_jobject(|bound| {
        buffer_obj.with_jobject(|buf| {
            volume_obj.with_jobject(|vol| {
                if bound.is_null() || buf.is_null() || vol.is_null() {
                    return Ok::<_, NativeError>(false);
                }
                let sampler = get_obj_field(&mut env, bound, "sampler", DS_DESC)?;
                if sampler.is_null() {
                    return Ok(false);
                }
                let Some(dag) = get_or_compile_dag(&mut env, &sampler)? else {
                    return Ok(false);
                };

                // If the DAG contains BlendDensityFunction, skip when chunk blending is active.
                if dag.has_blend_density {
                    let s_ctx = get_obj_field(
                        &mut env,
                        bound,
                        "context",
                        "Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;",
                    )?;
                    if !s_ctx.is_null() {
                        let uf = get_obj_field(
                            &mut env,
                            &s_ctx,
                            "userFields",
                            "Lnet/minecraft/util/context/ContextMap;",
                        )?;
                        if !uf.is_null() {
                            let keys = env
                                .call_method(&uf, "keySet", "()Ljava/util/Set;", &[])?
                                .l()?;
                            if !keys.is_null() {
                                let empty = env.call_method(&keys, "isEmpty", "()Z", &[])?.z()?;
                                if !empty {
                                    return Ok(false);
                                }
                            }
                        }
                    }
                }

                let size_x = McDensityVolume::size_x(&mut env, vol)? as usize;
                let size_y = McDensityVolume::size_y(&mut env, vol)? as usize;
                let size_z = McDensityVolume::size_z(&mut env, vol)? as usize;
                let min_x = McDensityVolume::min_x(&mut env, vol)?;
                let min_y = McDensityVolume::min_y(&mut env, vol)?;
                let min_z = McDensityVolume::min_z(&mut env, vol)?;
                let step_x = McDensityVolume::step_x(&mut env, vol)?;
                let step_y = McDensityVolume::step_y(&mut env, vol)?;
                let step_z = McDensityVolume::step_z(&mut env, vol)?;

                let values_obj = McDensityBuffer::values(&mut env, buf)?;
                if values_obj.is_null() {
                    return Ok(false);
                }

                let grid = VolumeGrid::new(
                    Vec3::new(size_x, size_y, size_z),
                    Vec3::new(min_x, min_y, min_z),
                    Vec3::new(step_x, step_y, step_z),
                );
                with_array_critical_mut::<f32, _>(&mut env, &values_obj, |dst| {
                    eval_compiled_dag(&dag, dst, grid);
                })?;

                stats::record_noise();
                Ok(true)
            })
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
