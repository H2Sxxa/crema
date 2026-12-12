//! Noise-backed density nodes: plain, XZ-shifted, and XYZ-shifted samplers.

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;

use crate::modules::density_vm::ir::DagOp;
use crate::modules::noise::extract_any_noise_layers;

use super::state::DagCompileState;
use super::{DS_DESC, NOISE_DESC, compile_node, get_obj_field};

pub(super) fn compile_noise_node<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let reg = match cname {
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$Sampler" => {
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let Some(layers) = extract_any_noise_layers(env, &noise_obj)? else {
                state.unsupported_class = Some(format!("{cname}(noise)"));
                return Ok(None);
            };
            let y_inv = y_scale == 0.0;
            Some(state.push(
                DagOp::Noise {
                    layers,
                    xz_scale,
                    y_scale,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXzSampler" =>
        {
            let sx_obj = get_obj_field(env, node, "shiftX", DS_DESC)?;
            let sz_obj = get_obj_field(env, node, "shiftZ", DS_DESC)?;
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let Some(layers) = extract_any_noise_layers(env, &noise_obj)? else {
                state.unsupported_class = Some(format!("{cname}(noise)"));
                return Ok(None);
            };
            let Some(shift_x) = compile_node(env, &sx_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let Some(shift_z) = compile_node(env, &sz_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = y_scale == 0.0 && state.y_inv(shift_x) && state.y_inv(shift_z);
            Some(state.push(
                DagOp::ShiftedXzNoise {
                    shift_x,
                    shift_z,
                    layers,
                    xz_scale,
                    y_scale,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXyzSampler" =>
        {
            let sx_obj = get_obj_field(env, node, "shiftX", DS_DESC)?;
            let sy_obj = get_obj_field(env, node, "shiftY", DS_DESC)?;
            let sz_obj = get_obj_field(env, node, "shiftZ", DS_DESC)?;
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let Some(layers) = extract_any_noise_layers(env, &noise_obj)? else {
                state.unsupported_class = Some(format!("{cname}(noise)"));
                return Ok(None);
            };
            let Some(shift_x) = compile_node(env, &sx_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let Some(shift_y) = compile_node(env, &sy_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let Some(shift_z) = compile_node(env, &sz_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = y_scale == 0.0
                && state.y_inv(shift_x)
                && state.y_inv(shift_y)
                && state.y_inv(shift_z);
            Some(state.push(
                DagOp::ShiftedXyzNoise {
                    shift_x,
                    shift_y,
                    shift_z,
                    layers,
                    xz_scale,
                    y_scale,
                },
                y_inv,
            ))
        }
        _ => {
            state.unsupported_class = Some(cname.to_owned());
            return Ok(None);
        }
    };
    Ok(reg)
}

pub(super) fn compile_shift_b<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
) -> Result<Option<u16>, NativeError> {
    let noise_obj = get_obj_field(env, node, "val$noise", NOISE_DESC)?;
    let Some(layers) = extract_any_noise_layers(env, &noise_obj)? else {
        state.unsupported_class = Some("ShiftNoiseFunction$ShiftB$1(noise)".to_owned());
        return Ok(None);
    };
    Ok(Some(state.push(DagOp::ShiftBNoise { layers }, true)))
}
