//! Range/interval selection and power nodes.

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JFloatArray, JObject, JObjectArray};

use crate::modules::density_vm::ir::{BinaryOp, DagOp};

use super::state::DagCompileState;
use super::{DS_DESC, compile_node, get_obj_field};

pub(super) fn compile_range_choice<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    match cname.rsplit('$').next().unwrap_or("") {
        "Sampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let min_inc = env.get_field(node, "minInclusive", "F")?.f()?;
            let max_exc = env.get_field(node, "maxExclusive", "F")?.f()?;
            let a_obj = get_obj_field(env, node, "whenInRange", DS_DESC)?;
            let b_obj = get_obj_field(env, node, "whenOutOfRange", DS_DESC)?;
            let (Some(input), Some(in_range), Some(out_range)) = (
                compile_node(env, &in_obj, state, depth + 1)?,
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &b_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(input) && state.y_inv(in_range) && state.y_inv(out_range);
            Ok(Some(state.push(
                DagOp::RangeChoice {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                },
                y_inv,
            )))
        }
        "ConstSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let min_inc = env.get_field(node, "minInclusive", "F")?.f()?;
            let max_exc = env.get_field(node, "maxExclusive", "F")?.f()?;
            let in_range = env.get_field(node, "whenInRange", "F")?.f()?;
            let out_range = env.get_field(node, "whenOutOfRange", "F")?.f()?;
            let Some(input) = compile_node(env, &in_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(input);
            Ok(Some(state.push(
                DagOp::RangeChoiceConst {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                },
                y_inv,
            )))
        }
        _ => {
            state.unsupported_class = Some(cname.to_owned());
            Ok(None)
        }
    }
}

pub(super) fn compile_single_threshold<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
    let threshold = env.get_field(node, "threshold", "F")?.f()?;
    let a_obj = get_obj_field(env, node, "ifBelow", DS_DESC)?;
    let b_obj = get_obj_field(env, node, "ifAbove", DS_DESC)?;
    let (Some(input), Some(if_below), Some(if_above)) = (
        compile_node(env, &in_obj, state, depth + 1)?,
        compile_node(env, &a_obj, state, depth + 1)?,
        compile_node(env, &b_obj, state, depth + 1)?,
    ) else {
        return Ok(None);
    };
    let y_inv = state.y_inv(input) && state.y_inv(if_below) && state.y_inv(if_above);
    Ok(Some(state.push(
        DagOp::SingleThreshold {
            input,
            threshold,
            if_below,
            if_above,
        },
        y_inv,
    )))
}

pub(super) fn compile_interval_select<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
    let Some(input) = compile_node(env, &in_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let th_obj = get_obj_field(env, node, "thresholds", "[F")?;
    let th_arr = JFloatArray::from(th_obj);
    let tlen = env.get_array_length(&th_arr)? as usize;
    let mut thresholds = vec![0.0f32; tlen];
    env.get_float_array_region(&th_arr, 0, &mut thresholds)?;

    let s_obj = get_obj_field(
        env,
        node,
        "samplers",
        "[Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;",
    )?;
    let s_arr = JObjectArray::from(s_obj);
    let slen = env.get_array_length(&s_arr)? as usize;
    let mut samplers = Vec::with_capacity(slen);
    let mut y_inv = state.y_inv(input);
    for i in 0..slen {
        let child = env.get_object_array_element(&s_arr, i as i32)?;
        let Some(reg) = compile_node(env, &child, state, depth + 1)? else {
            return Ok(None);
        };
        y_inv &= state.y_inv(reg);
        samplers.push(reg);
    }
    Ok(Some(state.push(
        DagOp::IntervalSelect {
            input,
            thresholds,
            samplers,
        },
        y_inv,
    )))
}

pub(super) fn compile_pow<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    match cname.rsplit('$').next().unwrap_or("") {
        "Sampler" => {
            let b_obj = get_obj_field(env, node, "base", DS_DESC)?;
            let e_obj = get_obj_field(env, node, "exponent", DS_DESC)?;
            let (Some(lhs), Some(rhs)) = (
                compile_node(env, &b_obj, state, depth + 1)?,
                compile_node(env, &e_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(lhs) && state.y_inv(rhs);
            Ok(Some(state.push(
                DagOp::Binary {
                    op: BinaryOp::Pow,
                    lhs,
                    rhs,
                },
                y_inv,
            )))
        }
        "ConstBaseSampler" => {
            let base = env.get_field(node, "base", "D")?.d()?;
            let e_obj = get_obj_field(env, node, "exponent", DS_DESC)?;
            let Some(exp) = compile_node(env, &e_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(exp);
            Ok(Some(state.push(DagOp::PowConstBase { base, exp }, y_inv)))
        }
        "ConstExponentSampler" => {
            let b_obj = get_obj_field(env, node, "base", DS_DESC)?;
            let exp = env.get_field(node, "exponent", "D")?.d()?;
            let Some(base) = compile_node(env, &b_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(base);
            Ok(Some(state.push(DagOp::PowConstExp { base, exp }, y_inv)))
        }
        _ => {
            state.unsupported_class = Some(cname.to_owned());
            Ok(None)
        }
    }
}
