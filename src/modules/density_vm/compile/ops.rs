//! Scalar arithmetic nodes: unary, binary, clamp, and lerp families.

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;

use crate::modules::density_vm::ir::{BinaryOp, DagOp, UnaryOp};

use super::state::DagCompileState;
use super::{DS_DESC, compile_node, get_obj_field};

pub(super) fn compile_unary<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let input_obj = get_obj_field(env, node, "input", DS_DESC)?;
    let Some(src) = compile_node(env, &input_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let (op, param) = match cname.rsplit('$').next().unwrap_or("") {
        "AbsSampler" => (UnaryOp::Abs, 0.0),
        "SquareSampler" => (UnaryOp::Square, 0.0),
        "CubeSampler" => (UnaryOp::Cube, 0.0),
        "SqueezeSampler" => (UnaryOp::Squeeze, 0.0),
        "NegateSampler" => (UnaryOp::Negate, 0.0),
        "SqrtSampler" => (UnaryOp::Sqrt, 0.0),
        "ReciprocalSampler" => (UnaryOp::Reciprocal, 0.0),
        "SignSampler" => (UnaryOp::Sign, 0.0),
        "LogSampler" => (UnaryOp::Log, 0.0),
        "LeakyReLUSampler" => (
            UnaryOp::LeakyRelu,
            env.get_field(node, "negativeFactor", "F")?.f()?,
        ),
        _ => {
            state.unsupported_class = Some(cname.to_owned());
            return Ok(None);
        }
    };
    let y_inv = state.y_inv(src);
    Ok(Some(state.push(DagOp::Unary { op, src, param }, y_inv)))
}

pub(super) fn compile_binary<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let l_obj = get_obj_field(env, node, "left", DS_DESC)?;
    let r_obj = get_obj_field(env, node, "right", DS_DESC)?;
    let (Some(lhs), Some(rhs)) = (
        compile_node(env, &l_obj, state, depth + 1)?,
        compile_node(env, &r_obj, state, depth + 1)?,
    ) else {
        return Ok(None);
    };
    let suffix = cname.rsplit('$').next().unwrap_or("");
    let reg = if suffix == "SubSampler" {
        let rhs_y_inv = state.y_inv(rhs);
        let neg_rhs = state.push(
            DagOp::Unary {
                op: UnaryOp::Negate,
                src: rhs,
                param: 0.0,
            },
            rhs_y_inv,
        );
        let y_inv = state.y_inv(lhs) && rhs_y_inv;
        Some(state.push(
            DagOp::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs: neg_rhs,
            },
            y_inv,
        ))
    } else {
        let op = match suffix {
            "AddSampler" => BinaryOp::Add,
            "MulSampler" => BinaryOp::Mul,
            "MinSampler" => BinaryOp::Min,
            "MaxSampler" => BinaryOp::Max,
            "DivSampler" => BinaryOp::Div,
            _ => {
                state.unsupported_class = Some(cname.to_owned());
                return Ok(None);
            }
        };
        let y_inv = state.y_inv(lhs) && state.y_inv(rhs);
        Some(state.push(DagOp::Binary { op, lhs, rhs }, y_inv))
    };
    Ok(reg)
}

pub(super) fn compile_const_sub<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let c = env.get_field(node, "left", "F")?.f()?;
    let r_obj = get_obj_field(env, node, "right", DS_DESC)?;
    let Some(src) = compile_node(env, &r_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let y_inv = state.y_inv(src);
    let neg = state.push(
        DagOp::Unary {
            op: UnaryOp::Negate,
            src,
            param: 0.0,
        },
        y_inv,
    );
    Ok(Some(state.push(
        DagOp::BinaryConst {
            op: BinaryOp::Add,
            src: neg,
            c,
        },
        y_inv,
    )))
}

pub(super) fn compile_const_div<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let c = env.get_field(node, "left", "F")?.f()?;
    let r_obj = get_obj_field(env, node, "right", DS_DESC)?;
    let Some(rhs) = compile_node(env, &r_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let lhs = state.push(DagOp::Const(c), true);
    let y_inv = state.y_inv(rhs);
    Ok(Some(state.push(
        DagOp::Binary {
            op: BinaryOp::Div,
            lhs,
            rhs,
        },
        y_inv,
    )))
}

pub(super) fn compile_binary_const<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let l_obj = get_obj_field(env, node, "left", DS_DESC)?;
    let c = env.get_field(node, "right", "F")?.f()?;
    let Some(src) = compile_node(env, &l_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let op = match cname.rsplit('$').next().unwrap_or("") {
        "ConstAddSampler" => BinaryOp::Add,
        "ConstMulSampler" => BinaryOp::Mul,
        "ConstMinSampler" => BinaryOp::Min,
        "ConstMaxSampler" => BinaryOp::Max,
        _ => {
            state.unsupported_class = Some(cname.to_owned());
            return Ok(None);
        }
    };
    let y_inv = state.y_inv(src);
    Ok(Some(state.push(DagOp::BinaryConst { op, src, c }, y_inv)))
}

pub(super) fn compile_clamp<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
    let min = env.get_field(node, "min", "F")?.f()?;
    let max = env.get_field(node, "max", "F")?.f()?;
    let Some(src) = compile_node(env, &in_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let y_inv = state.y_inv(src);
    Ok(Some(state.push(DagOp::Clamp { src, min, max }, y_inv)))
}

pub(super) fn compile_lerp<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    match cname.rsplit('$').next().unwrap_or("") {
        "Sampler" => {
            let a_obj = get_obj_field(env, node, "alpha", DS_DESC)?;
            let f_obj = get_obj_field(env, node, "first", DS_DESC)?;
            let s_obj = get_obj_field(env, node, "second", DS_DESC)?;
            let (Some(alpha), Some(first), Some(second)) = (
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &f_obj, state, depth + 1)?,
                compile_node(env, &s_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(alpha) && state.y_inv(first) && state.y_inv(second);
            Ok(Some(state.push(
                DagOp::Lerp {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            )))
        }
        "ConstFirstSampler" => {
            let a_obj = get_obj_field(env, node, "alpha", DS_DESC)?;
            let first = env.get_field(node, "first", "F")?.f()?;
            let s_obj = get_obj_field(env, node, "second", DS_DESC)?;
            let (Some(alpha), Some(second)) = (
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &s_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(alpha) && state.y_inv(second);
            Ok(Some(state.push(
                DagOp::LerpConstFirst {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            )))
        }
        "ConstSecondSampler" => {
            let a_obj = get_obj_field(env, node, "alpha", DS_DESC)?;
            let f_obj = get_obj_field(env, node, "first", DS_DESC)?;
            let second = env.get_field(node, "second", "F")?.f()?;
            let (Some(alpha), Some(first)) = (
                compile_node(env, &a_obj, state, depth + 1)?,
                compile_node(env, &f_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(alpha) && state.y_inv(first);
            Ok(Some(state.push(
                DagOp::LerpConstSecond {
                    alpha,
                    first,
                    second,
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
