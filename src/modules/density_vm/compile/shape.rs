//! Leaf and shape nodes: constant, gradient, interpolated volume, and slices.

use std::sync::Arc;

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JByteArray, JObject};

use crate::modules::density_vm::ir::{DagOp, DistanceMetric, RoundKind, insts_point_evaluable};
use crate::modules::noise::{SimplexPerm, UpscaleAxisSpec};

use super::spline::compile_sub_dag;
use super::state::DagCompileState;
use super::{DS_DESC, compile_node, get_obj_field};

pub(super) fn compile_constant<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
) -> Result<Option<u16>, NativeError> {
    let v = env.get_field(node, "value", "F")?.f()?;
    Ok(Some(state.push(DagOp::Const(v), true)))
}

pub(super) fn compile_gradient_clamped<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
) -> Result<Option<u16>, NativeError> {
    let axis_obj = get_obj_field(env, node, "axis", "Lnet/minecraft/core/Direction$Axis;")?;
    let ord = env.call_method(&axis_obj, "ordinal", "()I", &[])?.i()?;
    let axis = ord as u8; // 0=X, 1=Y, 2=Z
    let from_coord = env.get_field(node, "fromCoordinate", "I")?.i()?;
    let min_coord = env.get_field(node, "minCoordinate", "I")?.i()?;
    let max_coord = env.get_field(node, "maxCoordinate", "I")?.i()?;
    let from_val = env.get_field(node, "fromValue", "F")?.f()?;
    let factor = env.get_field(node, "coordinateFactor", "F")?.f()?;
    let y_inv = axis != 1;
    Ok(Some(state.push(
        DagOp::GradientClamped {
            axis,
            from_coord,
            min_coord,
            max_coord,
            from_val,
            factor,
        },
        y_inv,
    )))
}

pub(super) fn compile_interpolated<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
    let cell_xz = env.get_field(node, "cellSizeXz", "I")?.i()?;
    let cell_y = env.get_field(node, "cellSizeY", "I")?.i()?;
    let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1, state)? else {
        return Ok(None);
    };
    Ok(Some(state.push(
        DagOp::Interpolated {
            sub_dag,
            cell_xz,
            cell_y,
        },
        false,
    )))
}

fn read_upscale_axis<'local>(
    env: &mut JNIEnv<'local>,
    axis: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    label: &str,
) -> Result<Option<UpscaleAxisSpec>, NativeError> {
    if axis.is_null() {
        state.unsupported_class = Some(format!("UpscaleFunction$Axis(null {label})"));
        return Ok(None);
    }
    let mode_obj = get_obj_field(
        env,
        axis,
        "mode",
        "Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/UpscaleFunction$Mode;",
    )?;
    if mode_obj.is_null() {
        state.unsupported_class = Some(format!("UpscaleFunction$Axis(null {label} mode)"));
        return Ok(None);
    }
    let mode = env.call_method(&mode_obj, "ordinal", "()I", &[])?.i()?;
    let cell_size = env.get_field(axis, "cellSize", "I")?.i()?;
    if !(0..=4).contains(&mode) || !(1..=64).contains(&cell_size) {
        state.unsupported_class = Some(format!(
            "UpscaleFunction$Axis({label} mode={mode}, cellSize={cell_size})"
        ));
        return Ok(None);
    }
    Ok(Some(UpscaleAxisSpec { mode, cell_size }))
}

pub(super) fn compile_upscaled<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let input_obj = get_obj_field(env, node, "input", DS_DESC)?;
    let axes = if cname.ends_with("NearestNeighborSampler") {
        let x = env.get_field(node, "cellSizeX", "I")?.i()?;
        let y = env.get_field(node, "cellSizeY", "I")?.i()?;
        let z = env.get_field(node, "cellSizeZ", "I")?.i()?;
        if [x, y, z].iter().any(|size| !(1..=64).contains(size)) {
            state.unsupported_class = Some(format!(
                "UpscaleFunction$NearestNeighborSampler(cellSize={x}/{y}/{z})"
            ));
            return Ok(None);
        }
        [
            UpscaleAxisSpec {
                mode: 0,
                cell_size: x,
            },
            UpscaleAxisSpec {
                mode: 0,
                cell_size: y,
            },
            UpscaleAxisSpec {
                mode: 0,
                cell_size: z,
            },
        ]
    } else {
        let axis_desc =
            "Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/UpscaleFunction$Axis;";
        let x_obj = get_obj_field(env, node, "x", axis_desc)?;
        let y_obj = get_obj_field(env, node, "y", axis_desc)?;
        let z_obj = get_obj_field(env, node, "z", axis_desc)?;
        let Some(x) = read_upscale_axis(env, &x_obj, state, "x")? else {
            return Ok(None);
        };
        let Some(y) = read_upscale_axis(env, &y_obj, state, "y")? else {
            return Ok(None);
        };
        let Some(z) = read_upscale_axis(env, &z_obj, state, "z")? else {
            return Ok(None);
        };
        [x, y, z]
    };
    let Some(sub_dag) = compile_sub_dag(env, &input_obj, depth + 1, state)? else {
        return Ok(None);
    };
    Ok(Some(state.push(DagOp::Upscaled { sub_dag, axes }, false)))
}

pub(super) fn compile_slice<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    match cname.rsplit('$').next().unwrap_or("") {
        "XzSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let x = env.get_field(node, "x", "I")?.i()?;
            let z = env.get_field(node, "z", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1, state)? else {
                return Ok(None);
            };
            let y_inv = sub_dag.insts[sub_dag.root as usize].y_invariant;
            Ok(Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: Some(x),
                    fixed_y: None,
                    fixed_z: Some(z),
                },
                y_inv,
            )))
        }
        "YSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let y = env.get_field(node, "y", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1, state)? else {
                return Ok(None);
            };
            Ok(Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: None,
                    fixed_y: Some(y),
                    fixed_z: None,
                },
                true,
            )))
        }
        "XSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let x = env.get_field(node, "x", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1, state)? else {
                return Ok(None);
            };
            let y_inv = sub_dag.insts[sub_dag.root as usize].y_invariant;
            Ok(Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: Some(x),
                    fixed_y: None,
                    fixed_z: None,
                },
                y_inv,
            )))
        }
        "ZSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let z = env.get_field(node, "z", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1, state)? else {
                return Ok(None);
            };
            let y_inv = sub_dag.insts[sub_dag.root as usize].y_invariant;
            Ok(Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: None,
                    fixed_y: None,
                    fixed_z: Some(z),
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

pub(super) fn compile_distance_to_point<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
) -> Result<Option<u16>, NativeError> {
    let x = env.get_field(node, "x", "I")?.i()?;
    let y = env.get_field(node, "y", "I")?.i()?;
    let z = env.get_field(node, "z", "I")?.i()?;
    let metric_obj = get_obj_field(
        env,
        node,
        "metric",
        "Lnet/minecraft/world/level/levelgen/densityfunction/DistanceMetric;",
    )?;
    if metric_obj.is_null() {
        state.unsupported_class = Some("DistanceToPointFunction$Sampler(null metric)".to_owned());
        return Ok(None);
    }
    let ordinal = env.call_method(&metric_obj, "ordinal", "()I", &[])?.i()?;
    let metric = match ordinal {
        0 => DistanceMetric::Euclidean,
        1 => DistanceMetric::EuclideanSquared,
        2 => DistanceMetric::Manhattan,
        3 => DistanceMetric::Chebyshev,
        _ => {
            state.unsupported_class =
                Some(format!("DistanceToPointFunction$Sampler(metric={ordinal})"));
            return Ok(None);
        }
    };
    Ok(Some(
        state.push(DagOp::DistanceToPoint { x, y, z, metric }, false),
    ))
}

pub(super) fn compile_round<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    cname: &str,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let type_obj = get_obj_field(
        env,
        node,
        "type",
        "Lnet/minecraft/world/level/levelgen/densityfunction/op/RoundFunction$Type;",
    )?;
    if type_obj.is_null() {
        state.unsupported_class = Some("RoundFunction$Sampler(null type)".to_owned());
        return Ok(None);
    }
    let ordinal = env.call_method(&type_obj, "ordinal", "()I", &[])?.i()?;
    let kind = match ordinal {
        0 => RoundKind::Floor,
        1 => RoundKind::Round,
        2 => RoundKind::Ceil,
        3 => RoundKind::Truncate,
        _ => {
            state.unsupported_class = Some(format!("RoundFunction$Sampler(type={ordinal})"));
            return Ok(None);
        }
    };
    let input_obj = get_obj_field(env, node, "input", DS_DESC)?;
    let Some(input) = compile_node(env, &input_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let multiple = if cname.rsplit('$').next() == Some("IntegerMultipleSampler") {
        state.push(DagOp::Const(1.0), true)
    } else {
        let multiple_obj = get_obj_field(env, node, "multiple", DS_DESC)?;
        let Some(multiple) = compile_node(env, &multiple_obj, state, depth + 1)? else {
            return Ok(None);
        };
        multiple
    };
    let y_inv = state.y_inv(input) && state.y_inv(multiple);
    Ok(Some(state.push(
        DagOp::Round {
            kind,
            input,
            multiple,
        },
        y_inv,
    )))
}

pub(super) fn compile_find_top_surface<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let density_obj = get_obj_field(env, node, "density", DS_DESC)?;
    let upper_obj = get_obj_field(env, node, "upperBound", DS_DESC)?;
    let lower_bound = env.get_field(node, "lowerBound", "I")?.i()?;
    let cell_height = env.get_field(node, "cellHeight", "I")?.i()?;
    let Some(upper) = compile_node(env, &upper_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let Some(density) = compile_sub_dag(env, &density_obj, depth + 1, state)? else {
        return Ok(None);
    };
    if !insts_point_evaluable(&density.insts) {
        state.unsupported_class =
            Some("FindTopSurfaceFunction$Sampler(interpolated density)".to_owned());
        return Ok(None);
    }
    let y_invariant = state.y_inv(upper);
    if !y_invariant {
        state.requires_single_y = true;
    }
    Ok(Some(state.push(
        DagOp::FindTopSurface {
            density,
            upper,
            lower_bound,
            cell_height,
        },
        y_invariant,
    )))
}

pub(super) fn compile_end_island<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
) -> Result<Option<u16>, NativeError> {
    let noise_obj = get_obj_field(
        env,
        node,
        "islandNoise",
        "Lnet/minecraft/world/level/levelgen/synth/SimplexNoise;",
    )?;
    if noise_obj.is_null() {
        state.unsupported_class = Some("EndIslandFunction$Sampler(null noise)".to_owned());
        return Ok(None);
    }
    let perms_obj = get_obj_field(env, &noise_obj, "perms", "[B")?;
    if perms_obj.is_null() {
        state.unsupported_class = Some("EndIslandFunction$Sampler(null perms)".to_owned());
        return Ok(None);
    }
    let perms_arr = JByteArray::from(perms_obj);
    if env.get_array_length(&perms_arr)? != 256 {
        state.unsupported_class = Some("EndIslandFunction$Sampler(perms length)".to_owned());
        return Ok(None);
    }
    let mut signed = [0i8; 256];
    env.get_byte_array_region(&perms_arr, 0, &mut signed)?;
    let mut perms = [0u8; 256];
    for (dst, src) in perms.iter_mut().zip(signed) {
        *dst = src as u8;
    }
    let offset_x = env.get_field(&noise_obj, "offsetX", "D")?.d()?;
    let offset_y = env.get_field(&noise_obj, "offsetY", "D")?.d()?;
    Ok(Some(state.push(
        DagOp::EndIsland {
            noise: Arc::new(SimplexPerm::new(perms, offset_x, offset_y)),
        },
        true,
    )))
}
