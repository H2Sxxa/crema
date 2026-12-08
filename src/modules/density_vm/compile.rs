//! Zero-`unsafe` one-time reflective compiler from MC 26.3 Java `DensitySampler`
//! DAGs into [`CompiledDag`] with a `GlobalRef` process-lifetime cache.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{GlobalRef, JFloatArray, JObject, JObjectArray, JString};

use crate::bindings::jdk::{JavaSystem, JavaUtilList};
use crate::modules::noise::extract_any_noise_layers;

use super::ir::{BinaryOp, CompiledDag, CompiledSpline, DagInst, DagOp, UnaryOp};


struct DagCompileState<'a> {
    insts: Vec<DagInst>,
    seen: Vec<(i32, JObject<'a>, u16)>,
    has_blend_density: bool,
    unsupported_class: Option<String>,
}

impl<'a> DagCompileState<'a> {
    fn new() -> Self {
        Self {
            insts: Vec::with_capacity(64),
            seen: Vec::with_capacity(64),
            has_blend_density: false,
            unsupported_class: None,
        }
    }

    fn push(&mut self, op: DagOp, y_invariant: bool) -> u16 {
        let idx = self.insts.len() as u16;
        self.insts.push(DagInst { op, y_invariant });
        idx
    }

    fn y_inv(&self, reg: u16) -> bool {
        self.insts[reg as usize].y_invariant
    }
}

fn jclass_name(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<String, NativeError> {
    let cls = env.get_object_class(obj)?;
    let name_obj = env
        .call_method(&cls, "getName", "()Ljava/lang/String;", &[])?
        .l()?;
    let jstr = JString::from(name_obj);
    let s = env.get_string(&jstr)?;
    Ok(s.to_string_lossy().into_owned())
}

pub(super) fn get_obj_field<'local>(
    env: &mut JNIEnv<'local>,
    obj: &JObject<'_>,
    name: &str,
    desc: &str,
) -> Result<JObject<'local>, NativeError> {
    Ok(env.get_field(obj, name, desc)?.l()?)
}

fn compile_spline_node<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<CompiledSpline>, NativeError> {
    if node.is_null() || depth > 48 {
        return Ok(None);
    }
    let cname = jclass_name(env, node)?;
    if cname == "net.minecraft.util.CubicSpline$Constant" {
        let v = env.get_field(node, "value", "F")?.f()?;
        return Ok(Some(CompiledSpline::Constant(v)));
    }
    if cname == "net.minecraft.util.CubicSpline$Multipoint" {
        let coord_obj = get_obj_field(env, node, "coordinate", "Lnet/minecraft/util/BoundedFloatFunction;")?;
        let coord_sampler = get_obj_field(
            env,
            &coord_obj,
            "sampler",
            "Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;",
        )?;
        let Some(coord_reg) = compile_node(env, &coord_sampler, state, depth + 1)? else {
            return Ok(None);
        };

        let locs_obj = get_obj_field(env, node, "locations", "[F")?;
        let locs_arr = JFloatArray::from(locs_obj);
        let len = env.get_array_length(&locs_arr)? as usize;
        let mut locations = vec![0.0f32; len];
        env.get_float_array_region(&locs_arr, 0, &mut locations)?;

        let derivs_obj = get_obj_field(env, node, "derivatives", "[F")?;
        let derivs_arr = JFloatArray::from(derivs_obj);
        let dlen = env.get_array_length(&derivs_arr)? as usize;
        let mut derivatives = vec![0.0f32; dlen];
        env.get_float_array_region(&derivs_arr, 0, &mut derivatives)?;

        let vals_list = get_obj_field(env, node, "values", "Ljava/util/List;")?;
        let vlen = JavaUtilList::size(env, &vals_list)? as usize;
        let mut values = Vec::with_capacity(vlen);
        for i in 0..vlen {
            let child = JavaUtilList::get(env, &vals_list, i as i32)?;
            let Some(cs) = compile_spline_node(env, &child, state, depth + 1)? else {
                return Ok(None);
            };
            values.push(cs);
        }
        return Ok(Some(CompiledSpline::Multipoint {
            coord_reg,
            locations,
            values,
            derivatives,
        }));
    }
    state.unsupported_class = Some(cname);
    Ok(None)
}

fn compile_sub_dag<'local>(
    env: &mut JNIEnv<'local>,
    sampler: &JObject<'local>,
    depth: usize,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    let mut sub = DagCompileState::new();
    let Some(root) = compile_node(env, sampler, &mut sub, depth + 1)? else {
        return Ok(None);
    };
    let hoisted_2d_count = sub.insts.iter().filter(|i| i.y_invariant).count();
    let interp_count = sub
        .insts
        .iter()
        .filter(|i| matches!(i.op, DagOp::Interpolated { .. }))
        .count();
    let jit_kernels = super::jit::compile_dag_kernels(&sub.insts, root);
    Ok(Some(Arc::new(CompiledDag {
        insts: sub.insts,
        root,
        has_blend_density: sub.has_blend_density,
        hoisted_2d_count,
        interp_count,
        jit_kernels,
    })))
}

pub(super) const DS_DESC: &str = "Lnet/minecraft/world/level/levelgen/densityfunction/DensitySampler;";
const NOISE_DESC: &str = "Lnet/minecraft/world/level/levelgen/synth/Noise;";

fn compile_node<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    if node.is_null() || depth > 96 || state.insts.len() >= 1024 {
        return Ok(None);
    }

    // CSE: reuse SSA register if we already compiled this exact Java object.
    let id_hash = JavaSystem::identity_hash_code(env, node)?;
    for (h, existing, reg) in &state.seen {
        if *h == id_hash && env.is_same_object(existing, node).unwrap_or(false) {
            return Ok(Some(*reg));
        }
    }

    let cname = jclass_name(env, node)?;
    let reg_opt: Option<u16> = match cname.as_str() {
        "net.minecraft.world.level.levelgen.densityfunction.CachingDensitySampler" => {
            let inner = get_obj_field(env, node, "input", DS_DESC)?;
            return compile_node(env, &inner, state, depth + 1);
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.BlendDensityFunction$Sampler" => {
            state.has_blend_density = true;
            let inner = get_obj_field(env, node, "input", DS_DESC)?;
            return compile_node(env, &inner, state, depth + 1);
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.ConstantFunction$Sampler" => {
            let v = env.get_field(node, "value", "F")?.f()?;
            Some(state.push(DagOp::Const(v), true))
        }
        "net.minecraft.world.level.levelgen.densityfunction.generator.GradientFunction$ClampedSampler" => {
            let axis_obj = get_obj_field(env, node, "axis", "Lnet/minecraft/core/Direction$Axis;")?;
            let ord = env.call_method(&axis_obj, "ordinal", "()I", &[])?.i()?;
            let axis = ord as u8; // 0=X, 1=Y, 2=Z
            let from_coord = env.get_field(node, "fromCoordinate", "I")?.i()?;
            let min_coord = env.get_field(node, "minCoordinate", "I")?.i()?;
            let max_coord = env.get_field(node, "maxCoordinate", "I")?.i()?;
            let from_val = env.get_field(node, "fromValue", "F")?.f()?;
            let factor = env.get_field(node, "coordinateFactor", "F")?.f()?;
            let y_inv = axis != 1;
            Some(state.push(
                DagOp::GradientClamped {
                    axis,
                    from_coord,
                    min_coord,
                    max_coord,
                    from_val,
                    factor,
                },
                y_inv,
            ))
        }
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
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXzSampler" => {
            let sx_obj = get_obj_field(env, node, "shiftX", DS_DESC)?;
            let sz_obj = get_obj_field(env, node, "shiftZ", DS_DESC)?;
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let (Some(shift_x), Some(shift_z), Some(layers)) = (
                compile_node(env, &sx_obj, state, depth + 1)?,
                compile_node(env, &sz_obj, state, depth + 1)?,
                extract_any_noise_layers(env, &noise_obj)?,
            ) else {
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
        "net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction$ShiftedXyzSampler" => {
            let sx_obj = get_obj_field(env, node, "shiftX", DS_DESC)?;
            let sy_obj = get_obj_field(env, node, "shiftY", DS_DESC)?;
            let sz_obj = get_obj_field(env, node, "shiftZ", DS_DESC)?;
            let noise_obj = get_obj_field(env, node, "noise", NOISE_DESC)?;
            let xz_scale = env.get_field(node, "xzScale", "D")?.d()?;
            let y_scale = env.get_field(node, "yScale", "D")?.d()?;
            let (Some(shift_x), Some(shift_y), Some(shift_z), Some(layers)) = (
                compile_node(env, &sx_obj, state, depth + 1)?,
                compile_node(env, &sy_obj, state, depth + 1)?,
                compile_node(env, &sz_obj, state, depth + 1)?,
                extract_any_noise_layers(env, &noise_obj)?,
            ) else {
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
        // Unary samplers
        "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$AbsSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SquareSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$CubeSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SqueezeSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$NegateSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SqrtSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$ReciprocalSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$SignSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$LogSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction$LeakyReLUSampler" => {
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
                _ => return Ok(None),
            };
            let y_inv = state.y_inv(src);
            Some(state.push(DagOp::Unary { op, src, param }, y_inv))
        }
        // Binary (two samplers)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$AddSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$SubSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MulSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MinSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MaxSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$DivSampler" => {
            let l_obj = get_obj_field(env, node, "left", DS_DESC)?;
            let r_obj = get_obj_field(env, node, "right", DS_DESC)?;
            let (Some(lhs), Some(rhs)) = (
                compile_node(env, &l_obj, state, depth + 1)?,
                compile_node(env, &r_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let suffix = cname.rsplit('$').next().unwrap_or("");
            if suffix == "SubSampler" {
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
                    _ => return Ok(None),
                };
                let y_inv = state.y_inv(lhs) && state.y_inv(rhs);
                Some(state.push(DagOp::Binary { op, lhs, rhs }, y_inv))
            }
        }
        // Binary (sampler - const float, or const float - sampler)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstSubSampler" => {
            if let Ok(l_obj) = get_obj_field(env, node, "left", DS_DESC) {
                let c = env.get_field(node, "right", "F")?.f()?;
                let Some(src) = compile_node(env, &l_obj, state, depth + 1)? else {
                    return Ok(None);
                };
                let y_inv = state.y_inv(src);
                Some(state.push(
                    DagOp::BinaryConst {
                        op: BinaryOp::Add,
                        src,
                        c: -c,
                    },
                    y_inv,
                ))
            } else {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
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
                Some(state.push(
                    DagOp::BinaryConst {
                        op: BinaryOp::Add,
                        src: neg,
                        c,
                    },
                    y_inv,
                ))
            }
        }
        // Binary (sampler + const float)
        "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstAddSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMulSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMinSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstMaxSampler"
        | "net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$ConstDivSampler" => {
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
                "ConstDivSampler" => BinaryOp::Div,
                _ => return Ok(None),
            };
            let y_inv = state.y_inv(src);
            Some(state.push(DagOp::BinaryConst { op, src, c }, y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.ClampFunction$Sampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let min = env.get_field(node, "min", "F")?.f()?;
            let max = env.get_field(node, "max", "F")?.f()?;
            let Some(src) = compile_node(env, &in_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(src);
            Some(state.push(DagOp::Clamp { src, min, max }, y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$Sampler" => {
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
            Some(state.push(
                DagOp::Lerp {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$ConstFirstSampler" => {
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
            Some(state.push(
                DagOp::LerpConstFirst {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction$ConstSecondSampler" => {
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
            Some(state.push(
                DagOp::LerpConstSecond {
                    alpha,
                    first,
                    second,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction$Sampler" => {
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
            Some(state.push(
                DagOp::RangeChoice {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction$ConstSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let min_inc = env.get_field(node, "minInclusive", "F")?.f()?;
            let max_exc = env.get_field(node, "maxExclusive", "F")?.f()?;
            let in_range = env.get_field(node, "whenInRange", "F")?.f()?;
            let out_range = env.get_field(node, "whenOutOfRange", "F")?.f()?;
            let Some(input) = compile_node(env, &in_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(input);
            Some(state.push(
                DagOp::RangeChoiceConst {
                    input,
                    min_inc,
                    max_exc,
                    in_range,
                    out_range,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.IntervalSelectFunction$SingleThresholdSampler" => {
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
            Some(state.push(
                DagOp::SingleThreshold {
                    input,
                    threshold,
                    if_below,
                    if_above,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.IntervalSelectFunction$Sampler" => {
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
            Some(state.push(
                DagOp::IntervalSelect {
                    input,
                    thresholds,
                    samplers,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.PowFunction$Sampler" => {
            let b_obj = get_obj_field(env, node, "base", DS_DESC)?;
            let e_obj = get_obj_field(env, node, "exponent", DS_DESC)?;
            let (Some(lhs), Some(rhs)) = (
                compile_node(env, &b_obj, state, depth + 1)?,
                compile_node(env, &e_obj, state, depth + 1)?,
            ) else {
                return Ok(None);
            };
            let y_inv = state.y_inv(lhs) && state.y_inv(rhs);
            Some(state.push(
                DagOp::Binary {
                    op: BinaryOp::Pow,
                    lhs,
                    rhs,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.PowFunction$ConstBaseSampler" => {
            let base = env.get_field(node, "base", "D")?.d()?;
            let e_obj = get_obj_field(env, node, "exponent", DS_DESC)?;
            let Some(exp) = compile_node(env, &e_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(exp);
            Some(state.push(DagOp::PowConstBase { base, exp }, y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.PowFunction$ConstExponentSampler" => {
            let b_obj = get_obj_field(env, node, "base", DS_DESC)?;
            let exp = env.get_field(node, "exponent", "D")?.d()?;
            let Some(base) = compile_node(env, &b_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = state.y_inv(base);
            Some(state.push(DagOp::PowConstExp { base, exp }, y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SplineFunction$Sampler" => {
            let sp_obj = get_obj_field(env, node, "sampler", "Lnet/minecraft/util/BoundedFloatFunction;")?;
            let Some(compiled_sp) = compile_spline_node(env, &sp_obj, state, depth + 1)? else {
                return Ok(None);
            };
            let y_inv_flags: Vec<bool> = state.insts.iter().map(|i| i.y_invariant).collect();
            let y_inv = compiled_sp.is_y_invariant(&y_inv_flags);
            Some(state.push(DagOp::Spline(compiled_sp), y_inv))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.InterpolatedFunction$Sampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let cell_xz = env.get_field(node, "cellSizeXz", "I")?.i()?;
            let cell_y = env.get_field(node, "cellSizeY", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            if sub_dag.has_blend_density {
                state.has_blend_density = true;
            }
            Some(state.push(
                DagOp::Interpolated {
                    sub_dag,
                    cell_xz,
                    cell_y,
                },
                false,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$XzSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let x = env.get_field(node, "x", "I")?.i()?;
            let z = env.get_field(node, "z", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = sub_dag.insts[sub_dag.root as usize].y_invariant;
            Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: Some(x),
                    fixed_y: None,
                    fixed_z: Some(z),
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$YSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let y = env.get_field(node, "y", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: None,
                    fixed_y: Some(y),
                    fixed_z: None,
                },
                true,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$XSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let x = env.get_field(node, "x", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = sub_dag.insts[sub_dag.root as usize].y_invariant;
            Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: Some(x),
                    fixed_y: None,
                    fixed_z: None,
                },
                y_inv,
            ))
        }
        "net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction$ZSampler" => {
            let in_obj = get_obj_field(env, node, "input", DS_DESC)?;
            let z = env.get_field(node, "z", "I")?.i()?;
            let Some(sub_dag) = compile_sub_dag(env, &in_obj, depth + 1)? else {
                return Ok(None);
            };
            let y_inv = sub_dag.insts[sub_dag.root as usize].y_invariant;
            Some(state.push(
                DagOp::Slice {
                    sub_dag,
                    fixed_x: None,
                    fixed_y: None,
                    fixed_z: Some(z),
                },
                y_inv,
            ))
        }
        _ => {
            state.unsupported_class = Some(cname);
            None
        }
    };

    if let Some(reg) = reg_opt {
        let local_ref = env.new_local_ref(node)?;
        state.seen.push((id_hash, local_ref, reg));
    }
    Ok(reg_opt)
}

// ---------------------------------------------------------------------------
// GlobalRef Compiled-DAG Cache + MC 26.3 Mixin Entrypoint
// ---------------------------------------------------------------------------

struct CachedDag {
    id_hash: i32,
    sampler_ref: GlobalRef,
    dag: Option<Arc<CompiledDag>>,
}

static DAG_CACHE: OnceLock<RwLock<Vec<CachedDag>>> = OnceLock::new();
static COMPILED_LOG_COUNT: AtomicUsize = AtomicUsize::new(0);

fn dag_cache() -> &'static RwLock<Vec<CachedDag>> {
    DAG_CACHE.get_or_init(|| RwLock::new(Vec::with_capacity(64)))
}

/// Fast lock-read lookup by `identityHashCode` for 0-JNI Panama FFM dispatch.
///
/// Returns:
/// - `>= 0`: cached DAG slot index (ready for 0-JNI `eval_density_dag_raw`, no blend check needed)
/// - `-1`: cache miss (caller should invoke one-time `register_density_dag_object`)
/// - `-2`: cached unsupported DAG (skip cleanly, 0 JNI)
/// - `-3`: cached DAG with `BlendDensityFunction` (fall back to `eval_bound_density_dag_object`)
pub(super) fn lookup_dag_slot_by_hash(id_hash: i32) -> i32 {
    let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
    for (idx, entry) in cache.iter().enumerate() {
        if entry.id_hash == id_hash {
            return match &entry.dag {
                Some(dag) if dag.has_blend_density => -3,
                Some(_) => idx as i32,
                None => -2,
            };
        }
    }
    -1
}

/// Fetches a compiled DAG by its slot index returned by [`lookup_dag_slot_by_hash`].
pub(super) fn get_dag_by_slot(slot: i32) -> Option<Arc<CompiledDag>> {
    if slot < 0 {
        return None;
    }
    let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
    cache.get(slot as usize).and_then(|e| e.dag.clone())
}

pub(super) fn get_or_compile_dag<'a>(
    env: &mut JNIEnv<'a>,
    sampler: &JObject<'a>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    let id_hash = JavaSystem::identity_hash_code(env, sampler)?;
    // Clone matching `GlobalRef` handles (`Arc` refcount bump, zero JNI) and release
    // `DAG_CACHE` before calling `env.is_same_object`, so no JNI call ever blocks on a
    // JVM safepoint while holding `DAG_CACHE`.
    let candidates: Vec<(GlobalRef, Option<Arc<CompiledDag>>)> = {
        let cache = dag_cache().read().unwrap_or_else(|e| e.into_inner());
        cache
            .iter()
            .filter(|entry| entry.id_hash == id_hash)
            .map(|entry| (entry.sampler_ref.clone(), entry.dag.clone()))
            .collect()
    };
    for (sampler_ref, dag) in candidates {
        if env
            .is_same_object(sampler_ref.as_obj(), sampler)
            .unwrap_or(false)
        {
            return Ok(dag);
        }
    }

    let mut state = DagCompileState::new();
    let compiled = match compile_node(env, sampler, &mut state, 0)? {
        Some(root) if state.insts.len() >= 2 => {
            let hoisted_2d_count = state.insts.iter().filter(|i| i.y_invariant).count();
            let interp_count = state
                .insts
                .iter()
                .filter(|i| matches!(i.op, DagOp::Interpolated { .. }))
                .count();
            let jit_kernels = super::jit::compile_dag_kernels(&state.insts, root);
            let n = COMPILED_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
            if n < 8 {
                eprintln!(
                    "[crema] compiled DensitySampler DAG #{}: {} ops ({} 2D-hoisted, {} interpolated, {} x64-JIT kernels)",
                    n + 1,
                    state.insts.len(),
                    hoisted_2d_count,
                    interp_count,
                    jit_kernels.len(),
                );
            }
            Some(Arc::new(CompiledDag {
                insts: state.insts,
                root,
                has_blend_density: state.has_blend_density,
                hoisted_2d_count,
                interp_count,
                jit_kernels,
            }))
        }
        _ => {
            if let Some(ref unsup) = state.unsupported_class {
                let n = COMPILED_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
                if n < 8 {
                    eprintln!("[crema] DensitySampler DAG fallback (unsupported node: {unsup})");
                }
            }
            None
        }
    };

    if let Ok(sampler_ref) = env.new_global_ref(sampler) {
        let evicted = {
            let mut cache = dag_cache().write().unwrap_or_else(|e| e.into_inner());
            let evicted = if cache.len() >= 128 {
                Some(cache.remove(0))
            } else {
                None
            };
            cache.push(CachedDag {
                id_hash,
                sampler_ref,
                dag: compiled.clone(),
            });
            evicted
        };
        // Drop any evicted `GlobalRef` (which calls JNI `DeleteGlobalRef`) strictly
        // outside `DAG_CACHE` to prevent safepoint deadlocks with FFM `critical(true)` readers.
        drop(evicted);
    }
    Ok(compiled)
}
