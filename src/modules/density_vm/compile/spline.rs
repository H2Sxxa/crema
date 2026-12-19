//! Cubic-spline and nested sub-DAG compilation.

use std::sync::Arc;

use mocha_jvm::NativeError;
use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JFloatArray, JObject};

use crate::bindings::jdk::JavaUtilList;
use crate::modules::density_vm::ir::{CompiledDag, CompiledSpline, DagOp};

use super::state::DagCompileState;
use super::{compile_node, get_obj_field, jclass_name};

pub(super) fn compile_spline_node<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<CompiledSpline>, NativeError> {
    if node.is_null() {
        state.unsupported_class = Some("null CubicSpline".to_owned());
        return Ok(None);
    }
    if depth > 48 {
        state.unsupported_class = Some(format!("CubicSpline depth limit {depth}"));
        return Ok(None);
    }
    let cname = jclass_name(env, node)?;
    if cname == "net.minecraft.util.CubicSpline$1" {
        let multipoint = get_obj_field(
            env,
            node,
            "val$multipoint",
            "Lnet/minecraft/util/CubicSpline$Multipoint;",
        )?;
        return compile_spline_node(env, &multipoint, state, depth + 1);
    }
    if cname == "net.minecraft.util.BoundedFloatFunction$1" {
        let value = env.get_field(node, "val$value", "F")?.f()?;
        return Ok(Some(CompiledSpline::Constant(value)));
    }
    if cname == "net.minecraft.util.CubicSpline$Constant" {
        let v = env.get_field(node, "value", "F")?.f()?;
        return Ok(Some(CompiledSpline::Constant(v)));
    }
    if cname == "net.minecraft.util.CubicSpline$Multipoint" {
        let coord_obj = get_obj_field(
            env,
            node,
            "coordinate",
            "Lnet/minecraft/util/BoundedFloatFunction;",
        )?;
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

pub(super) fn compile_sub_dag<'local>(
    env: &mut JNIEnv<'local>,
    sampler: &JObject<'local>,
    depth: usize,
    parent: &mut DagCompileState<'local>,
) -> Result<Option<Arc<CompiledDag>>, NativeError> {
    let mut sub = DagCompileState::new();
    let Some(root) = compile_node(env, sampler, &mut sub, depth + 1)? else {
        if sub.unsupported_class.is_some() {
            parent.unsupported_class = sub.unsupported_class;
        }
        return Ok(None);
    };
    let root = crate::modules::density_vm::reorder::reorder_for_jit(&mut sub.insts, root);
    parent.has_blend_density |= sub.has_blend_density;
    parent.has_beardifier |= sub.has_beardifier;
    parent
        .context_checks
        .extend(sub.context_checks.iter().cloned());
    parent.requires_single_y |= sub.requires_single_y;
    let hoisted_2d_count = sub.insts.iter().filter(|i| i.y_invariant).count();
    let interp_count = sub
        .insts
        .iter()
        .filter(|i| matches!(i.op, DagOp::Interpolated { .. }))
        .count();
    let jit_kernels = crate::modules::density_vm::jit::compile_dag_kernels(&sub.insts, root);
    Ok(Some(Arc::new(CompiledDag {
        uid: crate::modules::density_vm::ir::next_dag_uid(),
        insts: sub.insts,
        root,
        has_blend_density: sub.has_blend_density,
        has_beardifier: sub.has_beardifier,
        context_checks: Arc::new(sub.context_checks),
        requires_single_y: sub.requires_single_y,
        hoisted_2d_count,
        interp_count,
        jit_kernels,
        all_live_steps: std::sync::OnceLock::new(),
        point_supported: std::sync::OnceLock::new(),
    })))
}

pub(super) fn compile_spline_function<'local>(
    env: &mut JNIEnv<'local>,
    node: &JObject<'local>,
    state: &mut DagCompileState<'local>,
    depth: usize,
) -> Result<Option<u16>, NativeError> {
    let sp_obj = match get_obj_field(env, node, "spline", "Lnet/minecraft/util/CubicSpline$Multipoint;")
    {
        Ok(sp_obj) => sp_obj,
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            get_obj_field(
                env,
                node,
                "sampler",
                "Lnet/minecraft/util/BoundedFloatFunction;",
            )?
        }
    };
    let Some(compiled_sp) = compile_spline_node(env, &sp_obj, state, depth + 1)? else {
        return Ok(None);
    };
    let y_inv_flags: Vec<bool> = state.insts.iter().map(|i| i.y_invariant).collect();
    let y_inv = compiled_sp.is_y_invariant(&y_inv_flags);
    Ok(Some(state.push(DagOp::Spline(compiled_sp), y_inv)))
}
