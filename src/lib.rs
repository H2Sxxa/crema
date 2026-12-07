//! Universal cross-loader, cross-version Minecraft performance mod authored in
//! Rust with Mocha.
//!
//! One `.jar` works across:
//! - **Fabric / Quilt** (`fabric.mod.json` → `dev.crema.fabric.CremaFabricMod`)
//! - **NeoForge** (`META-INF/neoforge.mods.toml` → `dev.crema.neoforge.CremaNeoForgeMod`)
//! - **Forge 1.13+** (`META-INF/mods.toml` → `dev.crema.forge.CremaForgeMod`)
//!
//! Every acceleration subsystem (`noise`, `lighting`, `compression`,
//! `bitstorage`, `meshing`, `dynamic_mixin`) is modular and independently
//! toggleable via `config/crema.toml` or off-heap [`config::CremaConfig`].

pub mod bindings;
pub mod buffer;
pub mod config;
pub mod config_screen;
pub mod config_ui;
pub mod loaders;
pub mod mixin;
pub mod mixins;
pub mod modules;
pub mod package;
pub mod stats;
pub mod versions;

use std::sync::atomic::{AtomicBool, Ordering};

use mocha_jvm::{NativeContext, mocha_native, mocha_shared};

use crate::config::{CremaConfig, CremaModule, default_config_path, load_or_create_config};

// Auto-exports `JNI_OnLoad` and `mocha_pack_jar_v1` for every item in this crate.
mocha_jvm::export!();

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Zero-JNI off-heap shared state accessible from both Rust and JVM bytecode.
#[mocha_shared(class = crate::package::CORE_STATE)]
pub struct CremaState {
    pub initialized: bool,
    pub loader_kind: i32,
}

/// Loader IDs stored in `CremaState::loader_kind`.
pub const LOADER_FABRIC: i32 = 1;
pub const LOADER_NEOFORGE: i32 = 2;
pub const LOADER_FORGE: i32 = 3;

/// Universal Rust entrypoint invoked by whichever mod loader boots Crema.
#[mocha_native(class = crate::package::CORE_NATIVE)]
pub fn on_loader_init(ctx: &mut NativeContext, loader: String) {
    if INITIALIZED.swap(true, Ordering::SeqCst) {
        return;
    }

    let config_path = default_config_path();
    load_or_create_config(&config_path);

    let threads = CremaConfig::worker_threads();
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
            .build_global();
    }

    let kind = match loader.as_str() {
        "fabric" => LOADER_FABRIC,
        "neoforge" => LOADER_NEOFORGE,
        "forge" => LOADER_FORGE,
        _ => 0,
    };
    CremaState::set_loader_kind(kind);
    CremaState::set_initialized(true);

    // Detect running Minecraft version & mapping, then activate the matching
    // version-specific optimization profile under `src/versions/`.
    let ver_info = versions::init_version_profile(ctx, &loader);

    // Best-effort universal Mod Config screen registration (NeoForge / Forge).
    // Fabric / Quilt uses the isolated `dev.crema.fabric.CremaModMenu` entrypoint.
    config_ui::try_register_loader_config_screen(ctx, &loader);

    eprintln!(
        "[crema] initialized loader={loader} mc={} profile={} mapping={} vulkan={} hooks={} master={} noise={} lighting={} compression={} bitstorage={} meshing={} dynamic_mixin={}",
        ver_info.version.raw,
        ver_info.profile_id,
        ver_info.mapping.as_str(),
        ver_info.vulkan_supported,
        ver_info.hooks.len(),
        CremaConfig::master_enabled(),
        CremaModule::Noise.is_enabled(),
        CremaModule::Lighting.is_enabled(),
        CremaModule::Compression.is_enabled(),
        CremaModule::BitStorage.is_enabled(),
        CremaModule::Meshing.is_enabled(),
        CremaModule::DynamicMixin.is_enabled(),
    );
}

#[cfg(test)]
mod frontier_smoke {
    use crate::modules::density_vm::eval_compiled_dag;
    use crate::modules::density_vm::interval::analyze_dag_intervals;
    use crate::modules::density_vm::ir::{BinaryOp, CompiledDag, DagInst, DagOp, UnaryOp};
    use crate::modules::density_vm::jit::{JitKernel, compile_dag_kernels};
    use crate::modules::lighting::simd_light::propagate_section_simd_relax;
    use crate::modules::noise::{Vec3, VolumeGrid};

    #[test]
    fn interval_pruning_and_constant_collapse() {
        let dag = CompiledDag {
            insts: vec![
                DagInst {
                    op: DagOp::GradientClamped {
                        axis: 1,
                        from_coord: 0,
                        min_coord: 0,
                        max_coord: 64,
                        from_val: 0.0,
                        factor: 1.0 / 64.0,
                    },
                    y_invariant: false,
                },
                DagInst { op: DagOp::Const(-99.0), y_invariant: true },
                DagInst { op: DagOp::Const(42.0), y_invariant: true },
                DagInst {
                    op: DagOp::RangeChoice {
                        input: 0,
                        min_inc: -10.0,
                        max_exc: 0.5,
                        in_range: 1,
                        out_range: 2,
                    },
                    y_invariant: false,
                },
            ],
            root: 3,
            has_blend_density: false,
            hoisted_2d_count: 2,
            interp_count: 0,
            jit_kernels: Vec::new(),
        };
        let grid = VolumeGrid::new(Vec3::new(4, 16, 4), Vec3::new(0, 100, 0), Vec3::new(1, 1, 1));
        let plan = analyze_dag_intervals(&dag, grid);
        assert_eq!(plan.const_root, Some(42.0));
    }

    #[test]
    fn x64_avx2_jit_matches_scalar_reference() {
        let dag = CompiledDag {
            insts: vec![
                DagInst { op: DagOp::Const(0.0), y_invariant: false },
                DagInst { op: DagOp::Const(0.0), y_invariant: false },
                DagInst { op: DagOp::Binary { op: BinaryOp::Add, lhs: 0, rhs: 1 }, y_invariant: false },
                DagInst { op: DagOp::Unary { op: UnaryOp::Abs, src: 2, param: 0.0 }, y_invariant: false },
                DagInst { op: DagOp::Clamp { src: 3, min: 0.25, max: 3.5 }, y_invariant: false },
                DagInst { op: DagOp::LerpConstSecond { alpha: 0, first: 4, second: 10.0 }, y_invariant: false },
                DagInst { op: DagOp::Unary { op: UnaryOp::Squeeze, src: 5, param: 0.0 }, y_invariant: false },
            ],
            root: 6,
            has_blend_density: false,
            hoisted_2d_count: 0,
            interp_count: 0,
            jit_kernels: Vec::new(),
        };
        let Some(kernel) = JitKernel::compile_range(&dag, 2, 7) else {
            return;
        };
        let mut slots = [[0.0f32; 8]; 7];
        let scalars = [0.0f32; 7];
        for lane in 0..8 {
            slots[0][lane] = (lane as f32 - 3.5) * 0.35;
            slots[1][lane] = (lane as f32) * 0.4 - 1.5;
        }
        kernel.execute_packet8(&mut slots, &scalars);
        for lane in 0..8 {
            let a = slots[0][lane];
            let b = slots[1][lane];
            let r4 = (a + b).abs().clamp(0.25, 3.5);
            let r5 = r4 + a * (10.0 - r4);
            let c = r5.clamp(-1.0, 1.0);
            let expected = c * 0.5 - (c * c * c) * (1.0 / 24.0);
            let got = slots[6][lane];
            assert!((got - expected).abs() < 1e-5, "lane {lane}: got={got}, expected={expected}");
        }
    }

    #[test]
    fn simd_light_relaxation_matches_manhattan_decay() {
        let opacity = [1u8; 4096];
        let mut emission = [0u8; 4096];
        emission[(8 << 8) | (8 << 4) | 8] = 15;
        let mut data = [0i8; 2048];
        let mut boundary = Vec::new();
        let updates = propagate_section_simd_relax(&opacity, &emission, &mut data, &mut boundary);
        assert!(updates > 1000);
        let get = |x: usize, y: usize, z: usize| -> u8 {
            let idx = (y << 8) | (z << 4) | x;
            let b = data[idx >> 1] as u8;
            if (idx & 1) == 0 { b & 0x0F } else { b >> 4 }
        };
        assert_eq!(get(8, 8, 8), 15);
        assert_eq!(get(0, 8, 8), 7);
        assert_eq!(get(15, 8, 8), 8);
        assert_eq!(get(8, 0, 8), 7);
        assert_eq!(get(8, 15, 8), 8);
        assert_eq!(get(0, 0, 0), 0);
        assert!(!boundary.is_empty());
    }

    #[test]
    fn x64_avx2_jit_mixed_2d_scalar_and_3d_vector() {
        let dag = CompiledDag {
            insts: vec![
                DagInst { op: DagOp::Const(0.0), y_invariant: false }, // r0: 3D
                DagInst { op: DagOp::Const(0.0), y_invariant: true },  // r1: hoisted 2D scalar
                DagInst { op: DagOp::Binary { op: BinaryOp::Mul, lhs: 0, rhs: 1 }, y_invariant: false }, // r2 = r0 * s1
                DagInst { op: DagOp::Lerp { alpha: 1, first: 0, second: 2 }, y_invariant: false }, // r3 = r0 + s1 * (r2 - r0)
            ],
            root: 3,
            has_blend_density: false,
            hoisted_2d_count: 1,
            interp_count: 0,
            jit_kernels: Vec::new(),
        };
        let Some(kernel) = JitKernel::compile_range(&dag, 2, 4) else {
            return;
        };
        let mut slots = [[0.0f32; 8]; 4];
        let scalars = [0.0f32, 0.75, 0.0, 0.0];
        for lane in 0..8 {
            slots[0][lane] = (lane as f32 - 3.0) * 0.5;
        }
        kernel.execute_packet8(&mut slots, &scalars);
        for lane in 0..8 {
            let v0 = slots[0][lane];
            let s1 = scalars[1];
            let r2 = v0 * s1;
            let expected = v0 + s1 * (r2 - v0);
            let got = slots[3][lane];
            assert!((got - expected).abs() < 1e-5, "lane {lane}: got={got}, expected={expected}");
        }
    }

    #[test]
    fn packet8_evaluator_handles_non_multiple_of_8_y_with_jit() {
        let insts = vec![
            DagInst {
                op: DagOp::GradientClamped {
                    axis: 1,
                    from_coord: 0,
                    min_coord: 0,
                    max_coord: 48,
                    from_val: -1.0,
                    factor: 2.0 / 48.0,
                },
                y_invariant: false,
            }, // r0: 3D Y gradient (-1..1)
            DagInst {
                op: DagOp::GradientClamped {
                    axis: 0,
                    from_coord: 0,
                    min_coord: 0,
                    max_coord: 4,
                    from_val: 0.25,
                    factor: 0.25,
                },
                y_invariant: true,
            }, // r1: 2D X gradient
            DagInst { op: DagOp::Binary { op: BinaryOp::Mul, lhs: 0, rhs: 1 }, y_invariant: false }, // r2
            DagInst { op: DagOp::Unary { op: UnaryOp::Abs, src: 2, param: 0.0 }, y_invariant: false }, // r3
            DagInst { op: DagOp::Clamp { src: 3, min: 0.1, max: 0.9 }, y_invariant: false }, // r4
        ];
        let jit_kernels = compile_dag_kernels(&insts, 4);
        assert!(!jit_kernels.is_empty());
        let dag = CompiledDag {
            insts,
            root: 4,
            has_blend_density: false,
            hoisted_2d_count: 1,
            interp_count: 0,
            jit_kernels,
        };
        // Coarse MC grid shape (5×49×5): 49 is NOT a multiple of 8.
        let grid = VolumeGrid::new(Vec3::new(5, 49, 5), Vec3::new(0, 0, 0), Vec3::new(1, 1, 1));
        let mut dst = vec![0.0f32; grid.total()];
        eval_compiled_dag(&dag, &mut dst, grid);
        for iz in 0..5 {
            for ix in 0..5 {
                let s1 = 0.25 + (ix as f32) * 0.25;
                for iy in 0..49 {
                    let g0 = -1.0 + (iy as f32) * (2.0 / 48.0);
                    let expected = (g0 * s1).abs().clamp(0.1, 0.9);
                    let got = dst[(iz * 5 + ix) * 49 + iy];
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "({ix},{iy},{iz}): got={got}, expected={expected}"
                    );
                }
            }
        }
    }
}
