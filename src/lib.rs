//! Universal cross-loader, cross-version Minecraft performance mod authored in
//! Rust with Mocha.
//!
//! One `.jar` works across:
//! - **Fabric / Quilt** (`fabric.mod.json` → `io.github.h2sxxa.crema.fabric.CremaFabricMod`)
//! - **NeoForge** (`META-INF/neoforge.mods.toml` → `io.github.h2sxxa.crema.neoforge.CremaNeoForgeMod`)
//! - **Forge 1.21+** (`META-INF/mods.toml` → `io.github.h2sxxa.crema.forge.CremaForgeMod`)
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
pub mod pool;
pub mod stats;
mod trace;
pub mod versions;

use std::sync::atomic::{AtomicBool, Ordering};

use mocha_jvm::{NativeContext, mocha_native, mocha_shared};

use crate::config::{CremaConfig, CremaModule, default_config_path, load_or_create_config};
use crate::package::{pkg, root};

// Auto-exports `JNI_OnLoad` and `mocha_pack_jar_v1` for every item in this crate.
mocha_jvm::export!();

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Zero-JNI off-heap shared state accessible from both Rust and JVM bytecode.
#[mocha_shared(class = pkg!("core/CremaState"))]
pub struct CremaState {
    pub initialized: bool,
    pub loader_kind: i32,
}

/// Loader IDs stored in `CremaState::loader_kind`.
pub const LOADER_FABRIC: i32 = 1;
pub const LOADER_NEOFORGE: i32 = 2;
pub const LOADER_FORGE: i32 = 3;

/// Universal Rust entrypoint invoked by whichever mod loader boots Crema.
#[mocha_native(class = pkg!("core/CremaNative"))]
pub fn on_loader_init(ctx: &mut NativeContext, loader: String) {
    if INITIALIZED.swap(true, Ordering::SeqCst) {
        return;
    }

    let config_path = default_config_path();
    load_or_create_config(&config_path);

    // Pre-initialize Crema's bounded adaptive Rayon pool.
    let _ = pool::crema_pool();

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
    // Fabric / Quilt uses the isolated `io.github.h2sxxa.crema.fabric.CremaModMenu` entrypoint.
    config_ui::try_register_loader_config_screen(ctx, &loader);

    eprintln!(
        "[crema] initialized loader={loader} mc={} profile={} mapping={} master={} noise={} biome={} lighting={} compression={} bitstorage={} meshing={} occlusion={} dynamic_mixin={} hud_overlay={} worker_threads={} trace={}",
        ver_info.version.raw,
        ver_info.profile_id,
        ver_info.mapping.as_str(),
        CremaConfig::master_enabled(),
        CremaModule::Noise.is_enabled(),
        CremaModule::Biome.is_enabled(),
        CremaModule::Lighting.is_enabled(),
        CremaModule::Compression.is_enabled(),
        CremaModule::BitStorage.is_enabled(),
        CremaModule::Meshing.is_enabled(),
        CremaModule::Occlusion.is_enabled(),
        CremaModule::DynamicMixin.is_enabled(),
        CremaModule::HudOverlay.is_enabled(),
        CremaConfig::worker_threads(),
        CremaConfig::trace_enabled(),
    );
}

#[cfg(test)]
mod native_kernel_tests {
    use crate::modules::biome::{BiomeLeaf, ClimateBatch, FlatBiomeBvh, FlatBvhNode};
    use crate::modules::compression::{
        compress_netty_direct_raw, decompress_netty_direct_raw, peek_varint_direct_raw,
        read_varint, zlib_compress_into, zlib_decompress_exact,
    };
    use crate::modules::density_vm::eval_compiled_dag;
    use crate::modules::density_vm::interval::analyze_dag_intervals;
    use crate::modules::density_vm::ir::{
        BinaryOp, CompiledDag, DagInst, DagOp, DistanceMetric, RoundKind, UnaryOp,
    };
    use crate::modules::density_vm::jit::{JitKernel, compile_dag_kernels};
    use crate::modules::lighting::simd_light::propagate_section_simd_relax;
    use crate::modules::noise::{Vec3, VolumeGrid};
    use crate::modules::occlusion::{VoxelHiZ, pack_section_pos};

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
                DagInst {
                    op: DagOp::Const(-99.0),
                    y_invariant: true,
                },
                DagInst {
                    op: DagOp::Const(42.0),
                    y_invariant: true,
                },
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
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 2,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: Default::default(),
        };
        let grid = VolumeGrid::new(
            Vec3::new(4, 16, 4),
            Vec3::new(0, 100, 0),
            Vec3::new(1, 1, 1),
        );
        let plan = analyze_dag_intervals(&dag, grid, false);
        assert_eq!(plan.const_root, Some(42.0));
    }

    #[test]
    fn x64_avx2_jit_matches_scalar_reference() {
        let dag = CompiledDag {
            insts: vec![
                DagInst {
                    op: DagOp::Const(0.0),
                    y_invariant: false,
                },
                DagInst {
                    op: DagOp::Const(0.0),
                    y_invariant: false,
                },
                DagInst {
                    op: DagOp::Binary {
                        op: BinaryOp::Add,
                        lhs: 0,
                        rhs: 1,
                    },
                    y_invariant: false,
                },
                DagInst {
                    op: DagOp::Unary {
                        op: UnaryOp::Abs,
                        src: 2,
                        param: 0.0,
                    },
                    y_invariant: false,
                },
                DagInst {
                    op: DagOp::Clamp {
                        src: 3,
                        min: 0.25,
                        max: 3.5,
                    },
                    y_invariant: false,
                },
                DagInst {
                    op: DagOp::LerpConstSecond {
                        alpha: 0,
                        first: 4,
                        second: 10.0,
                    },
                    y_invariant: false,
                },
                DagInst {
                    op: DagOp::Unary {
                        op: UnaryOp::Squeeze,
                        src: 5,
                        param: 0.0,
                    },
                    y_invariant: false,
                },
            ],
            root: 6,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 0,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: Default::default(),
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
            assert!(
                (got - expected).abs() < 1e-5,
                "lane {lane}: got={got}, expected={expected}"
            );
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
                DagInst {
                    op: DagOp::Const(0.0),
                    y_invariant: false,
                }, // r0: 3D
                DagInst {
                    op: DagOp::Const(0.0),
                    y_invariant: true,
                }, // r1: hoisted 2D scalar
                DagInst {
                    op: DagOp::Binary {
                        op: BinaryOp::Mul,
                        lhs: 0,
                        rhs: 1,
                    },
                    y_invariant: false,
                }, // r2 = r0 * s1
                DagInst {
                    op: DagOp::Lerp {
                        alpha: 1,
                        first: 0,
                        second: 2,
                    },
                    y_invariant: false,
                }, // r3 = r0 + s1 * (r2 - r0)
            ],
            root: 3,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 1,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: Default::default(),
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
            assert!(
                (got - expected).abs() < 1e-5,
                "lane {lane}: got={got}, expected={expected}"
            );
        }
    }

    #[test]
    fn x64_avx2_jit_extended_unary_and_pow_match_scalar() {
        let mut dag = CompiledDag {
            insts: vec![
                DagInst {
                    op: DagOp::Const(0.0),
                    y_invariant: false,
                }, // r0: slot input
                DagInst {
                    op: DagOp::Unary {
                        op: UnaryOp::Reciprocal,
                        src: 0,
                        param: 0.0,
                    },
                    y_invariant: false,
                }, // r1 = 1 / r0
                DagInst {
                    op: DagOp::Unary {
                        op: UnaryOp::Sign,
                        src: 1,
                        param: 0.0,
                    },
                    y_invariant: false,
                }, // r2 = sign(r1)
                DagInst {
                    op: DagOp::PowConstExp { base: 0, exp: 2.0 },
                    y_invariant: false,
                }, // r3
                DagInst {
                    op: DagOp::PowConstExp { base: 0, exp: 3.0 },
                    y_invariant: false,
                }, // r4
                DagInst {
                    op: DagOp::PowConstExp { base: 0, exp: 0.5 },
                    y_invariant: false,
                }, // r5
                DagInst {
                    op: DagOp::PowConstExp { base: 0, exp: -1.0 },
                    y_invariant: false,
                }, // r6
                DagInst {
                    op: DagOp::PowConstExp { base: 0, exp: -2.0 },
                    y_invariant: false,
                }, // r7
            ],
            root: 1,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 0,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: Default::default(),
        };

        let mut slots = [[0.0f32; 8]; 8];
        let scalars = [0.0f32; 8];
        for lane in 0..8 {
            slots[0][lane] = 0.25 + lane as f32 * 0.2;
        }

        dag.root = 1;
        let Some(recip) = JitKernel::compile_range(&dag, 1, 2) else {
            return;
        };
        recip.execute_packet8(&mut slots, &scalars);
        for lane in 0..8 {
            let x = slots[0][lane];
            assert!(
                (slots[1][lane] - 1.0 / x).abs() < 1e-6,
                "lane {lane} x={x} reciprocal got={}",
                slots[1][lane],
            );
        }

        for lane in 0..8 {
            slots[1][lane] = lane as f32 - 3.5;
        }
        slots[1][4] = 0.0;
        dag.root = 2;
        let Some(sign) = JitKernel::compile_range(&dag, 2, 3) else {
            return;
        };
        sign.execute_packet8(&mut slots, &scalars);
        for lane in 0..8 {
            let x = slots[1][lane];
            let expected = if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            };
            assert_eq!(slots[2][lane], expected, "lane {lane} x={x}");
        }

        for lane in 0..8 {
            slots[0][lane] = 0.25 + lane as f32 * 0.2;
        }
        let cases = [
            (3usize, 2.0f64),
            (4usize, 3.0f64),
            (5usize, 0.5f64),
            (6usize, -1.0f64),
            (7usize, -2.0f64),
        ];
        for (dst, exp) in cases {
            dag.root = dst as u16;
            let Some(kernel) = JitKernel::compile_range(&dag, dst, dst + 1) else {
                return;
            };
            kernel.execute_packet8(&mut slots, &scalars);
            for lane in 0..8 {
                let x = slots[0][lane];
                let expected = (x as f64).powf(exp) as f32;
                assert!(
                    (slots[dst][lane] - expected).abs() < 1e-6,
                    "lane {lane} x={x} exp={exp} got={} expected={expected}",
                    slots[dst][lane],
                );
            }
        }
    }

    #[test]
    fn x64_avx2_jit_interval_select_matches_scalar() {
        let dag = CompiledDag {
            insts: vec![
                DagInst {
                    op: DagOp::Const(0.0),
                    y_invariant: false,
                }, // r0 input
                DagInst {
                    op: DagOp::Const(10.0),
                    y_invariant: false,
                }, // r1
                DagInst {
                    op: DagOp::Const(20.0),
                    y_invariant: false,
                }, // r2
                DagInst {
                    op: DagOp::Const(30.0),
                    y_invariant: false,
                }, // r3
                DagInst {
                    op: DagOp::IntervalSelect {
                        input: 0,
                        thresholds: vec![0.0, 1.0],
                        samplers: vec![1, 2, 3],
                    },
                    y_invariant: false,
                }, // r4
            ],
            root: 4,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 0,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: Default::default(),
        };
        let Some(kernel) = JitKernel::compile_range(&dag, 4, 5) else {
            return;
        };
        let mut slots = [[0.0f32; 8]; 5];
        let scalars = [0.0f32; 5];
        let inputs = [-1.0f32, 0.0, 0.5, 1.0, 2.0, -0.25, 0.999, 1.5];
        slots[1].fill(10.0);
        slots[2].fill(20.0);
        slots[3].fill(30.0);
        for lane in 0..8 {
            slots[0][lane] = inputs[lane];
        }
        kernel.execute_packet8(&mut slots, &scalars);
        for (lane, input) in inputs.iter().enumerate() {
            let expected = if *input < 0.0 {
                10.0
            } else if *input < 1.0 {
                20.0
            } else {
                30.0
            };
            assert_eq!(
                slots[4][lane], expected,
                "lane {lane} input={input} got={}",
                slots[4][lane]
            );
        }
    }

    #[test]
    fn x64_avx2_jit_interval_select_handles_register_pressure() {
        let dag = CompiledDag {
            insts: vec![
                DagInst {
                    op: DagOp::Const(0.0),
                    y_invariant: false,
                }, // r0 input
                DagInst {
                    op: DagOp::Const(10.0),
                    y_invariant: false,
                }, // r1
                DagInst {
                    op: DagOp::Const(20.0),
                    y_invariant: false,
                }, // r2
                DagInst {
                    op: DagOp::Const(30.0),
                    y_invariant: false,
                }, // r3
                DagInst {
                    op: DagOp::Const(40.0),
                    y_invariant: false,
                }, // r4
                DagInst {
                    op: DagOp::Const(50.0),
                    y_invariant: false,
                }, // r5
                DagInst {
                    op: DagOp::Const(60.0),
                    y_invariant: false,
                }, // r6
                DagInst {
                    op: DagOp::IntervalSelect {
                        input: 0,
                        thresholds: vec![-2.0, -1.0, 0.0, 1.0, 2.0],
                        samplers: vec![1, 2, 3, 4, 5, 6],
                    },
                    y_invariant: false,
                }, // r7
            ],
            root: 7,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 0,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: Default::default(),
        };
        let Some(kernel) = JitKernel::compile_range(&dag, 7, 8) else {
            return;
        };
        let mut slots = [[0.0f32; 8]; 8];
        let scalars = [0.0f32; 8];
        for (idx, slot) in slots.iter_mut().enumerate().skip(1) {
            slot.fill(idx as f32 * 10.0);
        }
        let inputs = [-3.0f32, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 0.5];
        for (lane, input) in inputs.iter().enumerate() {
            slots[0][lane] = *input;
        }
        kernel.execute_packet8(&mut slots, &scalars);
        for (lane, input) in inputs.iter().enumerate() {
            let expected = if *input < -2.0 {
                10.0
            } else if *input < -1.0 {
                20.0
            } else if *input < 0.0 {
                30.0
            } else if *input < 1.0 {
                40.0
            } else if *input < 2.0 {
                50.0
            } else {
                60.0
            };
            assert_eq!(
                slots[7][lane], expected,
                "lane {lane} input={input} got={}",
                slots[7][lane]
            );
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
            DagInst {
                op: DagOp::Binary {
                    op: BinaryOp::Mul,
                    lhs: 0,
                    rhs: 1,
                },
                y_invariant: false,
            }, // r2
            DagInst {
                op: DagOp::Unary {
                    op: UnaryOp::Abs,
                    src: 2,
                    param: 0.0,
                },
                y_invariant: false,
            }, // r3
            DagInst {
                op: DagOp::Clamp {
                    src: 3,
                    min: 0.1,
                    max: 0.9,
                },
                y_invariant: false,
            }, // r4
        ];
        let jit_kernels = compile_dag_kernels(&insts, 4);
        assert!(!jit_kernels.is_empty());
        let dag = CompiledDag {
            insts,
            root: 4,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 1,
            interp_count: 0,
            jit_kernels,
            all_live_steps: Default::default(),
        };
        // Coarse MC grid shape (5×49×5): 49 is NOT a multiple of 8.
        let grid = VolumeGrid::new(Vec3::new(5, 49, 5), Vec3::new(0, 0, 0), Vec3::new(1, 1, 1));
        let mut dst = vec![0.0f32; grid.total()];
        eval_compiled_dag(&dag, &mut dst, grid, None);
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

    #[test]
    fn hierarchical_interval_subdivision_collapses_sky_slabs() {
        // 16×128×16 volume where y >= 64 forces RangeChoice out_range (-1.0) in O(1).
        let insts = vec![
            DagInst {
                op: DagOp::GradientClamped {
                    axis: 1,
                    from_coord: 0,
                    min_coord: 0,
                    max_coord: 127,
                    from_val: 0.0,
                    factor: 1.0,
                },
                y_invariant: false,
            }, // r0 = y
            DagInst {
                op: DagOp::BinaryConst {
                    op: BinaryOp::Mul,
                    src: 0,
                    c: 0.01,
                },
                y_invariant: false,
            }, // r1
            DagInst {
                op: DagOp::Const(-1.0),
                y_invariant: true,
            }, // r2
            DagInst {
                op: DagOp::RangeChoice {
                    input: 0,
                    min_inc: 0.0,
                    max_exc: 64.0,
                    in_range: 1,
                    out_range: 2,
                },
                y_invariant: false,
            }, // r3
        ];
        let jit_kernels = compile_dag_kernels(&insts, 3);
        let dag = CompiledDag {
            insts,
            root: 3,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y: false,
            hoisted_2d_count: 1,
            interp_count: 0,
            jit_kernels,
            all_live_steps: Default::default(),
        };
        let grid = VolumeGrid::new(Vec3::new(4, 128, 4), Vec3::new(0, 0, 0), Vec3::new(1, 1, 1));
        let mut dst = vec![0.0f32; grid.total()];
        eval_compiled_dag(&dag, &mut dst, grid, None);
        for col in 0..16 {
            for y in 0..128 {
                let expected = if y < 64 { (y as f32) * 0.01 } else { -1.0 };
                let got = dst[col * 128 + y];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "col {col} y {y}: got={got}, expected={expected}"
                );
            }
        }
    }

    #[test]
    fn biome_bvh_avx2_matches_brute_force_7d() {
        let mut leaves = Vec::new();
        let mut child_min = [[0i32; 8]; 7];
        let mut child_max = [[0i32; 8]; 7];
        let mut child_ref = [0i32; 8];
        for k in 0..6usize {
            let base = (k as i32 - 3) * 3000;
            let mn = [base, base - 500, -1000, -500, 0, -2000, (k as i32) * 100];
            let mx = [
                base + 2000,
                base + 1500,
                1000,
                500,
                1000,
                2000,
                (k as i32) * 100,
            ];
            leaves.push(BiomeLeaf {
                min: mn,
                max: mx,
                palette_idx: k as i32,
            });
            child_ref[k] = !(k as i32);
            for d in 0..7 {
                child_min[d][k] = mn[d];
                child_max[d][k] = mx[d];
            }
        }
        let bvh = FlatBiomeBvh {
            nodes: vec![FlatBvhNode {
                child_min,
                child_max,
                child_ref,
                count: 6,
            }],
            leaves: leaves.clone(),
            root: 0,
        };

        let n = 128usize;
        let mut t = vec![0.0f32; n];
        let mut h = vec![0.0f32; n];
        let mut c = vec![0.0f32; n];
        let mut e = vec![0.0f32; n];
        let mut d = vec![0.0f32; n];
        let mut w = vec![0.0f32; n];
        for i in 0..n {
            t[i] = (i as f32 / n as f32) * 2.0 - 1.0;
            h[i] = ((i * 7) % n) as f32 / n as f32 * 2.0 - 1.0;
            c[i] = 0.0;
            e[i] = 0.1;
            d[i] = 0.05;
            w[i] = -0.1;
        }
        let mut out = vec![-1i32; n];
        bvh.resolve_batch(&ClimateBatch::new(&t, &h, &c, &e, &d, &w), &mut out);

        for i in 0..n {
            let q = [
                (t[i] * 10000.0) as i64,
                (h[i] * 10000.0) as i64,
                (c[i] * 10000.0) as i64,
                (e[i] * 10000.0) as i64,
                (d[i] * 10000.0) as i64,
                (w[i] * 10000.0) as i64,
                0i64,
            ];
            let mut best_d = i64::MAX;
            let mut best_p = 0i32;
            for leaf in &leaves {
                let mut dist = 0i64;
                for dim in 0..7 {
                    let ax = (q[dim] - leaf.max[dim] as i64)
                        .max(leaf.min[dim] as i64 - q[dim])
                        .max(0);
                    dist += ax * ax;
                }
                if dist < best_d {
                    best_d = dist;
                    best_p = leaf.palette_idx;
                }
            }
            assert_eq!(
                out[i], best_p,
                "sample {i}: got={}, expected={best_p}",
                out[i]
            );
        }
    }

    #[test]
    fn netty_varint_and_zlib_roundtrip() {
        let payload: Vec<u8> = (0..4096).map(|i| ((i * 31) ^ (i >> 3)) as u8).collect();
        let mut comp = vec![0u8; 8192];
        let clen = zlib_compress_into(&payload, 1, &mut comp).unwrap();
        let mut decomp = vec![0u8; payload.len()];
        let dlen = zlib_decompress_exact(&comp[..clen], &mut decomp).unwrap();
        assert_eq!(dlen, payload.len());
        assert_eq!(decomp, payload);
        assert_eq!(read_varint(&[0x80, 0x02]), Some((256, 2)));
        assert_eq!(read_varint(&[0x00]), Some((0, 1)));

        // Verify 0-JNI direct-pointer FFM roundtrip (encode -> peek varint -> decode).
        crate::config::apply_defaults();
        let mut framed = vec![0u8; 8192];
        let written = compress_netty_direct_raw(
            payload.as_ptr() as i64,
            payload.len() as i32,
            framed.as_mut_ptr() as i64,
            framed.len() as i32,
        );
        assert!(written > 0);
        let packed = peek_varint_direct_raw(framed.as_ptr() as i64, written);
        let ulen = (packed & 0xFFFF_FFFF) as i32;
        let vlen = (packed >> 32) as i32;
        assert_eq!(ulen, payload.len() as i32);
        let mut restored = vec![0u8; payload.len()];
        let dec = decompress_netty_direct_raw(
            unsafe { framed.as_ptr().add(vlen as usize) } as i64,
            written - vlen,
            restored.as_mut_ptr() as i64,
            ulen,
        );
        assert_eq!(dec, ulen);
        assert_eq!(restored, payload);
    }

    #[test]
    fn voxel_hiz_culls_behind_wall_without_false_positives() {
        // Simple perspective projection looking down -Z (aspect=16/9, fov=90deg, near=0.1, far=500).
        let aspect = 16.0f32 / 9.0;
        let f = 1.0f32; // 1 / tan(45 deg)
        let near = 0.1f32;
        let far = 500.0f32;
        let m: [f32; 16] = [
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            -(far + near) / (far - near),
            -1.0,
            0.0,
            0.0,
            -(2.0 * far * near) / (far - near),
            0.0,
        ];
        // Build a 4x4 solid wall of sections at sz = -3 (z = -48..-32), sx in -2..2, sy in -2..2.
        let mut nodes = Vec::new();
        let mut solid = Vec::new();
        for sy in -2..2 {
            for sx in -2..2 {
                nodes.push(pack_section_pos(sx, sy, -3));
                solid.push(1i8);
            }
        }
        // Hidden section directly behind the center of the wall at sz = -8 (z = -128..-112).
        let hidden_idx = nodes.len();
        nodes.push(pack_section_pos(0, 0, -8));
        solid.push(0i8);
        // Visible section in front of the wall at sz = -2 (z = -32..-16).
        let front_idx = nodes.len();
        nodes.push(pack_section_pos(0, 0, -2));
        solid.push(0i8);
        // Visible section far above the wall at sy = 4, sz = -6.
        let above_idx = nodes.len();
        nodes.push(pack_section_pos(0, 4, -6));
        solid.push(0i8);

        let mut vis = vec![1i8; nodes.len()];
        let mut hiz = VoxelHiZ::new();
        let culled = hiz.cull_sections(&m, (8.0, 8.0, 0.0), &nodes, &solid, &mut vis);
        assert!(
            culled >= 1,
            "expected hidden section behind solid wall to be culled"
        );
        assert_eq!(
            vis[hidden_idx], 0,
            "section directly behind solid wall must be culled"
        );
        assert_eq!(
            vis[front_idx], 1,
            "section in front of wall must stay visible"
        );
        assert_eq!(vis[above_idx], 1, "section above wall must stay visible");
    }

    #[test]
    fn density_round_distance_and_top_surface_match_reference() {
        let empty_dag = |insts: Vec<DagInst>, root: u16, requires_single_y: bool| CompiledDag {
            insts,
            root,
            has_blend_density: false,
            has_beardifier: false,
            context_checks: std::sync::Arc::new(Vec::new()),
            requires_single_y,
            hoisted_2d_count: 0,
            interp_count: 0,
            jit_kernels: Vec::new(),
            all_live_steps: Default::default(),
        };

        let distance = empty_dag(
            vec![DagInst {
                op: DagOp::DistanceToPoint {
                    x: 0,
                    y: 0,
                    z: 0,
                    metric: DistanceMetric::Manhattan,
                },
                y_invariant: false,
            }],
            0,
            false,
        );
        let grid = VolumeGrid::new(Vec3::new(2, 2, 2), Vec3::new(0, 0, 0), Vec3::new(1, 1, 1));
        let mut dst = vec![0.0f32; grid.total()];
        eval_compiled_dag(&distance, &mut dst, grid, None);
        for z in 0..2 {
            for x in 0..2 {
                for y in 0..2 {
                    let got = dst[(z * 2 + x) * 2 + y];
                    assert_eq!(got, (x + y + z) as f32);
                }
            }
        }

        let round = empty_dag(
            vec![
                DagInst {
                    op: DagOp::Const(2.5),
                    y_invariant: true,
                },
                DagInst {
                    op: DagOp::Const(1.0),
                    y_invariant: true,
                },
                DagInst {
                    op: DagOp::Round {
                        kind: RoundKind::Floor,
                        input: 0,
                        multiple: 1,
                    },
                    y_invariant: true,
                },
            ],
            2,
            false,
        );
        let grid = VolumeGrid::new(Vec3::new(1, 1, 1), Vec3::new(0, 0, 0), Vec3::new(1, 1, 1));
        let mut dst = [0.0f32; 1];
        eval_compiled_dag(&round, &mut dst, grid, None);
        assert_eq!(dst[0], 2.0);

        let density = std::sync::Arc::new(empty_dag(
            vec![DagInst {
                op: DagOp::GradientClamped {
                    axis: 1,
                    from_coord: 0,
                    min_coord: 0,
                    max_coord: 64,
                    from_val: -1.0,
                    factor: 2.0 / 64.0,
                },
                y_invariant: false,
            }],
            0,
            false,
        ));
        let top_surface = empty_dag(
            vec![
                DagInst {
                    op: DagOp::Const(48.0),
                    y_invariant: true,
                },
                DagInst {
                    op: DagOp::FindTopSurface {
                        density,
                        upper: 0,
                        lower_bound: 0,
                        cell_height: 16,
                    },
                    y_invariant: false,
                },
            ],
            1,
            true,
        );
        let grid = VolumeGrid::new(Vec3::new(1, 1, 1), Vec3::new(0, 0, 0), Vec3::new(1, 1, 1));
        let mut dst = [0.0f32; 1];
        eval_compiled_dag(&top_surface, &mut dst, grid, None);
        assert_eq!(dst[0], 48.0);
    }

    #[test]
    fn end_island_matches_simplex_reference() {
        use crate::modules::noise::SimplexPerm;

        struct FakeRandom {
            state: u64,
        }

        impl FakeRandom {
            fn next_long(&mut self) -> i64 {
                self.state = self
                    .state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                self.state as i64
            }

            fn next_int(&mut self, bound: i32) -> i32 {
                ((self.next_long() as u64 >> 33) % bound as u64) as i32
            }

            fn next_double(&mut self) -> f64 {
                ((self.next_long() as u64 >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
            }
        }

        let mut rng = FakeRandom { state: 123_456_789 };
        let _offset_x = rng.next_double();
        let _offset_y = rng.next_double();
        let _offset_z = rng.next_double();
        let mut perms = [0u8; 256];
        for (i, slot) in perms.iter_mut().enumerate() {
            *slot = i as u8;
        }
        for i in 0..256 {
            let j = rng.next_int((256 - i) as i32) as usize;
            perms.swap(i, i + j);
        }

        let noise = SimplexPerm::new(perms, 0.0, 0.0);
        let simplex = [
            (0.0, 0.0, 0.0),
            (1.25, -3.5, -0.244_323_54),
            (-17.0, 9.0, 0.176_417_41),
            (1234.5, -987.25, 0.160_943_31),
        ];
        for (x, z, expected) in simplex {
            let got = noise.get(x, z);
            assert!(
                (got - expected).abs() <= 1e-6,
                "simplex({x}, {z}) = {got}, expected {expected}"
            );
        }

        let islands = [
            (0, 0, -0.84375),
            (8, 0, -0.84375),
            (-8, 8, -0.84375),
            (64, -64, -0.84375),
            (1000, -1000, 0.422_286_45),
            (131_072, -131_072, 0.40625),
        ];
        for (x, z, expected) in islands {
            let got = noise.end_island_value(x, z);
            assert!(
                (got - expected).abs() <= 1e-6,
                "end island({x}, {z}) = {got}, expected {expected}"
            );
        }
    }
}
