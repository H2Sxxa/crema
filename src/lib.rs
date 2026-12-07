//! Universal cross-loader, cross-version Minecraft performance mod authored in
//! Rust with Mocha.
//!
//! One `.jar` works across:
//! - **Fabric / Quilt** (`fabric.mod.json` → `dev.crema.fabric.CremaFabricMod`)
//! - **NeoForge** (`META-INF/neoforge.mods.toml` → `dev.crema.neoforge.CremaNeoForgeMod`)
//! - **Forge 1.13+** (`META-INF/mods.toml` → `dev.crema.forge.CremaForgeMod`)
//!
//! Every acceleration subsystem (`noise`, `lighting`, `collision`, `compression`,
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
        "[crema] initialized loader={loader} mc={} profile={} mapping={} vulkan={} hooks={} master={} noise={} lighting={} collision={} compression={} bitstorage={} meshing={} dynamic_mixin={}",
        ver_info.version.raw,
        ver_info.profile_id,
        ver_info.mapping.as_str(),
        ver_info.vulkan_supported,
        ver_info.hooks.len(),
        CremaConfig::master_enabled(),
        CremaModule::Noise.is_enabled(),
        CremaModule::Lighting.is_enabled(),
        CremaModule::Collision.is_enabled(),
        CremaModule::Compression.is_enabled(),
        CremaModule::BitStorage.is_enabled(),
        CremaModule::Meshing.is_enabled(),
        CremaModule::DynamicMixin.is_enabled(),
    );
}

#[cfg(test)]
mod frontier_smoke {
    use crate::modules::density_vm::interval::analyze_dag_intervals;
    use crate::modules::density_vm::ir::{BinaryOp, CompiledDag, DagInst, DagOp, UnaryOp};
    use crate::modules::density_vm::jit::JitKernel;
    use crate::modules::lighting::simd_light::propagate_section_simd_relax;
    use crate::modules::meshing::greedy_mesh_section;
    use crate::modules::noise::{Vec3, VolumeGrid};
    use crate::modules::pathfinder::{AstarGrid, compute_flow_field_3d};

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
        };
        let Some(kernel) = JitKernel::compile_range(&dag, 2, 7) else {
            return;
        };
        let stride = 24usize;
        let mut regs = vec![0.0f32; 7 * stride];
        for i in 0..stride {
            regs[i] = (i as f32 - 12.0) * 0.15;
            regs[stride + i] = (i as f32) * 0.2 - 1.5;
        }
        kernel.execute_chunks8(&mut regs, stride, stride / 8);
        for i in 0..stride {
            let a = regs[i];
            let b = regs[stride + i];
            let r4 = (a + b).abs().clamp(0.25, 3.5);
            let r5 = r4 + a * (10.0 - r4);
            let c = r5.clamp(-1.0, 1.0);
            let expected = c * 0.5 - (c * c * c) * (1.0 / 24.0);
            let got = regs[6 * stride + i];
            assert!((got - expected).abs() < 1e-5, "lane {i}: got={got}, expected={expected}");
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
    fn binary_greedy_meshing_collapses_solid_cube_to_6_quads() {
        let states = [1i32; 4096];
        let mut quads = [0i64; 1024];
        assert_eq!(greedy_mesh_section(&states, &mut quads), 6);
    }

    #[test]
    fn flow_field_3d_reaches_goal() {
        let grid = AstarGrid { sx: 8, sy: 4, sz: 8 };
        let costs = vec![1.0f32; 8 * 4 * 8];
        let goal = (2 * 8 + 4) * 8 + 5;
        let mut dirs = vec![-1i8; 8 * 4 * 8];
        assert_eq!(compute_flow_field_3d(&costs, grid, &[goal as i32], 64.0, &mut dirs), 256);
        assert_eq!(dirs[goal], -1);
        let (mut x, mut y, mut z, mut steps) = (0usize, 0usize, 0usize, 0usize);
        while (y * 8 + z) * 8 + x != goal && steps < 32 {
            match dirs[(y * 8 + z) * 8 + x] {
                0 => x += 1,
                1 => x -= 1,
                2 => z += 1,
                3 => z -= 1,
                4 => y += 1,
                5 => y -= 1,
                d => panic!("unexpected flow dir {d}"),
            }
            steps += 1;
        }
        assert_eq!(steps, 11);
    }
}
