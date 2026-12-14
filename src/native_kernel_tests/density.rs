use crate::modules::density_vm::eval_compiled_dag;
use crate::modules::density_vm::interval::analyze_dag_intervals;
use crate::modules::density_vm::ir::{
    BinaryOp, CompiledDag, DagInst, DagOp, DistanceMetric, RoundKind, UnaryOp,
};
use crate::modules::density_vm::jit::{JitKernel, compile_dag_kernels};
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
        ..Default::default()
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
        ..Default::default()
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
        ..Default::default()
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
        ..Default::default()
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
        ..Default::default()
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
        ..Default::default()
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
        ..Default::default()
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
        ..Default::default()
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
        ..Default::default()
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
