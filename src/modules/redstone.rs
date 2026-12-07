//! Alternate-Current-inspired linear-time $O(V + E)$ native Rust Redstone wire
//! network topological solver for Minecraft 26.3 `DefaultRedstoneWireEvaluator`.
//!
//! Vanilla `DefaultRedstoneWireEvaluator#updatePowerStrength` mutates one wire
//! at a time and floods 6-way `updateNeighborsAt` calls recursively ($O(N^2)$ on
//! large dust networks). Crema discovers the connected redstone dust component,
//! solves final signal strengths `[0..=15]` in a single 16-bucket BFS sweep in
//! Rust, writes back only wires whose power actually changed, and emits a
//! deduplicated set of neighbor updates.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_native};

use crate::bindings::jdk::JavaInteger;
use crate::bindings::mc::{
    McBlockPos, McBlockState, McLevel, McRedstoneWireBlock, McRedstoneWireEvaluator,
};
use crate::config::CremaModule;
use crate::stats;

/// Safety cap on single-pulse connected wire component size to bound latency
/// and prevent pathological infinite-world scans.
const MAX_NETWORK_NODES: usize = 4096;

const HORIZ_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const SIX_DIRS: [(i32, i32, i32); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

thread_local! {
    /// Prevents nested re-entrant solves while writing back neighbor updates.
    static IN_REDSTONE_SOLVE: Cell<bool> = const { Cell::new(false) };
    static BUCKETS_SCRATCH: RefCell<[Vec<usize>; 16]> = RefCell::new(std::array::from_fn(|_| Vec::with_capacity(64)));
}

/// Pure-Rust 16-bucket linear-time ($O(V + E)$) redstone signal solver.
///
/// - `ext_power`: external block power `[0..=15]` for each wire node `0..n`.
/// - `adj_offsets`: CSR row pointer of length `n + 1`.
/// - `adj_indices`: CSR column indices of connected neighbor wires.
/// - `out_power`: receives the exact final wire power `[0..=15]` for each node.
///
/// Returns the number of powered nodes (`out_power[i] > 0`).
pub fn solve_redstone_graph(
    ext_power: &[i32],
    adj_offsets: &[i32],
    adj_indices: &[i32],
    out_power: &mut [i32],
) -> usize {
    let n = ext_power.len().min(out_power.len());
    if n == 0 || adj_offsets.len() <= n {
        return 0;
    }

    BUCKETS_SCRATCH.with(|b_cell| {
        let mut buckets = b_cell.borrow_mut();
        for bucket in buckets.iter_mut() {
            bucket.clear();
        }

        for i in 0..n {
            let p = ext_power[i].clamp(0, 15);
            out_power[i] = p;
            if p > 1 {
                buckets[p as usize].push(i);
            }
        }

        for lvl in (2..=15).rev() {
            let next_lvl = (lvl - 1) as i32;
            while let Some(u) = buckets[lvl].pop() {
                if out_power[u] > lvl as i32 {
                    continue;
                }
                let start = (adj_offsets[u] as usize).min(adj_indices.len());
                let end = (adj_offsets[u + 1] as usize).min(adj_indices.len());
                for &v_raw in &adj_indices[start..end] {
                    let v = v_raw as usize;
                    if v < n && next_lvl > out_power[v] {
                        out_power[v] = next_lvl;
                        if next_lvl > 1 {
                            buckets[next_lvl as usize].push(v);
                        }
                    }
                }
            }
        }

        out_power[..n].iter().filter(|&&p| p > 0).count()
    })
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) redstone network solver.
///
/// Returns the number of powered nodes, or `-1` if disabled or invalid buffers.
#[mocha_native(class = crate::package::ENGINE_REDSTONE)]
pub fn solve_redstone_graph_raw(
    ext_power: &[i32],
    adj_offsets: &[i32],
    adj_indices: &[i32],
    out_power: &mut [i32],
) -> i32 {
    if !CremaModule::Redstone.is_enabled() || ext_power.is_empty() || out_power.len() < ext_power.len()
    {
        return -1;
    }
    let powered = solve_redstone_graph(ext_power, adj_offsets, adj_indices, out_power);
    stats::record_redstone();
    powered as i32
}

struct WireNode {
    pos: (i32, i32, i32),
    old_power: i32,
    ext_power: i32,
    adj_start: i32,
    adj_end: i32,
}

/// Real MC 26.3 Mixin entrypoint for `DefaultRedstoneWireEvaluator#updatePowerStrength`.
///
/// Discovers the connected redstone dust component starting from `pos`, solves all
/// final power levels in one Rust 16-bucket BFS sweep, writes back only changed wires
/// (`level.setBlock(pos, state.setValue(POWER, p), 2)`), and emits deduplicated
/// `level.updateNeighborsAt(p, wireBlock)` notifications.
#[mocha_native(class = crate::package::ENGINE_REDSTONE)]
pub fn update_wire_power_object(
    ctx: &mut NativeContext,
    evaluator_obj: JvmObject,
    level_obj: JvmObject,
    pos_obj: JvmObject,
    state_obj: JvmObject,
) -> Result<bool, NativeError> {
    if !CremaModule::Redstone.is_enabled() {
        return Ok(false);
    }

    // Re-entrant call during our own `updateNeighborsAt` writeback: skip redundant flood.
    if IN_REDSTONE_SOLVE.with(Cell::get) {
        return Ok(true);
    }

    let mut env = ctx.env()?;
    let handled = evaluator_obj.with_jobject(|evaluator| {
        level_obj.with_jobject(|level| {
            pos_obj.with_jobject(|pos| {
                state_obj.with_jobject(|state| {
                    if evaluator.is_null()
                        || level.is_null()
                        || pos.is_null()
                        || state.is_null()
                    {
                        return Ok::<_, NativeError>(false);
                    }

                    let wire_block = McRedstoneWireEvaluator::wire_block(&mut env, evaluator)?;
                    let power_prop = McRedstoneWireBlock::power_prop(&mut env)?;
                    if wire_block.is_null() || power_prop.is_null() {
                        return Ok(false);
                    }

                    let start_x = McBlockPos::get_x(&mut env, pos)?;
                    let start_y = McBlockPos::get_y(&mut env, pos)?;
                    let start_z = McBlockPos::get_z(&mut env, pos)?;

                    // Helper to check if a BlockState belongs to `wire_block`.
                    let is_wire =
                        |env: &mut mocha_jvm::jni::JNIEnv<'_>, bs: &JObject<'_>| -> Result<bool, NativeError> {
                            if bs.is_null() {
                                return Ok(false);
                            }
                            let blk = McBlockState::get_block(env, bs)?;
                            Ok(env.is_same_object(&blk, &wire_block)?)
                        };

                    let read_power =
                        |env: &mut mocha_jvm::jni::JNIEnv<'_>, bs: &JObject<'_>| -> Result<i32, NativeError> {
                            let val = McBlockState::get_value(env, bs, &power_prop)?;
                            if val.is_null() {
                                return Ok(0);
                            }
                            JavaInteger::int_value(env, &val)
                        };

                    if !is_wire(&mut env, state)? {
                        return Ok(false);
                    }

                    let mut node_map: HashMap<(i32, i32, i32), usize> = HashMap::with_capacity(64);
                    let mut nodes: Vec<WireNode> = Vec::with_capacity(64);
                    let mut adj_indices: Vec<i32> = Vec::with_capacity(256);

                    let start_old = read_power(&mut env, state)?;
                    let start_ext = McRedstoneWireEvaluator::get_block_signal(
                        &mut env, evaluator, level, pos,
                    )?;
                    node_map.insert((start_x, start_y, start_z), 0);
                    nodes.push(WireNode {
                        pos: (start_x, start_y, start_z),
                        old_power: start_old,
                        ext_power: start_ext,
                        adj_start: 0,
                        adj_end: 0,
                    });

                    // BFS component discovery over connected redstone dust.
                    let mut cursor = 0usize;
                    while cursor < nodes.len() {
                        let (cx, cy, cz) = nodes[cursor].pos;
                        let adj_start = adj_indices.len() as i32;

                        // Check whether the block directly above `(cx, cy + 1, cz)` blocks step-up.
                        let above_pos = McBlockPos::new(&mut env, cx, cy + 1, cz)?;
                        let above_state = McLevel::get_block_state(&mut env, level, &above_pos)?;
                        let above_solid = !above_state.is_null()
                            && McBlockState::is_solid_render(&mut env, &above_state)?;

                        for &(dx, dz) in &HORIZ_DIRS {
                            let nx = cx + dx;
                            let nz = cz + dz;
                            let side_pos = McBlockPos::new(&mut env, nx, cy, nz)?;
                            let side_state = McLevel::get_block_state(&mut env, level, &side_pos)?;
                            let side_solid = !side_state.is_null()
                                && McBlockState::is_solid_render(&mut env, &side_state)?;

                            // Candidate neighbor positions matching MC redstone wire connectivity:
                            // 1) Same level `(nx, cy, nz)`
                            // 2) Step up `(nx, cy + 1, nz)` if `!above_solid`
                            // 3) Step down `(nx, cy - 1, nz)` if `!side_solid`
                            let mut try_wire = |tx: i32, ty: i32, tz: i32, cached_state: Option<&JObject<'_>>| -> Result<bool, NativeError> {
                                if let Some(&existing_idx) = node_map.get(&(tx, ty, tz)) {
                                    adj_indices.push(existing_idx as i32);
                                    return Ok(true);
                                }
                                let tpos = McBlockPos::new(&mut env, tx, ty, tz)?;
                                let is_w = if let Some(st) = cached_state {
                                    is_wire(&mut env, st)?
                                } else {
                                    let st = McLevel::get_block_state(&mut env, level, &tpos)?;
                                    is_wire(&mut env, &st)?
                                };
                                if !is_w {
                                    return Ok(false);
                                }
                                if nodes.len() >= MAX_NETWORK_NODES {
                                    return Ok(false);
                                }
                                let st = if let Some(st) = cached_state {
                                    read_power(&mut env, st)?
                                } else {
                                    let st = McLevel::get_block_state(&mut env, level, &tpos)?;
                                    read_power(&mut env, &st)?
                                };
                                let ext = McRedstoneWireEvaluator::get_block_signal(
                                    &mut env, evaluator, level, &tpos,
                                )?;
                                let new_idx = nodes.len();
                                node_map.insert((tx, ty, tz), new_idx);
                                nodes.push(WireNode {
                                    pos: (tx, ty, tz),
                                    old_power: st,
                                    ext_power: ext,
                                    adj_start: 0,
                                    adj_end: 0,
                                });
                                adj_indices.push(new_idx as i32);
                                Ok(true)
                            };

                            if try_wire(nx, cy, nz, Some(&side_state))? {
                                continue;
                            }
                            if !above_solid {
                                let _ = try_wire(nx, cy + 1, nz, None)?;
                            }
                            if !side_solid {
                                let _ = try_wire(nx, cy - 1, nz, None)?;
                            }
                        }

                        nodes[cursor].adj_start = adj_start;
                        nodes[cursor].adj_end = adj_indices.len() as i32;
                        cursor += 1;

                        // If component exceeds cap, bail cleanly to vanilla before any mutation.
                        if nodes.len() >= MAX_NETWORK_NODES {
                            return Ok(false);
                        }
                    }

                    // Build CSR offsets and solve all wire powers in one 16-bucket Rust pass.
                    let n = nodes.len();
                    let mut ext_power = Vec::with_capacity(n);
                    let mut adj_offsets = Vec::with_capacity(n + 1);
                    for node in &nodes {
                        ext_power.push(node.ext_power);
                        adj_offsets.push(node.adj_start);
                    }
                    adj_offsets.push(adj_indices.len() as i32);

                    let mut new_power = vec![0i32; n];
                    solve_redstone_graph(&ext_power, &adj_offsets, &adj_indices, &mut new_power);

                    // Collect changed wires; if none changed, we're done with zero world mutations!
                    let mut changed: Vec<usize> = Vec::new();
                    for i in 0..n {
                        if new_power[i] != nodes[i].old_power {
                            changed.push(i);
                        }
                    }
                    if changed.is_empty() {
                        stats::record_redstone();
                        return Ok(true);
                    }

                    // Write back changed wire states & emit deduplicated neighbor updates under guard.
                    IN_REDSTONE_SOLVE.with(|g| g.set(true));
                    let write_res: Result<(), NativeError> = (|| {
                        let mut notify_positions: HashSet<(i32, i32, i32)> =
                            HashSet::with_capacity(changed.len() * 6);

                        for &idx in &changed {
                            let (wx, wy, wz) = nodes[idx].pos;
                            let wpos = McBlockPos::new(&mut env, wx, wy, wz)?;
                            let cur_state = McLevel::get_block_state(&mut env, level, &wpos)?;
                            if is_wire(&mut env, &cur_state)? {
                                let p_obj = JavaInteger::value_of(&mut env, new_power[idx])?;
                                let updated_state =
                                    McBlockState::set_value(&mut env, &cur_state, &power_prop, &p_obj)?;
                                let _ = McLevel::set_block(&mut env, level, &wpos, &updated_state, 2)?;
                            }
                            notify_positions.insert((wx, wy, wz));
                            for &(dx, dy, dz) in &SIX_DIRS {
                                notify_positions.insert((wx + dx, wy + dy, wz + dz));
                            }
                        }

                        for (nx, ny, nz) in notify_positions {
                            let npos = McBlockPos::new(&mut env, nx, ny, nz)?;
                            McLevel::update_neighbors_at(&mut env, level, &npos, &wire_block)?;
                        }
                        Ok(())
                    })();
                    IN_REDSTONE_SOLVE.with(|g| g.set(false));
                    write_res?;

                    stats::record_redstone();
                    Ok(true)
                })
            })
        })
    });

    match handled {
        Ok(v) => Ok(v),
        Err(err) => {
            IN_REDSTONE_SOLVE.with(|g| g.set(false));
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[crema] redstone solver fallback: {}", err.message());
            }
            Ok(false)
        }
    }
}
