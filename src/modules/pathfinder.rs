//! Zero-allocation flat-array 3D A* grid pathfinder engine.
//!
//! Vanilla Minecraft's `PathFinder` allocates heap `Node` objects and probes an
//! `Int2ObjectMap` for every visited voxel. Crema uses `thread_local!` flat arrays
//! with a generation stamp ($O(1)$ reset between queries) and a compact binary
//! min-heap, exposed via zero-JNI Panama FFM (`Linker.Option.critical(true)`).

use std::cell::RefCell;

use mocha_jvm::mocha_native;

use crate::config::CremaModule;
use crate::stats;

struct AstarScratch {
    stamp: Vec<u32>,
    closed_stamp: Vec<u32>,
    g_score: Vec<f32>,
    came_from: Vec<i32>,
    heap: Vec<(f32, usize)>,
    epoch: u32,
}

impl AstarScratch {
    fn new() -> Self {
        Self {
            stamp: Vec::new(),
            closed_stamp: Vec::new(),
            g_score: Vec::new(),
            came_from: Vec::new(),
            heap: Vec::with_capacity(512),
            epoch: 0,
        }
    }

    fn prepare(&mut self, len: usize) -> u32 {
        if self.stamp.len() < len {
            self.stamp.resize(len, 0);
            self.closed_stamp.resize(len, 0);
            self.g_score.resize(len, 0.0);
            self.came_from.resize(len, -1);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.closed_stamp.fill(0);
            self.epoch = 1;
        }
        self.heap.clear();
        self.epoch
    }

    #[inline(always)]
    fn push(&mut self, f: f32, idx: usize) {
        let mut i = self.heap.len();
        self.heap.push((f, idx));
        while i > 0 {
            let p = (i - 1) >> 1;
            if self.heap[p].0 <= f {
                break;
            }
            self.heap.swap(i, p);
            i = p;
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<(f32, usize)> {
        if self.heap.is_empty() {
            return None;
        }
        let top = self.heap.swap_remove(0);
        let len = self.heap.len();
        let mut i = 0;
        loop {
            let l = (i << 1) + 1;
            if l >= len {
                break;
            }
            let r = l + 1;
            let best = if r < len && self.heap[r].0 < self.heap[l].0 {
                r
            } else {
                l
            };
            if self.heap[i].0 <= self.heap[best].0 {
                break;
            }
            self.heap.swap(i, best);
            i = best;
        }
        Some(top)
    }
}

thread_local! {
    static ASTAR_SCRATCH: RefCell<AstarScratch> = RefCell::new(AstarScratch::new());
}

/// 3D grid descriptor for [`astar_grid_3d`].
#[derive(Copy, Clone, Debug)]
pub struct AstarGrid {
    pub sx: usize,
    pub sy: usize,
    pub sz: usize,
}

/// Pure-Rust 6-connected 3D A* over a flat YZX cost grid `(y * sz + z) * sx + x`.
///
/// - `costs[i] < 0.0` or `NaN` marks an impassable obstacle; `>= 0.0` is extra traversal malus.
/// - Writes the reconstructed path (start → goal) into `out_path` and returns its length,
///   or `0` if unreachable within `max_visited` expansions.
pub fn astar_grid_3d(
    costs: &[f32],
    grid: AstarGrid,
    start_idx: usize,
    goal_idx: usize,
    max_visited: usize,
    out_path: &mut [i32],
) -> usize {
    let total = grid.sx * grid.sy * grid.sz;
    if total == 0
        || costs.len() < total
        || start_idx >= total
        || goal_idx >= total
        || out_path.is_empty()
    {
        return 0;
    }
    if start_idx == goal_idx {
        out_path[0] = start_idx as i32;
        return 1;
    }

    let stride_z = grid.sx;
    let stride_y = grid.sx * grid.sz;
    let gx = (goal_idx % grid.sx) as i32;
    let gz = ((goal_idx / grid.sx) % grid.sz) as i32;
    let gy = (goal_idx / stride_y) as i32;

    let heuristic = |idx: usize| -> f32 {
        let x = (idx % grid.sx) as i32;
        let z = ((idx / grid.sx) % grid.sz) as i32;
        let y = (idx / stride_y) as i32;
        ((x - gx).abs() + (y - gy).abs() + (z - gz).abs()) as f32
    };

    ASTAR_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let epoch = s.prepare(total);

        s.stamp[start_idx] = epoch;
        s.g_score[start_idx] = 0.0;
        s.came_from[start_idx] = -1;
        let h0 = heuristic(start_idx);
        s.push(h0, start_idx);

        let mut visited = 0usize;
        let mut best_node = start_idx;
        let mut best_h = h0;
        let mut reached = false;

        while let Some((_, u)) = s.pop() {
            if s.closed_stamp[u] == epoch {
                continue;
            }
            s.closed_stamp[u] = epoch;
            if u == goal_idx {
                best_node = u;
                reached = true;
                break;
            }
            visited += 1;
            if visited >= max_visited {
                break;
            }

            let cur_g = s.g_score[u];
            let x = u % grid.sx;
            let z = (u / grid.sx) % grid.sz;
            let y = u / stride_y;

            let mut neighbors = [usize::MAX; 6];
            let mut n_count = 0usize;
            if x > 0 {
                neighbors[n_count] = u - 1;
                n_count += 1;
            }
            if x + 1 < grid.sx {
                neighbors[n_count] = u + 1;
                n_count += 1;
            }
            if z > 0 {
                neighbors[n_count] = u - stride_z;
                n_count += 1;
            }
            if z + 1 < grid.sz {
                neighbors[n_count] = u + stride_z;
                n_count += 1;
            }
            if y > 0 {
                neighbors[n_count] = u - stride_y;
                n_count += 1;
            }
            if y + 1 < grid.sy {
                neighbors[n_count] = u + stride_y;
                n_count += 1;
            }

            for &v in &neighbors[..n_count] {
                if s.closed_stamp[v] == epoch {
                    continue;
                }
                let malus = costs[v];
                if malus < 0.0 || malus.is_nan() {
                    continue;
                }
                let tentative_g = cur_g + 1.0 + malus;
                if s.stamp[v] != epoch || tentative_g < s.g_score[v] {
                    s.stamp[v] = epoch;
                    s.g_score[v] = tentative_g;
                    s.came_from[v] = u as i32;
                    let h = heuristic(v);
                    if h < best_h {
                        best_h = h;
                        best_node = v;
                    }
                    // MC PathFinder uses 1.5f heuristic fudging for faster goal convergence.
                    s.push(tentative_g + h * 1.5, v);
                }
            }
        }

        if !reached && best_node == start_idx {
            return 0;
        }

        let mut len = 0usize;
        let mut cur = best_node as i32;
        while cur >= 0 && len < out_path.len() {
            out_path[len] = cur;
            len += 1;
            if cur as usize == start_idx {
                break;
            }
            cur = s.came_from[cur as usize];
        }
        out_path[..len].reverse();
        len
    })
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) 3D A* pathfinder.
///
/// Returns the number of path cells written into `out_path`, or `-1` if disabled/invalid.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_PATHFINDER)]
pub fn astar_grid_3d_raw(
    costs: &[f32],
    sx: i32,
    sy: i32,
    sz: i32,
    start_idx: i32,
    goal_idx: i32,
    max_visited: i32,
    out_path: &mut [i32],
) -> i32 {
    if !CremaModule::Collision.is_enabled()
        || sx <= 0
        || sy <= 0
        || sz <= 0
        || start_idx < 0
        || goal_idx < 0
        || max_visited <= 0
    {
        return -1;
    }
    let len = astar_grid_3d(
        costs,
        AstarGrid {
            sx: sx as usize,
            sy: sy as usize,
            sz: sz as usize,
        },
        start_idx as usize,
        goal_idx as usize,
        max_visited as usize,
        out_path,
    );
    stats::record_collision();
    len as i32
}

// ---------------------------------------------------------------------------
// Shared 3D Flow Field Pathfinding (O(1) per-mob lookup for dense hordes)
// ---------------------------------------------------------------------------

/// Multi-source 3D Dijkstra flow-field solver over a flat `(y * sz + z) * sx + x` grid.
///
/// Writes the optimal next-step direction for every reachable cell into `out_dir`:
/// - `0 = +X`, `1 = -X`, `2 = +Z`, `3 = -Z`, `4 = +Y`, `5 = -Y`
/// - `-1 = goal cell or unreachable`
///
/// Once computed for a shared target (e.g., player or village bell), any number of mobs
/// can navigate in `O(1)` per tick instead of running `M` redundant 3D A* searches.
/// Returns the number of reachable cells populated.
#[derive(Copy, Clone)]
struct FlowNode {
    f: f32,
    idx: u32,
}

impl PartialEq for FlowNode {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits() && self.idx == other.idx
    }
}
impl Eq for FlowNode {}
impl PartialOrd for FlowNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FlowNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.f.total_cmp(&self.f)
    }
}

pub fn compute_flow_field_3d(
    costs: &[f32],
    grid: AstarGrid,
    goals: &[i32],
    max_dist: f32,
    out_dir: &mut [i8],
) -> usize {
    let total = grid.sx * grid.sy * grid.sz;
    if total == 0 || costs.len() < total || out_dir.len() < total || goals.is_empty() {
        return 0;
    }

    out_dir[..total].fill(-1);

    let mut dist = vec![f32::INFINITY; total];
    let mut heap: std::collections::BinaryHeap<FlowNode> =
        std::collections::BinaryHeap::with_capacity(total.min(4096));

    for &g in goals {
        let gi = g as usize;
        if g >= 0 && gi < total && costs[gi].is_finite() && costs[gi] > 0.0 {
            dist[gi] = 0.0;
            heap.push(FlowNode { f: 0.0, idx: gi as u32 });
        }
    }

    let stride_z = grid.sx;
    let stride_y = grid.sx * grid.sz;
    let mut reached = 0usize;

    while let Some(FlowNode { f: d, idx }) = heap.pop() {
        let u = idx as usize;
        if d > dist[u] || d > max_dist {
            continue;
        }
        reached += 1;

        let x = u % grid.sx;
        let rem = u / grid.sx;
        let z = rem % grid.sz;
        let y = rem / grid.sz;

        // Neighbor offsets paired with the reverse direction a mob at `n` takes to step into `u`.
        let neighbors: [(bool, usize, i8); 6] = [
            (x + 1 < grid.sx, u.wrapping_add(1), 1),        // n is +X from u -> mob steps -X (1)
            (x > 0, u.wrapping_sub(1), 0),                  // n is -X from u -> mob steps +X (0)
            (z + 1 < grid.sz, u.wrapping_add(stride_z), 3), // n is +Z from u -> mob steps -Z (3)
            (z > 0, u.wrapping_sub(stride_z), 2),           // n is -Z from u -> mob steps +Z (2)
            (y + 1 < grid.sy, u.wrapping_add(stride_y), 5), // n is +Y from u -> mob steps -Y (5)
            (y > 0, u.wrapping_sub(stride_y), 4),           // n is -Y from u -> mob steps +Y (4)
        ];

        for (valid, n, dir_to_u) in neighbors {
            if !valid {
                continue;
            }
            let c = costs[n];
            if !c.is_finite() || c <= 0.0 {
                continue;
            }
            let nd = d + c;
            if nd < dist[n] && nd <= max_dist {
                dist[n] = nd;
                out_dir[n] = dir_to_u;
                heap.push(FlowNode {
                    f: nd,
                    idx: n as u32,
                });
            }
        }
    }

    reached
}

/// Zero-JNI Panama FFM (`Linker.Option.critical(true)`) shared 3D flow-field solver.
///
/// Returns the number of reachable cells written to `out_dir`, or `-1` if disabled/invalid.
#[allow(clippy::too_many_arguments)]
#[mocha_native(class = crate::package::ENGINE_PATHFINDER)]
pub fn compute_flow_field_3d_raw(
    costs: &[f32],
    sx: i32,
    sy: i32,
    sz: i32,
    goals: &[i32],
    max_dist: f32,
    out_dir: &mut [i8],
) -> i32 {
    if !CremaModule::Collision.is_enabled() || sx <= 0 || sy <= 0 || sz <= 0 || max_dist <= 0.0 {
        return -1;
    }
    let reached = compute_flow_field_3d(
        costs,
        AstarGrid {
            sx: sx as usize,
            sy: sy as usize,
            sz: sz as usize,
        },
        goals,
        max_dist,
        out_dir,
    );
    stats::record_collision();
    reached as i32
}
