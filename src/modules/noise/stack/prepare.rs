//! Per-layer coordinate tables and Y-lattice face preparation shared by the
//! full-column and packet evaluators.

use std::cell::RefCell;
use std::sync::Arc;

use super::super::perlin::{
    GRAD_XF, GRAD_ZF, compute_fudge_y, lerp_f32, smoothstep_f32, wrap_coord,
};
use super::super::{NoiseScale, VolumeGrid};
use super::NoiseLayerSpec;

pub(super) struct PreparedLayerY {
    /// Precomputed contiguous `(yi, start, end)` runs for branchless AVX2 inner loops.
    pub(super) y_runs: Vec<(usize, usize, usize)>,
    pub(super) yi: Vec<usize>,
    /// Per-voxel Y fraction, stored separately for contiguous AVX2 loads.
    pub(super) yf: Vec<f32>,
    /// Per-voxel smoothstep factor, stored separately for contiguous AVX2 loads.
    pub(super) v: Vec<f32>,
    /// One flag per 8-lane packet: all lanes land in the same Y lattice cell.
    pub(super) uniform_cell: Vec<bool>,
}

#[derive(Clone, Copy)]
pub(super) struct AxisEntry {
    pub(super) i: usize,
    pub(super) f: f32,
    pub(super) u: f32,
}

pub(super) enum AxisPrep {
    Scalar(AxisEntry),
    Table(Vec<AxisEntry>),
}

impl AxisPrep {
    #[inline(always)]
    pub(super) fn get(&self, index: usize) -> AxisEntry {
        match self {
            Self::Scalar(entry) => {
                debug_assert_eq!(index, 0);
                *entry
            }
            Self::Table(entries) => entries[index],
        }
    }
}

pub(super) struct PreparedLayer<'a> {
    pub(super) p16: &'a [u16; 512],
    pub(super) gy_pair: &'a [[f32; 2]; 512],
    pub(super) amplitude: f32,
    pub(super) x: AxisPrep,
    pub(super) z: AxisPrep,
    pub(super) y: Arc<PreparedLayerY>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct YCacheKey {
    id: u64,
    min_y: i32,
    size_y: usize,
    step_y: i32,
    eff_y: u64,
}

const Y_CACHE_CAPACITY: usize = 128;

thread_local! {
    static Y_CACHE: RefCell<Vec<(YCacheKey, Arc<PreparedLayerY>)>> = const { RefCell::new(Vec::new()) };
}

fn prepare_y(
    layer: &NoiseLayerSpec,
    min_y: i32,
    size_y: usize,
    step_y: i32,
    eff_y: f64,
) -> Arc<PreparedLayerY> {
    let key = YCacheKey {
        id: layer.id,
        min_y,
        size_y,
        step_y,
        eff_y: eff_y.to_bits(),
    };
    Y_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(index) = cache.iter().rposition(|(cached, _)| *cached == key) {
            let entry = cache.remove(index);
            let y = entry.1.clone();
            cache.push(entry);
            return y;
        }
        let y = Arc::new(compute_y(layer, min_y, size_y, step_y, eff_y));
        if cache.len() >= Y_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push((key, y.clone()));
        y
    })
}

fn compute_y(
    layer: &NoiseLayerSpec,
    min_y: i32,
    size_y: usize,
    step_y: i32,
    eff_y: f64,
) -> PreparedLayerY {
    let mut yi = Vec::with_capacity(size_y);
    let mut yf_out = Vec::with_capacity(size_y);
    let mut v_out = Vec::with_capacity(size_y);
    match layer.fudge_y_scale {
        Some(fudge_scale) => {
            for iy in 0..size_y {
                let y_raw = (min_y + (iy as i32) * step_y) as f64 * eff_y;
                let wy = wrap_coord(y_raw) + layer.offset_y;
                let y_floor = wy.floor();
                let y_frac = wy - y_floor;
                let yf = y_frac as f32;
                let y_fudged = (y_frac - compute_fudge_y(y_raw, y_frac, fudge_scale)) as f32;
                yi.push((y_floor as i32 & 255) as usize);
                yf_out.push(y_fudged);
                v_out.push(smoothstep_f32(yf));
            }
        }
        None => {
            for iy in 0..size_y {
                let wy = wrap_coord((min_y + (iy as i32) * step_y) as f64 * eff_y) + layer.offset_y;
                let y_floor = wy.floor();
                let yf = (wy - y_floor) as f32;
                yi.push((y_floor as i32 & 255) as usize);
                yf_out.push(yf);
                v_out.push(smoothstep_f32(yf));
            }
        }
    }

    let mut y_runs: Vec<(usize, usize, usize)> = Vec::with_capacity(size_y.min(64));
    let mut run_start = 0usize;
    while run_start < size_y {
        let cur_yi = yi[run_start];
        let mut run_end = run_start + 1;
        while run_end < size_y && yi[run_end] == cur_yi {
            run_end += 1;
        }
        y_runs.push((cur_yi, run_start, run_end));
        run_start = run_end;
    }
    let mut uniform_cell = Vec::with_capacity(size_y.div_ceil(8));
    let max_y = size_y.saturating_sub(1);
    let mut iy0 = 0usize;
    while iy0 < size_y {
        let first = yi[iy0.min(max_y)];
        let mut uniform = true;
        for lane in 1..8 {
            if yi[(iy0 + lane).min(max_y)] != first {
                uniform = false;
                break;
            }
        }
        uniform_cell.push(uniform);
        iy0 += 8;
    }
    PreparedLayerY {
        y_runs,
        yi,
        yf: yf_out,
        v: v_out,
        uniform_cell,
    }
}

impl<'a> PreparedLayer<'a> {
    pub(super) fn prepare(layer: &'a NoiseLayerSpec, grid: VolumeGrid, scale: NoiseScale) -> Self {
        let (size_x, size_y, size_z) = (grid.size.x, grid.size.y, grid.size.z);
        let (min_x, min_y, min_z) = (grid.min.x, grid.min.y, grid.min.z);
        let (step_x, step_y, step_z) = (grid.step.x, grid.step.y, grid.step.z);
        let eff_xz = scale.xz * layer.frequency;
        let eff_y = scale.y * layer.frequency;
        let eff_amp = scale.amplitude * layer.amplitude;

        let x = build_axis(size_x, min_x, step_x, eff_xz, layer.offset_x);
        let z = build_axis(size_z, min_z, step_z, eff_xz, layer.offset_z);

        let y = prepare_y(layer, min_y, size_y, step_y, eff_y);
        Self {
            p16: &layer.p16,
            gy_pair: &layer.gy_pair,
            amplitude: eff_amp,
            x,
            z,
            y,
        }
    }
}

fn build_axis(size: usize, min: i32, step: i32, eff: f64, offset: f64) -> AxisPrep {
    let entry = |index: usize| {
        let coord = wrap_coord((min + (index as i32) * step) as f64 * eff) + offset;
        let floor = coord.floor();
        let f = (coord - floor) as f32;
        AxisEntry {
            i: (floor as i32 & 255) as usize,
            f,
            u: smoothstep_f32(f),
        }
    };
    if size == 1 {
        return AxisPrep::Scalar(entry(0));
    }
    let mut entries = Vec::with_capacity(size);
    for index in 0..size {
        entries.push(entry(index));
    }
    AxisPrep::Table(entries)
}

/// Per-column X/Z gradient dot products. For a fixed `(ix, iz)` the X/Z
/// factors are constant, so the four Y-corner planes reduce to table lookups.
#[inline(always)]
pub(super) fn build_dot_tables(xf: f32, zf: f32, xf1: f32, zf1: f32) -> [[f32; 16]; 4] {
    let mut t = [[0f32; 16]; 4];
    for h in 0..16 {
        let gx = GRAD_XF[h];
        let gz = GRAD_ZF[h];
        t[0][h] = gx * xf + gz * zf;
        t[1][h] = gx * xf1 + gz * zf;
        t[2][h] = gx * xf + gz * zf1;
        t[3][h] = gx * xf1 + gz * zf1;
    }
    t
}

/// Collapses one Y-lattice face into `[xz, y]`.
///
/// Adjacent Y-cells share a face: the top face of cell `yi` is the bottom
/// face of cell `yi + 1`, so the column walker computes each face once.
#[inline(always)]
pub(super) fn prepare_face(
    p16: &[u16; 512],
    gy_pair: &[[f32; 2]; 512],
    dot: &[[f32; 16]; 4],
    u: f32,
    w: f32,
    px0: usize,
    px1: usize,
    y_face: usize,
    zi: usize,
) -> [f32; 2] {
    let t = y_face & 255;
    let ra = p16[px0 + t];
    let rb = p16[px1 + t];
    let aa = (ra & 0xff) as usize + zi;
    let ba = (rb & 0xff) as usize + zi;

    let qaa = p16[aa];
    let qba = p16[ba];

    let h00 = (qaa & 0xf) as usize;
    let h01 = ((qaa >> 8) & 0xf) as usize;
    let h10 = (qba & 0xf) as usize;
    let h11 = ((qba >> 8) & 0xf) as usize;

    let xz = lerp_f32(
        w,
        lerp_f32(u, dot[0][h00], dot[1][h10]),
        lerp_f32(u, dot[2][h01], dot[3][h11]),
    );
    let gy_a = gy_pair[aa];
    let gy_b = gy_pair[ba];
    let y = lerp_f32(
        w,
        lerp_f32(u, gy_a[0], gy_b[0]),
        lerp_f32(u, gy_a[1], gy_b[1]),
    );
    [xz, y]
}

/// Precomputed multi-octave Perlin tables for zero-allocation L1-hot 8-lane packet evaluation.
#[derive(Clone, Copy)]
pub(crate) struct FaceCarry {
    /// Y lattice cell whose bottom/top faces are cached, or `usize::MAX`.
    pub(crate) cell: usize,
    pub(crate) bot: [f32; 2],
    pub(crate) top: [f32; 2],
}

impl FaceCarry {
    pub(crate) const EMPTY: Self = Self {
        cell: usize::MAX,
        bot: [0.0; 2],
        top: [0.0; 2],
    };
}

/// Per-column constants shared by every 8-lane packet of one layer.
#[derive(Clone, Copy)]
pub(crate) struct ColumnLayer {
    pub(crate) dot: [[f32; 16]; 4],
    pub(crate) px0: usize,
    pub(crate) px1: usize,
    pub(crate) u: f32,
    pub(crate) w: f32,
    pub(crate) amp: f32,
}

impl ColumnLayer {
    pub(crate) const EMPTY: Self = Self {
        dot: [[0.0; 16]; 4],
        px0: 0,
        px1: 0,
        u: 0.0,
        w: 0.0,
        amp: 0.0,
    };
}

/// Returns the four interpolation coefficients for one Y lattice cell.
///
/// `FaceCarry` keeps both faces of the current cell, so walking many packets
/// inside a tall low-frequency cell prepares at most two faces per cell
/// instead of two per packet.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn cell_faces(
    p16: &[u16; 512],
    gy_pair: &[[f32; 2]; 512],
    dot: &[[f32; 16]; 4],
    u: f32,
    w: f32,
    px0: usize,
    px1: usize,
    yi: usize,
    zi: usize,
    state: &mut FaceCarry,
) -> [f32; 4] {
    if state.cell == yi {
        return [state.bot[0], state.bot[1], state.top[0], state.top[1]];
    }
    let bot = if state.cell != usize::MAX && (state.cell + 1) & 255 == yi {
        state.top
    } else {
        prepare_face(p16, gy_pair, dot, u, w, px0, px1, yi, zi)
    };
    let top_y = (yi + 1) & 255;
    let top = prepare_face(p16, gy_pair, dot, u, w, px0, px1, top_y, zi);
    *state = FaceCarry { cell: yi, bot, top };
    [bot[0], bot[1], top[0], top[1]]
}
