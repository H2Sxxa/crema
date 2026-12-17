//! Aquifer cell candidate selection and per-block substance classification.

use super::{
    AquiferSampler, CODE_NULL, FluidKind, FluidStatus, SafeSpan, SamplerResult, encode, grid_x,
    grid_y, grid_z,
};

const FLOWING_UPDATE_SIMILARITY: f64 = -0.76;
/// Distance gap that pushes `similarity` below `FLOWING_UPDATE_SIMILARITY`.
const SAFE_DISTANCE_GAP: i32 = 45;

#[derive(Clone, Copy)]
pub(super) struct Candidate {
    slot: usize,
    base_distance: i32,
    location_y: i32,
}

pub(super) const UNSET_CANDIDATE: Candidate = Candidate {
    slot: usize::MAX,
    base_distance: 0,
    location_y: 0,
};

#[inline(always)]
fn similarity(a: i32, b: i32) -> f64 {
    1.0 - (b - a) as f64 / 25.0
}

impl AquiferSampler {
    #[inline]
    fn candidate_cells(&mut self, x: i32, z: i32, gy: i32) -> SamplerResult<[Candidate; 12]> {
        let gx = grid_x(x - 5);
        let gz = grid_z(z - 5);
        let mut candidates = [UNSET_CANDIDATE; 12];
        let mut next = 0usize;
        for i in 0..=1 {
            for j in -1..=1 {
                for k in 0..=1 {
                    let cell_x = gx + i;
                    let cell_y = gy + j;
                    let cell_z = gz + k;
                    let Some(slot) = self.index(cell_x, cell_y, cell_z) else {
                        return Err(());
                    };
                    let location = self.location(slot, cell_x, cell_y, cell_z);
                    let dx = location.x - x;
                    let dz = location.z - z;
                    candidates[next] = Candidate {
                        slot,
                        base_distance: dx * dx + dz * dz,
                        location_y: location.y,
                    };
                    next += 1;
                }
            }
        }
        Ok(candidates)
    }

    #[inline]
    pub(super) fn update_candidates(
        &mut self,
        x: i32,
        z: i32,
        gy: i32,
        cached_gy: i32,
        candidates: &mut [Candidate; 12],
    ) -> SamplerResult<()> {
        if gy != cached_gy + 1 {
            if cached_gy != i32::MIN && gy == cached_gy - 1 {
                candidates[4] = candidates[2];
                candidates[5] = candidates[3];
                candidates[10] = candidates[8];
                candidates[11] = candidates[9];
                candidates[2] = candidates[0];
                candidates[3] = candidates[1];
                candidates[8] = candidates[6];
                candidates[9] = candidates[7];

                let gx = grid_x(x - 5);
                let gz = grid_z(z - 5);
                for i in 0..=1 {
                    for k in 0..=1 {
                        let cell_x = gx + i;
                        let cell_y = gy - 1;
                        let cell_z = gz + k;
                        let Some(slot) = self.index(cell_x, cell_y, cell_z) else {
                            return Err(());
                        };
                        let location = self.location(slot, cell_x, cell_y, cell_z);
                        let dx = location.x - x;
                        let dz = location.z - z;
                        candidates[i as usize * 6 + k as usize] = Candidate {
                            slot,
                            base_distance: dx * dx + dz * dz,
                            location_y: location.y,
                        };
                    }
                }
                return Ok(());
            }
            *candidates = self.candidate_cells(x, z, gy)?;
            return Ok(());
        }

        candidates[0] = candidates[2];
        candidates[1] = candidates[3];
        candidates[6] = candidates[8];
        candidates[7] = candidates[9];
        candidates[2] = candidates[4];
        candidates[3] = candidates[5];
        candidates[8] = candidates[10];
        candidates[9] = candidates[11];

        let gx = grid_x(x - 5);
        let gz = grid_z(z - 5);
        for i in 0..=1 {
            for k in 0..=1 {
                let cell_x = gx + i;
                let cell_y = gy + 1;
                let cell_z = gz + k;
                let Some(slot) = self.index(cell_x, cell_y, cell_z) else {
                    return Err(());
                };
                let location = self.location(slot, cell_x, cell_y, cell_z);
                let dx = location.x - x;
                let dz = location.z - z;
                candidates[i as usize * 6 + 4 + k as usize] = Candidate {
                    slot,
                    base_distance: dx * dx + dz * dz,
                    location_y: location.y,
                };
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn safe_kind(&self, x: i32, z: i32, y: i32) -> Option<i32> {
        let span = self.safe_span?;
        (x == span.x && z == span.z && y >= span.y_lo && y <= span.y_hi)
            .then(|| span.status.at(y).code())
    }

    #[inline]
    fn cache_safe_column(
        &mut self,
        x: i32,
        z: i32,
        y: i32,
        candidates: &[Candidate; 12],
        nearest_slot: usize,
        nearest_distance: i32,
        status: FluidStatus,
    ) {
        let nearest = candidates
            .iter()
            .position(|candidate| candidate.slot == nearest_slot)
            .expect("nearest candidate is always in the candidate set");
        let nearest_y = candidates[nearest].location_y;
        let mut span = i32::MAX;
        for (index, candidate) in candidates.iter().enumerate() {
            if index == nearest {
                continue;
            }
            let rise = candidate.location_y - nearest_y;
            if rise <= 0 {
                continue;
            }
            let dy = candidate.location_y - y;
            let distance = candidate.base_distance + dy * dy;
            let gap = distance - nearest_distance - SAFE_DISTANCE_GAP;
            let step = rise * 2;
            if gap < step {
                span = 0;
                break;
            }
            span = span.min(gap / step);
        }
        span = span.min((grid_y(y + 1) + 1) * 12 - 2 - y);
        if span > 0 {
            self.safe_span = Some(SafeSpan {
                x,
                z,
                y_lo: y,
                y_hi: y.saturating_add(span),
                status,
            });
        }
    }

    #[inline(always)]
    pub(super) fn classify_below_surface(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        density: f64,
        candidates: &[Candidate; 12],
    ) -> SamplerResult<i32> {
        if let Some(code) = self.safe_kind(x, z, y) {
            return Ok(code);
        }
        let (distances, slots) = select_nearest(candidates, y);
        let status1 = self.get_aquifer_status(slots[0])?;
        if distances[1] - distances[0] >= SAFE_DISTANCE_GAP {
            self.cache_safe_column(x, z, y, candidates, slots[0], distances[0], status1);
            return Ok(encode(status1.at(y), false));
        }
        let sim1 = similarity(distances[0], distances[1]);
        let kind1 = status1.at(y);
        if sim1 <= 0.0 {
            let schedule = if sim1 >= FLOWING_UPDATE_SIMILARITY {
                status1 != self.get_aquifer_status(slots[1])?
            } else {
                false
            };
            return Ok(encode(kind1, schedule));
        }
        if kind1 == FluidKind::Water && self.picker_kind(y - 1) == FluidKind::Lava {
            return Ok(encode(kind1, true));
        }

        let status2 = self.get_aquifer_status(slots[1])?;
        let mut barrier = None;
        let mut pressure =
            sim1 * self.calculate_pressure(x, y, z, &mut barrier, status1, status2)?;
        if density + pressure > 0.0 {
            return Ok(CODE_NULL);
        }

        let status3 = self.get_aquifer_status(slots[2])?;
        let sim2 = similarity(distances[0], distances[2]);
        if sim2 > 0.0 {
            pressure =
                sim1 * sim2 * self.calculate_pressure(x, y, z, &mut barrier, status1, status3)?;
            if density + pressure > 0.0 {
                return Ok(CODE_NULL);
            }
        }

        let sim3 = similarity(distances[1], distances[2]);
        if sim3 > 0.0 {
            pressure =
                sim1 * sim3 * self.calculate_pressure(x, y, z, &mut barrier, status2, status3)?;
            if density + pressure > 0.0 {
                return Ok(CODE_NULL);
            }
        }

        let changed1 = status1 != status2;
        let changed2 = sim3 >= FLOWING_UPDATE_SIMILARITY && status2 != status3;
        let changed3 = sim2 >= FLOWING_UPDATE_SIMILARITY && status1 != status3;
        let schedule = changed1
            || changed2
            || changed3
            || (sim2 >= FLOWING_UPDATE_SIMILARITY
                && similarity(distances[0], distances[3]) >= FLOWING_UPDATE_SIMILARITY
                && status1 != self.get_aquifer_status(slots[3])?);
        Ok(encode(kind1, schedule))
    }
}

#[inline(always)]
fn select_nearest(candidates: &[Candidate; 12], y: i32) -> ([i32; 4], [usize; 4]) {
    let mut keys = [u64::MAX; 12];
    for (index, candidate) in candidates.iter().enumerate() {
        let dy = candidate.location_y - y;
        let distance = candidate.base_distance + dy * dy;
        keys[index] = ((distance as u32 as u64) << 4) | (15 - index as u64);
    }

    let mut distances = [0; 4];
    let mut slots = [0; 4];
    for position in 0..4 {
        let mut selected = u64::MAX;
        for key in keys {
            selected = selected.min(key);
        }
        let index = 15 - (selected & 0xF) as usize;
        distances[position] = (selected >> 4) as i32;
        slots[position] = candidates[index].slot;
        keys[index] = u64::MAX;
    }
    (distances, slots)
}
