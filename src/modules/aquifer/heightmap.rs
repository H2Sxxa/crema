//! Batched `Heightmap#update` replay for the three `doFill` block states.
//!
//! Vanilla updates both `OCEAN_FLOOR_WG` and `WORLD_SURFACE_WG` once per
//! non-air block while it walks each column top-down. The only state-dependent
//! input is the heightmap's opaque predicate, so we evaluate it once for
//! default/water/lava and then update the two `SimpleBitStorage` columns in
//! native memory. Downward scans only happen when overwriting a pre-existing
//! heightmap top; those rare probes still query the untouched chunk.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::JObject;
use mocha_jvm::{JvmObject, NativeError, with_array_critical, with_array_critical_mut};

use crate::bindings::jdk::JavaPredicate;
use crate::bindings::mc::{
    McChunkAccess, McHeightmap, McHeightmapTypes, McMutableBlockPos, McSimpleBitStorage,
};

const HEIGHTMAP_CELLS: usize = 256;

pub(super) struct HeightmapState {
    raw_data: JvmObject,
    predicate: JvmObject,
    bits: u32,
    values_per_word: usize,
    mask: u64,
    min_y: i32,
    opaque: [bool; 4],
    heights: [i32; HEIGHTMAP_CELLS],
}

impl HeightmapState {
    fn new(
        env: &mut JNIEnv<'_>,
        chunk: &JObject<'_>,
        kind: &JObject<'_>,
        min_y: i32,
        states: [&JObject<'_>; 3],
    ) -> Result<Option<Self>, NativeError> {
        let heightmap = McChunkAccess::get_or_create_heightmap_unprimed(env, chunk, kind)?;
        if heightmap.is_null() {
            return Ok(None);
        }
        let raw_heightmap = McHeightmap::data(env, &heightmap)?;
        if raw_heightmap.is_null() || !McSimpleBitStorage::is_instance(env, &raw_heightmap)? {
            return Ok(None);
        }
        let bits = McSimpleBitStorage::bits(env, &raw_heightmap)?;
        let size = McSimpleBitStorage::size(env, &raw_heightmap)?;
        let raw_data_obj = McSimpleBitStorage::data(env, &raw_heightmap)?;
        if !(1..=16).contains(&bits) || size != HEIGHTMAP_CELLS as i32 || raw_data_obj.is_null() {
            return Ok(None);
        }
        let predicate_obj = McHeightmap::is_opaque(env, &heightmap)?;
        if predicate_obj.is_null() {
            return Ok(None);
        }
        let mut opaque = [false; 4];
        for (kind_index, state) in [
            (0usize, states[0]),
            (2usize, states[1]),
            (3usize, states[2]),
        ] {
            opaque[kind_index] = JavaPredicate::test(env, &predicate_obj, state)?;
        }
        let raw_data = JvmObject::from_local(raw_data_obj);
        let predicate = JvmObject::from_local(predicate_obj);

        let values_per_word = (64 / bits) as usize;
        let mask = (1u64 << bits) - 1;
        let mut heights = [min_y; HEIGHTMAP_CELLS];
        raw_data.with_jobject(|raw| {
            with_array_critical::<u64, _>(env, raw, |words| {
                for (index, height) in heights.iter_mut().enumerate() {
                    let word = index / values_per_word;
                    if word >= words.len() {
                        break;
                    }
                    let shift = (index % values_per_word) * bits as usize;
                    let stored = ((words[word] >> shift) & mask) as i32;
                    *height = stored + min_y;
                }
            })
        })?;

        Ok(Some(Self {
            raw_data,
            predicate,
            bits: bits as u32,
            values_per_word,
            mask,
            min_y,
            opaque,
            heights,
        }))
    }

    fn scan_down(
        &self,
        env: &mut JNIEnv<'_>,
        chunk: &JObject<'_>,
        pos: &JObject<'_>,
        local_x: i32,
        y: i32,
        local_z: i32,
    ) -> Result<i32, NativeError> {
        let mut yy = y - 1;
        let found =
            self.predicate
                .with_jobject(|predicate| -> Result<Option<i32>, NativeError> {
                    while yy >= self.min_y {
                        let _ = McMutableBlockPos::set(env, pos, local_x, yy, local_z)?;
                        let state = McChunkAccess::get_block_state(env, chunk, pos)?;
                        if JavaPredicate::test(env, predicate, &state)? {
                            return Ok(Some(yy + 1));
                        }
                        yy -= 1;
                    }
                    Ok(None)
                })?;
        Ok(found.unwrap_or(self.min_y))
    }

    fn apply(&self, env: &mut JNIEnv<'_>) -> Result<(), NativeError> {
        let bits = self.bits as usize;
        let mask = self.mask;
        let min_y = self.min_y;
        let values_per_word = self.values_per_word;
        self.raw_data.with_jobject(|raw| {
            with_array_critical_mut::<u64, _>(env, raw, |words| {
                words.fill(0);
                for (index, &height) in self.heights.iter().enumerate() {
                    let word = index / values_per_word;
                    if word >= words.len() {
                        break;
                    }
                    let shift = (index % values_per_word) * bits;
                    let stored = ((height - min_y).max(0) as u64) & mask;
                    words[word] |= stored << shift;
                }
            })
        })
    }
}

pub(super) struct HeightmapPair {
    ocean: HeightmapState,
    surface: HeightmapState,
}

impl HeightmapPair {
    pub(super) fn new(
        env: &mut JNIEnv<'_>,
        chunk: &JObject<'_>,
        states: [&JObject<'_>; 3],
        min_y: i32,
    ) -> Result<Option<Self>, NativeError> {
        let ocean_type = McHeightmapTypes::ocean_floor_wg(env)?;
        let surface_type = McHeightmapTypes::world_surface_wg(env)?;
        let Some(ocean) = HeightmapState::new(env, chunk, &ocean_type, min_y, states)? else {
            return Ok(None);
        };
        let Some(surface) = HeightmapState::new(env, chunk, &surface_type, min_y, states)? else {
            return Ok(None);
        };
        Ok(Some(Self { ocean, surface }))
    }

    pub(super) fn update_and_collect<F>(
        &mut self,
        env: &mut JNIEnv<'_>,
        chunk: &JObject<'_>,
        pos: &JObject<'_>,
        values: &[f32],
        min_y: i32,
        size_x: i32,
        size_y: i32,
        size_z: i32,
        default_is_air: bool,
        default_has_fluid: bool,
        water_has_fluid: bool,
        lava_has_fluid: bool,
        marks: &mut Vec<u32>,
        mut on_block: F,
    ) -> Result<(), NativeError>
    where
        F: FnMut(i32, i32, i32, i32),
    {
        let ocean_opaque = self.ocean.opaque;
        let surface_opaque = self.surface.opaque;
        let (stride_x, stride_z) =
            crate::versions::density_layout().column_strides(size_x as usize, size_z as usize);
        let mut iz = 0i32;
        while iz < size_z {
            let mut ix = 0i32;
            while ix < size_x {
                let column_base =
                    (ix as usize * stride_x + iz as usize * stride_z) * size_y as usize;
                let column = &values[column_base..column_base + size_y as usize];
                let height_index = (iz as usize) * 16 + ix as usize;
                let mut ocean_height = self.ocean.heights[height_index];
                let mut surface_height = self.surface.heights[height_index];
                for (iy, &value) in column.iter().enumerate().rev() {
                    let code = value as i32;
                    let kind = code & 3;
                    if kind == 1 || (kind == 0 && default_is_air) {
                        continue;
                    }
                    let iy_i32 = iy as i32;
                    let y = min_y + iy_i32;
                    if y > ocean_height - 2 {
                        let opaque = if kind == 0 {
                            ocean_opaque[0]
                        } else if kind == 2 {
                            ocean_opaque[2]
                        } else {
                            ocean_opaque[3]
                        };
                        if opaque {
                            if y >= ocean_height {
                                ocean_height = y + 1;
                            }
                        } else if ocean_height - 1 == y {
                            ocean_height = self.ocean.scan_down(env, chunk, pos, ix, y, iz)?;
                        }
                    }
                    if y > surface_height - 2 {
                        let opaque = if kind == 0 {
                            surface_opaque[0]
                        } else if kind == 2 {
                            surface_opaque[2]
                        } else {
                            surface_opaque[3]
                        };
                        if opaque {
                            if y >= surface_height {
                                surface_height = y + 1;
                            }
                        } else if surface_height - 1 == y {
                            surface_height = self.surface.scan_down(env, chunk, pos, ix, y, iz)?;
                        }
                    }
                    if (code & 4) != 0 {
                        let has_fluid = if kind == 0 {
                            default_has_fluid
                        } else if kind == 2 {
                            water_has_fluid
                        } else {
                            lava_has_fluid
                        };
                        if has_fluid {
                            marks.push(((iy_i32 as u32) << 8) | ((iz as u32) << 4) | (ix as u32));
                        }
                    }
                    on_block(kind, y, ix, iz);
                }
                self.ocean.heights[height_index] = ocean_height;
                self.surface.heights[height_index] = surface_height;
                ix += 1;
            }
            iz += 1;
        }
        Ok(())
    }

    pub(super) fn apply(&self, env: &mut JNIEnv<'_>) -> Result<(), NativeError> {
        self.ocean.apply(env)?;
        self.surface.apply(env)
    }
}
