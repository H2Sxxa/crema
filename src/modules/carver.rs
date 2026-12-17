//! JVM-side replay of `NoiseBasedChunkGenerator#applyCarvingMask`.
//!
//! The native batch evaluates only the aquifer substance for the carved
//! voxels. This helper walks those results in vanilla order and keeps every
//! block-state, filter, heightmap, post-processing and `topMaterial` check on
//! the JVM side, so modded rules and block behaviors remain unchanged.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaFunction, JavaOptional};
use crate::bindings::mc::{
    McBlock, McBlockState, McBlockTags, McCarvingMask, McCarvingMaskFilter, McChunkAccess,
    McChunkPos, McFluidState, McMaterialRule, McMutableBlockPos, McTagKey,
};
use crate::bindings::mc_worldgen::{
    McAquifer, McBlocks, McDensitySamplerSet, McMaterialSystem, McNoiseChunk, McRandomState,
    McWorldGenerationContext,
};
use crate::modules::aquifer::carver::CarverBatch;
use crate::package::*;

#[mocha_class(pkg!("engine/JvmCarverFill"))]
pub struct JvmCarverFill;

#[mocha_class_impl]
impl JvmCarverFill {
    pub fn apply(
        chunk: McChunkAccess,
        mask: McCarvingMask,
        random_state: McRandomState,
        material_rule: McMaterialRule,
        context: McWorldGenerationContext,
        noise_chunk: McNoiseChunk,
        biome_function: JavaFunction,
        filter: McCarvingMaskFilter,
    ) -> bool {
        if McCarvingMask::is_empty(mask) {
            return true;
        }
        let chunk_pos: McChunkPos = McChunkAccess::get_pos(chunk);
        let base_x: i32 = McChunkPos::x(chunk_pos) << 4;
        let base_z: i32 = McChunkPos::z(chunk_pos) << 4;
        let aquifer: McAquifer = McNoiseChunk::aquifer(noise_chunk);
        let batch_obj: JvmObject = crate::modules::aquifer::carver::compute_carver_substance_batch(
            aquifer, mask, base_x, base_z,
        );
        if batch_obj == JvmObject::null() {
            return false;
        }
        let batch: CarverBatch = batch_obj.cast::<CarverBatch>();
        let data: Array<i32> = batch.data();
        let count: i32 = batch.count();
        if count < 0 || count > 1_048_576 {
            return false;
        }

        let mask_min_y: i32 = batch.min_y();

        let air: McBlockState = McBlock::default_block_state(McBlocks::air());
        let water: McBlockState = McBlock::default_block_state(McBlocks::water());
        let lava: McBlockState = McBlock::default_block_state(McBlocks::lava());
        let air_has_fluid: bool = !McFluidState::is_empty(McBlockState::get_fluid_state(air));
        let water_has_fluid: bool = !McFluidState::is_empty(McBlockState::get_fluid_state(water));
        let lava_has_fluid: bool = !McFluidState::is_empty(McBlockState::get_fluid_state(lava));

        let grass_block: McBlock = McBlocks::grass_block();
        let mycelium: McBlock = McBlocks::mycelium();
        let dirt: McBlock = McBlocks::dirt();
        let uncarvable: McTagKey = McBlockTags::uncarvable();
        let surface_system: McMaterialSystem = McRandomState::surface_system(random_state);
        let samplers: McDensitySamplerSet = McNoiseChunk::caching_samplers(noise_chunk);
        let null_filter: McCarvingMaskFilter = JvmObject::null().cast::<McCarvingMaskFilter>();
        let has_filter: bool = filter != null_filter;

        let mut pos: McMutableBlockPos = McMutableBlockPos::new();
        let mut below: McMutableBlockPos = McMutableBlockPos::new();
        // `applyCarvingMask` keeps this flag across all y values of one
        // `CarvingMask#visit` column segment; the native marker restores those
        // segment boundaries.
        let mut is_grass: bool = false;
        let mut index: i32 = 0;
        while index < count {
            let packed: i32 = data[index];
            let local_x: i32 = packed & 15;
            let local_z: i32 = (packed >> 4) & 15;
            let y_offset: i32 = (packed >> 8) & 4095;
            let y: i32 = mask_min_y + y_offset;
            let code: i32 = (packed >> 20) & 7;

            if (packed & (1 << 23)) != 0 {
                is_grass = false;
            }
            if has_filter && !McCarvingMaskFilter::test(filter, local_x, y, local_z) {
                index += 1;
                continue;
            }

            let x: i32 = base_x + local_x;
            let z: i32 = base_z + local_z;
            McMutableBlockPos::set(pos, x, y, z);
            let current: McBlockState = McChunkAccess::get_block_state(chunk, pos);
            if McBlockState::is_tag(current, uncarvable) {
                index += 1;
                continue;
            }
            if is_grass
                || McBlockState::is_block(current, grass_block)
                || McBlockState::is_block(current, mycelium)
            {
                is_grass = true;
            }

            if code == 0 {
                index += 1;
                continue;
            }
            let kind: i32 = code & 3;
            let mut state: McBlockState = air;
            let mut has_fluid: bool = air_has_fluid;
            if kind == 2 {
                state = water;
                has_fluid = water_has_fluid;
            } else if kind == 3 {
                state = lava;
                has_fluid = lava_has_fluid;
            }

            McChunkAccess::set_block_state(chunk, pos, state);
            if (code & 4) != 0 && has_fluid {
                McChunkAccess::mark_pos_for_postprocessing(chunk, pos);
            }

            if is_grass {
                McMutableBlockPos::set(below, x, y - 1, z);
                let below_state: McBlockState = McChunkAccess::get_block_state(chunk, below);
                if McBlockState::is_block(below_state, dirt) {
                    let top: JavaOptional = McMaterialSystem::top_material(
                        surface_system,
                        material_rule,
                        random_state,
                        context,
                        biome_function,
                        chunk,
                        samplers,
                        below,
                        has_fluid,
                    );
                    if JavaOptional::is_present(top) {
                        let top_state: McBlockState = JavaOptional::get(top).cast::<McBlockState>();
                        McChunkAccess::set_block_state(chunk, below, top_state);
                        if !McFluidState::is_empty(McBlockState::get_fluid_state(top_state)) {
                            McChunkAccess::mark_pos_for_postprocessing(chunk, below);
                        }
                    }
                }
            }
            index += 1;
        }
        true
    }
}
