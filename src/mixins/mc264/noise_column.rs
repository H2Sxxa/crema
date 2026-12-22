//! 26.4 `NoiseColumn` bulk write-back helper.
//!
//! `NoiseColumn.blocks` and `fluidUpdates` are package-private, so the write
//! side lives in a Mixin merged into the target class. Native code supplies a
//! compact substance-code array and this helper performs the whole column in
//! one JVM call.

use mocha_jvm::{Array, mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaBitSet;
use crate::bindings::mc::{McBlock, McBlockState};
use crate::bindings::mc_worldgen::{Mc264NoiseColumn, McBlocks};
use crate::bindings::mixin::{Mixin, Unique};
use crate::package::*;

#[mocha_class(pkg!("mixin/mc264/NoiseColumnMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.NoiseColumn"],
})]
pub struct Mc264NoiseColumnMixin {}

#[mocha_class_impl]
impl Mc264NoiseColumnMixin {
    #[annotate(Unique)]
    #[rename("crema$applyColumn")]
    pub fn crema_apply_column(
        &self,
        codes: Array<i32>,
        top_index: i32,
        gradient_x: i32,
        gradient_z: i32,
        size_y: i32,
    ) {
        let blocks: Array<McBlockState> = Mc264NoiseColumn::blocks(self);
        let fluid_updates: JavaBitSet = Mc264NoiseColumn::fluid_updates(self);
        let air: McBlockState = Mc264NoiseColumn::air();
        let solid: McBlockState = Mc264NoiseColumn::solid();
        let water_block: McBlock = McBlocks::water();
        let water: McBlockState = McBlock::default_block_state(water_block);
        let lava_block: McBlock = McBlocks::lava();
        let lava: McBlockState = McBlock::default_block_state(lava_block);

        let mut i: i32 = 0;
        while i < size_y {
            blocks[i] = air;
            i += 1;
        }
        JavaBitSet::clear(fluid_updates);
        Mc264NoiseColumn::set_top_index_y(self, top_index);
        Mc264NoiseColumn::set_surface_gradient_x(self, gradient_x);
        Mc264NoiseColumn::set_surface_gradient_z(self, gradient_z);

        if top_index >= 0 {
            i = 0;
            while i <= top_index {
                let code: i32 = codes[i];
                let kind: i32 = code & 3;
                if kind == 0 {
                    blocks[i] = solid;
                } else if kind == 2 {
                    blocks[i] = water;
                } else if kind == 3 {
                    blocks[i] = lava;
                }
                if kind != 0 && kind != 1 && (code & 4) != 0 {
                    JavaBitSet::set(fluid_updates, i);
                }
                i += 1;
            }
        }
    }

    #[annotate(Unique)]
    #[rename("crema$applyChunkColumn")]
    pub fn crema_apply_chunk_column(
        &self,
        codes: Array<i8>,
        offset: i32,
        top_index: i32,
        gradient_x: i32,
        gradient_z: i32,
        size_y: i32,
    ) {
        let blocks: Array<McBlockState> = Mc264NoiseColumn::blocks(self);
        let fluid_updates: JavaBitSet = Mc264NoiseColumn::fluid_updates(self);
        let air: McBlockState = Mc264NoiseColumn::air();
        let solid: McBlockState = Mc264NoiseColumn::solid();
        let water_block: McBlock = McBlocks::water();
        let water: McBlockState = McBlock::default_block_state(water_block);
        let lava_block: McBlock = McBlocks::lava();
        let lava: McBlockState = McBlock::default_block_state(lava_block);

        let mut i: i32 = 0;
        while i < size_y {
            blocks[i] = air;
            i += 1;
        }
        JavaBitSet::clear(fluid_updates);
        Mc264NoiseColumn::set_top_index_y(self, top_index);
        Mc264NoiseColumn::set_surface_gradient_x(self, gradient_x);
        Mc264NoiseColumn::set_surface_gradient_z(self, gradient_z);

        if top_index >= 0 {
            i = 0;
            while i <= top_index {
                let code: i32 = codes[offset + i] as i32;
                let kind: i32 = code & 3;
                if kind == 0 {
                    blocks[i] = solid;
                } else if kind == 2 {
                    blocks[i] = water;
                } else if kind == 3 {
                    blocks[i] = lava;
                }
                if kind != 0 && kind != 1 && (code & 4) != 0 {
                    JavaBitSet::set(fluid_updates, i);
                }
                i += 1;
            }
        }
    }
}
