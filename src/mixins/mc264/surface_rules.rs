//! Minecraft 26.4 surface-rule compilation Mixin.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::{
    McBlockPos, McBlockState, McChunkAccess, McFluid, McFluidState, McFluids,
    McLevelChunkSection, McMaterialRule, McMaterialRuleContext, McRuleEvaluator,
};
use crate::bindings::mixin::{AtTarget, Mixin, Redirect, Unique};
use crate::config::CremaConfig;
use crate::package::*;

#[mocha_class(pkg!("mixin/mc264/ChunkTerrainBuilderMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.ChunkTerrainBuilder"],
})]
pub struct Mc264ChunkTerrainBuilderMixin {
    #[annotate(Unique)]
    #[rename("crema$cachedSectionIndex")]
    cached_section_index: i32,
    #[annotate(Unique)]
    #[rename("crema$cachedSection")]
    cached_section: McLevelChunkSection,
    #[annotate(Unique)]
    #[rename("crema$configChecked")]
    config_checked: bool,
    #[annotate(Unique)]
    #[rename("crema$fastEnabled")]
    fast_enabled: bool,
    #[annotate(Unique)]
    #[rename("crema$emptyFluid")]
    empty_fluid: McFluidState,
}

#[mocha_class_impl]
impl Mc264ChunkTerrainBuilderMixin {
    pub fn new() -> Self {
        Self {
            cached_section_index: -1,
            cached_section: JvmObject::null().cast::<McLevelChunkSection>(),
            config_checked: false,
            fast_enabled: false,
            empty_fluid: JvmObject::null().cast::<McFluidState>(),
        }
    }

    fn ensure_config(&mut self) {
        if !self.config_checked {
            self.config_checked = true;
            self.fast_enabled = CremaConfig::master_enabled() && CremaConfig::noise_enabled();
        }
    }

    fn ensure_empty_fluid(&mut self) -> McFluidState {
        if self.empty_fluid == JvmObject::null() {
            self.empty_fluid = McFluid::default_fluid_state(McFluids::empty());
        }
        self.empty_fluid
    }

    #[annotate(Redirect {
        method: &["<init>(Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/levelgen/densityfunction/DensitySamplerSet;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;Lnet/minecraft/world/level/levelgen/material/rule/MaterialRule;Lnet/minecraft/world/level/biome/BiomeResolver;Ljava/util/Set;)V"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/levelgen/material/rule/MaterialRule;compile(Lnet/minecraft/world/level/levelgen/material/MaterialRuleContext;)Lnet/minecraft/world/level/levelgen/material/rule/RuleEvaluator;",
        }],
        require: 0,
    })]
    pub fn crema_compile_surface_rule(
        &self,
        rule: McMaterialRule,
        context: McMaterialRuleContext,
    ) -> McRuleEvaluator {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            let evaluator: JvmObject =
                crate::modules::surface_compile::compile_surface_rule_object(rule, context);
            if evaluator != JvmObject::null() {
                return evaluator.cast::<McRuleEvaluator>();
            }
        }
        McMaterialRule::compile(rule, context)
    }

    #[annotate(Redirect {
        method: &["fillColumn(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/NoiseColumn;IILnet/minecraft/world/level/chunk/CarvingMask$Column;Lnet/minecraft/world/level/levelgen/Aquifer;)V"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/levelgen/ChunkTerrainBuilder;setBlock(Lnet/minecraft/world/level/chunk/ChunkAccess;IIILnet/minecraft/world/level/block/state/BlockState;)V",
        }],
        require: 0,
    })]
    pub fn crema_set_block(
        &mut self,
        chunk: McChunkAccess,
        x: i32,
        y: i32,
        z: i32,
        state: McBlockState,
    ) {
        self.ensure_config();
        let section_index: i32 = McChunkAccess::get_section_index(chunk, y);
        if section_index != self.cached_section_index {
            self.cached_section = McChunkAccess::get_section(chunk, section_index);
            self.cached_section_index = section_index;
        }
        if self.fast_enabled {
            let current: McBlockState =
                McLevelChunkSection::get_block_state(self.cached_section, x, y & 15, z);
            if current == state {
                let fluid: McFluidState = McBlockState::get_fluid_state(state);
                let empty: McFluidState = self.ensure_empty_fluid();
                if fluid == empty || McFluidState::is_empty(fluid) {
                    return;
                }
            }
        }
        McLevelChunkSection::set_block_state(
            self.cached_section,
            x,
            y & 15,
            z,
            state,
            false,
        );
    }

    #[annotate(Redirect {
        method: &["fillColumn(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/NoiseColumn;IILnet/minecraft/world/level/chunk/CarvingMask$Column;Lnet/minecraft/world/level/levelgen/Aquifer;)V"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/material/FluidState;isEmpty()Z",
        }],
        require: 0,
    })]
    pub fn crema_fluid_empty(&mut self, fluid: McFluidState) -> bool {
        self.ensure_config();
        if self.fast_enabled {
            let empty: McFluidState = self.ensure_empty_fluid();
            if fluid == empty {
                return true;
            }
        }
        McFluidState::is_empty(fluid)
    }
}

#[mocha_class(pkg!("mixin/mc264/ChunkTerrainBuilderColumnMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.ChunkTerrainBuilder$1"],
})]
pub struct Mc264ChunkTerrainBuilderColumnMixin {
    #[annotate(Unique)]
    #[rename("crema$cachedSectionIndex")]
    cached_section_index: i32,
    #[annotate(Unique)]
    #[rename("crema$cachedSection")]
    cached_section: McLevelChunkSection,
    #[annotate(Unique)]
    #[rename("crema$configChecked")]
    config_checked: bool,
    #[annotate(Unique)]
    #[rename("crema$fastEnabled")]
    fast_enabled: bool,
    #[annotate(Unique)]
    #[rename("crema$emptyFluid")]
    empty_fluid: McFluidState,
}

#[mocha_class_impl]
impl Mc264ChunkTerrainBuilderColumnMixin {
    pub fn new() -> Self {
        Self {
            cached_section_index: -1,
            cached_section: JvmObject::null().cast::<McLevelChunkSection>(),
            config_checked: false,
            fast_enabled: false,
            empty_fluid: JvmObject::null().cast::<McFluidState>(),
        }
    }

    fn ensure_config(&mut self) {
        if !self.config_checked {
            self.config_checked = true;
            self.fast_enabled = CremaConfig::master_enabled() && CremaConfig::noise_enabled();
        }
    }

    fn ensure_empty_fluid(&mut self) -> McFluidState {
        if self.empty_fluid == JvmObject::null() {
            self.empty_fluid = McFluid::default_fluid_state(McFluids::empty());
        }
        self.empty_fluid
    }

    #[annotate(Redirect {
        method: &["getBlock(I)Lnet/minecraft/world/level/block/state/BlockState;"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/chunk/ChunkAccess;getBlockState(Lnet/minecraft/core/BlockPos;)Lnet/minecraft/world/level/block/state/BlockState;",
        }],
        require: 0,
    })]
    pub fn crema_get_block_state(
        &mut self,
        chunk: McChunkAccess,
        pos: McBlockPos,
    ) -> McBlockState {
        self.ensure_config();
        if self.fast_enabled {
            let y: i32 = McBlockPos::get_y(pos);
            let section_index: i32 = McChunkAccess::get_section_index(chunk, y);
            if section_index >= 0 && section_index < McChunkAccess::get_sections_count(chunk) {
                if section_index != self.cached_section_index {
                    self.cached_section = McChunkAccess::get_section(chunk, section_index);
                    self.cached_section_index = section_index;
                }
                return McLevelChunkSection::get_block_state(
                    self.cached_section,
                    McBlockPos::get_x(pos) & 15,
                    y & 15,
                    McBlockPos::get_z(pos) & 15,
                );
            }
        }
        McChunkAccess::get_block_state(chunk, pos)
    }

    #[annotate(Redirect {
        method: &["setBlock(ILnet/minecraft/world/level/block/state/BlockState;)V"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/levelgen/ChunkTerrainBuilder;setBlock(Lnet/minecraft/world/level/chunk/ChunkAccess;IIILnet/minecraft/world/level/block/state/BlockState;)V",
        }],
        require: 0,
    })]
    pub fn crema_set_block(
        &mut self,
        chunk: McChunkAccess,
        x: i32,
        y: i32,
        z: i32,
        state: McBlockState,
    ) {
        self.ensure_config();
        let section_index: i32 = McChunkAccess::get_section_index(chunk, y);
        if section_index != self.cached_section_index {
            self.cached_section = McChunkAccess::get_section(chunk, section_index);
            self.cached_section_index = section_index;
        }
        if self.fast_enabled {
            let current: McBlockState =
                McLevelChunkSection::get_block_state(self.cached_section, x, y & 15, z);
            if current == state {
                let fluid: McFluidState = McBlockState::get_fluid_state(state);
                let empty: McFluidState = self.ensure_empty_fluid();
                if fluid == empty || McFluidState::is_empty(fluid) {
                    return;
                }
            }
        }
        McLevelChunkSection::set_block_state(
            self.cached_section,
            x,
            y & 15,
            z,
            state,
            false,
        );
    }

    #[annotate(Redirect {
        method: &["setBlock(ILnet/minecraft/world/level/block/state/BlockState;)V"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/material/FluidState;isEmpty()Z",
        }],
        require: 0,
    })]
    pub fn crema_fluid_empty(&mut self, fluid: McFluidState) -> bool {
        self.ensure_config();
        if self.fast_enabled {
            let empty: McFluidState = self.ensure_empty_fluid();
            if fluid == empty {
                return true;
            }
        }
        McFluidState::is_empty(fluid)
    }
}
