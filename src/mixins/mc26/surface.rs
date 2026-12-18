//! Surface-rule hot-path mixins.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::{
    McBlock, McBlockColumn, McBlockPos, McBlockState, McBlocks, McChunkAccess, McFluid,
    McFluidState, McFluids, McLevelChunkSection, McMaterialRule, McMaterialRuleContext, McPalette,
    McPalettedContainer, McRuleEvaluator,
};
use crate::bindings::mixin::{At, AtTarget, CallbackInfo, Inject, Mixin, Redirect, Unique};
use crate::config::CremaConfig;
use crate::package::*;

/// Skips surface writes that would replace a block with the same non-fluid state.
#[mocha_class(pkg!("mixin/mc26/MaterialSystemColumnMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.material.MaterialSystem$1"],
})]
pub struct Mc26MaterialSystemColumnMixin {
    #[annotate(Unique)]
    #[rename("crema$minY")]
    min_y: i32,
    #[annotate(Unique)]
    #[rename("crema$sectionCount")]
    section_count: i32,
    #[annotate(Unique)]
    #[rename("crema$cachedSectionIndex")]
    cached_section_index: i32,
    #[annotate(Unique)]
    #[rename("crema$cacheValid")]
    cache_valid: bool,
    #[annotate(Unique)]
    #[rename("crema$cachedSection")]
    cached_section: McLevelChunkSection,
    #[annotate(Unique)]
    #[rename("crema$cachedSingleState")]
    cached_single_state: McBlockState,
    #[annotate(Unique)]
    #[rename("crema$heightmapsPrepared")]
    heightmaps_prepared: bool,
    #[annotate(Unique)]
    #[rename("crema$protoChecked")]
    proto_checked: bool,
    #[annotate(Unique)]
    #[rename("crema$protoChunk")]
    proto_chunk: bool,
    #[annotate(Unique)]
    #[rename("crema$configChecked")]
    config_checked: bool,
    #[annotate(Unique)]
    #[rename("crema$fastEnabled")]
    fast_enabled: bool,
}

#[mocha_class_impl]
impl Mc26MaterialSystemColumnMixin {
    pub fn new() -> Self {
        Self {
            min_y: 0,
            section_count: 0,
            cached_section_index: -1,
            cache_valid: false,
            cached_section: JvmObject::null().cast::<McLevelChunkSection>(),
            cached_single_state: JvmObject::null().cast::<McBlockState>(),
            heightmaps_prepared: false,
            proto_checked: false,
            proto_chunk: false,
            config_checked: false,
            fast_enabled: false,
        }
    }

    #[annotate(Inject {
        method: &["setBlock(ILnet/minecraft/world/level/block/state/BlockState;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_skip_unchanged_block(&self, y: i32, state: McBlockState, ci: CallbackInfo) {
        if !self.config_checked {
            self.config_checked = true;
            self.fast_enabled = CremaConfig::master_enabled() && CremaConfig::noise_enabled();
        }
        if self.fast_enabled {
            if !self.heightmaps_prepared {
                // Let the first write prime vanilla's final heightmaps before skipping.
                self.heightmaps_prepared = true;
            } else {
                let current: McBlockState = McBlockColumn::get_block(self, y);
                if current == state {
                    let fluid: McFluidState = McBlockState::get_fluid_state(state);
                    let empty: McFluidState = McFluid::default_fluid_state(McFluids::empty());
                    if fluid == empty || McFluidState::is_empty(fluid) {
                        CallbackInfo::cancel(ci);
                        return;
                    }
                }
            }
        }
        if self.cache_valid
            && self.section_count > 0
            && ((y - self.min_y) >> 4) == self.cached_section_index
        {
            self.cached_single_state = JvmObject::null().cast::<McBlockState>();
        }
    }

    #[annotate(Redirect {
        method: &["setBlock(ILnet/minecraft/world/level/block/state/BlockState;)V"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/material/FluidState;isEmpty()Z",
        }],
        require: 0,
    })]
    pub fn crema_set_block_fluid_empty(&self, fluid: McFluidState) -> bool {
        if !self.config_checked {
            self.config_checked = true;
            self.fast_enabled = CremaConfig::master_enabled() && CremaConfig::noise_enabled();
        }
        if self.fast_enabled {
            let empty: McFluidState = McFluid::default_fluid_state(McFluids::empty());
            if fluid == empty {
                return true;
            }
        }
        McFluidState::is_empty(fluid)
    }

    #[annotate(Redirect {
        method: &["getBlock(I)Lnet/minecraft/world/level/block/state/BlockState;"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/chunk/ChunkAccess;getBlockState(Lnet/minecraft/core/BlockPos;)Lnet/minecraft/world/level/block/state/BlockState;",
        }],
        require: 0,
    })]
    pub fn crema_get_block_state_fast(
        &self,
        chunk: McChunkAccess,
        pos: McBlockPos,
    ) -> McBlockState {
        if !self.config_checked {
            self.config_checked = true;
            self.fast_enabled = CremaConfig::master_enabled() && CremaConfig::noise_enabled();
        }
        if self.fast_enabled {
            if !self.proto_checked {
                self.proto_checked = true;
                self.proto_chunk = crate::modules::surface::SurfaceRuntime::is_proto_chunk(chunk);
            }
            if self.proto_chunk {
                let y: i32 = McBlockPos::get_y(pos);
                if self.section_count == 0 {
                    self.min_y = McChunkAccess::get_min_y(chunk);
                    self.section_count = McChunkAccess::get_sections_count(chunk);
                }
                let min_y: i32 = self.min_y;
                let section_index: i32 = (y - min_y) >> 4;
                if section_index >= 0 && section_index < self.section_count {
                    if !self.cache_valid || section_index != self.cached_section_index {
                        let sections: Array<McLevelChunkSection> = McChunkAccess::sections(chunk);
                        self.cache_valid = true;
                        self.cached_section_index = section_index;
                        let section: McLevelChunkSection = sections[section_index];
                        self.cached_section = section;
                        if McLevelChunkSection::has_only_air(section) {
                            self.cached_single_state =
                                McBlock::default_block_state(McBlocks::air());
                        } else {
                            let container: McPalettedContainer =
                                McLevelChunkSection::get_states(section);
                            let palette: McPalette = McPalettedContainer::crema_palette(container);
                            if McPalette::get_size(palette) == 1 {
                                self.cached_single_state =
                                    McPalette::value_for(palette, 0).cast::<McBlockState>();
                            } else {
                                self.cached_single_state = JvmObject::null().cast::<McBlockState>();
                            }
                        }
                    }
                    let null_state: McBlockState = JvmObject::null().cast::<McBlockState>();
                    if self.cached_single_state != null_state {
                        return self.cached_single_state;
                    }
                    return McLevelChunkSection::get_block_state(
                        self.cached_section,
                        McBlockPos::get_x(pos) & 15,
                        y & 15,
                        McBlockPos::get_z(pos) & 15,
                    );
                }
            }
        }
        McChunkAccess::get_block_state(chunk, pos)
    }
}

/// Replaces nested vanilla material-rule lambdas with a flat evaluator.
#[mocha_class(pkg!("mixin/mc26/MaterialSystemMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.material.MaterialSystem"],
})]
pub struct Mc26MaterialSystemMixin {
    #[annotate(Unique)]
    #[rename("crema$configChecked")]
    config_checked: bool,
    #[annotate(Unique)]
    #[rename("crema$fastEnabled")]
    fast_enabled: bool,
}

#[mocha_class_impl]
impl Mc26MaterialSystemMixin {
    pub fn new() -> Self {
        Self {
            config_checked: false,
            fast_enabled: false,
        }
    }

    #[annotate(Redirect {
        method: &["buildSurface(Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/biome/BiomeManager;Lnet/minecraft/world/level/levelgen/WorldGenerationContext;Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/NoiseChunk;Lnet/minecraft/world/level/levelgen/material/rule/MaterialRule;Ljava/util/Set;)V"],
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
        method: &[
            "buildSurface(Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/biome/BiomeManager;Lnet/minecraft/world/level/levelgen/WorldGenerationContext;Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/NoiseChunk;Lnet/minecraft/world/level/levelgen/material/rule/MaterialRule;Ljava/util/Set;)V",
            "isStone(Lnet/minecraft/world/level/block/state/BlockState;)Z",
        ],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/material/FluidState;isEmpty()Z",
        }],
        require: 0,
    })]
    pub fn crema_surface_fluid_empty(&self, fluid: McFluidState) -> bool {
        if !self.config_checked {
            self.config_checked = true;
            self.fast_enabled = CremaConfig::master_enabled() && CremaConfig::noise_enabled();
        }
        if self.fast_enabled {
            let empty: McFluidState = McFluid::default_fluid_state(McFluids::empty());
            if fluid == empty {
                return true;
            }
        }
        McFluidState::is_empty(fluid)
    }
}
