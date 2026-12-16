//! Surface-rule hot-path mixins.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::JavaFunction;
use crate::bindings::mc::{McBlockColumn, McBlockPos, McBlockState, McFluidState};
use crate::bindings::mixin::{
    At, AtTarget, CallbackInfo, Inject, Mixin, Redirect, Unique,
};
use crate::config::CremaConfig;
use crate::package::*;

/// Reuses `MaterialRuleContext#getBiome()` inside one quart-Y slice.
///
/// `MaterialRuleContext#updateY` clears its biome field every block, while
/// `BiomeManager#getBiome` only changes at quart boundaries. Caching the
/// resolved holder by `(x, y >> 2, z)` preserves vanilla's exact weighted
/// selection and only avoids repeating it for the other three blocks.
#[mocha_class(pkg!("mixin/mc26/MaterialRuleContextMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.material.MaterialRuleContext"],
})]
pub struct Mc26MaterialRuleContextMixin {
    #[annotate(Unique)]
    #[rename("crema$cachedBiomeX")]
    cached_biome_x: i32,
    #[annotate(Unique)]
    #[rename("crema$cachedBiomeYQuart")]
    cached_biome_y_quart: i32,
    #[annotate(Unique)]
    #[rename("crema$cachedBiomeZ")]
    cached_biome_z: i32,
    #[annotate(Unique)]
    #[rename("crema$cachedBiome")]
    cached_biome: JvmObject,
}

#[mocha_class_impl]
impl Mc26MaterialRuleContextMixin {
    pub fn new() -> Self {
        Self {
            cached_biome_x: 0,
            cached_biome_y_quart: -2147483648,
            cached_biome_z: 0,
            cached_biome: JvmObject::null(),
        }
    }

    #[annotate(Redirect {
        method: &["getBiome()Lnet/minecraft/core/Holder;"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Ljava/util/function/Function;apply(Ljava/lang/Object;)Ljava/lang/Object;",
        }],
        require: 0,
    })]
    pub fn crema_get_biome(&self, getter: JavaFunction, pos: JvmObject) -> JvmObject {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            let block_pos: McBlockPos = pos.cast::<McBlockPos>();
            let x: i32 = McBlockPos::get_x(block_pos);
            let y_quart: i32 = McBlockPos::get_y(block_pos) >> 2;
            let z: i32 = McBlockPos::get_z(block_pos);
            if self.cached_biome != JvmObject::null()
                && self.cached_biome_x == x
                && self.cached_biome_y_quart == y_quart
                && self.cached_biome_z == z
            {
                return self.cached_biome;
            }
            let holder: JvmObject = JavaFunction::apply(getter, pos);
            if holder != JvmObject::null() {
                self.cached_biome_x = x;
                self.cached_biome_y_quart = y_quart;
                self.cached_biome_z = z;
                self.cached_biome = holder;
            }
            return holder;
        }
        JavaFunction::apply(getter, pos)
    }
}

/// Skips surface writes that would replace a block with the same non-fluid state.
#[mocha_class(pkg!("mixin/mc26/MaterialSystemColumnMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.material.MaterialSystem$1"],
})]
pub struct Mc26MaterialSystemColumnMixin;

#[mocha_class_impl]
impl Mc26MaterialSystemColumnMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Inject {
        method: &["setBlock(ILnet/minecraft/world/level/block/state/BlockState;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_skip_unchanged_block(
        &self,
        y: i32,
        state: McBlockState,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            let current: McBlockState = McBlockColumn::get_block(self, y);
            if current == state
                && McFluidState::is_empty(McBlockState::get_fluid_state(state))
            {
                CallbackInfo::cancel(ci);
            }
        }
    }
}
