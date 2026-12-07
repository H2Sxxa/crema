//! MC 26.x gameplay Mixins (RedstoneWire, EntitySectionCollision).

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_REDSTONE_WIRE)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.redstone.DefaultRedstoneWireEvaluator"]
})]
pub mod mc26_redstone_wire_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["updatePowerStrength(Lnet/minecraft/world/level/Level;Lnet/minecraft/core/BlockPos;Lnet/minecraft/world/level/block/state/BlockState;Lnet/minecraft/world/level/redstone/Orientation;Z)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_update_power_strength(
        &self,
        level: crate::bindings::mc::McLevel,
        pos: crate::bindings::mc::McBlockPos,
        state: crate::bindings::mc::McBlockState,
        _orientation: crate::bindings::mixin::McRedstoneOrientation,
        _added: bool,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::redstone_enabled() {
                if crate::modules::redstone::update_wire_power_object(self, level, pos, state) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_ENTITY_COLLISION)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.entity.EntitySection"] })]
pub mod mc26_entity_collision_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["getEntities(Lnet/minecraft/world/phys/AABB;Lnet/minecraft/util/AbortableIterationConsumer;)Lnet/minecraft/util/Continuation;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_filter_entity_section(
        &self,
        aabb: crate::bindings::mixin::MojmapAabb,
        consumer: crate::bindings::mixin::MojmapAbortableConsumer,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::collision_enabled() {
                let result: mocha_jvm::Object =
                    crate::modules::collision::filter_entity_section_aabb_object(
                        self, aabb, consumer,
                    );
                if result != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(cir, result);
                }
            }
        }
    }
}
