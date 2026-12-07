//! MC 26.x gameplay Mixins (EntitySectionCollision).

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_ENTITY_COLLISION)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.entity.EntitySection"] })]
pub mod mc26_entity_collision_mixin {
    use mocha_jvm::Object;
    use crate::bindings::mc::McEntitySection;
    use crate::bindings::mixin::{
        At, CallbackInfoReturnable, Inject, Mixin, MojmapAabb, MojmapAbortableConsumer,
    };
    use crate::config::CremaConfig;
    use crate::modules::collision;

    pub fn new() {}

    #[annotate(Inject {
        method: &["getEntities(Lnet/minecraft/world/phys/AABB;Lnet/minecraft/util/AbortableIterationConsumer;)Lnet/minecraft/util/Continuation;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_filter_entity_section(
        &self,
        aabb: MojmapAabb,
        consumer: MojmapAbortableConsumer,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::collision_enabled() {
                if McEntitySection::size(self) >= 32 {
                    let result: Object =
                        collision::filter_entity_section_aabb_object(self, aabb, consumer);
                    if result != null {
                        CallbackInfoReturnable::set_return_value(cir, result);
                    }
                }
            }
        }
    }
}
