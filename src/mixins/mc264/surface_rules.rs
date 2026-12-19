//! Minecraft 26.4 surface-rule compilation Mixin.

use mocha_jvm::{JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::mc::{McMaterialRule, McMaterialRuleContext, McRuleEvaluator};
use crate::bindings::mixin::{AtTarget, Mixin, Redirect};
use crate::config::CremaConfig;
use crate::package::*;

#[mocha_class(pkg!("mixin/mc264/ChunkTerrainBuilderMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.ChunkTerrainBuilder"],
})]
pub struct Mc264ChunkTerrainBuilderMixin;

#[mocha_class_impl]
impl Mc264ChunkTerrainBuilderMixin {
    pub fn new() -> Self {
        Self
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
}
