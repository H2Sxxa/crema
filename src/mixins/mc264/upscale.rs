//! Minecraft 26.4 density upscaling Mixin.

use mocha_jvm::{Array, mocha_class, mocha_class_impl};

use crate::bindings::mc::{
    Mc264UpscaleMode, Mc264Upscaler, Mc264UpscalerAxisPlan, Mc264UpscalerCache,
    McDensityBuffer, McDensityVolume,
};
use crate::bindings::mixin::{AtTarget, Mixin, Redirect};
use crate::config::CremaConfig;
use crate::modules::noise;
use crate::package::*;

#[mocha_class(pkg!("mixin/mc264/UpscalerMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.densityfunction.op.upscale.UpscaleFunction$Sampler"],
})]
pub struct Mc264UpscalerMixin;

#[mocha_class_impl]
impl Mc264UpscalerMixin {
    pub fn new() -> Self {
        Self
    }

    #[annotate(Redirect {
        method: &["sampleAndUpscale(Lnet/minecraft/world/level/levelgen/densityfunction/SamplerContext;Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$AxisPlan;Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$AxisPlan;Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$AxisPlan;)V"],
        at: vec![AtTarget {
            value: "INVOKE",
            target: "Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler;upscale(Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$Cache;Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$AxisPlan;Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$AxisPlan;Lnet/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler$AxisPlan;Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;Lnet/minecraft/world/level/levelgen/densityfunction/DensityBuffer;Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;)V",
        }],
        require: 0,
    })]
    pub fn crema_upscale(
        &self,
        cache: Mc264UpscalerCache,
        plan_x: Mc264UpscalerAxisPlan,
        plan_y: Mc264UpscalerAxisPlan,
        plan_z: Mc264UpscalerAxisPlan,
        output: McDensityBuffer,
        output_volume: McDensityVolume,
        input: McDensityBuffer,
        input_volume: McDensityVolume,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            let input_values: Array<f32> = McDensityBuffer::crema_values(input);
            let output_values: Array<f32> = McDensityBuffer::crema_values(output);
            let done: bool = noise::upscale_volume_raw(
                input_values,
                output_values,
                McDensityVolume::get_size_x(input_volume),
                McDensityVolume::get_size_y(input_volume),
                McDensityVolume::get_size_z(input_volume),
                McDensityVolume::get_size_x(output_volume),
                McDensityVolume::get_size_y(output_volume),
                McDensityVolume::get_size_z(output_volume),
                Mc264UpscaleMode::ordinal(Mc264UpscalerAxisPlan::mode(plan_x)),
                Mc264UpscalerAxisPlan::cell_output_count(plan_x),
                Mc264UpscalerAxisPlan::min_cell_output(plan_x),
                Mc264UpscalerAxisPlan::cell_size(plan_x),
                Mc264UpscaleMode::ordinal(Mc264UpscalerAxisPlan::mode(plan_y)),
                Mc264UpscalerAxisPlan::cell_output_count(plan_y),
                Mc264UpscalerAxisPlan::min_cell_output(plan_y),
                Mc264UpscalerAxisPlan::cell_size(plan_y),
                Mc264UpscaleMode::ordinal(Mc264UpscalerAxisPlan::mode(plan_z)),
                Mc264UpscalerAxisPlan::cell_output_count(plan_z),
                Mc264UpscalerAxisPlan::min_cell_output(plan_z),
                Mc264UpscalerAxisPlan::cell_size(plan_z),
            );
            if done {
                return;
            }
        }
        Mc264Upscaler::upscale(
            cache,
            plan_x,
            plan_y,
            plan_z,
            output,
            output_volume,
            input,
            input_volume,
        );
    }
}
