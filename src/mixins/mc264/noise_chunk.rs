//! 26.4 `NoiseChunk` column pipeline hooks.
//!
//! `findColumnMaxY` and `prepareColumn` are the two hot loops introduced by
//! 26.4's `NoiseColumn` pipeline. Both delegate to the same native aquifer
//! sampler; unsupported states leave the vanilla method untouched.

use mocha_jvm::{Array, JvmObject, mocha_class, mocha_class_impl};

use crate::bindings::jdk::{JavaInteger, JavaMath};
use crate::bindings::mc::{McAquifer, McDensityVolume, McNoiseChunk, McScopedDensityBuffer};
use crate::bindings::mc_worldgen::{Mc264NoiseChunk, Mc264NoiseColumn};
use crate::bindings::mixin::{At, CallbackInfo, CallbackInfoReturnable, Inject, Mixin, Unique};
use crate::config::CremaConfig;
use crate::modules::aquifer;
use crate::package::*;

#[mocha_class(pkg!("mixin/mc264/NoiseChunkMixin"))]
#[annotate(Mixin {
    targets: &["net.minecraft.world.level.levelgen.NoiseChunk"],
})]
pub struct Mc264NoiseChunkMixin {
    #[annotate(Unique)]
    #[rename("crema$columnPlan")]
    _column_plan: JvmObject,
}

#[mocha_class_impl]
impl Mc264NoiseChunkMixin {
    pub fn new() -> Self {
        Self {
            _column_plan: JvmObject::null(),
        }
    }

    #[annotate(Inject {
        method: &["findColumnMaxY(Lnet/minecraft/world/level/levelgen/densityfunction/DensityVolume;IILnet/minecraft/world/level/levelgen/densityfunction/ScopedDensityBuffer;Lnet/minecraft/world/level/levelgen/Aquifer;)I"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_find_column_max_y(
        volume: McDensityVolume,
        x_index: i32,
        z_index: i32,
        density_buffer: McScopedDensityBuffer,
        aquifer: McAquifer,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            let result: i32 = aquifer::noise_column::find_column_max_y_264(
                aquifer,
                volume,
                density_buffer,
                x_index,
                z_index,
            );
            if result != -2147483648 {
                let boxed: JavaInteger = JavaInteger::value_of(result);
                CallbackInfoReturnable::set_return_value(cir, boxed);
            }
        }
    }

    // NoiseChunk's densityBuffer/columnMaxYs/columnPlan fields are private, so
    // ChunkTerrainBuilder calls this method on the merged NoiseChunk instead of
    // reading those fields across classes.
    #[annotate(Unique)]
    #[rename("crema$prepareChunkPlan")]
    pub fn crema_prepare_chunk_plan(&self) {
        if !CremaConfig::master_enabled() || !CremaConfig::noise_enabled() {
            Mc264NoiseChunk::set_column_plan(self, JvmObject::null());
            return;
        }
        let aquifer: JvmObject = McNoiseChunk::aquifer(self).cast::<JvmObject>();
        let volume: JvmObject = McNoiseChunk::volume(self).cast::<JvmObject>();
        let density_buffer: JvmObject = Mc264NoiseChunk::density_buffer(self).cast::<JvmObject>();
        let column_max_ys: JvmObject = Mc264NoiseChunk::column_max_ys(self).cast::<JvmObject>();
        let plan: JvmObject = aquifer::chunk_plan::prepare_chunk_plan_264(
            aquifer,
            volume,
            density_buffer,
            column_max_ys,
        );
        Mc264NoiseChunk::set_column_plan(self, plan);
    }

    #[annotate(Inject {
        method: &["prepareColumn(II)Lnet/minecraft/world/level/levelgen/NoiseColumn;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_prepare_column(
        &self,
        x_index: i32,
        z_index: i32,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() && CremaConfig::noise_enabled() {
            let volume: McDensityVolume = McNoiseChunk::volume(self);
            let size_x: i32 = McDensityVolume::get_size_x(volume);
            let size_z: i32 = McDensityVolume::get_size_z(volume);
            if size_x <= 0 || size_z <= 0 {
                return;
            }
            if x_index < 0 || x_index >= size_x || z_index < 0 || z_index >= size_z {
                return;
            }

            let column_max_ys: Array<i32> = Mc264NoiseChunk::column_max_ys(self);
            let top_index: i32 = column_max_ys[x_index + z_index * size_x];
            let xp: i32 = JavaMath::min(x_index + 1, size_x - 1);
            let xm: i32 = JavaMath::max(x_index - 1, 0);
            let zp: i32 = JavaMath::min(z_index + 1, size_z - 1);
            let zm: i32 = JavaMath::max(z_index - 1, 0);
            let gradient_x: i32 =
                column_max_ys[xp + z_index * size_x] - column_max_ys[xm + z_index * size_x];
            let gradient_z: i32 =
                column_max_ys[x_index + zp * size_x] - column_max_ys[x_index + zm * size_x];

            let aquifer: McAquifer = McNoiseChunk::aquifer(self);
            let density_buffer: McScopedDensityBuffer = Mc264NoiseChunk::density_buffer(self);
            let column: Mc264NoiseColumn = Mc264NoiseChunk::mutable_column(self);
            let plan_obj: JvmObject = Mc264NoiseChunk::column_plan(self);
            if plan_obj != JvmObject::null() {
                let plan = plan_obj.cast::<aquifer::chunk_plan::ChunkColumnPlan>();
                let terrain_codes: Array<i8> =
                    aquifer::chunk_plan::ChunkColumnPlan::terrain_codes(plan);
                let terrain_height: i32 =
                    aquifer::chunk_plan::ChunkColumnPlan::terrain_height(plan);
                let size_y: i32 = McDensityVolume::get_size_y(volume);
                let offset: i32 = (x_index * size_z + z_index) * terrain_height;
                Mc264NoiseColumn::crema_apply_chunk_column(
                    column,
                    terrain_codes,
                    offset,
                    top_index,
                    gradient_x,
                    gradient_z,
                    size_y,
                );
                CallbackInfoReturnable::set_return_value(cir, column);
                return;
            }
            let result: i32 = aquifer::noise_column::prepare_column_264(
                aquifer,
                volume,
                density_buffer,
                column,
                x_index,
                z_index,
                top_index,
                gradient_x,
                gradient_z,
            );
            if result == 0 {
                CallbackInfoReturnable::set_return_value(cir, column);
            }
        }
    }

    #[annotate(Inject {
        method: &["close()V"],
        at: vec![At("HEAD")],
        cancellable: false,
        require: 0,
    })]
    pub fn crema_close_noise_chunk(&self, _ci: CallbackInfo) {
        let aquifer: McAquifer = McNoiseChunk::aquifer(self);
        aquifer::noise_column::remove_aquifer_sampler_264(aquifer);
    }
}
