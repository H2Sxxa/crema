//! MC 26.x chunk storage, heightmap & region compression Mixins.

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_BITSTORAGE)]
#[annotate(Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mc26_bitstorage_mixin {
    use mocha_jvm::Array;
    use crate::bindings::mc::McSimpleBitStorage;
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;

    pub fn new() {}

    #[annotate(Inject {
        method: &["unpack([I)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_unpack_bit_storage(&self, out: Array<i32>, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                if bitstorage::unpack_bit_storage_raw(
                    McSimpleBitStorage::get_raw(self),
                    McSimpleBitStorage::get_bits(self),
                    McSimpleBitStorage::get_size(self),
                    out,
                ) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_PALETTED_COUNT)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mc26_paletted_count_mixin {
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin, MojmapCountConsumer};
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;

    pub fn new() {}

    #[annotate(Inject {
        method: &["count(Lnet/minecraft/world/level/chunk/PalettedContainer$CountConsumer;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_count_paletted(&self, consumer: MojmapCountConsumer, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                if bitstorage::count_paletted_container_object(self, consumer) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_HEIGHTMAP_PRIME)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.levelgen.Heightmap"] })]
pub mod mc26_heightmap_prime_mixin {
    use crate::bindings::mc::McChunkAccess;
    use crate::bindings::mixin::{At, CallbackInfo, Inject, JavaSet, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;

    pub fn new() {}

    #[annotate(Inject {
        method: &["primeHeightmaps(Lnet/minecraft/world/level/chunk/ChunkAccess;Ljava/util/Set;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_prime_heightmaps(chunk: McChunkAccess, types: JavaSet, ci: CallbackInfo) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                if bitstorage::prime_heightmaps_object(chunk, types) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_COMPRESSION)]
#[annotate(Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mc26_compression_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, Mixin, NettyByteBuf, NettyChannelHandlerContext,
    };
    use crate::config::CremaConfig;
    use crate::modules::compression;

    pub fn new() {}

    #[annotate(Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_encode_packet(
        &self,
        _ctx: NettyChannelHandlerContext,
        msg: NettyByteBuf,
        out: NettyByteBuf,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::compression_enabled() {
                if compression::encode_netty_packet(self, msg, out) {
                    CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_REGION_DECOMPRESS)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_decompress_mixin {
    use mocha_jvm::Object;
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, JavaInputStream, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::compression;

    pub fn new() {}

    #[annotate(Inject {
        method: &["wrap(Ljava/io/InputStream;)Ljava/io/InputStream;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_input(&self, raw_in: JavaInputStream, cir: CallbackInfoReturnable) {
        if CremaConfig::master_enabled() {
            if CremaConfig::compression_enabled() {
                let fast_stream: Object = compression::decompress_region_input_stream(self, raw_in);
                if fast_stream != null {
                    CallbackInfoReturnable::set_return_value(cir, fast_stream);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_REGION_COMPRESS)]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_compress_mixin {
    use mocha_jvm::Object;
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, JavaOutputStream, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::compression;

    pub fn new() {}

    #[annotate(Inject {
        method: &["wrap(Ljava/io/OutputStream;)Ljava/io/OutputStream;"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_output(&self, raw_out: JavaOutputStream, cir: CallbackInfoReturnable) {
        if CremaConfig::master_enabled() {
            if CremaConfig::compression_enabled() {
                let fast_stream: Object = compression::compress_region_output_stream(self, raw_out);
                if fast_stream != null {
                    CallbackInfoReturnable::set_return_value(cir, fast_stream);
                }
            }
        }
    }
}
