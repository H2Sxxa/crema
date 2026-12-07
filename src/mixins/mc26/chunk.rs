//! MC 26.x chunk storage, heightmap & region compression Mixins.

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::MIXIN_MC26_BITSTORAGE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mc26_bitstorage_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["unpack([I)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_unpack_bit_storage(
        &self,
        out: mocha_jvm::Array<i32>,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::unpack_bit_storage_raw(
                    crate::bindings::mc::McSimpleBitStorage::get_raw(self),
                    crate::bindings::mc::McSimpleBitStorage::get_bits(self),
                    crate::bindings::mc::McSimpleBitStorage::get_size(self),
                    out,
                ) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_PALETTED_COUNT)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mc26_paletted_count_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["count(Lnet/minecraft/world/level/chunk/PalettedContainer$CountConsumer;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_count_paletted(
        &self,
        consumer: crate::bindings::mixin::MojmapCountConsumer,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::count_paletted_container_object(self, consumer) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_PALETTED_REENCODE)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mc26_paletted_reencode_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["reencodeContents(Lnet/minecraft/util/BitStorage;Lnet/minecraft/world/level/chunk/Palette;Lnet/minecraft/world/level/chunk/Palette;)[I"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_reencode_contents(
        storage: crate::bindings::mixin::MojmapBitStorage,
        old_palette: crate::bindings::mixin::MojmapPalette,
        new_palette: crate::bindings::mixin::MojmapPalette,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                let remapped: mocha_jvm::Object =
                    crate::modules::bitstorage::reencode_paletted_contents_object(
                        storage,
                        old_palette,
                        new_palette,
                    );
                if remapped != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        remapped,
                    );
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_HEIGHTMAP_PRIME)]
#[annotate(crate::bindings::mixin::Mixin {
    targets: &["net.minecraft.world.level.levelgen.Heightmap"],
})]
pub mod mc26_heightmap_prime_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["primeHeightmaps(Lnet/minecraft/world/level/chunk/ChunkAccess;Ljava/util/Set;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_prime_heightmaps(
        chunk: crate::bindings::mc::McChunkAccess,
        types: crate::bindings::mixin::JavaSet,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::bitstorage_enabled() {
                if crate::modules::bitstorage::prime_heightmaps_object(chunk, types) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_COMPRESSION)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mc26_compression_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["encode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_encode_packet(
        &self,
        _ctx: crate::bindings::mixin::NettyChannelHandlerContext,
        msg: crate::bindings::mixin::NettyByteBuf,
        out: crate::bindings::mixin::NettyByteBuf,
        ci: crate::bindings::mixin::CallbackInfo,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                if crate::modules::compression::encode_netty_packet(self, msg, out) {
                    crate::bindings::mixin::CallbackInfo::cancel(ci);
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_REGION_DECOMPRESS)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_decompress_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/InputStream;)Ljava/io/InputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_input(
        &self,
        raw_in: crate::bindings::mixin::JavaInputStream,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                let fast_stream: mocha_jvm::Object =
                    crate::modules::compression::decompress_region_input_stream(self, raw_in);
                if fast_stream != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        fast_stream,
                    );
                }
            }
        }
    }
}

#[mocha_class(crate::package::MIXIN_MC26_REGION_COMPRESS)]
#[annotate(crate::bindings::mixin::Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_compress_mixin {
    pub fn new() {}

    #[annotate(crate::bindings::mixin::Inject {
        method: &["wrap(Ljava/io/OutputStream;)Ljava/io/OutputStream;"],
        at: vec![crate::bindings::mixin::At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_wrap_output(
        &self,
        raw_out: crate::bindings::mixin::JavaOutputStream,
        cir: crate::bindings::mixin::CallbackInfoReturnable,
    ) {
        if crate::config::CremaConfig::master_enabled() {
            if crate::config::CremaConfig::compression_enabled() {
                let fast_stream: mocha_jvm::Object =
                    crate::modules::compression::compress_region_output_stream(self, raw_out);
                if fast_stream != null {
                    crate::bindings::mixin::CallbackInfoReturnable::set_return_value(
                        cir,
                        fast_stream,
                    );
                }
            }
        }
    }
}
