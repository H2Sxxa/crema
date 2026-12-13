//! MC 26.x chunk storage, heightmap & region compression Mixins.

use mocha_jvm::mocha_class;

use crate::package::{pkg, root};

#[mocha_class(pkg!("mixin/mc26/BitStorageMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.util.SimpleBitStorage"] })]
pub mod mc26_bitstorage_mixin {
    use crate::bindings::mc::McSimpleBitStorage;
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;
    use mocha_jvm::Array;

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

#[mocha_class(pkg!("mixin/mc26/PalettedContainerCountMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mc26_paletted_count_mixin {
    use crate::bindings::mc::{
        McBitStorage, McPalette, McPalettedContainer, McPalettedContainerData,
    };
    use crate::bindings::mixin::{At, CallbackInfo, Inject, Mixin, MojmapCountConsumer};
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;

    pub fn new() {}

    #[rename("crema$palette")]
    pub fn crema_palette(&self) -> McPalette {
        McPalettedContainerData::palette(McPalettedContainer::data(self))
    }

    #[rename("crema$storage")]
    pub fn crema_storage(&self) -> McBitStorage {
        McPalettedContainerData::storage(McPalettedContainer::data(self)) as McBitStorage
    }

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

#[mocha_class(pkg!("mixin/mc26/PalettedReencodeMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.PalettedContainer"] })]
pub mod mc26_paletted_reencode_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfoReturnable, Inject, Mixin, MojmapBitStorage, MojmapPalette,
    };
    use crate::config::CremaConfig;
    use crate::modules::bitstorage;
    use mocha_jvm::Object;

    pub fn new() {}

    #[annotate(Inject {
        method: &["reencodeContents(Lnet/minecraft/util/BitStorage;Lnet/minecraft/world/level/chunk/Palette;Lnet/minecraft/world/level/chunk/Palette;)[I"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    fn crema_reencode_contents(
        storage: MojmapBitStorage,
        old_palette: MojmapPalette,
        new_palette: MojmapPalette,
        cir: CallbackInfoReturnable,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::bitstorage_enabled() {
                let remapped: Object = bitstorage::reencode_paletted_contents_object(
                    storage,
                    old_palette,
                    new_palette,
                );
                if remapped != null {
                    CallbackInfoReturnable::set_return_value(cir, remapped);
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/HeightmapPrimeMixin"))]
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

#[mocha_class(pkg!("mixin/mc26/CompressionMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.network.CompressionEncoder"] })]
pub mod mc26_compression_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, McCompressionEncoder, Mixin, NettyByteBuf,
        NettyChannelHandlerContext,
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
                let readable: i32 = NettyByteBuf::readable_bytes(msg);
                let threshold: i32 = McCompressionEncoder::threshold(self);
                if readable >= threshold {
                    if NettyByteBuf::has_memory_address(msg) {
                        if NettyByteBuf::has_memory_address(out) {
                            let max_out: i32 = readable + (readable >> 10) + 64;
                            NettyByteBuf::ensure_writable(out, max_out);
                            let in_addr: i64 = NettyByteBuf::memory_address(msg)
                                + (NettyByteBuf::reader_index(msg) as i64);
                            let w_idx: i32 = NettyByteBuf::writer_index(out);
                            let out_cap: i32 = NettyByteBuf::writable_bytes(out);
                            let out_addr: i64 = NettyByteBuf::memory_address(out) + (w_idx as i64);
                            let written: i32 = compression::compress_netty_direct_raw(
                                in_addr, readable, out_addr, out_cap,
                            );
                            if written > 0 {
                                NettyByteBuf::skip_bytes(msg, readable);
                                NettyByteBuf::set_writer_index(out, w_idx + written);
                                CallbackInfo::cancel(ci);
                                return;
                            }
                        }
                    }
                    if compression::encode_netty_packet(self, msg, out) {
                        CallbackInfo::cancel(ci);
                    }
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/CompressionDecoderMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.network.CompressionDecoder"] })]
pub mod mc26_compression_decoder_mixin {
    use crate::bindings::mixin::{
        At, CallbackInfo, Inject, JavaList, McCompressionDecoder, Mixin, NettyByteBuf,
        NettyByteBufAllocator, NettyChannelHandlerContext,
    };
    use crate::config::CremaConfig;
    use crate::modules::compression;

    pub fn new() {}

    #[annotate(Inject {
        method: &["decode(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Ljava/util/List;)V"],
        at: vec![At("HEAD")],
        cancellable: true,
        require: 0,
    })]
    pub fn crema_decode_packet(
        &self,
        ctx: NettyChannelHandlerContext,
        in_buf: NettyByteBuf,
        out_list: JavaList,
        ci: CallbackInfo,
    ) {
        if CremaConfig::master_enabled() {
            if CremaConfig::compression_enabled() {
                let readable: i32 = NettyByteBuf::readable_bytes(in_buf);
                if readable >= 2 {
                    if NettyByteBuf::has_memory_address(in_buf) {
                        let in_addr: i64 = NettyByteBuf::memory_address(in_buf)
                            + (NettyByteBuf::reader_index(in_buf) as i64);
                        let packed: i64 = compression::peek_varint_direct_raw(in_addr, readable);
                        if packed >= 0i64 {
                            let ulen: i32 = packed as i32;
                            let vlen: i32 = (packed >> 32) as i32;
                            if ulen > 0 {
                                if ulen <= 8388608 {
                                    let mut valid: bool = true;
                                    if McCompressionDecoder::validate_decompressed(self) {
                                        if ulen < McCompressionDecoder::threshold(self) {
                                            valid = false;
                                        }
                                    }
                                    if valid {
                                        let comp_len: i32 = readable - vlen;
                                        if comp_len > 0 {
                                            let alloc: NettyByteBufAllocator =
                                                NettyChannelHandlerContext::alloc(ctx);
                                            let out_buf: NettyByteBuf =
                                                NettyByteBufAllocator::direct_buffer(alloc, ulen);
                                            if NettyByteBuf::has_memory_address(out_buf) {
                                                let out_addr: i64 =
                                                    NettyByteBuf::memory_address(out_buf);
                                                let written: i32 =
                                                    compression::decompress_netty_direct_raw(
                                                        in_addr + (vlen as i64),
                                                        comp_len,
                                                        out_addr,
                                                        ulen,
                                                    );
                                                if written == ulen {
                                                    NettyByteBuf::skip_bytes(in_buf, readable);
                                                    NettyByteBuf::set_writer_index(out_buf, ulen);
                                                    JavaList::add(out_list, out_buf);
                                                    CallbackInfo::cancel(ci);
                                                    return;
                                                }
                                            }
                                            NettyByteBuf::release(out_buf);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[mocha_class(pkg!("mixin/mc26/RegionDecompressMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_decompress_mixin {
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, JavaInputStream, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::compression;
    use mocha_jvm::Object;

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

#[mocha_class(pkg!("mixin/mc26/RegionCompressMixin"))]
#[annotate(Mixin { targets: &["net.minecraft.world.level.chunk.storage.RegionFileVersion"] })]
pub mod mc26_region_compress_mixin {
    use crate::bindings::mixin::{At, CallbackInfoReturnable, Inject, JavaOutputStream, Mixin};
    use crate::config::CremaConfig;
    use crate::modules::compression;
    use mocha_jvm::Object;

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
