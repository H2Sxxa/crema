//! SpongePowered Mixin annotation & type bindings using upstream
//! `#[mocha_annotation]` and `#[mocha_bind]`.

use mocha_jvm::{Array, JvmObject, mocha_annotation, mocha_bind};

/// `@org.spongepowered.asm.mixin.Mixin` (`@Retention(RetentionPolicy.CLASS)`).
#[mocha_annotation("org/spongepowered/asm/mixin/Mixin", invisible)]
pub struct Mixin {
    pub targets: &'static [&'static str],
}

/// `@org.spongepowered.asm.mixin.Shadow`.
#[mocha_annotation("org/spongepowered/asm/mixin/Shadow", invisible)]
pub struct Shadow;

/// `@org.spongepowered.asm.mixin.Final`.
#[mocha_annotation("org/spongepowered/asm/mixin/Final", invisible)]
pub struct Final;

/// `@org.spongepowered.asm.mixin.Unique`.
#[mocha_annotation("org/spongepowered/asm/mixin/Unique", invisible)]
pub struct Unique;

/// `@org.spongepowered.asm.mixin.injection.At`.
#[mocha_annotation("org/spongepowered/asm/mixin/injection/At")]
pub struct At(pub &'static str);

/// `@org.spongepowered.asm.mixin.injection.At` with an explicit injection target.
#[mocha_annotation("org/spongepowered/asm/mixin/injection/At")]
pub struct AtTarget {
    pub value: &'static str,
    pub target: &'static str,
}

/// `@org.spongepowered.asm.mixin.injection.Inject`.
#[mocha_annotation("org/spongepowered/asm/mixin/injection/Inject")]
pub struct Inject {
    pub method: &'static [&'static str],
    pub at: Vec<At>,
    pub cancellable: bool,
    pub require: i32,
}

/// `@org.spongepowered.asm.mixin.injection.Redirect`.
#[mocha_annotation("org/spongepowered/asm/mixin/injection/Redirect")]
pub struct Redirect {
    pub method: &'static [&'static str],
    pub at: Vec<AtTarget>,
    pub require: i32,
}

/// `org.spongepowered.asm.mixin.injection.callback.CallbackInfo`.
#[mocha_bind("org/spongepowered/asm/mixin/injection/callback/CallbackInfo")]
pub trait CallbackInfo {
    fn cancel(&self);
}

/// `org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable`.
#[mocha_bind("org/spongepowered/asm/mixin/injection/callback/CallbackInfoReturnable")]
pub trait CallbackInfoReturnable {
    #[rename("setReturnValue")]
    fn set_return_value(&self, value: JvmObject);
}

/// `org.spongepowered.asm.mixin.extensibility.IMixinConfigPlugin`.
#[mocha_bind(interface = "org/spongepowered/asm/mixin/extensibility/IMixinConfigPlugin")]
pub trait IMixinConfigPlugin {}

/// `org.spongepowered.asm.mixin.extensibility.IMixinInfo`.
#[mocha_bind(interface = "org/spongepowered/asm/mixin/extensibility/IMixinInfo")]
pub trait IMixinInfo {}

/// `org.objectweb.asm.tree.ClassNode`.
#[mocha_bind("org/objectweb/asm/tree/ClassNode")]
pub trait AsmClassNode {}

/// `java.util.Set`.
#[mocha_bind(interface = "java/util/Set")]
pub trait JavaSet {}

/// `java.util.List`.
/// `java.util.List`.
#[mocha_bind(interface = "java/util/List")]
pub trait JavaList {
    fn add(&self, item: JvmObject) -> bool;
    fn size(&self) -> i32;
    fn get(&self, index: i32) -> JvmObject;
    fn set(&self, index: i32, elem: JvmObject) -> JvmObject;
    fn remove(&self, index: i32) -> JvmObject;
}

/// `java.io.InputStream`.
#[mocha_bind("java/io/InputStream")]
pub trait JavaInputStream {}

/// `java.io.OutputStream`.
#[mocha_bind("java/io/OutputStream")]
pub trait JavaOutputStream {}

/// Netty `io.netty.buffer.ByteBufAllocator`.
#[mocha_bind(interface = "io/netty/buffer/ByteBufAllocator")]
pub trait NettyByteBufAllocator {
    #[rename("directBuffer")]
    fn direct_buffer(&self, initial_capacity: i32) -> NettyByteBuf;
}

/// Netty `io.netty.channel.ChannelHandlerContext`.
#[mocha_bind(interface = "io/netty/channel/ChannelHandlerContext")]
pub trait NettyChannelHandlerContext {
    fn alloc(&self) -> NettyByteBufAllocator;
}

/// Netty `io.netty.buffer.ByteBuf`.
#[mocha_bind("io/netty/buffer/ByteBuf")]
pub trait NettyByteBuf {
    #[rename("readableBytes")]
    fn readable_bytes(&self) -> i32;
    #[rename("writableBytes")]
    fn writable_bytes(&self) -> i32;
    #[rename("hasMemoryAddress")]
    fn has_memory_address(&self) -> bool;
    #[rename("memoryAddress")]
    fn memory_address(&self) -> i64;
    #[rename("readerIndex")]
    fn reader_index(&self) -> i32;
    #[rename("writerIndex")]
    fn writer_index(&self) -> i32;
    #[rename("writerIndex")]
    fn set_writer_index(&self, writer_index: i32) -> NettyByteBuf;
    #[rename("ensureWritable")]
    fn ensure_writable(&self, min_writable_bytes: i32) -> NettyByteBuf;
    #[rename("skipBytes")]
    fn skip_bytes(&self, length: i32) -> NettyByteBuf;
    #[rename("readBytes")]
    fn read_bytes(&self, dst: Array<i8>) -> NettyByteBuf;
    #[rename("writeBytes")]
    fn write_bytes(&self, src: Array<i8>) -> NettyByteBuf;
    fn release(&self) -> bool;
}

/// MC `net.minecraft.network.CompressionEncoder`.
#[mocha_bind("net/minecraft/network/CompressionEncoder")]
pub trait McCompressionEncoder {
    #[field("threshold")]
    fn threshold(&self) -> i32;
}

/// MC `net.minecraft.network.CompressionDecoder`.
#[mocha_bind("net/minecraft/network/CompressionDecoder")]
pub trait McCompressionDecoder {
    #[field("threshold")]
    fn threshold(&self) -> i32;
    #[field("validateDecompressed")]
    fn validate_decompressed(&self) -> bool;
}

/// MC 26.x `net.minecraft.world.level.levelgen.densityfunction.DensityBuffer`.
#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/DensityBuffer")]
pub trait Mc26DensityBuffer {}

/// MC 26.x `net.minecraft.world.level.levelgen.densityfunction.DensityVolume`.
#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/DensityVolume")]
pub trait Mc26DensityVolume {}

/// MC 26.x `net.minecraft.world.level.levelgen.densityfunction.SamplerContext`.
#[mocha_bind("net/minecraft/world/level/levelgen/densityfunction/SamplerContext")]
pub trait Mc26SamplerContext {}

/// Mojmap `net.minecraft.world.level.chunk.PalettedContainer$CountConsumer`.
#[mocha_bind(interface = "net/minecraft/world/level/chunk/PalettedContainer$CountConsumer")]
pub trait MojmapCountConsumer {}

/// Mojmap `net.minecraft.util.BitStorage`.
#[mocha_bind(interface = "net/minecraft/util/BitStorage")]
pub trait MojmapBitStorage {}

/// Mojmap `net.minecraft.world.level.chunk.Palette`.
#[mocha_bind(interface = "net/minecraft/world/level/chunk/Palette")]
pub trait MojmapPalette {}

/// `java.util.function.BiConsumer`.
#[mocha_bind(interface = "java/util/function/BiConsumer")]
pub trait JavaBiConsumer {}

/// MC 26.x `net.minecraft.world.level.redstone.Orientation`.
#[mocha_bind("net/minecraft/world/level/redstone/Orientation")]
pub trait McRedstoneOrientation {}

/// MC 26.x `com.mojang.blaze3d.vertex.VertexSorting`.
#[mocha_bind(interface = "com/mojang/blaze3d/vertex/VertexSorting")]
pub trait McVertexSorting {}

/// MC 26.x `net.minecraft.client.renderer.SectionBufferBuilderPack`.
#[mocha_bind("net/minecraft/client/renderer/SectionBufferBuilderPack")]
pub trait McSectionBufferBuilderPack {}

/// MC 26.x `com.mojang.blaze3d.vertex.PoseStack$Pose`.
#[mocha_bind("com/mojang/blaze3d/vertex/PoseStack$Pose")]
pub trait McPoseStackPose {}

/// MC 26.x `com.mojang.blaze3d.vertex.VertexConsumer`.
#[mocha_bind(interface = "com/mojang/blaze3d/vertex/VertexConsumer")]
pub trait McVertexConsumer {}
