//! SpongePowered Mixin annotation & type bindings using upstream
//! `#[mocha_annotation]` and `#[mocha_bind]`.

use mocha_jvm::{mocha_annotation, mocha_bind};

/// `@org.spongepowered.asm.mixin.Mixin` (`@Retention(RetentionPolicy.CLASS)`).
#[mocha_annotation("org/spongepowered/asm/mixin/Mixin", invisible)]
pub struct Mixin {
    pub targets: &'static [&'static str],
}

/// `@org.spongepowered.asm.mixin.injection.At`.
#[mocha_annotation("org/spongepowered/asm/mixin/injection/At")]
pub struct At(pub &'static str);

/// `@org.spongepowered.asm.mixin.injection.Inject`.
#[mocha_annotation("org/spongepowered/asm/mixin/injection/Inject")]
pub struct Inject {
    pub method: &'static [&'static str],
    pub at: Vec<At>,
    pub cancellable: bool,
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
    fn set_return_value(&self, value: mocha_jvm::Object);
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
#[mocha_bind(interface = "java/util/List")]
pub trait JavaList {}

/// `java.io.InputStream`.
#[mocha_bind("java/io/InputStream")]
pub trait JavaInputStream {}

/// `java.io.OutputStream`.
#[mocha_bind("java/io/OutputStream")]
pub trait JavaOutputStream {}

/// Netty `io.netty.channel.ChannelHandlerContext`.
#[mocha_bind(interface = "io/netty/channel/ChannelHandlerContext")]
pub trait NettyChannelHandlerContext {}

/// Netty `io.netty.buffer.ByteBuf`.
#[mocha_bind("io/netty/buffer/ByteBuf")]
pub trait NettyByteBuf {}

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

/// Mojmap `net.minecraft.world.phys.AABB`.
#[mocha_bind("net/minecraft/world/phys/AABB")]
pub trait MojmapAabb {}

/// Mojmap `net.minecraft.util.AbortableIterationConsumer`.
#[mocha_bind(interface = "net/minecraft/util/AbortableIterationConsumer")]
pub trait MojmapAbortableConsumer {}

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
