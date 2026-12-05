//! SpongePowered Mixin annotation & type bindings using upstream
//! `#[mocha_annotation]` and `#[mocha_java]`.

use mocha_jvm::{mocha_annotation, mocha_java};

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
#[mocha_java("org/spongepowered/asm/mixin/injection/callback/CallbackInfo")]
pub trait CallbackInfo {
    fn cancel(&self);
}

/// `org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable`.
#[mocha_java("org/spongepowered/asm/mixin/injection/callback/CallbackInfoReturnable")]
pub trait CallbackInfoReturnable {
    #[java(name = "setReturnValue")]
    fn set_return_value(&self, value: mocha_jvm::Object);
}

/// `org.spongepowered.asm.mixin.extensibility.IMixinConfigPlugin`.
#[mocha_java(interface = "org/spongepowered/asm/mixin/extensibility/IMixinConfigPlugin")]
pub trait IMixinConfigPlugin {}

/// `org.spongepowered.asm.mixin.extensibility.IMixinInfo`.
#[mocha_java(interface = "org/spongepowered/asm/mixin/extensibility/IMixinInfo")]
pub trait IMixinInfo {}

/// `org.objectweb.asm.tree.ClassNode`.
#[mocha_java("org/objectweb/asm/tree/ClassNode")]
pub trait AsmClassNode {}

/// `java.util.Set`.
#[mocha_java(interface = "java/util/Set")]
pub trait JavaSet {}

/// `java.util.List`.
#[mocha_java(interface = "java/util/List")]
pub trait JavaList {}

/// `java.io.InputStream`.
#[mocha_java("java/io/InputStream")]
pub trait JavaInputStream {}

/// `java.io.OutputStream`.
#[mocha_java("java/io/OutputStream")]
pub trait JavaOutputStream {}

/// Netty `io.netty.channel.ChannelHandlerContext`.
#[mocha_java(interface = "io/netty/channel/ChannelHandlerContext")]
pub trait NettyChannelHandlerContext {}

/// Netty `io.netty.buffer.ByteBuf`.
#[mocha_java("io/netty/buffer/ByteBuf")]
pub trait NettyByteBuf {}

/// MC 26.x `net.minecraft.world.level.levelgen.densityfunction.DensityBuffer`.
#[mocha_java("net/minecraft/world/level/levelgen/densityfunction/DensityBuffer")]
pub trait Mc26DensityBuffer {}

/// MC 26.x `net.minecraft.world.level.levelgen.densityfunction.DensityVolume`.
#[mocha_java("net/minecraft/world/level/levelgen/densityfunction/DensityVolume")]
pub trait Mc26DensityVolume {}

/// MC 26.x `net.minecraft.world.level.levelgen.densityfunction.SamplerContext`.
#[mocha_java("net/minecraft/world/level/levelgen/densityfunction/SamplerContext")]
pub trait Mc26SamplerContext {}

/// Mojmap `net.minecraft.world.level.chunk.PalettedContainer$CountConsumer`.
#[mocha_java(interface = "net/minecraft/world/level/chunk/PalettedContainer$CountConsumer")]
pub trait MojmapCountConsumer {}

/// Mojmap `net.minecraft.util.BitStorage`.
#[mocha_java(interface = "net/minecraft/util/BitStorage")]
pub trait MojmapBitStorage {}

/// Mojmap `net.minecraft.world.level.chunk.Palette`.
#[mocha_java(interface = "net/minecraft/world/level/chunk/Palette")]
pub trait MojmapPalette {}

/// `java.util.function.BiConsumer`.
#[mocha_java(interface = "java/util/function/BiConsumer")]
pub trait JavaBiConsumer {}

/// Mojmap `net.minecraft.world.phys.AABB`.
#[mocha_java("net/minecraft/world/phys/AABB")]
pub trait MojmapAabb {}

/// Mojmap `net.minecraft.util.AbortableIterationConsumer`.
#[mocha_java(interface = "net/minecraft/util/AbortableIterationConsumer")]
pub trait MojmapAbortableConsumer {}
