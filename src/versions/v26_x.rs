//! Dynamic optimization profile for Minecraft 26.x+ (unobfuscated + Vulkan era).

use crate::config::CremaModule;

use super::{MappingKind, McVersion, VersionHookSpec, VersionProfile};

pub struct Profile26X;

impl VersionProfile for Profile26X {
    fn id(&self) -> &'static str {
        "26.x"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major >= 26
    }

    fn vulkan_supported(&self) -> bool {
        true
    }

    fn hooks(&self, _mapping: MappingKind) -> Vec<VersionHookSpec> {
        // MC 26.x+ ships unobfuscated Mojang mappings across all loaders.
        vec![
            VersionHookSpec {
                module: CremaModule::Noise,
                target_class: "net/minecraft/world/level/levelgen/synth/ImprovedNoise",
                target_method: "noise",
                target_descriptor: "(DDDDD)D",
                description: "ImprovedNoise 3D Perlin -> NoiseNative parallel batch",
            },
            VersionHookSpec {
                module: CremaModule::Lighting,
                target_class: "net/minecraft/world/level/lighting/BlockLightEngine",
                target_method: "propagateIncrease",
                target_descriptor: "(JJI)V",
                description: "BlockLightEngine -> LightingNative off-heap BFS",
            },
            VersionHookSpec {
                module: CremaModule::Collision,
                target_class: "net/minecraft/world/entity/LivingEntity",
                target_method: "pushEntities",
                target_descriptor: "()V",
                description: "LivingEntity.pushEntities -> CollisionNative spatial hash",
            },
            VersionHookSpec {
                module: CremaModule::Compression,
                target_class: "net/minecraft/network/CompressionEncoder",
                target_method: "encode",
                target_descriptor: "(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V",
                description: "CompressionEncoder -> CompressionNative zlib-rs",
            },
            VersionHookSpec {
                module: CremaModule::BitStorage,
                target_class: "net/minecraft/util/SimpleBitStorage",
                target_method: "unpack",
                target_descriptor: "([I)V",
                description: "SimpleBitStorage.unpack -> BitStorageNative SWAR",
            },
            VersionHookSpec {
                module: CremaModule::Meshing,
                target_class: "net/minecraft/client/renderer/chunk/SectionCompiler",
                target_method: "compile",
                target_descriptor: "(Lnet/minecraft/core/SectionPos;Lnet/minecraft/client/renderer/chunk/RenderChunkRegion;Lcom/mojang/blaze3d/vertex/VertexSorting;Lnet/minecraft/client/renderer/SectionBufferBuilderPack;)Lnet/minecraft/client/renderer/chunk/SectionCompiler$Results;",
                description: "Vulkan-ready SectionCompiler -> MeshingNative off-heap quad staging buffer",
            },
        ]
    }
}
