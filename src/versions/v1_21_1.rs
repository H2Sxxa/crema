//! Dynamic optimization profile for Minecraft 1.21.x (1.21.1 / 1.21.4).

use crate::config::CremaModule;

use super::{MappingKind, McVersion, VersionHookSpec, VersionProfile};

pub struct Profile1_21_1;

impl VersionProfile for Profile1_21_1 {
    fn id(&self) -> &'static str {
        "1.21.x"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major == 1 && version.minor == 21
    }

    fn vulkan_supported(&self) -> bool {
        false
    }

    fn hooks(&self, mapping: MappingKind) -> Vec<VersionHookSpec> {
        match mapping {
            MappingKind::Intermediary => vec![
                VersionHookSpec {
                    module: CremaModule::Noise,
                    target_class: "net/minecraft/class_3756",
                    target_method: "method_33658",
                    target_descriptor: "(DDDDD)D",
                    description: "ImprovedNoise 3D Perlin sampling -> NoiseNative batch",
                },
                VersionHookSpec {
                    module: CremaModule::Lighting,
                    target_class: "net/minecraft/class_3558",
                    target_method: "method_51531",
                    target_descriptor: "(JJI)V",
                    description: "BlockLightEngine.propagateIncrease -> LightingNative off-heap BFS",
                },
                VersionHookSpec {
                    module: CremaModule::Collision,
                    target_class: "net/minecraft/class_1309",
                    target_method: "method_6070",
                    target_descriptor: "()V",
                    description: "LivingEntity.tickCramming -> CollisionNative spatial hash",
                },
                VersionHookSpec {
                    module: CremaModule::Compression,
                    target_class: "net/minecraft/class_2532",
                    target_method: "encode",
                    target_descriptor: "(Lio/netty/channel/ChannelHandlerContext;Lio/netty/buffer/ByteBuf;Lio/netty/buffer/ByteBuf;)V",
                    description: "CompressionEncoder -> CompressionNative zlib-rs",
                },
                VersionHookSpec {
                    module: CremaModule::BitStorage,
                    target_class: "net/minecraft/class_3508",
                    target_method: "method_39892",
                    target_descriptor: "([I)V",
                    description: "SimpleBitStorage.unpack -> BitStorageNative SWAR",
                },
                VersionHookSpec {
                    module: CremaModule::Meshing,
                    target_class: "net/minecraft/class_9810",
                    target_method: "method_60904",
                    target_descriptor: "(Lnet/minecraft/class_4076;Lnet/minecraft/class_853;Lnet/minecraft/class_9799;Lnet/minecraft/class_750;)Lnet/minecraft/class_9810$class_9811;",
                    description: "SectionCompiler.compile (1.21+) -> MeshingNative binary face culling",
                },
            ],
            MappingKind::Mojmap | MappingKind::Srg => vec![
                VersionHookSpec {
                    module: CremaModule::Noise,
                    target_class: "net/minecraft/world/level/levelgen/synth/ImprovedNoise",
                    target_method: "noise",
                    target_descriptor: "(DDDDD)D",
                    description: "ImprovedNoise 3D Perlin sampling -> NoiseNative batch",
                },
                VersionHookSpec {
                    module: CremaModule::Lighting,
                    target_class: "net/minecraft/world/level/lighting/BlockLightEngine",
                    target_method: "propagateIncrease",
                    target_descriptor: "(JJI)V",
                    description: "BlockLightEngine.propagateIncrease -> LightingNative off-heap BFS",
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
                    description: "SectionCompiler.compile (1.21+) -> MeshingNative binary face culling",
                },
            ],
        }
    }
}
