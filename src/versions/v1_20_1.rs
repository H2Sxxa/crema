//! Dynamic optimization profile for Minecraft 1.20.x (1.20.1 LTS).

use crate::config::CremaModule;

use super::{MappingKind, McVersion, VersionHookSpec, VersionProfile};

pub struct Profile1_20_1;

impl VersionProfile for Profile1_20_1 {
    fn id(&self) -> &'static str {
        "1.20.x"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major == 1 && version.minor == 20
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
                    target_method: "method_15516",
                    target_descriptor: "(I)I",
                    description: "BlockLightEngine propagation -> LightingNative off-heap BFS",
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
                    target_class: "net/minecraft/class_846$class_851$class_4578",
                    target_method: "method_22785",
                    target_descriptor: "(FFFLnet/minecraft/class_750;)Ljava/util/Set;",
                    description: "ChunkBuilder RebuildTask -> MeshingNative binary face culling",
                },
            ],
            MappingKind::Srg | MappingKind::Mojmap => vec![
                VersionHookSpec {
                    module: CremaModule::Noise,
                    target_class: "net/minecraft/world/level/levelgen/synth/ImprovedNoise",
                    target_method: if mapping == MappingKind::Srg { "m_75325_" } else { "noise" },
                    target_descriptor: "(DDDDD)D",
                    description: "ImprovedNoise 3D Perlin sampling -> NoiseNative batch",
                },
                VersionHookSpec {
                    module: CremaModule::Lighting,
                    target_class: "net/minecraft/world/level/lighting/BlockLightEngine",
                    target_method: if mapping == MappingKind::Srg { "m_75812_" } else { "propagateIncrease" },
                    target_descriptor: "(JJI)V",
                    description: "BlockLightEngine propagation -> LightingNative off-heap BFS",
                },
                VersionHookSpec {
                    module: CremaModule::Collision,
                    target_class: "net/minecraft/world/entity/LivingEntity",
                    target_method: if mapping == MappingKind::Srg { "m_6138_" } else { "pushEntities" },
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
                    target_method: if mapping == MappingKind::Srg { "m_198160_" } else { "unpack" },
                    target_descriptor: "([I)V",
                    description: "SimpleBitStorage.unpack -> BitStorageNative SWAR",
                },
                VersionHookSpec {
                    module: CremaModule::Meshing,
                    target_class: "net/minecraft/client/renderer/chunk/ChunkRenderDispatcher$RenderChunk$RebuildTask",
                    target_method: if mapping == MappingKind::Srg { "m_234467_" } else { "compile" },
                    target_descriptor: "(FFFLnet/minecraft/client/renderer/ChunkBufferBuilderPack;)Lnet/minecraft/client/renderer/chunk/ChunkRenderDispatcher$RenderChunk$RebuildTask$CompileResults;",
                    description: "ChunkRenderDispatcher RebuildTask -> MeshingNative binary face culling",
                },
            ],
        }
    }
}
