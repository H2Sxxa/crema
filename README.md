# Crema

Universal cross-loader, cross-version modular Minecraft performance engine authored in Rust with [Mocha](../mocha).

## Modular Acceleration Subsystems

Every module is independently toggleable at startup (`config/crema.toml`) or at runtime via zero-JNI off-heap `dev.crema.core.CremaConfig`:

| Module | Config Key | Native Bridge | Technique |
|---|---|---|---|
| **3D Terrain Noise** | `noise_enabled` | `dev.crema.engine.NoiseNative` | Multi-octave 3D Perlin parallelized across Y slices with Rayon + DirectByteBuffer |
| **Chunk Lighting** | `lighting_enabled` | `dev.crema.engine.LightingNative` | Starlight-style flat off-heap BFS with zero-allocation thread-local queue |
| **Entity Collision** | `collision_enabled` | `dev.crema.engine.CollisionNative` | Zero-alloc CSR spatial hash grid + branchless AABB batch broadphase/narrowphase |
| **Zlib Compression** | `compression_enabled` | `dev.crema.engine.CompressionNative` | Pure-Rust `zlib-rs` SIMD-accelerated Deflate/Inflate on DirectByteBuffers |
| **BitStorage Palette** | `bitstorage_enabled` | `dev.crema.engine.BitStorageNative` | Specialized 4/5/6/8-bit SWAR batch unpacking for `SimpleBitStorage` |
| **Chunk Meshing (Vulkan/GL)** | `meshing_enabled` | `dev.crema.engine.MeshingNative` | Binary 6-face row-mask culling emitting compact 8-byte quads to off-heap staging buffers |
| **Dynamic Mixin Bridge** | `dynamic_mixin_enabled` | `dev.crema.mixin.CremaTransformer` | Runtime bytecode weaving (`mocha_jvm::apply_inject_hooks_to_bytes`) & per-module Mixin gating |

## Universal Loader Support (Single `.jar`)

All JVM bytecode is emitted as Java 8 (major 52) with loader-isolated entrypoints so a single `.jar` loads cleanly across:

| Loader | Metadata | Entrypoint |
|---|---|---|
| Fabric / Quilt (1.14+) | `fabric.mod.json` | `dev.crema.fabric.CremaFabricMod` (`implements ModInitializer`) |
| NeoForge (1.20.4+ / 1.21.x / 26.x) | `META-INF/neoforge.mods.toml` | `dev.crema.neoforge.CremaNeoForgeMod` (`@net.neoforged.fml.common.Mod`) |
| Forge (1.13+ / 1.20.x / 1.21.x) | `META-INF/mods.toml` | `dev.crema.forge.CremaForgeMod` (`@net.minecraftforge.fml.common.Mod`) |

## Build, Pack & Benchmark

```bash
mocha pack --release
```

Output: `target/crema-universal.jar` (drop directly into `mods/`).

Run the end-to-end JDK vs Rust benchmark:

```bash
javac -cp target/crema-universal.jar -d target/bench bench/CremaBenchmark.java
java -cp "target/bench;target/crema-universal.jar" CremaBenchmark
```
