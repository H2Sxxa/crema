# Crema

Universal cross-loader, cross-version modular Minecraft performance engine authored 100% declaratively in Rust with [Mocha](../mocha) (`#[mocha_class]`, `#[mocha_bind]`, `#[mocha_native]`, `#[mocha_shared]`, `#[mocha_annotation]`).

## Modular Acceleration Subsystems

Every module is independently toggleable at startup (`config/crema.toml`) or live in-game via the scrollable native Config Screen and zero-JNI off-heap `dev.crema.core.CremaConfig`:

| Module | Config Key | MC 26.3 Mixin / Native Bridge | Technique |
|---|---|---|---|
| **3D Terrain Noise** | `noise_enabled` | `NoiseStackMixin`, `SmearedPerlinNoiseMixin`, `NoiseMixin`, `InterpolatedSamplerMixin` (`NoiseNative`) | Fused multi-octave AVX2+FMA+Rayon with collapsed-XZ Y-runs & `GlobalRef` stack cache |
| **Chunk Lighting** | `lighting_enabled` | `LightSourceScanMixin` (`LightingNative`) | Palette-filtered SWAR light-source scanner + Starlight-style off-heap zero-GC BFS |
| **Entity Collision** | `collision_enabled` | `EntitySectionCollisionMixin` (`CollisionNative`) | Zero-Iterator cached-`#[mocha_bind]` AABB filtering + zero-alloc CSR spatial hash grid |
| **Zlib Compression** | `compression_enabled` | `RegionDecompressMixin`, `RegionCompressMixin`, `CompressionMixin` (`CompressionNative`) | Pure-Rust `zlib-rs` SIMD Deflate/Inflate + zero-JNI `CremaDeflateOutputStream` |
| **BitStorage Palette** | `bitstorage_enabled` | `BitStorageMixin`, `PalettedContainerCountMixin`, `PalettedReencodeMixin` (`BitStorageNative`) | Specialized 4/5/6/8-bit SWAR unpack, zero-GC stack histogram & 256-entry LUT reencode |
| **Chunk Meshing** | `meshing_enabled` | `VisGraphMixin` (`MeshingNative`) | Stack-allocated 64-bit bitwise `VisGraph#resolve()` flood-fill + binary 6-face row-mask culling |
| **Version Mixin Plugin** | `dynamic_mixin_enabled` | `CremaMixinPlugin` (`CremaTransformer`) | Classload-free `IMixinConfigPlugin` gating `intermediary.*` / `mojmap121.*` / `mc26.*` |
| **HUD Overlay** | `hud_overlay_enabled` (default `false`) | `HudOverlayMixin` (`CremaConfigScreenBridge`) | Compact vertical top-left card with `K/M/B/T` live counters |

## Package Customization

All generated JVM package and class names are centralized in [`src/package.rs`](src/package.rs). Change the single `root!()` literal (e.g. `"dev/crema"` → `"dev/cream"`) and keep `resources/fabric.mod.json`, `resources/crema.mixins.json`, and `resources/crema.neoforge.mixins.json` in sync.

## Universal Loader Support (Single `.jar`)

All JVM bytecode is emitted as Java 8 (major 52) with loader-isolated entrypoints and split-runtime native stripping (`~568 KiB` JAR):

| Loader | Metadata | Entrypoint |
|---|---|---|
| Fabric / Quilt (1.20.x–26.x) | `fabric.mod.json` | `dev.crema.fabric.CremaFabricMod` (`implements ModInitializer`) + `CremaModMenu` |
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
