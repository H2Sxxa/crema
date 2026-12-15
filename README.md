<p align="center">
  <img src="docs/crema.svg" width="128" alt="Crema" />
</p>

# Crema

English | [简体中文](README.zh.md)

**Alpha / Preview** · Universal cross-loader, cross-version Minecraft performance engine written 100% declaratively in Rust with [Mocha](https://github.com/H2Sxxa/mocha).

Crema focuses on **compute-heavy scenarios where native Rust clearly outperforms the JVM**—leveraging **SIMD / AVX2 vectorization, zero-GC off-heap memory, tiered Panama FFM, and native micro-JIT** to accelerate numerical and spatial hotspots that HotSpot C2 cannot fully optimize (density evaluation, 6D biome BVH, bit-parallel and branchless lighting relaxation, software Hi-Z culling, and zero-copy Zlib), complementing pure-Java rendering and logic mods such as Sodium and Lithium.

## Highlights

- **Zero-Java Toolchain**: Mixins, loader entrypoints, native Config Screens, and static-cached JVM helpers are compiled directly from Rust (`#[mocha_class]`, `#[mocha_bind]`, `#[mocha_native]`, `#[mocha_shared]`) into a single universal JAR.
- **MC 26.3 Density & Biome Engine**: Two-stage 8-lane packet evaluator with **Hierarchical Y-Slab Interval Subdivision**, register-resident W^X **x86-64 AVX2+FMA micro-JIT**, and an Embree-style **6D Biome Flat SoA SIMD BVH** (`MultiNoiseBiomeSourceMixin`).
- **Adaptive SIMD Lighting**: Unit-attenuation sections use an exact 4096-bit level wavefront with 6-direction AVX2 frontier dilation; mixed-attenuation sections fall back to queue-free AVX2/SSE2 Gauss-Seidel relaxation (`vpmaxub` / `vpsubusb`) on packed `DataLayer` nibbles.
- **Zero-Copy Netty & Client Hi-Z**: Off-heap direct `ByteBuf` `zlib-rs` SIMD encode/decode (`CompressionMixin`, `CompressionDecoderMixin`), **Voxel Inscribed-Rect 3-Level AVX2 Hi-Z** software occlusion culling (`SectionOcclusionGraphMixin`), SWAR bitstorage unpack, and adaptive Rayon scheduling (auto-disables nested fan-out when MC's `Worker-Main-*` threads are already active).
- **Live Controls & Zero-JNI-Per-Frame HUD**: Off-heap shared-memory toggles (~1 ns) + pure-JVM `CremaHudOverlay` refreshed at 1 Hz (no Cloth Config / YACL).

## Modules & References

All Rust kernels and JVM bytecode glue are clean-room implementations. Community projects that inspired each optimization direction are credited below:

| Module | Config Key | Runtime Path | Summary | Reference |
|---|---|---|---|---|
| **Terrain Noise & DensityVM** | `noise_enabled` | 0-JNI FFM + AVX2/FMA + x64 JIT | 8-lane packet VM, 2D hoisting, Y-slab interval pruning, micro-JIT & column-hoisted 3D Perlin stacks | `libfive` (interval pruning) |
| **Biome Resolver** | `biome_enabled` | AVX2 6D Flat SoA BVH | Embree-style 6D climate BVH batching with zero-JNI per-chunk lookup table | Embree (SoA BVH) |
| **Chunk Lighting** | `lighting_enabled` | 0-JNI FFM + SWAR + bit-parallel wavefront / AVX2 Gauss-Seidel | Palette-first scan, 0-JNI sky-light scan, 4096-bit unit-attenuation wavefront & queue-free SIMD nibble fallback | Original (bit wavefront + SIMD Gauss-Seidel) |
| **Zlib Compression** | `compression_enabled` | Standard FFM + `zlib-rs` SIMD + direct `ByteBuf` | Safepoint-safe zero-copy Netty encode/decode & region file deflate/inflate | [zlib-rs](https://github.com/trifectatechfoundation/zlib-rs), [Krypton](https://github.com/astei/krypton) |
| **BitStorage & Heightmaps** | `bitstorage_enabled` | 0-JNI FFM + SWAR | Unrolled 4/5/6/8-bit unpack, palette count/re-encode & top-down heightmap priming | Original |
| **VisGraph & Section Meshing** | `meshing_enabled` | 0-JNI FFM + 64-bit BFS | Bitwise `VisGraph` flood-fill & empty/buried section fast-path | Original |
| **Hi-Z Occlusion Culling** | `occlusion_enabled` | 0-JNI FFM + AVX2 3-Level Hi-Z | Cached conservative software Voxel Hi-Z frustum culling (`SectionOcclusionGraphMixin`) | Original (Hi-Z) |
| **HUD Overlay** | `hud_overlay_enabled` | Pure JVM bytecode (1 Hz refresh) | Compact top-left live stats card (`false` by default) | Original |
| **Worldgen DAG Scheduler** (opt-in) | `scheduler_enabled` | Pure JVM bytecode DAG + SpongePowered Mixin | Restart-scoped, default-off scheduler for the full MC 26.3 chunk-status pipeline: deduplicates shared holders, removes per-task layer barriers, preserves GEN/LOAD and FEATURES write ordering, and keeps vanilla behavior when disabled | Original |

> `trace_enabled = true` in `config/crema.toml` enables verbose trace/diagnostics across Crema, including DensityDAG compile/volume stats and Biome BVH compile stats. It is `false` by default; when disabled, trace counters and logs are skipped entirely.

> `scheduler_enabled` and `scheduler_threads` are restart-scoped. `scheduler_threads = 0` selects half the logical cores, clamped to `2..=8` (explicit values clamp to 64).

## Universal Loader Support

Single Java 8 bytecode JAR with isolated entrypoints (tested on Windows x86_64 + NeoForge MC 26.3; Fabric / Forge / Linux / macOS / ARM64 / Dedicated Server testing welcome):

| Loader | Metadata | Entrypoint |
|---|---|---|
| Fabric / Quilt (1.20.x–26.x) | `fabric.mod.json` | `io.github.h2sxxa.crema.fabric.CremaFabricMod` + `CremaModMenu` |
| NeoForge (1.20.4+ / 1.21.x / 26.x) | `META-INF/neoforge.mods.toml` | `io.github.h2sxxa.crema.neoforge.CremaNeoForgeMod` |
| Forge (1.21.x / 26.x) | `META-INF/mods.toml` | `io.github.h2sxxa.crema.forge.CremaForgeMod` |

> Package names are centralized in [`src/package.rs`](src/package.rs) (`root!()`).

## Build & Docs

```bash
mocha pack --release               # -> target/crema-universal.jar
cargo test --lib native_kernel_tests    # native kernel regression tests
```

- [Technical Details & Architecture](docs/TECHNICAL_DETAILS.md)
- [Benchmarks & Performance](docs/BENCHMARKS.md)
