<p align="center">
  <img src="docs/crema.svg" width="128" alt="Crema" />
</p>

# Crema

**Alpha / Preview** · Universal cross-loader, cross-version Minecraft performance engine written 100% declaratively in Rust with [Mocha](https://github.com/H2Sxxa/mocha).

Crema focuses on heavy numerical compute where **Rust SIMD + Java 25 Panama FFM (`critical(true)`) + native JIT** outperform HotSpot C2, complementing pure-Java rendering and logic mods such as Sodium and Lithium.

## Highlights

- **Zero-Java Toolchain**: Mixins, loader entrypoints, native Config Screens, and static-cached JVM helpers are compiled directly from Rust (`#[mocha_class]`, `#[mocha_bind]`, `#[mocha_native]`, `#[mocha_shared]`) into a single `~821 KiB` universal JAR.
- **MC 26.3 Density Engine**: Reflective SSA compiler with 2D hoisting, conservative **Interval Arithmetic** dead-branch pruning, and a zero-dependency W^X **x86-64 AVX2+FMA JIT**.
- **Branchless SIMD Lighting**: Queue-free AVX2/SSE2 Gauss-Seidel relaxation (`vpmaxub` / `vpsubusb`) on packed `DataLayer` nibbles.
- **Native Bulk Kernels**: 0-JNI Panama FFM kernels for `zlib-rs` SIMD compression, SWAR bitstorage unpack, 64-bit **Binary Greedy Meshing**, spatial-hash collision, 3D A\*, and shared **3D Flow Fields**.
- **Live Controls & Zero-JNI-Per-Frame HUD**: Off-heap shared-memory toggles (~1 ns) + pure-JVM `CremaHudOverlay` refreshed at 1 Hz (no Cloth Config / YACL).

## Modules & References

All Rust kernels and JVM bytecode glue are clean-room implementations. Community projects that inspired each optimization direction are credited below:

| Module | Config Key | Runtime Path | Summary | Reference |
|---|---|---|---|---|
| **Terrain Noise & DensityVM** | `noise_enabled` | 0-JNI FFM + AVX2/FMA + x64 JIT | Interval pruning, 2D-hoisted SSA VM, AVX2 Perlin & trilinear interp | [C2ME](https://github.com/RelativityMC/C2ME-fabric), `libfive` |
| **Chunk Lighting** | `lighting_enabled` | JNI + AVX2 Gauss-Seidel | Palette-first scan, `getLightDampening` sky-light fill, queue-free SIMD relaxation | [Starlight](https://github.com/PaperMC/Starlight) |
| **Collision & Pathfinding** | `collision_enabled` | JVM-gated (`size >= 32`) + 0-JNI FFM | Zero-overhead sparse gate, spatial-hash push, 3D A\* & shared Flow Fields | [Lithium](https://github.com/CaffeineMC/lithium) |
| **Zlib Compression** | `compression_enabled` | `zlib-rs` SIMD + 0-JNI FFM | Native deflate/inflate for region files and network packets | [zlib-rs](https://github.com/trifectatechfoundation/zlib-rs), [Krypton](https://github.com/astei/krypton) |
| **BitStorage & Heightmaps** | `bitstorage_enabled` | 0-JNI FFM + SWAR | Unrolled 4/5/6/8-bit unpack & fused multi-heightmap priming | [Lithium](https://github.com/CaffeineMC/lithium) |
| **Chunk Meshing** | `meshing_enabled` | Rust 64-bit BFS + 0-JNI FFM | Bitwise `VisGraph`, empty/buried fast-path & Binary Greedy Meshing | [Sodium](https://github.com/CaffeineMC/sodium), 0fps |
| **HUD Overlay** | `hud_overlay_enabled` | Pure JVM bytecode (1 Hz refresh) | Compact top-left live stats card (`false` by default) | Original |

## Universal Loader Support

Single Java 8 bytecode JAR with isolated entrypoints (tested on Windows x86_64 + NeoForge MC 26.3; Fabric / Forge / Linux / macOS / ARM64 / Dedicated Server testing welcome):

| Loader | Metadata | Entrypoint |
|---|---|---|
| Fabric / Quilt (1.20.x–26.x) | `fabric.mod.json` | `dev.crema.fabric.CremaFabricMod` + `CremaModMenu` |
| NeoForge (1.20.4+ / 1.21.x / 26.x) | `META-INF/neoforge.mods.toml` | `dev.crema.neoforge.CremaNeoForgeMod` |
| Forge (1.13+ / 1.20.x / 1.21.x) | `META-INF/mods.toml` | `dev.crema.forge.CremaForgeMod` |

> Package names are centralized in [`src/package.rs`](src/package.rs) (`root!()`).

## Build & Docs

```bash
mocha pack --release               # -> target/crema-universal.jar
cargo test --lib frontier_smoke    # native kernel verification
```

- [Technical Details & Architecture](docs/TECHNICAL_DETAILS.md)
- [Benchmarks & Performance](docs/BENCHMARKS.md)
