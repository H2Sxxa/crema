<p align="center">
  <img src="https://raw.githubusercontent.com/H2Sxxa/crema/main/docs/crema.svg" width="128" alt="Crema" />
</p>

# Crema

**Native Rust performance engine for Minecraft** — offloading compute-heavy hotspots where **Rust SIMD / AVX2, zero-GC off-heap memory, tiered Panama FFM, and native micro-JIT** outperform HotSpot C2.

> **Alpha / Preview** — Currently tested on **Windows x86_64 + NeoForge MC 26.3 (Java 25)**. Built as a single universal JAR supporting Fabric / Quilt, NeoForge, and Forge. Feedback and bug reports on other loaders/platforms are welcome!

---

## Why Crema?

Pure-Java optimization mods like **Sodium** and **Lithium** already do an amazing job optimizing rendering pipelines and game logic. Crema complements them by targeting **heavy numerical and spatial compute** where native Rust + AVX2/FMA has a structural edge over the JVM:

- **No GC pressure** — zero intermediate `float[]` / `byte[]` / `BlockPos` / `TargetPoint` churn inside hot kernels.
- **Zero-JNI Panama FFM** — on Java 22+, hot kernels bind directly via `java.lang.foreign` (tiered `critical(true)` for short zero-copy heap arrays, `critical(false)` for tiny off-heap helpers, and safepoint-safe standard downcalls for longer Zlib passes), with automatic JNI fallback on older JVMs.
- **100% vanilla-exact math** — every kernel is verified against vanilla Java output before shipping; unknown modded density functions or block types fall back cleanly to vanilla.

---

## What Crema Accelerates

Every subsystem can be toggled **live in-game** (via the built-in Mod Config screen or `config/crema.toml`, no Cloth Config / YACL required):

- **Terrain & Density (`noise_enabled`)** — Fused Density DAG VM with 2D-invariant hoisting, Y-slab interval pruning, register-resident **x86-64 AVX2+FMA micro-JIT**, 3D Perlin noise stacks, and batch trilinear interpolation.
- **Biome Resolver (`biome_enabled`)** — Flat SoA 6D climate BVH with AVX2 batching, producing a zero-JNI per-chunk biome lookup table.
- **Lighting Engine (`lighting_enabled`)** — Palette-first SWAR light-source scanning, 0-JNI sky-light scanning, and adaptive **15-bucket descending Dijkstra + full-3-axis AVX2/SSE2 Gauss-Seidel** light relaxation.
- **Native Zlib (`compression_enabled`)** — SIMD-accelerated `zlib-rs` compression/decompression for region chunks and zero-copy off-heap Netty packets.
- **BitStorage & Heightmaps (`bitstorage_enabled`)** — Specialized 4/5/6/8-bit SWAR unpacking, zero-GC palette histogram counting/re-encoding, and fused top-down heightmap priming.
- **VisGraph & Section Mesh (`meshing_enabled`)** — 64-bit **bit-parallel flood-fill** `VisGraph` solver (zero queue) and fast-path empty/buried section compilation.
- **Hi-Z Occlusion Culling (`occlusion_enabled`)** — Conservative 3-level **AVX2 software Hi-Z** depth-buffer culling with static-camera frame caching to boost FPS at higher render distances (works without touching OpenGL/Vulkan pipelines).
- **Live HUD Overlay (`hud_overlay_enabled`, off by default)** — Compact top-left native call counter card rendered in pure JVM bytecode (0 JNI per frame, 1 Hz refresh).

---

## Kernel Benchmarks (1-Core vs. 1-Core)

Measured on **Windows 11 x86_64 (AVX2 + FMA) · Zulu OpenJDK 25.0.3** (`RAYON_NUM_THREADS=1`, 1,000 ms C2 JIT warmup, randomized corpus with `--seed=20261208 --cases=8`, exact output verified before timing):

| Workload (1 thread vs. 1 thread) | Java 25 (med) | Crema Rust FFM (med) | Speedup |
|---|---:|---:|---:|
| **PerlinNoise Low-Freq** (`16×384×16`, random perms/offsets) | `682.92 µs` | **`27.87 µs`** | **`24.51x`** |
| **Trilinear Interp** (`5×49×5 → 16×384×16`, random values) | `316.30 µs` | **`44.29 µs`** | **`7.14x`** |
| **VisGraph Bit-Parallel Flood** (`16×16×16` cave) | `2.93 µs` | **`0.72 µs`** | **`4.08x`** |
| **Section Light Open** (`4,096` vox, random cases) | `16.33 µs` | **`4.43 µs`** | **`3.68x`** |
| **BitStorage Unpack** (`4,096`, random `4/5/6/8`-bit) | `2.59 µs` | **`0.79 µs`** | **`3.27x`** |
| **3D Density DAG** (`16×384×16`, synthetic JIT, random DAG) | `10,864 µs` | **`3,682 µs`** | **`2.95x`** |
| **Netty Zlib Deflate** (`47.5 KiB` avg, direct) | `294.97 µs` | **`107.15 µs`** | **`2.75x`** |
| **PerlinNoise High-Freq** (`16×384×16`, random perms/offsets) | `768.62 µs` | **`306.12 µs`** | **`2.51x`** |
| **Netty Zlib Inflate** (`11.2 → 47.5 KiB`, direct) | `100.17 µs` | **`60.58 µs`** | **`1.65x`** |
| **Section Light Cave** (`4,096` vox, random cases) | `5.08 µs` | **`3.92 µs`** | **`1.30x`** |

> *Note: These are single-threaded kernel benchmarks, not total FPS or full world-gen multipliers. See [BENCHMARKS.md](https://github.com/H2Sxxa/crema/blob/main/docs/BENCHMARKS.md) for methodology, median/max timings, randomized inputs, and full caveats.*

---

## Compatibility & Configuration

- **Zero dependencies** — No Cloth Config, YACL, or extra library mods needed.
- **Works alongside Sodium & Lithium** — Client Hi-Z occlusion culling runs at the `SectionOcclusionGraph` frustum list level without modifying OpenGL/Vulkan state.
- **Instant kill-switch** — Turn off `master_enabled` or any individual module in-game to immediately fall back to vanilla without restarting.
- **Config file**: `config/crema.toml` (auto-generated on first launch).

---

## Requirements & Links

- **Java 22+** is recommended to unlock zero-JNI Panama FFM (Java 25 for MC 26.3); older JVMs automatically fall back to JNI.
- **Platform**: Native library is currently built for **Windows x86_64** (AVX2 recommended; scalar fallbacks exist).
- **Powered by [Mocha](https://github.com/H2Sxxa/mocha)** — compiled 100% from Rust into a universal JAR with zero Java source files.
- **Docs**: [Benchmarks & Methodology](https://github.com/H2Sxxa/crema/blob/main/docs/BENCHMARKS.md) · [Technical Details](https://github.com/H2Sxxa/crema/blob/main/docs/TECHNICAL_DETAILS.md) · [GitHub](https://github.com/H2Sxxa/crema)
