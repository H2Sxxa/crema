# Crema — Benchmarks

Measured on **Windows x86_64 (AVX2 + FMA) · Zulu OpenJDK 25.0.3 · Panama FFM `critical(true)`** (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, 500 ms C2 JIT warmup per workload, exact output verified before timing).

All numbers below are **strictly 1-thread vs. 1-thread (`RAYON_NUM_THREADS=1`)** with matching inputs and compression levels, because Minecraft already parallelizes across chunks on `Worker-Main-*` threads.

---

## 1. Fair 1-Core Head-to-Head (`Java 25 C2` vs. `Crema Rust 0-JNI FFM`)

| Workload (1 thread vs. 1 thread) | Java 25 C2 | Crema Rust (FFM) | Speedup |
|---|---:|---:|---:|
| **Netty Zlib Deflate** (`44.9 KiB` Overworld chunk packet, L1 vs. L1) | `82.02 µs` | **`38.87 µs`** | **`2.11x`** |
| **Netty Zlib Inflate** (`6.4 → 44.9 KiB` chunk packet, pooled `zlib-rs`) | `35.10 µs` | **`31.44 µs`** | **`1.12x`** |
| **BitStorage Unpack** (`4,096 × 5-bit`) | `2.34 µs` | **`0.76 µs`** | **`3.10x`** |
| **Trilinear Interp** (`5×49×5 → 16×384×16`) | `266.72 µs` | **`51.57 µs`** | **`5.17x`** |
| **PerlinNoise Low-Freq** (`16×384×16`, `scale=0.015`) | `930.75 µs` | **`39.27 µs`** | **`23.70x`** |
| **PerlinNoise High-Freq** (`16×384×16`, `scale=0.500`) | `933.95 µs` | **`385.52 µs`** | **`2.42x`** |
| **Section Light Open** (`4,096` vox, 2 sources, AVX2 vs. BFS) | `21.81 µs` | **`9.93 µs`** | **`2.20x`** |
| **Section Light Cave** (`4,096` vox, 60% solid stone walls, 2 sources) | `11.04 µs` | **`8.78 µs`** | **`1.26x`** |

> Note: The chunk packet payload models a 24-section Overworld `ClientboundLevelChunkWithLightPacket` (deepslate/bedrock/ores, stone+caves, surface terrain, 14 empty sky sections, biome palettes, heightmaps, and 8 lit `DataLayer` arrays: `44.9 KiB` raw → `6.4 KiB` compressed). Both low- and high-frequency Perlin octaves and both open and obstructed cave lighting are reported so best- and worst-case behavior are visible.

---

## 2. Native Engine Verification (`cargo test --lib frontier_smoke`)

| Engine | Verified Behavior |
|---|---|
| **Interval Subdivision** (`interval.rs`, `exec.rs`) | Collapses constant `RangeChoice` volumes and upper sky Y-slabs to O(1) fill |
| **x86-64 AVX2+FMA Micro-JIT** (`jit.rs`) | Register-resident `ymm0`–`ymm5` W^X code matches scalar `< 1e-5` on pure-3D, mixed 2D/3D, and `5×49×5` grids |
| **6D Biome SIMD BVH** (`biome.rs`) | AVX2 7D squared-distance flat SoA BVH matches brute-force exact nearest neighbor across 128 samples |
| **Netty Direct Zlib** (`compression.rs`) | Exact `zlib-rs` deflate/inflate & VarInt framing roundtrip over raw direct pointers |
| **AVX2 Light Relaxation** (`simd_light.rs`) | Exact Manhattan decay `(15 → 7/8/0)` across 4,096 voxels, zero BFS queue |

---

## 3. Reproducing

```bash
mocha pack --release -o target/crema-universal-new.jar
cargo test --lib frontier_smoke
javac -cp target/crema-universal-new.jar -d target/bench bench/CremaBenchmark.java
RAYON_NUM_THREADS=1 java --enable-native-access=ALL-UNNAMED -cp "target/bench;target/crema-universal-new.jar" CremaBenchmark
```
