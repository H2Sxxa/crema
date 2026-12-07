# Crema — Benchmarks

Measured on **Windows x86_64 (AVX2 + FMA) · Zulu OpenJDK 25.0.3 · Panama FFM `critical(true)`** (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, 500 ms C2 JIT warmup per workload, exact output verified before timing).

All numbers below are **strictly 1-thread vs. 1-thread (`RAYON_NUM_THREADS=1`)** with matching inputs and compression levels, because Minecraft already parallelizes across chunks on `Worker-Main-*` threads.

---

## 1. Fair 1-Core Head-to-Head (`Java 25 C2` vs. `Crema Rust 0-JNI FFM`)

| Workload (1 thread vs. 1 thread) | Java 25 C2 | Crema Rust (FFM) | Speedup |
|---|---:|---:|---:|
| **PerlinNoise Volume** (`16×384×16`, 1 octave) | `917.10 µs` | **`37.63 µs`** | **`24.37x`** |
| **Trilinear Interp** (`5×49×5 → 16×384×16`) | `251.06 µs` | **`46.68 µs`** | **`5.38x`** |
| **BitStorage Unpack** (`4,096 × 5-bit`) | `2.12 µs` | **`0.73 µs`** | **`2.92x`** |
| **Section Light Relax** (`4,096` voxels, 2 sources, AVX2 vs. BFS) | `21.07 µs` | **`9.73 µs`** | **`2.17x`** |
| **Netty Direct Zlib Deflate** (16 KiB, level 1 vs. level 1) | `54.66 µs` | **`27.73 µs`** | **`1.97x`** |
| **Netty Direct Zlib Inflate** (16 KiB, pooled `zlib-rs`) | `21.86 µs` | **`21.34 µs`** | **`1.02x`** |

> Note: Java's `Deflater`/`Inflater` already call native C `zlib` via JNI; Crema's `zlib-rs` SIMD + `thread_local!` state reuse + 0-JNI direct `ByteBuf` FFM beats JDK `Deflater(1)` by **~2×** and matches/edges out `Inflater` with zero heap copies or GC pressure.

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
