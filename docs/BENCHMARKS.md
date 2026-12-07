# Crema — Benchmarks

Measured on **Windows x86_64 · 32 logical cores (AVX2 + FMA) · Zulu OpenJDK 25.0.3 · Panama FFM `critical(true)`** (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, 250 ms C2 JIT warmup).

---

## 1. End-to-End MC 26.3 DensityDAG (`98,304` voxels / chunk)

Evaluated against real MC 26.3 `DensitySampler` / `DensityBuffer` classes (40 Perlin octaves + 14 ops, 8 2D-hoisted):

| Implementation | Time / Chunk | Throughput | Max Abs Error | Speedup |
|---|---:|---:|---:|---:|
| Vanilla MC 26.3 (Java 25 C2) | `33.25 ms` | `2.96 M vox/s` | `0` | `1.00x` |
| **Crema Rust DAG VM (AVX2 + FMA + Rayon)** | **`1.00 ms`** | **`98.30 M vox/s`** | **`3.72e-8`** | **`33.33x`** |

---

## 2. Kernel Head-to-Head (Java 25 C2 vs. Rust FFM)

| Workload | Java 25 C2 | Crema Rust (FFM) | Speedup |
|---|---:|---:|---:|
| **Zlib Chunk Deflate** (16 KiB, level 6) | `48.48 µs` | **`2.67 µs`** | **`18.16x`** |
| **BitStorage Unpack** (4,096 × 5-bit) | `5.67 µs` | **`0.83 µs`** | **`6.80x`** |
| **Trilinear Interpolation** (`5×49×5 → 16×384×16`) | `248.83 µs` | **`43.34 µs`** | **`5.74x`** |

---

## 3. Native Kernel Verification (`cargo test --lib frontier_smoke`)

| Engine | Verified Behavior |
|---|---|
| **Interval Subdivision** (`interval.rs`, `exec.rs`) | Collapses constant `RangeChoice` volumes and upper sky Y-slabs to O(1) fill |
| **x86-64 AVX2+FMA Micro-JIT** (`jit.rs`) | Register-resident `ymm0`–`ymm5` W^X code matches scalar `< 1e-5` on pure-3D, mixed 2D/3D, and `5×49×5` grids |
| **6D Biome SIMD BVH** (`biome.rs`) | AVX2 7D squared-distance flat SoA BVH matches brute-force exact nearest neighbor across 128 samples |
| **Netty Direct Zlib** (`compression.rs`) | Exact `zlib-rs` deflate/inflate & VarInt framing roundtrip with zero intermediate heap copies |
| **AVX2 Light Relaxation** (`simd_light.rs`) | Exact Manhattan decay `(15 → 7/8/0)` across 4,096 voxels, zero BFS queue |

---

## 4. FFM Boundaries

| Case | Java 25 C2 | Crema Rust (FFM) | Takeaway |
|---|---:|---:|---|
| Raw `18×18×18` face cull | `3.31 µs` | `8.47 µs` (`0.39x`) | Use $O(\text{palette})$ empty/buried fast-paths instead of raw block-by-block FFM |
| Tiny `<60 B` Zlib inflate | `0.24 µs` | `0.56 µs` (`0.42x`) | Call setup dominates sub-100 B buffers; `zlib-rs` wins on real multi-KiB chunks |

**Rule of Thumb**: Cross FFM only for bulk contiguous workloads (thousands of elements) or asymptotic wins (interval pruning, branchless SIMD sweeps). Never do per-entity JNI loops; keep per-frame UI (`CremaHudOverlay`) in pure JVM bytecode.

---

## 5. Reproducing

```bash
mocha pack --release -o target/crema-universal.jar
cargo test --lib frontier_smoke
javac -cp target/crema-universal.jar -d target/bench bench/CremaBenchmark.java
java --enable-native-access=ALL-UNNAMED -cp "target/bench;target/crema-universal.jar" CremaBenchmark
```
