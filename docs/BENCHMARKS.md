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
| **3D A\* Pathfinder** (`16×8×16` maze, 44 steps) | `74.35 µs` | **`19.37 µs`** | **`3.84x`** |
| **Spatial-Hash Entity Push** (500 mobs) | `92.24 µs` | **`60.03 µs`** | **`1.54x`** |

---

## 3. Native Kernel Verification (`cargo test --lib frontier_smoke`)

| Engine | Verified Behavior |
|---|---|
| **Interval Pruning** (`interval.rs`) | Collapses provably constant `RangeChoice` volumes to O(1) fill |
| **x86-64 AVX2+FMA JIT** (`jit.rs`) | W^X `RW → RX` machine code matches scalar within `< 1e-5` across 24 lanes |
| **AVX2 Light Relaxation** (`simd_light.rs`) | Exact Manhattan decay `(15 → 7/8/0)` across 4,096 voxels, zero BFS queue |
| **Binary Greedy Meshing** (`meshing.rs`) | Collapses 1,536 faces on a solid 16×16×16 cube into **6 quads** (99.6% reduction) |
| **Shared 3D Flow Field** (`pathfinder.rs`) | Multi-source Dijkstra populates 256/256 cells; O(1) steps hit exact Manhattan distance |

---

## 4. FFM Boundaries

| Case | Java 25 C2 | Crema Rust (FFM) | Takeaway |
|---|---:|---:|---|
| Raw `18×18×18` face cull | `3.31 µs` | `8.47 µs` (`0.39x`) | Use $O(\text{palette})$ empty/buried fast-paths or full greedy merging |
| Tiny `<60 B` Zlib inflate | `0.24 µs` | `0.56 µs` (`0.42x`) | Call setup dominates sub-100 B buffers; `zlib-rs` wins on real multi-KiB chunks |

**Rule of Thumb**: Cross FFM only for bulk contiguous workloads (thousands of elements) or asymptotic wins ($O(N^2) \to O(N)$, interval pruning, shared flow fields). Keep tiny per-object guards (`EntitySection#size() >= 32`) and per-frame UI (`CremaHudOverlay`) in pure JVM bytecode.

---

## 5. Reproducing

```bash
mocha pack --release -o target/crema-universal.jar
cargo test --lib frontier_smoke
javac -cp target/crema-universal.jar -d target/bench bench/CremaBenchmark.java
java --enable-native-access=ALL-UNNAMED -cp "target/bench;target/crema-universal.jar" CremaBenchmark
```
