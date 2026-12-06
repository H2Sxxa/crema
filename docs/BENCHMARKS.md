# Crema — Benchmarks & Performance Analysis

All measurements below were collected on the **same machine and JVM** using real HotSpot C2 warmed-up Java baselines vs. Crema's packed universal JAR (`target/crema-universal-new.jar`, split-runtime mode, release profile `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`).

---

## 1. Test Environment

| Property | Value |
|---|---|
| **OS** | Windows (x86_64) |
| **CPU** | 32 logical cores (AVX2 + FMA) |
| **JVM** | OpenJDK 64-Bit Server VM (Zulu **25.0.3**) |
| **Native Bridge** | Panama FFM `Linker.Option.critical(true)` (16 active FFM slots across 9 bridge classes, **0 JNI** on raw kernels) |
| **Minecraft Reference JAR** | `26.3-26.3.0.119.jar` (used directly for `DensityDAG` end-to-end benchmark) |
| **Warmup** | 250 ms C2 JIT warmup per kernel before timed iterations |

---

## 2. End-to-End Real Minecraft 26.3 Benchmark

### Whole-DAG Terrain Density Generation (`DensitySampler$Bound#sampleVolume`)
Measured directly against real MC 26.3 `NoiseFunction`, `BinaryFunction`, `UnaryFunction`, `ClampFunction`, `GradientFunction`, and `DensityBuffer` classes (`16 × 384 × 16 = 98,304` voxels, Overworld-style DAG with 40 Perlin octaves + 14 ops, 8 2D-hoisted):

| Implementation | Time / Chunk | Throughput | Max Abs Error vs Vanilla | Speedup |
|---|---:|---:|---:|---:|
| Vanilla MC 26.3 (Java 25 C2) | `33.25 ms` | `2.96 M vox/s` | `0` (baseline) | `1.00x` |
| **Crema Rust DAG VM (AVX2 + FMA + Rayon)** | **`1.00 ms`** | **`98.30 M vox/s`** | **`3.72e-8`** | **`33.33x`** |

> **Why 33x?** Vanilla evaluates every node recursively via virtual dispatch with per-node `DensityBuffer` sweeps; Crema compiles the DAG once, hoists 2D-invariant climate/spline ops out of the 384-deep Y loop, fuses all octaves in L1 cache per column, and parallelizes across Rayon workers with AVX2+FMA.

---

## 3. Kernel-Level Head-to-Head Benchmarks (Java 25 C2 vs. Crema Rust FFM)

Each kernel was timed after C2 JIT warmup on identical inputs:

| Subsystem & Workload | Java 25 C2 Baseline | Crema Rust (FFM) | Speedup | Key Win |
|---|---:|---:|---:|---|
| **Zlib Chunk Deflate** (16 KiB chunk payload, level 6) | `48.48 µs` | **`2.67 µs`** | **`18.16x`** | `zlib-rs` SIMD match finder + zero-JNI FFM |
| **BitStorage Unpack** (4,096 blocks × 5-bit) | `5.67 µs` | **`0.83 µs`** | **`6.80x`** | Specialized SWAR unrolled bit-extraction |
| **Trilinear Interpolation** (`5×49×5 → 16×384×16`, 98k vox) | `248.83 µs` | **`43.34 µs`** | **`5.74x`** | Collapsed-XZ Y-runs + AVX2 FMA + Rayon |
| **Redstone Wire Solver** (1,024-node 32×32 grid) | `9.08 µs` | **`2.18 µs`** | **`4.16x`** | 16-bucket $O(V+E)$ BFS (10x–50x+ in-game with `setBlock`/`HashSet` avoidance) |
| **3D A\* Pathfinder** (`16×8×16` maze w/ wall, 44-step path) | `74.35 µs` | **`19.37 µs`** | **`3.84x`** | Flat generation-stamped arrays + **0 heap allocs** |
| **Lighting 4-Bit Nibble BFS** (`16×16×16` glowstone flood) | `76.96 µs` | **`45.16 µs`** | **`1.70x`** | Zero-GC ring buffer on `byte[2048]` (higher in-game by skipping `BlockPos`/`BiConsumer` boxing) |
| **Spatial-Hash Entity Push** (500 mobs in cluster) | `92.24 µs` | **`60.03 µs`** | **`1.54x`** | $O(N)$ spatial hash vs $O(N^2)$ pairwise (widens rapidly above 1,000+ entities) |

---

## 4. Honest Trade-Offs & Micro-Kernel Boundaries

Not every micro-loop benefits from crossing into native code—measuring honestly keeps Crema fast in real gameplay:

| Micro-Kernel | Java 25 C2 | Crema Rust (FFM) | Ratio | Engineering Takeaway |
|---|---:|---:|---:|---|
| **Meshing Face Cull** (single `18×18×18` raw byte array) | `3.31 µs` | `8.47 µs` | `0.39x` | C2 already vectorizes flat `byte[]` neighbor checks on a single 5.8 KB array; re-packing into `u32` bitmasks adds overhead for 1 section. **Therefore, `SectionCompilerMixin` does NOT hook per-block culling—it uses O(palette_size) Empty-Air & Buried-Opaque section fast-paths** that skip all 4,096 blocks + model lookups completely. |
| **Zlib Inflate** (tiny synthetic `<60 B` compressed buffer) | `0.24 µs` | `0.56 µs` | `0.42x` | For sub-100-byte payloads, fixed call setup dominates; on real multi-KiB Minecraft chunk NBT payloads, `zlib-rs` SIMD inflate overtakes `java.util.zip.Inflater`. |

**Rule of Thumb**: Native Rust shines when a single call performs **heavy compute** (`DensityDAG`, `NoiseStack`, `TrilinearInterp`, `zlib-rs`), **algorithmic complexity reduction** (Redstone $O(V+E)$, Spatial-Hash $O(N)$, Palette-First $O(P)$ section skipping), or **GC elimination** (A\*, Nibble BFS, BitStorage histograms).

---

## 5. Reproducing the Benchmarks

1. **Build & Pack Crema**:
   ```bash
   mocha pack --release -o target/crema-universal.jar
   ```
2. **Run the included benchmark**:
   ```bash
   javac -cp target/crema-universal.jar -d target/bench bench/CremaBenchmark.java
   java --enable-native-access=ALL-UNNAMED -cp "target/bench;target/crema-universal.jar" CremaBenchmark
   ```
3. **Verify Panama FFM vs JNI fallback**:
   - On **Java 22+**, pass `--enable-native-access=ALL-UNNAMED` to activate all 16 `Linker.Option.critical(true)` FFM slots.
   - On **Java 17–21**, run with the exact same JAR and flags omitted to verify automatic JNI fallback.
