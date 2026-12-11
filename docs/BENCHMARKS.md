# Crema — Benchmarks

Measured on **Windows 11 x86_64 (AVX2 + FMA) · Zulu OpenJDK 25.0.3 · Tiered Panama FFM** (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `--seed=20261208`, `--cases=8`).

All numbers below are **strictly 1-thread vs. 1-thread (`RAYON_NUM_THREADS=1`)** with identical randomized inputs, because Minecraft already parallelizes across chunks on `Worker-Main-*` threads.

## Methodology

- Every randomized case (`--cases=8` per suite) is verified against the Java reference output before timing; any mismatch aborts the run.
- `1000 ms` C2 JIT warmup per side, then a calibration pass targeting `~150 ms` of work per timed block.
- `7` timed rounds per side, alternating Java/Rust order each round to cancel thermal/frequency drift.
- Reported values are the **median** and **max** of those rounds. The speedup column is `Java med / Rust med`.
- Off-heap compression uses symmetric direct `ByteBuffer` views (`Arena` `MemorySegment`) on **both** Java (`Deflater`/`Inflater`) and Rust (`Standard` non-critical FFM).
- Density DAG Java invocations use a pre-bound `MethodHandle.invokeExact` (zero reflection/boxing overhead).
- A short smoke run is available with `--quick` (`3` rounds, `300 ms` warmup, `80 ms` target, `3` cases).

The benchmarks are split into 7 independent suites:

| Suite | Java Baseline (Compared Against) | Crema Rust Algorithm & Provenance |
|---|---|---|
| `compression` | **JDK `Deflater`/`Inflater`** (native C `zlib` via JDK JNI over direct `ByteBuffer`) + VarInt framing (mirrors vanilla Netty codec) | [`zlib-rs`](https://github.com/trifectatechfoundation/zlib-rs) SIMD + [Krypton](https://github.com/astei/krypton)-style off-heap direct `ByteBuf` (`Standard` FFM) |
| `bitstorage` | **Vanilla-equivalent `SimpleBitStorage#unpack`** (`long[]` shift/mask loop into `int[4096]`, zero alloc) | Original SWAR bit-width-specialized unrolled unpacker |
| `trilinear` | **Vanilla-equivalent `InterpolatedFunction$Sampler`** (per-voxel 3-axis trilinear lerp loop in Java) | Original X/Z-hoisted FMA inner-loop kernel |
| `noise` | **Optimized Java `PerlinNoise#addToVolume`** (vanilla Perlin math with Y-lattice `yi != lastYi` hash caching) | Original Y-column lattice-cached AVX2+FMA Perlin kernel with packed permutation-hash pairs and per-column gradient dot tables |
| `lighting` | **Zero-alloc Java 3D FIFO BFS** (reusable `int[]` queue directly on packed `byte[2048]` nibbles; leaner than vanilla `BlockLightEngine`) | Original adaptive engine: zero-unpack 15-bucket descending Dijkstra (cave) + full-3-axis AVX2/SSE2 Gauss-Seidel with 2-row logarithmic `±X` doubling (open) |
| `visgraph` | **Zero-alloc Java `long[64]` + `int[4096]` BFS** (leaner than vanilla `VisGraph#resolve()` which allocates `IntArrayFIFOQueue` / `EnumSet`) | Original 64-bit bit-parallel flood-fill over `[u64; 64]` (at most 5 face-seeded waves, zero queue) |
| `density` | **Real Minecraft 26.3 `DensitySampler$Bound#sampleVolume`** (invoked via `MethodHandle.invokeExact`, `enableCaches()` on) | Original 8-lane packet VM + W^X x86-64 AVX2 micro-JIT; interval pruning inspired by `libfive` |

---

## 1. Fair 1-Core Head-to-Head (`Java 25 C2` vs. `Crema Rust FFM`, `--seed=20261208`)

| Workload (1 thread vs. 1 thread, 8 random cases) | Java med | Rust med | Speedup | Java max | Rust max |
|---|---:|---:|---:|---:|---:|
| **Netty Zlib Deflate** (`47.5 KiB` avg, L1, direct) | `294.97 µs` | **`107.15 µs`** | **`2.75x`** | `297.17 µs` | `109.35 µs` |
| **Netty Zlib Inflate** (`11.2 → 47.5 KiB` avg, direct) | `100.17 µs` | **`60.58 µs`** | **`1.65x`** | `104.35 µs` | `62.36 µs` |
| **BitStorage Unpack** (`4,096`, random `4/5/6/8`-bit) | `2.59 µs` | **`0.79 µs`** | **`3.27x`** | `2.74 µs` | `0.82 µs` |
| **Trilinear Interp** (`5×49×5 → 16×384×16`) | `316.30 µs` | **`44.29 µs`** | **`7.14x`** | `326.22 µs` | `46.52 µs` |
| **PerlinNoise Low-Freq** (`16×384×16`, `scale=0.015`) | `604.28 µs` | **`19.86 µs`** | **`30.43x`** | `649.10 µs` | `20.28 µs` |
| **PerlinNoise High-Freq** (`16×384×16`, `scale=0.500`) | `758.21 µs` | **`194.64 µs`** | **`3.90x`** | `794.21 µs` | `198.11 µs` |
| **Section Light Open** (`4,096` vox, 1–4 sources) | `16.33 µs` | **`4.43 µs`** | **`3.68x`** | `16.61 µs` | `4.56 µs` |
| **Section Light Cave** (`4,096` vox, dense rock walls) | `5.08 µs` | **`3.92 µs`** | **`1.30x`** | `5.38 µs` | `3.96 µs` |
| **VisGraph BFS** (`16×16×16` cave section) | `2.93 µs` | **`0.72 µs`** | **`4.08x`** | `3.08 µs` | `0.75 µs` |

> **Notes on honest trade-offs**:
> - **Compression**: Both sides operate on off-heap direct buffers with zero heap copies. Rust uses safepoint-safe `Standard` FFM (non-critical) so long Zlib passes never stall JVM GC safepoints.
> - **Section Light Adaptive Dispatch (`3.68x` open / `1.30x` cave)**: Counts open voxels (`opacity < 15`) in ~80 ns with AVX2 `_mm256_cmpeq_epi8`. Sparse/cave sections (`< 3600` open) run an in-place zero-unpack 15-bucket descending Dijkstra directly on packed `DataLayer` nibbles; open-air sections run full-3-axis AVX2/SSE2 Gauss-Seidel (including 2-row AVX2 logarithmic prefix-max doubling along `±X`).
> - **VisGraph Bit-Parallel Flood-Fill (`4.08x`)**: Replaces per-voxel queue BFS with at most 5 face-seeded 64-bit bit-parallel waves over `[u64; 64]` (512 bytes, L1-resident), beating even the hand-tuned zero-allocation Java `long[64]` + `int[4096]` baseline by ~4x.

---

## 2. Density DAG (Minecraft 26.3, `--seed=20261208`)

Compares real Minecraft 26.3 `DensitySampler$Bound#sampleVolume` (invoked via pre-bound `MethodHandle.invokeExact`) against `NoiseNative.eval_density_dag_raw` on randomized 13-op DAGs built from MC 26.3 `ConstantFunction`, `NoiseFunction`, `BinaryFunction`, `UnaryFunction`, and `ClampFunction` instances. Outputs are verified with `maxDiff <= 1e-4`.

| Workload | Java med | Rust med | Speedup | Java max | Rust max | maxDiff |
|---|---:|---:|---:|---:|---:|---:|
| **3D DAG** `16×384×16` (JIT path) | `10044.05 µs` | **`3137.09 µs`** | **`3.20x`** | `10220.48 µs` | `3196.01 µs` | `7.451e-09` |
| **3D DAG** `16×49×16` (scalar path) | `1316.74 µs` | **`456.92 µs`** | **`2.88x`** | `1359.67 µs` | `462.36 µs` | `0.000e+00` |
| **2D-hoist DAG** `16×384×16` | `14991.02 µs` | **`87.65 µs`** | **`171.04x`** | `15608.52 µs` | `91.40 µs` | `0.000e+00` |
| **High-freq 3D DAG** `16×384×16` | `12377.41 µs` | **`4074.12 µs`** | **`3.04x`** | `12766.00 µs` | `4243.30 µs` | `0.000e+00` |

Important caveats:

- This is a **synthetic 13-op DAG**, not the full Overworld `finalDensity` graph. The `3.20x` figure is a kernel-level result and must not be quoted as overall world-generation speedup.
- The Rust side measures `eval_density_dag_raw` directly. Production Mixin slot lookup, cancellation, and dispatch overhead are **not** included.
- The `2D-hoist` row is an upper bound: the Y dimension is constant, so the native VM hoists the 2D field across all 384 Y levels. Real terrain DAGs only hit this shape where the graph is genuinely Y-independent.
- Because `DensityBenchmark` randomizes octave counts (`1..=3`) per run, always pass a fixed `--seed=...` when comparing across commits.

---

## 3. Native Engine Verification (`cargo test --lib native_kernel_tests`)

| Engine | Algorithm Provenance | Verified Behavior |
|---|---|---|
| **Interval Subdivision** (`interval.rs`, `exec.rs`) | Inspired by `libfive` | Collapses constant `RangeChoice` volumes and upper sky Y-slabs to O(1) fill |
| **x86-64 AVX2+FMA Micro-JIT** (`jit.rs`) | Original | Register-resident `ymm0`–`ymm5` W^X code matches scalar `< 1e-5` on pure-3D, mixed 2D/3D, and `5×49×5` grids |
| **6D Biome SIMD BVH** (`biome.rs`) | Inspired by Intel Embree (flat SoA BVH) | AVX2 7D squared-distance flat SoA BVH matches brute-force exact nearest neighbor across 128 samples |
| **Netty Direct Zlib** (`compression.rs`) | `zlib-rs` + Krypton-style direct `ByteBuf` | Exact `zlib-rs` deflate/inflate & VarInt framing roundtrip over raw direct pointers |
| **AVX2 Light Relaxation** (`simd_light.rs`) | Original | Exact Manhattan decay `(15 → 7/8/0)` across 4,096 voxels, zero BFS queue |
| **3-Level Voxel Hi-Z** (`occlusion.rs`) | Original | Conservative inscribed-sphere projection onto `128×72 → 32×18 → 8×5` linear-`w` depth pyramid |

---

## 4. Reproducing

Run all commands from the repository root. The examples use a POSIX-compatible shell (`bash`, `zsh`, Git Bash, or WSL) and a JDK 22+ installation exposed through `JAVA_HOME`.

The suite entry point is `CremaBenchmark`; all `bench/*.java` files must be compiled together.

```bash
export JAVA_HOME="${JAVA_HOME:?set JAVA_HOME to a JDK 22+ installation}"
export RAYON_NUM_THREADS=1
CP_SEP="$("$JAVA_HOME/bin/java" -XshowSettings:properties -version 2>&1 | sed -n 's/^ *path.separator = //p')"
BENCH_CP="target/bench${CP_SEP}target/crema-universal-bench.jar"

mocha pack --release -o target/crema-universal-bench.jar
cargo test --lib native_kernel_tests

mkdir -p target/bench
"$JAVA_HOME/bin/javac" -cp target/crema-universal-bench.jar -d target/bench bench/*.java
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED \
    -cp "$BENCH_CP" CremaBenchmark --seed=20261208
```

Run a single suite, or a quick smoke pass (with the variables above still exported):

```bash
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED \
    -cp "$BENCH_CP" CremaBenchmark visgraph --seed=20261208

"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED \
    -cp "$BENCH_CP" CremaBenchmark --quick
```

Available options: `--quick`, `--rounds=N`, `--warmup=MS`, `--target=MS`, `--cases=N`, `--seed=N`, `--list`. Suites: `all`, `compression`, `bitstorage`, `trilinear`, `noise`, `lighting`, `visgraph`, `density`.

To include the density suite, set `MC_HOME` to the Minecraft installation directory and optionally override `MC_VERSION`:

```bash
: "${MC_HOME:?set MC_HOME to the Minecraft installation directory}"
MC_VERSION="${MC_VERSION:-26.3-26.3.0.119}"
MC_JAR="$MC_HOME/versions/$MC_VERSION/$MC_VERSION.jar"
MC_LIBS="$(find "$MC_HOME/libraries" -name '*.jar' -print | paste -sd"$CP_SEP" -)"
CP="${BENCH_CP}${CP_SEP}${MC_JAR}${CP_SEP}${MC_LIBS}"

"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED -cp "$CP" CremaBenchmark --seed=20261208
```

Java 22+ is required for `java.lang.foreign`; always point `JAVA_HOME` at a compatible JDK rather than relying on whichever `java` happens to be on `PATH`.
