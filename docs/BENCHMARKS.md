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
| `noise` | **Optimized Java `PerlinNoise#addToVolume`** (vanilla Perlin math with Y-lattice `yi != lastYi` hash caching) | Original Y-column lattice-cached AVX2+FMA Perlin kernel with packed permutation-hash pairs, per-column gradient dot tables, shared Y boundary faces, and packed `[y_frac, smoothstep]` factors |
| `lighting` | **Zero-alloc Java 3D FIFO BFS** (reusable `int[]` queue directly on packed `byte[2048]` nibbles; leaner than vanilla `BlockLightEngine`) | Original adaptive engine: bit-parallel level wavefront for unit-attenuation sections + zero-unpack 15-bucket descending Dijkstra (mixed-attenuation cave) + full-3-axis AVX2/SSE2 Gauss-Seidel (open) |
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
| **PerlinNoise Low-Freq** (`16×384×16`, `scale=0.015`) | `605.60 µs` | **`19.21 µs`** | **`31.52x`** | `617.34 µs` | `20.76 µs` |
| **PerlinNoise High-Freq** (`16×384×16`, `scale=0.500`) | `800.53 µs` | **`129.16 µs`** | **`6.20x`** | `819.44 µs` | `132.57 µs` |
| **Section Light Open** (`4,096` vox, 1–4 sources) | `15.71 µs` | **`1.57 µs`** | **`10.01x`** | `15.89 µs` | `1.61 µs` |
| **Section Light Cave** (`4,096` vox, dense rock walls) | `4.98 µs` | **`1.09 µs`** | **`4.56x`** | `5.01 µs` | `1.12 µs` |
| **VisGraph BFS** (`16×16×16` cave section) | `2.93 µs` | **`0.72 µs`** | **`4.08x`** | `3.08 µs` | `0.75 µs` |

> **Notes on honest trade-offs**:
> - **Compression**: Both sides operate on off-heap direct buffers with zero heap copies. Rust uses safepoint-safe `Standard` FFM (non-critical) so long Zlib passes never stall JVM GC safepoints.
> - **Section Light Adaptive Dispatch (`10.0x` open / `4.6x` cave)**: Unit-attenuation sections (`opacity ∈ {0,1,15}`, detected with AVX2 `_mm256_cmpeq_epi8` in the same pass that counts open voxels) run an exact bit-parallel level wavefront: a 4096-bit open mask plus a 64-bit-word frontier dilated over six directions per level, so one light level costs ~16 AVX2 registers instead of thousands of scalar neighbour checks. Non-binary sections still fall back to the in-place zero-unpack 15-bucket descending Dijkstra (`< 3600` open) or full-3-axis AVX2/SSE2 Gauss-Seidel (open air).
> - **VisGraph Bit-Parallel Flood-Fill (`4.08x`)**: Replaces per-voxel queue BFS with at most 5 face-seeded 64-bit bit-parallel waves over `[u64; 64]` (512 bytes, L1-resident), beating even the hand-tuned zero-allocation Java `long[64]` + `int[4096]` baseline by ~4x.

---

## 2. Density DAG (Minecraft 26.3, `--seed=20261208`)

Compares real Minecraft 26.3 `DensitySampler$Bound#sampleVolume` (invoked via pre-bound `MethodHandle.invokeExact`) against `NoiseNative.eval_density_dag_raw` on randomized 13-op DAGs built from MC 26.3 `ConstantFunction`, `NoiseFunction`, `BinaryFunction`, `UnaryFunction`, and `ClampFunction` instances. Outputs are verified with `maxDiff <= 1e-4`.

| Workload | Java med | Rust med | Speedup | Java max | Rust max | maxDiff |
|---|---:|---:|---:|---:|---:|---:|
| **3D DAG** `16×384×16` (JIT path) | `9794.64 µs` | **`2711.04 µs`** | **`3.61x`** | `10205.80 µs` | `2759.46 µs` | `7.451e-09` |
| **3D DAG** `16×49×16` (scalar path) | `1282.95 µs` | **`417.53 µs`** | **`3.07x`** | `1286.64 µs` | `428.85 µs` | `0.000e+00` |
| **2D-hoist DAG** `16×384×16` | `14655.69 µs` | **`84.73 µs`** | **`172.97x`** | `15122.16 µs` | `88.23 µs` | `0.000e+00` |
| **High-freq 3D DAG** `16×384×16` | `12375.73 µs` | **`3401.68 µs`** | **`3.64x`** | `13687.68 µs` | `3630.88 µs` | `0.000e+00` |

Important caveats:

- This is a **synthetic 13-op DAG**, not the full Overworld `finalDensity` graph. The `3.20x` figure is a kernel-level result and must not be quoted as overall world-generation speedup.
- The Rust side measures `eval_density_dag_raw` directly. Production Mixin slot lookup, cancellation, and dispatch overhead are **not** included.
- The `2D-hoist` row is an upper bound: the Y dimension is constant, so the native VM hoists the 2D field across all 384 Y levels. Real terrain DAGs only hit this shape where the graph is genuinely Y-independent.
- The packet VM builds each noise layer's per-column X/Z dot tables and hash-pair constants once per `(x, z)` column, then reuses them for all 48 Y packets; adjacent Y-cells share their boundary face, and each voxel's `[y_frac, smoothstep]` pair is packed for a single 8-byte load.
- Because `DensityBenchmark` randomizes octave counts (`1..=3`) per run, always pass a fixed `--seed=...` when comparing across commits.

### 2.1 2026-12-12 revalidation and boundary cost

Re-ran the density and noise suites on the alpha.3 jar with the same seed
(`--seed=20261208`, 4 cases, 5 rounds, `RAYON_NUM_THREADS=1`). The results are
within run-to-run noise of the table above:

| Workload | Speedup |
|---|---:|
| Density 3D `16×384×16` (JIT) | **3.42x** |
| Density 3D `16×49×16` (scalar) | **2.98x** |
| Density 2D-hoist `16×384×16` | **171.77x** (synthetic upper bound) |
| Density high-freq `16×384×16` | **3.59x** |
| Perlin low-freq | **31.71x** |
| Perlin high-freq | **6.27x** |

`bench/parity-probes/BoundaryProbe.java` isolates the FFM boundary: a bogus identity hash
misses the DAG cache and returns `-1` without running a kernel. Median over
7 rounds, 1,000,000 calls per round:

| Path | ns/call |
|---|---:|
| `eval_density_dag_raw_by_hash` (miss) | **25.5** |
| `get_density_dag_slot_raw` (miss) | 22.9 |
| `eval_density_dag_raw` (bad slot) | 14.1 |
| old two-call path | **37.0** |

Across two independent runs the medians ranged `21–26 ns/call` for `by_hash`
and `31–37 ns/call` for the old two-call path; the `25.5 / 37.0` values above
are the conservative run used for the per-chunk projection.

A separate hit-path probe on the same 13-op DAG found only **12.0 ns/call**
difference between `by_hash` and `by_slot` at `1×1×1`, so the identity-hash
scan and `Arc` clone are not the dominant cost; the kernel and per-volume
setup are.

A pre-Beardifier trace smoke (radius 128, 289 chunks) reported `22,508` native
+ `20` fallback volumes = **77.9 volumes/chunk**. Those 20 fallbacks were full
`16×384×16` Beardifier volumes; the Beardifier context node is now native, so
they no longer return to vanilla. At `25.5 ns` per by-hash call, the fast-path
boundary is about **1.99 µs/chunk**; a single `16×49×16` kernel is `436 µs`
and a `16×384×16` kernel is `2.86 ms`, so the boundary is
**0.0009–0.0058%** of kernel time. It is not the limiter. Re-run with
`trace_enabled = true` to confirm the current fallback count; only active
blending or non-`Beardifier` context overrides should remain.

The JFR `eval_bound_density_dag_object` self time (`6.12%`) is the JNI
object-entry path for context-guard full volumes. `NativeMethodSample`
attributes the whole Rust execution to that frame, so it is kernel time for
those volumes, not pure FFM/JNI switching. Do not quote it as bridge overhead.

### 2.2 Beardifier volume (2026-12-12)

`Beardifier#sampleVolume` walks every piece and junction once per output
voxel. The native path snapshots the piece list once per volume and writes
directly into the `DensityBuffer` array; the same `BeardifierData` snapshot is
also consumed by `DagOp::Beardifier` inside compiled density DAGs. Measured with
`bench/parity-probes/BeardifierProbe.java` on a `16×384×16` full volume with four
`TerrainAdjustment` variants plus two jigsaw junctions:

| Workload | Java | Native | Speedup |
|---|---:|---:|---:|
| Beardifier `16×384×16` | 2.72 ms | 0.58 ms | **4.67x** |
| Beardifier `16×384×16` (repeat run) | 2.40 ms | 0.49 ms | **4.87x** |

All five probe cases (`full`, `clipped`, `stepped`, `empty`, `outside`) are
bit-exact against a per-voxel `sampleValueUnchecked` reference:

```bash
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED \
    -cp "target/bench${CP_SEP}target/crema-universal-bench.jar${CP_SEP}${MC_JAR}${CP_SEP}${MC_LIBS}" \
    BeardifierProbe
```

### 2.3 Real Overworld `finalDensity` simulation (2026-12-12)

`bench/simulations/WorldgenSim.java` builds the real MC 26.3 Overworld `RandomState` and
samples `finalDensity` through Java and native on identical chunks. It verifies
parity before timing. This isolates the **density-sampling stage**; it does not
include surface rules, carvers, features, or lighting, so these numbers are not
end-to-end CPS.

Configuration: `seed=20261212`, `16×16 = 256` chunks, `7` timed rounds,
`4` warmup rounds, non-empty `--beardifier=probe` (`BURY`, `BEARD_THIN`,
`BEARD_BOX`, two jigsaw junctions). All runs used `RAYON_NUM_THREADS=1` and
were executed sequentially; no two Java benchmark processes overlapped. The
table reports the median of three independent runs per thread count. Java
medians varied by roughly `0.48–0.68 ms/chunk` between runs, so the speedup
column inherits that process-level noise; native `ms/chunk` and throughput are
stable to about `5–10%`.

| Caller threads | Java ms/chunk | Native ms/chunk | Speedup | Native chunks/s |
|---:|---:|---:|---:|---:|
| 8 | 0.673 | **0.321** | **2.068x** | 3,118 |
| 16 | 0.629 | **0.209** | **3.018x** | 4,782 |
| 32 | 0.512 | **0.201** | **2.581x** | 4,976 |

The 8→16 thread step raises native throughput by ~53%; 16→32 is nearly
saturated (+4%).
An empty-beardifier smoke run (`64` chunks) measured Java `2.779 ms/chunk`,
native `1.206 ms/chunk`, about **2.305x**. Treat the non-empty result as the
representative one, since real structure-heavy chunks exercise the native
Beardifier node.

Reproduce (JDK 25 required for MC 26.3):

```powershell
$cp = "target\bench;target\crema-universal.jar;" +
    (Get-Content target\bench\mc_classpath.txt -Raw).Trim()
& "$env:JAVA_HOME\bin\javac.exe" -cp $cp -d target\bench bench\simulations\WorldgenSim.java
$env:RAYON_NUM_THREADS = "1"
& "$env:JAVA_HOME\bin\java.exe" --enable-native-access=ALL-UNNAMED -cp $cp `
    WorldgenSim --seed=20261212 --chunks=16 --rounds=7 --warmup=4 `
    --threads=16 --beardifier=probe
```

### 2.4 Column-pattern simulation and 2026-12-13 update

The full-volume simulation above hides a second real call pattern: worldgen also
samples many narrow `1 x height x 1` volumes through the same
`DensitySampler.Bound`. `bench/simulations/WorldgenColumnsSim.java` replays that pattern
headlessly. It verifies every full volume and every column against Java before
timing, then reports column-only and full-volume-plus-columns medians.

Configuration: `seed=20261212`, `4x4 = 16` chunks, `8x8 = 64` columns per chunk
(step 2), `7` timed rounds, `3` warmup rounds, `--beardifier=probe`,
`RAYON_NUM_THREADS=1`. Runs were sequential; no benchmark processes overlapped.

| Pattern | Java ms/chunk | Native ms/chunk | Speedup | Parity |
|---|---:|---:|---:|---:|
| columns only, 8x8 | 9.754 | **1.638** | **5.957x** | 0 mismatches |
| full volume + columns, 8x8 | 13.735 | **2.769** | **4.959x** | 0 mismatches |
| columns only, 2x2 | 0.320 | **0.280** | **1.143x** | 0 mismatches |
| full volume + columns, 2x2 | 4.582 | **2.285** | **2.005x** | 0 mismatches |

Before the column-path fixes, the 8x8 column-only pattern was roughly `0.49x`
(native slower than Java). Skipping interval slabs, caching per-layer Y tables,
sharing normalized coarse interpolation lattices, inlining single-column X/Z
axis tables, reusing interpolation Y tables across columns, and precomputing an
all-live packet schedule for `1 x height x 1` volumes moved it to `1.99x`.
Caching coarse **point columns** — one `(cx, cz)` Y column evaluated once per
chunk and assembled into the exact 1/2-corner lattice each sample needs — then
moved the dense case to `5.96x` while keeping sparse aligned samples cheap
(`1.14x`). Native execution only happens when the root guard resolved every
context check to its compiled fallback and saw an empty Blender, so these
sub-DAG lattices are context-free and safe to share across columns.

Same-day full-volume rerun on the current build:

| Caller threads | Java ms/chunk | Native ms/chunk | Speedup | Native chunks/s |
|---:|---:|---:|---:|---:|
| 1 | 3.398 | **2.270** | **1.497x** | 441 |
| 16 | 0.533 | **0.207** | **2.575x** | 4,833 |

All numbers in this subsection measure the **density-sampling stage only**. They
do not include surface rules, carvers, features, lighting, I/O, or scheduling,
and must not be quoted as end-to-end CPS.

Reproduce:

```powershell
$cp = "target\bench;target\crema-universal.jar;" +
    (Get-Content target\bench\mc_classpath.txt -Raw).Trim()
& "$env:JAVA_HOME\bin\javac.exe" -cp $cp -d target\bench `
    bench\simulations\WorldgenSim.java bench\simulations\WorldgenColumnsSim.java
$env:RAYON_NUM_THREADS = "1"
& "$env:JAVA_HOME\bin\java.exe" --enable-native-access=ALL-UNNAMED -cp $cp `
    WorldgenColumnsSim --seed=20261212 --chunks=4 --columns=8 `
    --rounds=7 --warmup=3 --beardifier=probe
```

### 2.5 Instruction reordering (2026-12-13)

The real Overworld `finalDensity` DAG contains five `InterpolatedFunction`
nodes. Arithmetic was emitted in source order, so `Squeeze`, `Abs`, `Max`,
`RangeChoice`, and the final adds were interleaved with interpolations and only
a 6-op contiguous run reached the micro-JIT; the rest ran through the scalar
packet interpreter. A dependency-preserving topological reorder now schedules
non-JIT producers first and JIT-eligible arithmetic afterwards, collapsing that
arithmetic into a single contiguous kernel. The reorder only permutes
independent SSA instructions, so results stay bit-identical (still `0`
mismatches over 256 chunks).

Same configuration as 2.3/2.4 (`seed=20261212`, `--beardifier=probe`):

| Workload | Java | Native | Speedup | Parity |
|---|---:|---:|---:|---:|
| full volume, 1 thread | 3.404 ms/chunk | **1.896 ms/chunk** | **1.795x** | 0 mismatches |
| full volume, 16 threads | 0.522 ms/chunk | **0.169 ms/chunk** | **3.094x** | 0 mismatches |
| columns only, 8x8 | 9.494 ms/chunk | **1.461 ms/chunk** | **6.497x** | 0 mismatches |
| full volume + columns, 8x8 | 13.687 ms/chunk | **2.246 ms/chunk** | **6.094x** | 0 mismatches |

Native throughput at 16 caller threads is **5,930 chunks/s** for the density
stage, up from 4,833 chunks/s before the reorder. These are still
density-sampling numbers only, not end-to-end CPS.

### 2.6 Beardifier support-domain clipping (2026-12-13)

Vanilla's `Beardifier#sampleVolume` walks every voxel in the affected box, even
though `getBuryContribution` and `getBeardContribution` return exactly `0.0`
outside a compact support (a radius-6 bury sphere, or a ±12-cell beard kernel).
For the probe fixture, `BURY`/`BEARD_THIN` cover the full 384-block column and
the two junctions cover the full affected XZ area, so the old loops performed
roughly 5-8x more contribution evaluations than necessary.

The native fill now clips each rigid piece and junction to the Y samples inside
its kernel support, and skips columns whose XZ distance is already outside it.
Skipping addends that are exactly `0.0` preserves the f32 accumulation order of
all non-zero terms, so results stay bit-identical.

Isolated `BeardifierProbe` (`16x384x16`, worst-case probe fixture):

| Path | Median | Speedup |
|---|---:|---:|
| Java `sampleVolume` | 2.213 ms | 1.00x |
| Native | **0.326 ms** | **6.78x** |

End-to-end density stage, same configuration as 2.5:

| Workload | Java | Native | Speedup | Parity |
|---|---:|---:|---:|---:|
| full volume, 1 thread | 3.399 ms/chunk | **1.705 ms/chunk** | **1.993x** | 0 mismatches |
| full volume, 16 threads | 0.459-0.566 ms/chunk | **0.158-0.164 ms/chunk** | **2.9-3.6x** | 0 mismatches |
| columns only, 8x8 | 9.524 ms/chunk | **1.429 ms/chunk** | **6.664x** | 0 mismatches |
| full volume + columns, 8x8 | 13.453 ms/chunk | **2.022 ms/chunk** | **6.652x** | 0 mismatches |

Native 16-thread throughput is **6,082-6,318 chunks/s** (median 6,250), up from
5,930 chunks/s before the clipping. The 16-thread Java median moves between runs
on this machine, so the ratio range is wider than the other rows.

### 2.7 Supported-Y AVX2 for Beardifier (2026-12-13)

The clipped BURY, BEARD_THIN, and junction Y ranges are now evaluated eight
samples at a time with AVX2 when `step_y == 1` (the full-chunk volume case).
The vector path keeps the scalar multiplication/addition order, uses
`_mm256_div_ps` rather than an FMA contraction for the `/ 2.0` and `/ 6.0`
steps, and runs the double-precision `fastInvSqrt` approximation in two 4-lane
halves. Partial ranges and stepped volumes still use the scalar tails.

`BeardifierProbe` remains at **2.241 ms Java / 0.328 ms native (6.83x)**; the
standalone entrypoint is dominated by the per-call JNI snapshot read, so the
win shows up in the DAG path where `BeardifierData` is already cached:

| Workload | Java | Native | Speedup | Parity |
|---|---:|---:|---:|---:|
| full volume, 1 thread | 3.400 ms/chunk | **1.690 ms/chunk** | **2.011x** | 0 mismatches |
| full volume, 16 threads | 0.605-0.644 ms/chunk | **0.155-0.162 ms/chunk** | **3.7-4.2x** | 0 mismatches |
| columns only, 8x8 | 9.498 ms/chunk | **1.424 ms/chunk** | **6.670x** | 0 mismatches |
| full volume + columns, 8x8 | 13.603 ms/chunk | **2.013 ms/chunk** | **6.758x** | 0 mismatches |

Native 16-thread throughput is **6,175-6,471 chunks/s**. The gain over 2.6 is
small in the end-to-end numbers (about 1%), but the path is bit-exact and
removes the scalar square-root/approximation work from the full-column probe.

### 2.8 Nested sub-DAG scheduling and noise table trim (2026-12-13)

Two bit-exact follow-ups to 2.7:

- `reorder_for_jit` now runs on nested `Interpolated` and `Spline` sub-DAGs,
  not only the top-level volume DAG. The 118-op main `Interpolated` sub-DAG and
  every `Slice` sub-DAG previously kept reflective source order, leaving short
  scalar runs between interpolations that the JIT could not fuse.
- The per-layer Y-lattice stack no longer materializes a 4 KB `gy_pair` table.
  Y gradients are derived from `GRAD_YF[h]` using the hash indices already
  computed for the permutation lookup; `p16` stays one packed u16 pair per
  layer.

| Workload | Java | Native | Speedup | Parity |
|---|---:|---:|---:|---:|
| full volume, 1 thread | 3.39-3.44 ms/chunk | **1.638-1.672 ms/chunk** | **2.04-2.10x** | 0 mismatches (256 chunks) |
| full volume, 16 threads | 0.545-0.596 ms/chunk | **0.150-0.159 ms/chunk** | **3.63-3.74x** | 0 mismatches (256 chunks) |

Native 16-thread throughput is **6,277-6,651 chunks/s**. The single-thread
staged result is 1.684 ms/chunk before this round, 1.642-1.646 ms/chunk after
sub-DAG reordering, and 1.638-1.672 ms/chunk after the table trim.

An A/B of assembling coarse `Interpolated` grids from a cross-chunk column LRU
was rejected: `eval_coarse_column` repeats `PreparedNoiseStack::prepare` per
column, and the measured result was 20-25% slower (2.03-2.06 ms/chunk) than
evaluating the whole 5x7x5 coarse grid once.

### 2.9 BEARD_BOX AVX2 (2026-12-13)

The remaining scalar `BEARD_BOX` rigid-piece branch now evaluates eight Y lanes
at a time. Inside a box the kernel offset is constant across Y, so the kernel
value is broadcast with `_mm256_set1_ps`; when the clipped range starts at
offset 0 and the offset grows exactly with the lane index, the eight kernel
entries are loaded with `_mm256_loadu_ps`. Other alignments and stepped volumes
keep the scalar loop. `fastInvSqrt` runs in two 4-lane double halves and `/ 2.0`
uses `_mm256_div_ps`, so no FMA contraction changes the f32 result.

| Workload | Java | Native | Speedup | Parity |
|---|---:|---:|---:|---:|
| BeardifierProbe `16x384x16` | 2.230 ms | **0.167 ms** | **13.37x** | 5 cases, 0 mismatches |
| full volume, 1 thread | 3.401 ms/chunk | **1.506 ms/chunk** | **2.258x** | 256 chunks, 0 mismatches |
| full volume, 16 threads | 0.517 ms/chunk | **0.141 ms/chunk** | **3.667x** | 256 chunks, 0 mismatches |

Native 16-thread throughput is **7,090 chunks/s**, up from 6,277-6,651 chunks/s
in 2.8; the single-thread median drops from 1.638-1.672 to 1.506 ms/chunk, and
the isolated probe from 0.288 to 0.167 ms. An empty-beardifier run measures
1.34-1.38 ms/chunk, so the remaining Beardifier cost is roughly 0.13-0.17
ms/chunk of the staged density pass.

### 2.10 Coarse noise precompute, grouped interpolation, and bulk packet reads (2026-12-13)

Five bit-exact follow-ups on the staged density path:

- **Grouped interpolation**: interpolated nodes with identical geometry are
  merged into one interleaved 8-lane coarse lattice and resolved by a single
  AVX2 pass; `transpose8` turns the per-Y rows into per-member columns. Four of
  the five root interpolations now share one pass.
- **Coarse 3D noise precompute**: non-Y-invariant `Noise` nodes over small
  coarse grids (`total <= 2048`) are evaluated once into a `FullVolume` buffer
  with the fused column kernel, reusing per-cell face coefficients across Y
  instead of re-assembling packets per voxel.
- **Zero-fill skip**: freshly allocated Beardifier buffers are already zeroed,
  so `fill_grid_zeroed` no longer clears them a second time.
- **Bulk packet reads**: `FullVolume` noise, Beardifier, and Slice lanes are
  copied as one 32-byte block per interior packet; only the clamped tail uses
  per-lane indexing.
- **Vectorized long Y runs**: inside the fused noise column kernel, Y-cell runs
  of eight or more samples apply four AVX2 FMAs per eight voxels. Short runs
  keep the scalar path, and FMA order is unchanged, so results stay bit-exact.

| Workload | Java | Native | Speedup | Parity |
|---|---:|---:|---:|---:|
| full volume, 1 thread | 3.41-3.43 ms/chunk | **0.897-0.903 ms/chunk** | **3.80x** | 0 mismatches (256 chunks) |
| full volume, 16 threads | 0.616 ms/chunk | **0.090 ms/chunk** | **6.87x** | 0 mismatches (256 chunks) |
| columns only, 8x8 | 8.807 ms/chunk | **1.408 ms/chunk** | **6.26x** | 0 mismatches (256 x 64) |
| full volume + columns, 8x8 | 12.687 ms/chunk | **1.453 ms/chunk** | **8.73x** | 0 mismatches (256 x 64) |

The two column rows above share one `DensitySampler.Bound` per case, so
column-only timing warmed the subsequent full-volume path. They are superseded
by the isolated measurements in 2.11.

Native 16-thread throughput is **11,159 chunks/s** (up from 7,090 in 2.9); the
single-thread median falls from 1.506 to 0.897-0.903 ms/chunk. The intermediate
steps measured 1.082 ms/chunk after grouped interpolation, 0.940 after coarse
noise precompute, and 0.930 after the zero-fill skip. A second seed
(`20261214`, 64 chunks) reports 3.80x with 0 mismatches, and an empty
Beardifier run reports 2.54x with 0 mismatches.

Rejected this round: an 8-column AVX2 batch of the coarse noise kernel
(0.958 vs 0.948 ms, neutral), batching noise faces in eight-run windows to break
the shared-face dependency (0.968 ms, worse), and routing tiny noise-bearing
slice trees through the prepared path instead of scalar point sampling
(0.960 ms, worse). The 16-thread number is dominated by chunk-level scheduling
and the Java-side harness, so the single-thread gain only shows up as a small
throughput movement.

### 2.11 Fresh-coordinate benchmarking and column cache isolation (2026-12-13)

The earlier harness reused the same chunk coordinates every round and shared one
`DensitySampler.Bound` between a case's column-only and full+column timings.
Both Java `NoiseChunk` samplers and Crema's prepared coarse lattices cache by
chunk/sampler identity, so later rounds could hit state warmed by earlier ones.
The effect is visible in 2.10: `full volume + columns` reported 1.453 ms/chunk
while `columns only` reported 1.408 ms/chunk, even though a full volume alone
costs about 0.90 ms. That row is superseded by the measurements below.

Changes in `bench/simulations/WorldgenSim.java` and `bench/simulations/WorldgenColumnsSim.java`:

- Each round uses a non-overlapping chunk origin (`round * (chunks + 1)`), so
  warmup and timed rounds never reuse a coordinate.
- Column-only and full+column cases use separate `Case` objects, `Bound`s, and
  coordinate regions, so neither measurement warms the other.
- New `--verify-timed` (full volume) and `--verify-rounds` (columns) modes run
  parity over exactly the coordinates used by warmup and timed rounds, then exit
  without timing. They cover negative origins as well as the large positive
  origins reached by later rounds.

Tables report the median of three independent processes per row. Timed
coordinates were verified separately: **2816 full chunks** and **320 chunks x
64 columns**, 0 mismatches above `1e-4`.

| Workload | Java ms/chunk | Native ms/chunk | Speedup | Native chunks/s |
|---|---:|---:|---:|---:|
| full volume, 1 thread | 3.421 | **0.918** | **3.73x** | 1,089 |
| full volume, 16 threads | 0.593 | **0.097** | **6.11x** | 10,309 |
| columns only, 8x8 | 9.465 | **1.136** | **8.33x** | 880 |
| full volume + columns, 8x8 | 13.649 | **2.030** | **6.72x** | 493 |

The column rows use `4x4` chunks. `full+columns` native minus `columns-only`
native is `0.894 ms/chunk`, matching the `0.90 ms/chunk` single-thread
full-volume number. This additivity confirms that the 2.10 anomaly was cache
carry-over rather than a real algorithmic win. Process-to-process Java medians
varied by about `±15%` at 16 threads (`0.525-0.673 ms/chunk`), while native
stayed within `3%`; the 16-thread speedup range across process pairs was
`5.4-6.9x`.

An isolated `--verify-timed` run also compiles the current real Overworld
`finalDensity` DAG as 16 ops (1 2D-hoisted, 5 interpolated, 1 x64-JIT kernel)
with no fallback nodes. These remain density-stage numbers, not end-to-end CPS.

### 2.12 Per-column heightmap simulation and context-free bound path (2026-12-13)

Vanilla heightmap generation (`NoiseBasedChunkGenerator#iterateNoiseColumn`)
builds a fresh `NoiseChunk` for every XZ column with a `1 x height x 1` volume,
a **null** `Beardifier`, `Blender.empty()`, and the Overworld `finalDensity`
bound. `bench/simulations/WorldgenHeightmapSim.java` replays that exact pattern headlessly
and verifies every column against Java before timing.

The defaults match vanilla (`--beardifier=null`). `--shared-chunks` reuses one
Bound per chunk (the older column pattern), `--end-to-end` moves `NoiseChunk`
construction, bound lookup, sampling, and `close()` inside the timed region,
and `--verify-timed` reruns parity over exactly the coordinates used by warmup
and timed rounds, then exits without timing.

Configuration: `seed=20261212`, `4x4 = 16` chunks, `16x16 = 256` columns per
chunk, 7 timed rounds, 3 warmup rounds, `RAYON_NUM_THREADS=1`, JDK 25. Rows are
the median of three independent processes; the first run after replacing the
jar is excluded from the native range when Windows Defender scans the new file.

| Workload | Java ms/chunk | Native ms/chunk | Speedup |
|---|---:|---:|---:|
| fresh chunk per column, null beardifier | 46.9–49.5 | **2.9–3.0** | **15.9–16.1x** |
| one shared chunk, null beardifier | 29.2–29.6 | **1.67–1.72** | **17.0–17.7x** |
| fresh chunk per column, empty beardifier | 46.6 | **3.23** | **14.4x** |
| fresh chunk per column, probe beardifier | 55.6 | 43.9 | 1.27x |

The `probe` row is a context-guard stress case, not vanilla heightmap behavior:
vanilla passes `null`, and every probe column snapshots a non-empty
`BeardifierData`. It is kept only to exercise the guarded path.

`--end-to-end` with the null beardifier splits the fixed cost from the kernel:

| Phase | Java ms/chunk | Native ms/chunk |
|---|---:|---:|
| construct `NoiseChunk` | 10.7–12.1 | 10.7–12.1 |
| `cachingSamplers().get(finalDensity)` | 0.01–0.02 | 0.01–0.02 |
| sample `1 x height x 1` | 47.5–52.8 | **2.8–4.1** |
| `NoiseChunk.close()` | 0.01 | 0.01 |
| **total** | **58–65** | **13.7–15.9** |

The density kernel is about **17x** faster, but the heightmap stage end-to-end
is only **4.0–4.3x** because Java `NoiseChunk` construction costs about
`11 ms/chunk` and is identical on both paths. That construction is now the
dominant fixed cost; further kernel work alone cannot move the end-to-end
number much.

The context-free path behind these numbers:

- A fresh `SamplerContext` with a null `Beardifier` and no `Blender` entry is
  resolved directly to `Native(None)`, bypassing the guard cache's linear
  identity scan and global-ref store.
- `Bound.sampler`, `Bound.context`, and `SamplerContext.getField` now use cached
  `JClass` / `JFieldID` / `JMethodID` handles with unchecked JNI reads.
- `CachedDag.sampler_ref` is an `Arc<GlobalRef>`, so an identity-cache scan no
  longer performs `NewGlobalRef` / `DeleteGlobalRef` per candidate.
- A 256-slot identity-hash ring only retains a `Bound` after its second
  sighting. Per-column bounds are sampled once and never allocate a global ref;
  actual cache hits still verify object identity.

### 2.13 `doFill` classification simulation (2026-12-14)

`bench/simulations/WorldgenFillSim.java` samples the real Overworld
`finalDensity` for fresh `NoiseChunk`s and times the aquifer stage separately
from density sampling. The Java arm calls `Aquifer#computeSubstance` per block;
the native arm converts the density buffer through
`NoiseNative#aquifer_compute_substance_batch` and replays the codes. Both arms
verify density and substance parity before timing.

Block writes and heightmap updates are excluded because the native JVM replay
performs the same writes as vanilla. The reported delta is therefore the
density + aquifer-classification portion of `doFill`, not end-to-end CPS.

For fresh columns, the null-context shortcut moved native sampling from about
`3.9` to `3.6 ms/chunk`; cached JNI handles and the `Arc<GlobalRef>` cache then
moved it to about `2.8 ms/chunk`, and the bound ring measured `2.77` vs
`3.09 ms/chunk` in an A/B pass. Process noise is roughly `±10%`, so treat the
ring as removing global-ref/GC churn rather than a guaranteed percentage.

Reproduce (the `--verify-timed` pass runs separately from the timing pass):

```powershell
$env:JAVA_HOME = "C:\SDK\Java\Zulu\25"
$cp = "target\bench;target\crema-universal.jar;" +
    (Get-Content target\bench\mc_classpath.txt -Raw).Trim()
& "$env:JAVA_HOME\bin\javac.exe" -cp $cp -d target\bench `
    bench\simulations\WorldgenHeightmapSim.java
$env:RAYON_NUM_THREADS = "1"
& "$env:JAVA_HOME\bin\java.exe" --enable-native-access=ALL-UNNAMED -cp $cp `
    WorldgenHeightmapSim --seed=20261212 --chunks=4 --rounds=7 --warmup=3 `
    --end-to-end
```

### 2.14 Worldgen scheduler simulation and parity probe (2026-12-15)

`bench/simulations/WorldgenSchedulerSim.java` compares vanilla's
layer-barrier scheduling against the optional DAG scheduler using the real
MC 26.3 `ChunkPyramid`, `ChunkDependencies`, and `ChunkStatus` tables. Each
status is given a synthetic cost, so the output isolates scheduling overhead and
barrier stalls rather than end-to-end worldgen throughput.

Measured makespan speedups (DAG / vanilla, 8 workers):

| Scenario | Tasks | Nodes | Speedup |
|---|---:|---:|---:|
| `single-full` | 1 | 1,202 | `1.310x` |
| `pure-generation-8x8` | 64 | 2,728 | `1.002x` |
| `mixed-persisted-6x6` | 36 | 2,092 | `0.977x` |
| `overlapping-waves-4x4` | 32 | 2,075 | `1.121x` |

The scheduling win is concentrated in single-task and overlapping-wave
scenarios where the vanilla layer barrier leaves workers idle. Dense generation
already saturates the worker pool and has little barrier slack, so it remains
near parity; the mixed-persisted case is within run-to-run noise of parity.

`bench/parity-probes/SchedulerGraphProbe.java` loads the real Crema
`SchedulerGraph`, `SchedulerHost`, `SchedulerRuntime`, and `SchedulerNode`
classes from `target/crema-universal.jar` in an isolated class loader. ASM adds
the same MC bridge methods used by production Mixins, and the probe drives the
actual scheduler state machine against an independent vanilla layer model. The
current run passes `520728` checks covering node sets, GEN/LOAD selection, EMPTY
two-phase decisions, dependency closure, FEATURES write ordering, cancellation,
failure propagation, close, and exactly-once `releaseClaim`.

Reproduce:

```powershell
$javac = "C:\SDK\Java\Zulu\25\bin\javac.exe"
$java = "C:\SDK\Java\Zulu\25\bin\java.exe"
$cp = "target\bench;target\crema-universal.jar;" +
    (Get-Content target\bench\mc_classpath.txt -Raw)

& $javac -encoding UTF-8 -cp $cp -d target\bench `
    bench\parity-probes\SchedulerProbeHooks.java `
    bench\parity-probes\ProbeGenerationChunkHolder.java `
    bench\parity-probes\SchedulerProbeClassLoader.java `
    bench\parity-probes\SchedulerGraphProbe.java
& $java -cp $cp SchedulerGraphProbe

& $javac -encoding UTF-8 -cp $cp -d target\bench `
    bench\simulations\WorldgenSchedulerSim.java
& $java -cp $cp WorldgenSchedulerSim
```

`scripts/bench_cps/run_bench.ps1 -SmokeTest -Scheduler` also completed with
`scheduler=true` and no Mixin injection failures. The smoke pass only verifies
weaving and runtime startup; its single-round CPS sample is not a benchmark.

---

## 3. Native Engine Verification (`cargo test --lib native_kernel_tests`)

| Engine | Algorithm Provenance | Verified Behavior |
|---|---|---|
| **Interval Subdivision** (`interval.rs`, `exec.rs`) | Inspired by `libfive` | Collapses constant `RangeChoice` volumes and upper sky Y-slabs to O(1) fill |
| **x86-64 AVX2+FMA Micro-JIT** (`jit.rs`) | Original | Register-resident `ymm0`–`ymm5` W^X code matches scalar `< 1e-5` on pure-3D, mixed 2D/3D, and `5×49×5` grids |
| **6D Biome SIMD BVH** (`biome.rs`) | Inspired by Intel Embree (flat SoA BVH) | AVX2 7D squared-distance flat SoA BVH matches brute-force exact nearest neighbor across 128 samples |
| **Netty Direct Zlib** (`compression.rs`) | `zlib-rs` + Krypton-style direct `ByteBuf` | Exact `zlib-rs` deflate/inflate & VarInt framing roundtrip over raw direct pointers |
| **Bit Wavefront / AVX2 Light Relaxation** (`simd_light.rs`) | Original | Exact Manhattan decay `(15 → 7/8/0)` across 4,096 voxels, zero BFS queue; unit-attenuation wavefront and mixed-attenuation fallback share the same fixed point |
| **3-Level Voxel Hi-Z** (`occlusion.rs`) | Original | Conservative inscribed-sphere projection onto `128×72 → 32×18 → 8×5` linear-`w` depth pyramid |

---

## 4. Reproducing

Run all commands from the repository root. The examples use a POSIX-compatible shell (`bash`, `zsh`, Git Bash, or WSL) and a JDK 22+ installation exposed through `JAVA_HOME`.

The suite entry point is `CremaBenchmark`. Shared harness code lives in
`bench/harness/`, native-vs-Java parity and cross-boundary probes live in
`bench/parity-probes/`, and standalone worldgen simulations live in
`bench/simulations/`. Compile each group together.

```bash
export JAVA_HOME="${JAVA_HOME:?set JAVA_HOME to a JDK 22+ installation}"
export RAYON_NUM_THREADS=1
CP_SEP="$("$JAVA_HOME/bin/java" -XshowSettings:properties -version 2>&1 | sed -n 's/^ *path.separator = //p')"
BENCH_CP="target/bench${CP_SEP}target/crema-universal-bench.jar"

mocha pack --release -o target/crema-universal-bench.jar
cargo test --lib native_kernel_tests

mkdir -p target/bench
"$JAVA_HOME/bin/javac" -cp target/crema-universal-bench.jar -d target/bench bench/harness/*.java
"$JAVA_HOME/bin/javac" -cp "$BENCH_CP${CP_SEP}${MC_JAR}${CP_SEP}${MC_LIBS}" -d target/bench bench/parity-probes/*.java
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

Boundary probe (no Minecraft classpath needed):

```bash
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED \
    -cp "$BENCH_CP" BoundaryProbe
```

Java 22+ is required for `java.lang.foreign`; always point `JAVA_HOME` at a compatible JDK rather than relying on whichever `java` happens to be on `PATH`.
