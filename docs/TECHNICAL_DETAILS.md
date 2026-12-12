# Crema — Technical Details

Crema compiles all JVM classes, Mixin annotations, runtime bindings, and native bridges from a single Rust codebase via [Mocha](https://github.com/H2Sxxa/mocha) into one universal JAR (`~855 KiB`, Java 8 bytecode + split-runtime native library).

---

## 1. Cross-Language Architecture

- **Tiered Zero-JNI Panama FFM + JNI Fallback**: Eligible `#[mocha_native]` functions automatically bind via Panama FFM on Java 22+ (`Linker.Option.critical(true)` for short zero-copy heap-array kernels, `critical(false)` for nanosecond off-heap helpers, and safepoint-safe standard FFM downcalls for longer off-heap Zlib or I/O paths) and transparently fall back to JNI (`GetPrimitiveArrayCritical`) on Java 8–21 without `NoClassDefFoundError`.
- **Declarative `#[mocha_class]` & `#[mocha_bind]`**: Rust modules with `use` imports, `static` fields, `extends`, `implements`, and annotations compile directly to `.class` bytecode. Runtime object access uses `#[mocha_bind]` (`OnceLock`-cached `jclass`/`jfieldID`/`jmethodID`).
- **Off-Heap Shared State (`#[mocha_shared]`)**: `CremaConfig`, `CremaState`, and `CremaStats` map directly into JVM bytecode (~1 ns memory load, 0 JNI) for live in-game hot-toggling.
- **Zero-JNI-Per-Frame HUD (`CremaHudOverlay`)**: Caches `Font` and `Component` lines in static JVM fields; steady-state frames execute pure JVM bytecode (`getstatic` + `fill`/`text`) with a 1 Hz JNI refresh.
- **Split-Runtime Packaging & Mixin Partitioning**: `mocha pack --release` emits bytecode first, then strips the bytecode generator with `--cfg mocha_runtime`. `CremaMixinPlugin` gates `intermediary.*`, `mojmap121.*`, and `mc26.*` without premature classloading.

---

## 2. Subsystem Designs

### 2.1 DensityDAG VM, Interval Pruning & x86-64 AVX2 JIT (`src/modules/density_vm/`)
- **Hooks**: `DensityBufferMixin` (exposes backing `float[]`), `DensityDagMixin` → 0-JNI FFM `eval_density_dag_raw`.
- **SSA Compiler (`compile.rs`)**: Lowers MC 26.3 `DensitySampler` trees (`Const`, `Noise`, `ShiftedXz/XyzNoise`, `ShiftBNoise`, `DistanceToPoint`, `EndIsland`, `Binary`, `Unary`, `Clamp`, `Lerp`, `RangeChoice`, `IntervalSelect`, `Pow`, `Round`, `GradientClamped`, `Spline`, `Interpolated`, `Slice`, `FindTopSurface`) into a flat SSA IR (`CompiledDag`) with 2D-invariant hoisting. `ContextBoundSampler` is compiled through its fallback sampler, except the `Beardifier` context key with a constant-zero fallback, which becomes a native `Beardifier` node. Unknown modded nodes fall back to vanilla. First-time compilation is single-flight, so concurrent workers that miss the same DAG compile it once; cache hits only take the `RwLock` read path, never the compile gate.
- **Context-Bound & Blend Guards**: Resolved bound contexts are cached by `(identity hash, object identity)` and reused across volumes, so the hot path does not repeat `SamplerContext.getField` / `getFieldOrDefault`. `BlendDensityFunction` passes through only when `Blender` is absent or `isEmpty()`. For the `Beardifier` context key, the bound instance is snapshotted per context into `BeardifierData` and shared by both the volume entrypoint and the compiled `Beardifier` node; an empty beardifier folds to zero. Only a non-`Beardifier` override, active blending, or a Y-dependent `FindTopSurface` volume returns to vanilla.
- **Opt-in Trace Diagnostics**: `trace_enabled` (default `false`) is the shared verbose-diagnostics switch. It gates DensityDAG compile/volume/fallback logs and Biome BVH compile stats; when disabled, trace paths reduce to one off-heap bool load and an early return.
- **Hierarchical Interval Subdivision (`interval.rs`, `exec.rs`)**: Propagates conservative `[lo, hi]` bounds per 32-voxel Y-slab (`libfive`-style). Provably constant slabs (e.g. upper sky bands) collapse to O(1) fill; backward liveness prunes unreachable `RangeChoice`/`SingleThreshold`/`IntervalSelect` subtrees per slab with 100% vanilla equivalence. `1 x height x 1` column volumes bypass interval analysis and Y-slab subdivision, which are pure overhead for a single X/Z sample.
- **Two-Stage 8-Lane Packet Executor (`exec.rs`)**: Stage 2D evaluates `y_invariant` ops once per column; Stage 3D streams Y in L1-locked `slots: [[f32; 8]; N]` with coordinate-clamping tail padding (`size_y = 1/17/33/49/384`), on-the-fly `PreparedInterpolated` trilinear sampling, and `PreparedNoiseStack::eval_packet8` (zero 384 KB full-volume intermediate allocations). `PreparedInterpolated` coarse sub-DAGs are cached per thread when they have no blend/context inputs; single-column coarse grids are snapped to whole X/Z cells so nearby columns share the same lattice.
- **Y-Lattice Reuse (`stack/prepare.rs`)**: Per-layer `(yi, yf, smoothstep, runs, uniform-cell)` tables depend only on the layer and Y geometry, not on X/Z. They are cached per thread and shared by all columns in a volume, removing repeated Y preparation from the column hot path.
- **Register-Resident x86-64 AVX2+FMA Micro-JIT (`jit.rs`)**: Emits loop-free W^X (`RW` → `RX`) 8-wide machine code (`fn(slots, scalars, consts)`) with direct `[rcx + r*32]` addressing and `ymm0`–`ymm5` volatile register allocation (100% Win64 & SysV ABI safe), flushing only live-out slots.
- **JIT-Oriented Instruction Scheduling (`reorder.rs`)**: The reflective compiler emits source order, which interleaves interpolations and noises with independent arithmetic and fragments contiguous JIT runs. A stable topological reorder schedules non-eligible producers first and JIT-eligible arithmetic afterwards, remapping SSA registers (including nested spline coordinate registers). Semantics are unchanged because only independent instructions move; the real Overworld `finalDensity` DAG collapses its `Squeeze`/`Abs`/`Max`/`RangeChoice`/adds into one register-resident kernel, leaving the scalar packet interpreter only the five interpolations and the Beardifier load.

### 2.2 6D Biome Flat SoA SIMD BVH (`src/modules/biome.rs`)
- **Hook**: `MultiNoiseBiomeSourceMixin` intercepts `createResolverForChunk` at the coarse chunk boundary (1,536 biome cells per call).
- **Flat SoA BVH (`FlatBiomeBvh`)**: Compiles MC 26.3's `Climate$RTree` once into a contiguous 8-wide SoA 7D BVH (`child_min[7][8]`, `child_max[7][8]`) paired with a compact `Holder<Biome>[]` palette. Computes exact 64-bit squared distances for all children in parallel via AVX2 `_mm256_mul_epi32` with stack-local `last_leaf` temporal coherence, returning a pure-JVM `CremaChunkBiomeResolver` (O(1) array lookup, zero `TargetPoint` allocations, zero per-query JNI).

### 2.3 Noise & Trilinear Interpolation (`src/modules/noise/`)
- **Hooks**: `NoiseStackMixin`, `SmearedPerlinNoiseMixin`, `NoiseMixin`, `InterpolatedSamplerMixin` (0-JNI FFM).
- **Fused Perlin Stack (`stack.rs`)**: Fuses all octaves into one Y-column pass with AVX2+FMA. Per-column X/Z gradient dot tables and packed permutation-hash pairs are built once per `(ix, iz)` and reused for every Y cell; adjacent Y-cells share a lattice face, so each face is evaluated once; each voxel's `[yf_grad, smoothstep(yf)]` pair is packed into one 8-byte load, reducing the inner Y-cell to 4 FMAs per voxel.
- **Trilinear (`interp.rs`)**: Collapses X/Z lerps per coarse Y-cell so inner voxels reduce to a single FMA.

### 2.4 Chunk Lighting & Adaptive SIMD Relaxation (`src/modules/lighting/`)
- **Hooks**: `LightSourceScanMixin`, `SkyLightSourcesMixin` (0-JNI FFM sky-light scan + `getLightDampening`), `BlockLightPropagateMixin`.
- **Palette-First Scan (`scan.rs`)**: Skips zero-emitter and all-air sections in $O(\text{palette\_size})$.
- **Bit-Parallel Level Wavefront (`simd_light.rs`)**: For unit-attenuation sections (`opacity ∈ {0,1,15}`), a 4096-bit open mask and a `[u64; 64]` frontier are dilated six ways per light level. AVX2 `vpsllw`/`vpsrlw` handle ±X, `vpsllq`/`vpsrlq` + `vpermq` handle ±Z carries across the four Z rows packed in each 64-bit word, whole-register moves handle ±Y, and a `vpshufb` packer emits nibbles. Exact output with no per-voxel queue, at roughly 16 AVX2 registers per level.
- **AVX2 Gauss-Seidel Fallback (`simd_light.rs`)**: Mixed-attenuation sections use branchless in-place sweeps (`±Y` 32-wide AVX2 `vpmaxub`/`vpsubusb`, `±Z` 16-wide SSE2, `±X` sequential row sweep). Converges in 2–4 passes with identical fixed-point output, spilling only dirty boundary voxels (`level > 1`) back to vanilla `LightEngine`.

### 2.5 Meshing, Occlusion, BitStorage & Compression
- **Meshing & Client Occlusion (`meshing.rs`, `occlusion.rs`)**: 64-bit bitwise `VisGraph#resolve()`, $O(\text{palette})$ empty/buried `SectionCompiler` fast-path, and 0-JNI **Voxel Inscribed-Rect 3-Level AVX2 Hi-Z** (`128×72 → 32×18 → 8×5`, `SectionOcclusionGraphMixin` + non-Mixin `CremaOcclusionHelper` with 30-frame static-camera caching) using inscribed-sphere conservative rects + linear clip `w` depth (auto-gated when `< 8` solid occluders).
- **Adaptive Rayon Scheduler (`pool.rs`)**: Tracks concurrent native calls via `ACTIVE_NATIVE_TASKS`; fans out onto a bounded `crema-worker` pool (reserving cores for client rendering) on single-chunk bursts and runs sequentially on the caller's thread when MC's `Worker-Main-*` pool is already busy across chunks.
- **BitStorage (`bitstorage.rs`)**: Specialized 4/5/6/8-bit SWAR unpack (`unpack_bit_storage_raw`), zero-GC histogram count, and fused multi-heightmap priming (`HeightmapPrimeMixin`).
- **Compression (`compression.rs`)**: Pure-Rust `zlib-rs` SIMD deflate/inflate with safepoint-safe zero-copy off-heap Netty direct `ByteBuf` paths (`CompressionMixin`, `CompressionDecoderMixin`) and region storage (`RegionDecompressMixin`, `RegionCompressMixin`).

### 2.6 Structure Beardifier (`src/modules/beardifier.rs`)
- **Hook**: `BeardifierMixin` cancels `Beardifier#sampleVolume(SamplerContext, DensityBuffer, DensityVolume)` at `HEAD` and runs the whole volume natively.
- **Volume Snapshot**: `BeardifierData` copies the immutable piece/junction lists and `BEARD_KERNEL` once per volume (cheap, bounded to 4,096 entries), hoists piece bounds out of the Y loop, and writes straight into the `DensityBuffer` backing `float[]` through one array critical section. The same snapshot feeds `DagOp::Beardifier` when the node appears inside a compiled density DAG, so the two entrypoints share one implementation.
- **Fallback**: A non-intersecting `affectedBox` or empty lists fold to zero; unknown `TerrainAdjustment`, malformed volumes, active `Blender`, or a non-`Beardifier` context override return `false` and let vanilla evaluate unchanged. Parity probes: `bench/BeardifierProbe.java` (5 volume cases) and `bench/WorldgenSim.java --beardifier=probe` (real Overworld `finalDensity` DAG), both bit-exact or within `1e-4` respectively.
