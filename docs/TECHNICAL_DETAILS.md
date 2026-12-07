# Crema — Technical Details

Crema compiles all JVM classes, Mixin annotations, runtime bindings, and native bridges from a single Rust codebase via [Mocha](https://github.com/H2Sxxa/mocha) into one universal JAR (`~821 KiB`, Java 8 bytecode + split-runtime native library).

---

## 1. Cross-Language Architecture

- **Zero-JNI Panama FFM (`critical(true)`) + JNI Fallback**: Pure-slice `#[mocha_native]` functions (25 FFM slots) bind via `Linker.Option.critical(true)` on Java 22+ (zero-copy `MemorySegment.ofArray`, C2 constant-folded `MethodHandle`) and transparently fall back to JNI `GetPrimitiveArrayCritical` on Java 8–21 without `NoClassDefFoundError`.
- **Declarative `#[mocha_class]` & `#[mocha_bind]`**: Rust modules with `use` imports, `static` fields, `extends`, `implements`, and annotations compile directly to `.class` bytecode. Runtime object access uses `#[mocha_bind]` (`OnceLock`-cached `jclass`/`jfieldID`/`jmethodID`).
- **Off-Heap Shared State (`#[mocha_shared]`)**: `CremaConfig`, `CremaState`, and `CremaStats` map directly into JVM bytecode (~1 ns memory load, 0 JNI) for live in-game hot-toggling.
- **Zero-JNI-Per-Frame HUD (`CremaHudOverlay`)**: Caches `Font` and `Component` lines in static JVM fields; steady-state frames execute pure JVM bytecode (`getstatic` + `fill`/`text`) with a 1 Hz JNI refresh.
- **Split-Runtime Packaging & Mixin Partitioning**: `mocha pack --release` emits bytecode first, then strips the bytecode generator with `--cfg mocha_runtime`. `CremaMixinPlugin` gates `intermediary.*`, `mojmap121.*`, and `mc26.*` without premature classloading.

---

## 2. Subsystem Designs

### 2.1 DensityDAG VM, Interval Pruning & x86-64 AVX2 JIT (`src/modules/density_vm/`)
- **Hooks**: `DensityBufferMixin` (exposes backing `float[]`), `DensityDagMixin` → 0-JNI FFM `eval_density_dag_raw`.
- **SSA Compiler (`compile.rs`)**: Lowers MC 26.3 `DensitySampler` trees (`Const`, `Noise`, `ShiftedNoise`, `Binary`, `Unary`, `Clamp`, `Lerp`, `RangeChoice`, `IntervalSelect`, `Pow`, `GradientClamped`, `Spline`, `Interpolated`, `Slice`) into a flat SSA IR (`CompiledDag`) with 2D-invariant hoisting. Unknown modded nodes fall back to vanilla.
- **Interval Arithmetic Pruning (`interval.rs`)**: Propagates conservative `[lo, hi]` bounds over the current `VolumeGrid` before sampling. Provably constant volumes fill in O(1); backward liveness prunes unreachable `RangeChoice`/`SingleThreshold`/`IntervalSelect` subtrees (including nested 3D `Interpolated` sub-volumes) with 100% vanilla equivalence.
- **Zero-Dep x86-64 AVX2+FMA JIT (`jit.rs`)**: Emits W^X (`RW` → `RX`) 8-wide AVX2+FMA machine code for contiguous pure-3D arithmetic runs using only volatile registers (`rax`, `rcx`, `rdx`, `r8`–`r11`, `ymm0`–`ymm5`), eliminating interpreter dispatch without LLVM/Cranelift bloat.
- **Column Executor (`exec.rs`)**: Runs live columns in parallel on Rayon with L1-hot `thread_local!` register files.

### 2.2 Noise & Trilinear Interpolation (`src/modules/noise/`)
- **Hooks**: `NoiseStackMixin`, `SmearedPerlinNoiseMixin`, `NoiseMixin`, `InterpolatedSamplerMixin` (0-JNI FFM).
- Caches octave permutation tables once and fuses all octaves per Y-column in AVX2+FMA; `interp.rs` collapses X/Z lerps per coarse Y-cell so inner voxels reduce to a single FMA.

### 2.3 Chunk Lighting & Branchless SIMD Relaxation (`src/modules/lighting/`)
- **Hooks**: `LightSourceScanMixin`, `SkyLightSourcesMixin` (`getLightDampening`), `BlockLightPropagateMixin`.
- **Palette-First Scan (`scan.rs`)**: Skips zero-emitter and all-air sections in $O(\text{palette\_size})$.
- **AVX2 Gauss-Seidel Relaxation (`simd_light.rs`)**: Replaces queue-based 3D BFS with branchless in-place sweeps (`±Y` 32-wide AVX2 `vpmaxub`/`vpsubusb`, `±Z` 16-wide SSE2, `±X` sequential row sweep). Converges in 2–4 passes with identical fixed-point output, spilling only dirty boundary voxels (`level > 1`) back to vanilla `LightEngine`.

### 2.4 Collision, A\* & Shared 3D Flow Fields (`src/modules/collision.rs`, `pathfinder.rs`)
- **Hook**: `EntitySectionCollisionMixin` checks `EntitySection#size() >= 32` in 3 bytecode instructions before crossing JNI—zero overhead on sparse sections, Rust batch AABB filtering on dense clusters.
- **0-JNI FFM Kernels**: $O(N)$ spatial-hash entity separation (`resolve_entity_pushes_raw`), epoch-stamped zero-alloc 3D A\* (`astar_grid_3d_raw`), and multi-source 3D Dijkstra **Flow Fields** (`compute_flow_field_3d_raw`) giving unlimited mobs $O(1)$ per-tick navigation.

### 2.5 Meshing, BitStorage & Compression
- **Meshing (`meshing.rs`)**: 64-bit bitwise `VisGraph#resolve()`, $O(\text{palette})$ empty/buried `SectionCompiler` fast-path, and 0-JNI **Binary Greedy Mesher** (`greedy_mesh_section_raw`: `col & !(col >> 1)` + `trailing_zeros()` 2D quad merging).
- **BitStorage (`bitstorage.rs`)**: Specialized 4/5/6/8-bit SWAR unpack (`unpack_bit_storage_raw`), zero-GC histogram count, and fused multi-heightmap priming (`HeightmapPrimeMixin`).
- **Compression (`compression.rs`)**: Pure-Rust `zlib-rs` SIMD deflate/inflate (`RegionDecompressMixin`, `RegionCompressMixin`, `CompressionMixin`).
