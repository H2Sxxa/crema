# Crema — Technical Details & Architecture

Crema is a universal, cross-loader, cross-version Minecraft performance engine written declaratively in Rust using [Mocha](https://github.com/H2Sxxa/mocha). Every JVM class, Mixin annotation, runtime binding, off-heap config flag, and native FFM/JNI bridge is generated from Rust source and packaged into a single self-extracting universal JAR (`~712 KiB`, Java 8 bytecode + split-runtime native library).

---

## 1. Core Architectural Pillars

### 1.1 Zero-JNI Panama FFM (`Linker.Option.critical(true)`) with Automatic JNI Fallback
- **Mechanism**: Pure-slice `#[mocha_native]` entrypoints accept Rust `&[T]` / `&mut [T]` slices (16 FFM slots across 9 engine bridge classes).
- **Java 22+ (MC 26.3 / Java 25)**: Mocha's isolated `FfmBinder` binds `Linker.nativeLinker().downcallHandle(..., Linker.Option.critical(true))` at class init. Primitive Java arrays (`byte[]`, `int[]`, `long[]`, `float[]`, `double[]`) are passed directly as `MemorySegment.ofArray(...)` with zero copy and zero JNI transition overhead. HotSpot C2 constant-folds the `static final MethodHandle`.
- **Java 8–21 (MC 1.20 / 1.21)**: If `java.lang.foreign` is unavailable or restricted, `FfmBinder` is never resolved at classload time (`NoClassDefFoundError`-free) and execution transparently falls back to JNI `GetPrimitiveArrayCritical`.
- **Reference**: JEP 454 (Foreign Function & Memory API) and Project Panama critical downcalls.

### 1.2 Declarative Runtime Bindings (`#[mocha_bind]`) & Minimal `unsafe`
- All Minecraft and JDK object-graph interactions live in `src/bindings/{mc,mc_gui,jdk,loaders,mixin}.rs`.
- `#[mocha_bind]` generates `OnceLock`-cached `jclass`, `jfieldID`, and `jmethodID` accessors plus safe wrappers (`with_array_critical`, `with_array_critical_mut`, `with_direct_buffer`), eliminating manual JNI ID boilerplate and keeping all new acceleration engines at **0 `unsafe`** (outside explicit `#[target_feature(enable = "avx2", enable = "fma")]` SIMD dispatch).

### 1.3 Zero-JNI Off-Heap Config & Live Stats (`#[mocha_shared]`)
- `CremaConfig` and `CremaStats` expose flat off-heap memory slots mapped into JVM bytecode (`dev.crema.core.CremaConfig`, `dev.crema.core.CremaStats`).
- Every Mixin guard (`if CremaConfig::master_enabled() && CremaConfig::<mod>_enabled()`) compiles to a direct memory load (~1 ns, 0 JNI calls, 0 allocations), allowing every subsystem—including the HUD overlay—to be toggled live in-game without restarting.

### 1.4 Split-Runtime Universal Packaging & Version-Partitioned Mixins
- **Split Runtime**: `mocha pack --release` runs a two-stage build: stage 1 emits all JVM `.class` bytecode (Fabric, NeoForge, Forge entrypoints + Mixins + Config Screens), and stage 2 compiles the runtime `cdylib` with `--cfg mocha_runtime` to strip the bytecode generator, cutting native binary size significantly.
- **Version Partitioning**: `CremaMixinPlugin` (`IMixinConfigPlugin`) inspects the runtime Minecraft version and mapping (`intermediary.*`, `mojmap121.*`, `mc26.*`) without triggering premature classloading, applying only matching Mixins.

---

## 2. Subsystem Designs & Reference Inspirations

### 2.1 Whole-DAG Density Function VM (`src/modules/density_vm/`)
- **Files**: `mod.rs`, `ir.rs`, `exec.rs`, `compile.rs`
- **Hook**: `mc26.DensityDagMixin` → `DensitySampler$Bound#sampleVolume(DensityBuffer, DensityVolume)`
- **Problem**: MC 26.3 terrain generation evaluates deep trees of immutable `DensitySampler` Java records (40+ Perlin octaves + splines + binary/unary/clamp/lerp/range/pow/slice/interpolated ops) via virtual dispatch over 98,304 voxels per chunk, allocating intermediate `DensityBuffer`s and thrashing L2/L3 cache.
- **Design**:
  1. **Reflective Compiler (`compile.rs`)**: Walks the Java `DensitySampler` DAG once per unique root (`GlobalRef` cache), lowering all supported MC 26.3 record nodes (`Const`, `Noise`, `ShiftedXz/XyzNoise`, `Binary`, `BinaryConst`, `Unary`, `Clamp`, `Lerp`, `RangeChoice`, `IntervalSelect`, `Pow`, `GradientClamped`, `Spline`, `Interpolated`, `Slice`) into a flat SSA instruction stream (`CompiledDag`). Any unrecognized custom/modded node triggers a clean fallback to vanilla.
  2. **2D-Invariant Hoisting**: Marks instructions independent of `Y` (`y_invariant`) during compilation so 2D climate/continentalness/erosion/spline chains are evaluated **once per `(x, z)` column** instead of 384 times.
  3. **L1-Hot Column-Fused Rayon + AVX2/FMA Executor (`exec.rs`)**: Evaluates columns (`size_y` floats, ~1.5 KiB) in parallel across Rayon workers using `thread_local!` register files that stay resident in L1 cache, with `#[target_feature(enable = "avx2", enable = "fma")]` column kernels (`binary_col_avx2`, `binary_const_col_avx2`).
- **Inspirations**: C2ME (Concurrent Chunk Management Engine) density-function flattening, LLVM SSA IR / loop-invariant code motion (LICM).

### 2.2 Fused Multi-Octave Noise & Trilinear Interpolation (`src/modules/noise/`)
- **Files**: `mod.rs`, `perlin.rs`, `stack.rs`, `interp.rs`
- **Hooks**: `NoiseStackMixin`, `SmearedPerlinNoiseMixin`, `NoiseMixin`, `InterpolatedSamplerMixin`
- **Design**:
  - **Fused `NoiseStack` (`stack.rs`)**: Extracts all 8–16 octave permutation tables once into an `Arc<Vec<NoiseLayerSpec>>` (`GlobalRef` cache), precomputes X/Y/Z lattice indices and smoothstep weights, and accumulates all octaves into each L1-hot Y-column in one AVX2+FMA+Rayon pass.
  - **Collapsed-XZ Trilinear Interpolation (`interp.rs`)**: Precomputes contiguous Y-cell runs `(cy0, cy1, start, end)` so X and Z lerps are collapsed once per coarse Y-cell, reducing every output voxel inside a run to a single `mul_add` (FMA) instruction.
- **Inspirations**: FastNoiseLite SIMD octave fusion, C2ME / Noisium interpolation hoisting.

### 2.3 Chunk Lighting: Emitter Scan, SkyLightSources & 4-Bit Nibble BFS (`src/modules/lighting/`)
- **Files**: `mod.rs`, `scan.rs`, `propagate.rs`
- **Hooks**: `LightSourceScanMixin`, `SkyLightSourcesMixin` (`ChunkSkyLightSources#fillFrom`), `BlockLightPropagateMixin` (`BlockLightEngine#propagateLightSources`)
- **Design**:
  - **Palette-First Filtering**: Inspects the section's `Palette` (`O(palette_size)`, typically 1–30 entries) before touching any block data. Sections with zero light emitters (or all-air sections during sky-light heightmap fill) are skipped in O(1).
  - **Top-Down SWAR `SkyLightSources#fillFrom`**: Scans chunk sections from top to bottom, resolves all 256 columns with early-exit once every column finds an opaque blocker, and packs directly into `Heightmap.data` via `with_array_critical_mut`.
  - **Intra-Section 4-Bit Nibble BFS (`propagate.rs`)**: Pins `DataLayer.data` (`byte[2048]`) directly, runs a zero-allocation `thread_local!` ring-buffer 3D BFS over packed 4-bit nibbles (`YZX` layout), and hands off **only** boundary voxels (`level > 1`) to vanilla `LightEngine#enqueueIncrease` so cross-section/cross-chunk light spills remain 100% vanilla-exact. Sections with `useShapeForLightOcclusion() == true` fall back cleanly.
- **Inspirations**: Starlight / ScalableLux (Spottedleaf) palette-first light scanning and flat array BFS.

### 2.4 Redstone Wire Topological Solver (`src/modules/redstone.rs`)
- **Hook**: `mc26.RedstoneWireMixin` → `DefaultRedstoneWireEvaluator#updatePowerStrength`
- **Problem**: Vanilla `DefaultRedstoneWireEvaluator` mutates one wire at a time and floods 6-way `updateNeighborsAt` calls recursively, causing $O(N^2)$ redundant updates on large dust networks.
- **Design**:
  - Discovers the connected redstone dust component (up to `MAX_NETWORK_NODES = 4096`, honoring MC step-up/step-down solid-block occlusion) and measures external block signals via `RedstoneWireEvaluator#getBlockSignal`.
  - Runs a **16-bucket multi-source BFS** (`solve_redstone_graph`, levels `15 → 2`) in $O(V + E)$ linear time.
  - Under a `thread_local!` re-entrancy guard, writes back **only** wires whose power actually changed and emits a deduplicated set of `updateNeighborsAt` notifications.
- **Inspirations**: Alternate Current (Space Walker) and MC 1.21.2+ `ExperimentalRedstoneWireEvaluator`.

### 2.5 BitStorage, PalettedContainer & Multi-Heightmap Priming (`src/modules/bitstorage.rs`)
- **Hooks**: `BitStorageMixin`, `PalettedContainerCountMixin`, `PalettedReencodeMixin`, `HeightmapPrimeMixin` (`Heightmap#primeHeightmaps`)
- **Design**:
  - **Specialized 4/5/6/8-bit SWAR Unpack**: Eliminates integer division/modulo per block by unrolling bit-extractions per 64-bit word.
  - **Zero-GC Histogram & 256-Entry LUT Reencode**: Stack-allocated frequency counting and direct lookup-table remapping without boxing `Int2IntMap` entries.
  - **Fused Multi-Heightmap Priming**: Solves up to 8 `Heightmap$Types` simultaneously in a single top-down palette-first scan (testing each `Predicate<BlockState>` once per palette ID rather than once per block), writing packed results directly into each `Heightmap.data`.
- **Inspirations**: Lithium (JellySquid) `PalettedContainer` and `Heightmap` optimizations.

### 2.6 Entity Collision, Spatial-Hash Push & 3D A\* Pathfinder (`src/modules/collision.rs`, `src/modules/pathfinder.rs`)
- **Hook**: `mc26.EntitySectionCollisionMixin` (`EntitySection#getEntities`) + FFM kernels `filter_aabb_batch_raw`, `resolve_entity_pushes_raw`, `astar_grid_3d_raw`
- **Design**:
  - **Zero-Iterator AABB Filtering**: Iterates `ClassInstanceMultiMap.allInstances` by index with cached `#[mocha_bind]` AABB field reads and branch-ordered X/Z/Y rejection.
  - **Spatial-Hash Entity Push**: Maps entities into 2-block grid cells to compute exact vanilla `Entity#push` separation impulses in $O(N)$ instead of $O(N^2)$.
  - **Generation-Stamped Flat 3D A\***: Uses `thread_local!` flat arrays (`stamp`, `closed_stamp`, `g_score`, `came_from`, binary min-heap) with an incrementing `epoch: u32` for $O(1)$ reset between queries and zero heap allocations.
- **Inspirations**: Lithium entity section indexing, Recast/Detour flat-grid A\* with generation-stamped closed sets.

### 2.7 Chunk Meshing, VisGraph & SectionCompiler Fast-Cull (`src/modules/meshing.rs`)
- **Hooks**: `VisGraphMixin` (`VisGraph#resolve`), `SectionCompilerMixin` (`SectionCompiler#compile`) + FFM kernel `cull_section_faces_raw`
- **Design**:
  - **64-Bit Bitwise `VisGraph#resolve()`**: Operates directly on 64 `u64` words (4,096 bits) on the stack with `u16` flood-fill queue, emitting the 36-bit face-to-face `VisibilitySet` bitmask.
  - **Binary Row-Mask Face Culling**: Packs 18×18×18 padded occupancy into 18-bit `u32` rows and computes `-X/+X` visibility in 2 bitwise ops (`row & !(row << 1)` / `row & !(row >> 1)`).
  - **Palette-First `SectionCompiler#compile` Fast-Path**: Inspects the center `SectionCopy` (index 13 of the 3×3×3 `RenderSectionRegion`) in $O(\text{palette\_size})$: skips **all-air** sections (`visibilitySet.setAll(true)`) and **completely buried opaque** sections (center + all 6 face neighbors 100% `isSolidRender()`, `visibilitySet.setAll(false)`) in microseconds without touching block models or block iteration.
- **Inspirations**: Sodium (JellySquid) visibility graph bitsets, binary greedy/row-mask culling (0fps / TanTan), and empty/occluded section fast-paths.

### 2.8 SIMD Zlib Region Compression (`src/modules/compression.rs`)
- **Hooks**: `CompressionMixin`, `RegionDecompressMixin`, `RegionCompressMixin`
- **Design**: Replaces `java.util.zip.Deflater` / `Inflater` on region chunk I/O with pure-Rust `flate2` backed by **`zlib-rs`** (AVX2/SSE4.2/NEON SIMD hash/match/CRC/Adler32), bridged via zero-JNI FFM slices (`deflate_zlib_raw`, `inflate_zlib_raw`) and a lightweight `CremaDeflateOutputStream`.
- **Inspirations**: `zlib-rs` (Trifecta Tech Foundation) and Velocity/Krypton native zlib acceleration.
