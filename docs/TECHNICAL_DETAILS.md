# Crema — Technical Details

Crema compiles all JVM classes, Mixin annotations, runtime bindings, and native bridges from a single Rust codebase via [Mocha](https://github.com/H2Sxxa/mocha) into one universal JAR (`~855 KiB`, Java 8 bytecode + split-runtime native library).

This page covers the cross-language architecture and serves as the index for subsystem design notes under [docs/technical/](technical/).

---

## 1. Cross-Language Architecture

- **Tiered Zero-JNI Panama FFM + JNI Fallback**: Eligible `#[mocha_native]` functions automatically bind via Panama FFM on Java 22+ (`Linker.Option.critical(true)` for short zero-copy heap-array kernels, `critical(false)` for nanosecond off-heap helpers, and safepoint-safe standard FFM downcalls for longer off-heap Zlib or I/O paths) and transparently fall back to JNI (`GetPrimitiveArrayCritical`) on Java 8–21 without `NoClassDefFoundError`.
- **Declarative `#[mocha_class]` & `#[mocha_bind]`**: Rust modules with `use` imports, `static` fields, `extends`, `implements`, and annotations compile directly to `.class` bytecode. Runtime object access uses `#[mocha_bind]` (`OnceLock`-cached `jclass`/`jfieldID`/`jmethodID`).
- **Off-Heap Shared State (`#[mocha_shared]`)**: `CremaConfig`, `CremaState`, and `CremaStats` map directly into JVM bytecode (~1 ns memory load, 0 JNI) for live in-game hot-toggling.
- **Zero-JNI-Per-Frame HUD (`CremaHudOverlay`)**: Caches `Font` and `Component` lines in static JVM fields; steady-state frames execute pure JVM bytecode (`getstatic` + `fill`/`text`) with a 1 Hz JNI refresh.
- **Split-Runtime Packaging & Mixin Partitioning**: `mocha pack --release` emits bytecode first, then strips the bytecode generator with `--cfg mocha_runtime`. `CremaMixinPlugin` gates `intermediary.*`, `mojmap121.*`, and `mc26.*` without premature classloading.

---

## 2. Subsystem Designs

| Section | Design Note | Scope |
|---|---|---|
| 2.1 | [DensityDAG VM, Interval Pruning & x86-64 AVX2 JIT](technical/01-density-vm.md) | SSA lowering, context guards, packet executor, interval pruning, AVX2 micro-JIT |
| 2.2 | [6D Biome Flat SoA SIMD BVH](technical/02-biome.md) | Flat 7D AVX2 BVH, stable point plans, leaf cache, region reuse, zoom selection |
| 2.3 | [Noise & Trilinear Interpolation](technical/03-noise.md) | Fused Perlin octave stacks, Y-lattice reuse, shared trilinear interpolation |
| 2.4 | [Chunk Lighting & Adaptive SIMD Relaxation](technical/04-lighting.md) | Whole-column fixed point, cross-chunk boundary, batched layer I/O, section kernels |
| 2.5 | [Meshing, Occlusion, BitStorage & Compression](technical/05-client-storage.md) | VisGraph, Hi-Z occlusion, Rayon dispatch, SWAR BitStorage, zlib-rs and region I/O |
| 2.6 | [Structure Beardifier](technical/06-beardifier.md) | Volume snapshot, support-domain clipping, BURY/BEARD/BOX AVX2 kernels |
| 2.7 | [Native Aquifer Fill & Carver Batch](technical/07-worldgen-fill.md) | Fused `doFill` heightmaps/sections, exact aquifer mirror, carver batch |
| 2.8 | [Surface Material-Rule Evaluator](technical/08-surface.md) | Flat rule bytecode, column-scoped caches, surface write fast paths |
| 2.9 | [Optional Worldgen DAG Scheduler](technical/09-scheduler.md) | Graph/step model, dependency shortcuts, FEATURES ordering, worker pool, teardown |
