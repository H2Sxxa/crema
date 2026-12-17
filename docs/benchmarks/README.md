# Benchmark Logs

This directory contains dated measurement logs and detailed optimization notes.
The current benchmark overview, methodology, and reproduction instructions live
in [docs/BENCHMARKS.md](../BENCHMARKS.md).

- [2026-12-12](2026-12-12.md) — Density revalidation, FFM boundary cost, Beardifier, and real Overworld `finalDensity`
- [2026-12-13](2026-12-13.md) — Column-pattern simulation, instruction reordering, Beardifier clipping/AVX2, coarse precompute, fresh-coordinate isolation, and heightmaps
- [2026-12-14](2026-12-14.md) — `doFill` and aquifer classification
- [2026-12-15](2026-12-15.md) — Worldgen scheduler simulation and parity probe
- [2026-12-16](2026-12-16.md) — Headless scheduler overhead and contention probe
- [2026-12-17](2026-12-17.md) — Carver aquifer batch, point-biome plan/region reuse, parity, A/B, and profiling notes
