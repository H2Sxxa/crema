<p align="center">
  <img src="https://raw.githubusercontent.com/H2Sxxa/crema/main/docs/crema.svg" width="128" alt="Crema" />
</p>

# Crema

**Native Rust performance engine for Minecraft** — accelerates compute-heavy hotspots with **AVX2/FMA SIMD, zero-GC off-heap memory, tiered Panama FFM, and a native micro-JIT**, complementing Java mods such as Sodium and Lithium.

> **Alpha / Preview** — Supports **Minecraft 26.3–26.4**. The current in-game validation baseline is **Windows x86_64 + NeoForge MC 26.3 (Java 25)**. Ships as a single universal JAR for Fabric / Quilt, NeoForge, and Forge. Feedback and bug reports on other loaders/platforms are welcome.

## Requirements

- **Java 22+** recommended for zero-JNI Panama FFM; older JVMs fall back to JNI automatically.
- **Minecraft 26.3–26.4** supported; 26.1/26.2 and other 26.x releases are outside the supported range.
- **Windows x86_64** native build (AVX2 recommended; scalar fallbacks available).
- No Cloth Config / YACL dependency. Every subsystem can be toggled live in-game or via `config/crema.toml`.

## Documentation

The GitHub README is the single source of truth for the current feature list, module toggles, loader support, and build instructions:

- [README](https://github.com/H2Sxxa/crema#readme)
- [Benchmarks & Methodology](https://github.com/H2Sxxa/crema/blob/main/docs/BENCHMARKS.md)
- [Technical Details](https://github.com/H2Sxxa/crema/blob/main/docs/TECHNICAL_DETAILS.md)

Powered by [Mocha](https://github.com/H2Sxxa/mocha) — compiled 100% from Rust into a universal JAR.
