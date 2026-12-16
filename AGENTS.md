## Introduction

`Crema` is a optimization mod for `Minecraft`.

It is written in Rust 100%.

## Principles & Code Style

1. Using SIMD/AVX2 to speed up the code.
2. When the file is too large(~800-1000L), split it into a responsibility-clear module.
3. Dont changes the vanilla behaviors and make sure the compatibility with other mods is well.
4. Always finding a better algorithm to improve the performance instead of just rewriting it in rust from vanilla or other performance mods.
5. Never use `allow(xxx)` when there is a equivalent(no performance drop but make code clear) alternative.
6. Write `#[mocha_bind]` yourself instead of using bindgen.
7. When you make an optimization and it's possible, please comments the code and explain how it works.
8. Dont Leak the LOCAL information to any documentation, please use `bash` for a reproducible command.

## Testing & Benchmark

Writing a `Simulation` test and calling the method/class for minecraft jar for restoring the vanilla behaviors and make the benchmark is correct.

## About `Mocha`

Mocha: Write JVM bytecode and native Rust in one file — ship as a standalone .jar or hot-patch live JVMs

If you want to know how to use mocha, check out the `mocha/docs` folder for more information.

Please reduce the amount of boundary switches in your code and avoid using `unsafe` when there is a safe alternative in `mocha`

If there is a ability missing in `mocha`, please record in a `TODO_MOCHA_{NAME}.md` in `docs/`, dont commit it to the git.