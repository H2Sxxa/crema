<p align="center">
  <img src="docs/crema.svg" width="128" alt="Crema" />
</p>

# Crema

[English](README.md) | 简体中文

**Alpha / 预览版** · 基于 [Mocha](https://github.com/H2Sxxa/mocha) 以 100% 声明式 Rust 编写的跨加载器、跨版本 Minecraft 原生性能引擎。

Crema 专注于 **Rust 相对 JVM 具有明显优势的原生计算场景**——借助 **SIMD / AVX2 矢量化、零 GC 堆外内存、分级 Panama FFM 与原生微 JIT**，接管 Minecraft 中 HotSpot C2 难以充分优化的重度数值与空间计算热点（密度函数求值、6D 群系 BVH、位并行/无分支光照松弛、软件 Hi-Z 遮挡剔除与零拷贝 Zlib），并与 Sodium、Lithium 等纯 Java 渲染和逻辑优化模组形成互补。

## 核心特性

- **零 Java 工具链**：Mixin、加载器入口、原生配置界面与静态缓存 JVM 辅助类全部直接从 Rust（`#[mocha_class]`、`#[mocha_bind]`、`#[mocha_native]`、`#[mocha_shared]`）编译为单个通用 JAR。
- **MC 26.3 密度函数与群系引擎**：两阶段 8-lane 向量包求值器，集成 **层次 Y-Slab 区间细分剪枝**、寄存器驻留 W^X **x86-64 AVX2+FMA 微型 JIT**，以及 Embree 风格的 **6D 群系扁平 SoA SIMD BVH**（`MultiNoiseBiomeSourceMixin`）。
- **自适应 SIMD 光照**：单位衰减区段使用精确的 4096-bit 分层波前（6 方向 AVX2 前沿膨胀）；混合衰减区段回退到基于打包 `DataLayer` 半字节的队列无关 AVX2/SSE2 Gauss-Seidel 松弛（`vpmaxub` / `vpsubusb`），配合零 JNI FFM 天空光/方块光扫描。
- **零拷贝 Netty 压缩与客户端 Hi-Z**：基于堆外直连 `ByteBuf` 的 `zlib-rs` SIMD 编解码（`CompressionMixin`、`CompressionDecoderMixin`）、**精确不透明立方体 3 级 AVX2 Hi-Z** 软件遮挡剔除（`SectionOcclusionGraphMixin`）、SWAR 位存储解包，以及自适应 Rayon 调度（当 MC 自身的 `Worker-Main-*` 线程已满载时自动关闭嵌套并行）。
- **实时热开关与零每帧 JNI 性能浮层**：基于堆外共享内存的 ~1 ns 模块开关 + 1 Hz 刷新的纯 JVM `CremaHudOverlay`（无需 Cloth Config / YACL）。

## 模块与参考致谢

所有 Rust 内核与 JVM 字节码胶水均为独立净室实现。以下社区项目启发了各模块的优化方向，特此致谢：

| 模块 | 配置项 | 运行时路径 | 简介 | 参考来源 |
|---|---|---|---|---|
| **地形噪声与密度虚拟机** | `noise_enabled` | 0-JNI FFM + AVX2/FMA + x64 JIT | 8-lane 向量包 VM、2D 不变量提升、Y-Slab 区间剪枝、微型 JIT 与列级状态提升的 3D Perlin 噪声栈 | `libfive`（区间剪枝） |
| **群系解析** | `biome_enabled` | AVX2 6D 扁平 SoA BVH | Embree 风格 6D 气候 BVH 批量检索，构建区块级零 JNI 查找表 | Embree（SoA BVH） |
| **区块光照** | `lighting_enabled` | 0-JNI FFM + SWAR + 位并行波前 / AVX2 Gauss-Seidel | 调色板优先扫描、0-JNI 天空光扫描、4096-bit 单位衰减波前与无队列 SIMD 半字节回退 | 原创（位波前 + SIMD Gauss-Seidel） |
| **Zlib 压缩** | `compression_enabled` | Standard FFM + `zlib-rs` SIMD + 直连 `ByteBuf` | Safepoint 安全的零拷贝 Netty 编解码与区域文件压缩/解压 | [zlib-rs](https://github.com/trifectatechfoundation/zlib-rs)、[Krypton](https://github.com/astei/krypton) |
| **位存储与高度图** | `bitstorage_enabled` | 0-JNI FFM + SWAR | 展开的 4/5/6/8-bit 解包、调色板计数/重编码与自顶向下高度图预热 | 原创 |
| **区块可见性与网格构建** | `meshing_enabled` | 0-JNI FFM + 64-bit BFS | 位图 `VisGraph` 洪泛填充与空段/埋藏段快速通道 | 原创 |
| **Hi-Z 遮挡剔除** | `occlusion_enabled` | 0-JNI FFM + AVX2 3 级 Hi-Z | 按编译期不透明砖块掩码投影精确立方体面的 3 级 AVX2 Hi-Z 视锥剔除（`SectionOcclusionGraphMixin`，帧间缓存） | 原创（Hi-Z） |
| **性能浮层** | `hud_overlay_enabled` | 纯 JVM 字节码（1 Hz 刷新） | 左上角紧凑实时统计卡片（默认关闭） | 原创 |
| **世界生成 DAG 调度器**（可选） | `scheduler_enabled` | 纯 JVM 字节码 DAG + SpongePowered Mixin | 默认关闭、重启生效，覆盖 MC 26.3 全量 chunk-status 管线：共享节点去重、移除每任务层屏障、保持 GEN/LOAD 与 FEATURES 写序，关闭时完全走原版路径 | 原创 |

> 在 `config/crema.toml` 中设置 `trace_enabled = true` 可开启 Crema 的通用 trace/诊断日志（包括 DensityDAG 编译/体积统计与 Biome BVH 编译统计）。默认 `false`；关闭时 trace 计数与日志会完全跳过。

> `scheduler_enabled` 与 `scheduler_threads` 为重启生效配置。`scheduler_threads = 0` 表示取逻辑核心数的一半，并限制在 `2..=64`。

## 通用加载器支持

单个 Java 8 字节码 JAR 内含隔离的各加载器入口（当前已在 Windows x86_64 + NeoForge MC 26.3 上验证；欢迎反馈 Fabric / Forge / Linux / macOS / ARM64 / 专用服务器测试结果）：

| 加载器 | 元数据文件 | 入口类 |
|---|---|---|
| Fabric / Quilt (1.20.x–26.x) | `fabric.mod.json` | `io.github.h2sxxa.crema.fabric.CremaFabricMod` + `CremaModMenu` |
| NeoForge (1.20.4+ / 1.21.x / 26.x) | `META-INF/neoforge.mods.toml` | `io.github.h2sxxa.crema.neoforge.CremaNeoForgeMod` |
| Forge (1.13+ / 1.20.x / 1.21.x) | `META-INF/mods.toml` | `io.github.h2sxxa.crema.forge.CremaForgeMod` |

> 包名集中定义于 [`src/package.rs`](src/package.rs)（`root!()`）。

## 构建与文档

```bash
mocha pack --release               # -> target/crema-universal.jar
cargo test --lib native_kernel_tests    # 原生内核回归测试
```

- [技术细节与架构说明](docs/TECHNICAL_DETAILS.md)
- [基准测试与性能数据](docs/BENCHMARKS.md)
