# Spark Profile Analysis

Status: analysis playbook  
Date: 2026-12-12  
Scope: `spark` 1.10.x `SamplerData` (`.sparkprofile`) and Crema Mixin/native path verification  
Tool: [`spark_profile.py`](spark_profile.py)  
Case: `chunky.sparkprofile` (spark 1.10.187 / Minecraft 26.3 / NeoForge 26.3.0.119 / Crema 0.1.0-alpha.3)

---

## 0. TL;DR

First decode the profile into `thread -> sampled stack tree -> per-window time`
with a schema-aware parser, then rank frames by `self` / `inclusive`.
When checking whether a module is active, look at three things together:

1. Is the Mixin handler present in the call tree (for example
   `handler$zzk000$crema$add_to_volume`)?
2. Is there an `io.github.h2sxxa.crema.engine.*Native.*` frame below it?
3. Did the `self` time of the original Java method body drop or disappear?

Searching only for the string `crema` is not enough: a handler can be called and
immediately fall back to vanilla, leaving a small Crema frame while native code
does no real work.

---

## 1. What Spark can and cannot see

- Spark's execution sampler records **Java thread stacks**, in accumulated
  milliseconds per sampling window.
- Rust/native internals are **not** visible in the Spark tree. Only the Java-side
  FFM/JNI wrapper is visible, for example
  `CompressionNative.finish_deflate_stream`.
- When a native path is active, the usual signal is not a huge Crema frame.
  Instead:
  - a native wrapper frame appears below the Mixin handler;
  - the original vanilla Java subtree becomes shallow or disappears;
  - the vanilla method's `self` time drops toward zero.
- Spark is a statistical sampler, not instrumented timing. Very short methods may
  never be sampled, so "the handler is missing" alone is not proof that Mixin was
  not applied.

---

## 2. `.sparkprofile` wire format

`.sparkprofile` is a protobuf `SamplerData` message written by Spark. There is no
gzip outer layer. This tool depends only on the following fields, as observed
with Spark 1.10.x:

### 2.1 `SamplerData`

| # | Field | Type | Purpose |
|---:|---|---|---|
| 1 | `metadata` | message | Start/end time, sampling interval, ticks, mod list, JVM/system info |
| 2 | `threads` | repeated `ThreadNode` | Each sampled thread or thread group |
| 6 | `time_windows` | packed int64 | Window scalar values; the sample has 3, matching the node `times` array length |
| 7 | `window_statistics` | repeated message | Per-window statistics |
| 8 | `channel_info` | message | Sampler channel information |

### 2.2 `ThreadNode`

| # | Field | Type | Purpose |
|---:|---|---|---|
| 1 | `name` | string | Thread name, for example `Worker-Main (x31)` |
| 3 | `nodes` | repeated `StackTraceNode` | Flat node array for this thread |
| 4 | `times` | packed double | Thread total time, split by window |
| 5 | `roots` | packed int32 | Indexes of root nodes in `nodes` |

### 2.3 `StackTraceNode`

| # | Field | Type | Purpose |
|---:|---|---|---|
| 3 | `class_name` | string | Class name |
| 4 | `method_name` | string | Method name |
| 5 | `parent_line_number` | varint | Call-site line number, optional |
| 6 | `line_number` | varint | Current method line number, optional |
| 7 | `method_desc` | string | JVM method descriptor, optional |
| 8 | `times` | packed double | Frame time, split by window |
| 9 | `children_refs` | packed int32 | Child indexes into the same thread's `nodes` array |

### 2.4 Time semantics

`times` is **not** a `(self, inclusive, total)` tuple. It contains **one double
per sampling window**. This sample has 3 windows, so most nodes look like:

```text
times = [window0_ms, window1_ms, window2_ms]
```

Derived values:

```text
inclusive_ms = sum(times)
self_ms      = inclusive_ms - sum(inclusive_ms[child] for child in children_refs)
```

Notes:

- In execution mode the unit is milliseconds. `interval=4000 us` means roughly
  one sample every 4 ms.
- A node's `times` length usually equals the window count. This tool uses the
  larger of the metadata window count and the maximum node array length.
- After sampling aggregation, a few parent nodes can have less inclusive time
  than the sum of their children. This tool clamps negative `self` to 0 and
  reports the count in `summary`. A small number of negative values does not mean
  parsing failed.
- The sum of root inclusive time across all threads is **cross-thread CPU time**,
  not wall-clock time. `Unsafe.park` and other waiting frames inflate this number,
  so filter by thread before drawing conclusions.

---

## 3. Parsing pitfalls

1. **Do not recursively guess every length-delimited field as a message.**
   Method names, descriptors, and thread names are strings. Some strings happen to
   parse as protobuf fields and will corrupt `method_name`. Decode using the field
   tables in Section 2.
2. **Do not assume exactly 3 windows.**
   Parse packed doubles dynamically and derive the window count from metadata and
   array lengths.
3. **Do not recurse over the flat array using `children` alone.**
   `children_refs` are indexes. Build the `nodes` array first, then rebuild the
   tree from the refs.
4. **Do not mix all threads together and look at `Unsafe.park`.**
   During Chunky pre-generation many workers are waiting. Start with threads that
   actually do work, such as `Worker-Main (x31)`.

---

## 4. CLI usage

The script uses only the Python standard library. It does not need
`google.protobuf` or a `.proto` file.

```powershell
# Overview: time, thread/node counts, top self time
python scripts/spark_profile/spark_profile.py summary chunky.sparkprofile

# Thread ranking
python scripts/spark_profile/spark_profile.py threads chunky.sparkprofile --limit 12

# Hotspots for one thread
python scripts/spark_profile/spark_profile.py top chunky.sparkprofile `
  --thread "Worker-Main" --by self --limit 25

# Module keyword scan
python scripts/spark_profile/spark_profile.py scan chunky.sparkprofile --thread "Worker-Main"

# Find frames and show ancestors and immediate children
python scripts/spark_profile/spark_profile.py find chunky.sparkprofile `
  'PerlinNoise.addToVolume' --thread "Worker-Main" --children 4 --ancestors --times

# Print a thread tree
python scripts/spark_profile/spark_profile.py tree chunky.sparkprofile `
  --thread "Worker-Main" --depth 6 --limit 100

# Raw protobuf fields: top level, one thread, or one node
python scripts/spark_profile/spark_profile.py dump chunky.sparkprofile
python scripts/spark_profile/spark_profile.py dump chunky.sparkprofile `
  --thread "Worker-Main" --max-items 12
python scripts/spark_profile/spark_profile.py dump chunky.sparkprofile `
  --thread "Worker-Main" --node 2165
```

In PowerShell, quote patterns containing `$` with single quotes, for example
`find ... 'DensitySampler$Bound.sampleVolume'`. Otherwise `$Bound` is expanded as
a variable.

### Command reference

| Command | Purpose |
|---|---|
| `summary` | Metadata, thread/node counts, global top self time |
| `threads` | Per-thread total time, root count, largest self frame |
| `top` | Aggregate hot frames by `self` or `inclusive` |
| `scan` | Summarize self/inclusive by keyword to locate module families |
| `find` | Find class/method, show ancestors, children, and per-window time |
| `tree` | Rebuild and print one thread's call tree |
| `dump` | Raw fields for schema checks or inspecting a specific node |

---

## 5. Standard workflow

### Step 1 - Establish a baseline

```powershell
python scripts/spark_profile/spark_profile.py summary chunky.sparkprofile
```

Record:

- profile `start` / `end` / `duration`;
- sampling `interval` and window count;
- mod versions from `dump` metadata or the profile metadata;
- thread count and node count;
- `sum of root inclusive` and the number of negative self-time nodes.

For this sample:

```text
start: 2026-12-11 21:57:10.919+08:00
end:   2026-12-11 21:58:54.700+08:00
duration: 103.781s
interval: 4000 us
time windows: 3
threads: 33  nodes: 39663
sum of root inclusive: 11654.60s
negative self-time nodes (clamped to 0): 2078
```

`11654.60s` does not mean the server ran for three hours. It is the sum of root
inclusive time across 33 threads, including many waiting workers.

### Step 2 - Find the threads that do real work

```powershell
python scripts/spark_profile/spark_profile.py threads chunky.sparkprofile --limit 12
python scripts/spark_profile/spark_profile.py top chunky.sparkprofile `
  --thread "Worker-Main" --by self --limit 25
```

Start with `Worker-Main`, `Server thread`, `Render thread`, `IO-Worker`, and
similar threads. Do not treat every `Unsafe.park` as a CPU hotspot.

### Step 3 - Scan by module keyword

```powershell
python scripts/spark_profile/spark_profile.py scan chunky.sparkprofile --thread "Worker-Main"
```

Keywords only narrow the search:

- `native` also matches unrelated JDK frames such as `WindowsNativeDispatcher`;
- the `inclusive` column double-counts nested frames;
- a `crema` hit only proves that a Crema frame exists, not that native code owns
  that module.

### Step 4 - Check whether Mixin was woven and the handler was called

```powershell
python scripts/spark_profile/spark_profile.py find chunky.sparkprofile `
  'crema$add_to_volume' --thread "Worker-Main" --children 0
```

If you see:

```text
PerlinNoise.handler$zzk000$crema$add_to_volume
```

then Mixin reached the class and the handler was called at least once.

Now inspect its parent:

```powershell
python scripts/spark_profile/spark_profile.py find chunky.sparkprofile `
  'PerlinNoise.addToVolume' --thread "Worker-Main" --children 2 --ancestors --times --limit 1
```

A typical fallback shape:

```text
[2116] PerlinNoise.addToVolume                       incl=9.00s  self=8.98s
  [2115] PerlinNoise.handler$...$crema$add_to_volume incl=20ms    self=20ms
```

Interpretation: the handler is a child frame inside the vanilla method. It returns
quickly and the vanilla body continues, so the vanilla `self` remains large. This
does not mean Mixin failed; it means the handler entered but selected the vanilla
branch.

### Step 5 - Check whether native code actually took over

Look for three kinds of evidence:

1. an `io.github.h2sxxa.crema.engine.*Native.*` frame below the handler;
2. the vanilla method's `self` is near zero;
3. the vanilla subtree is visibly shallower or gone.

Common patterns:

| Observation | Interpretation |
|---|---|
| Vanilla method has large `self`; its handler child is small | Handler was called, then fell back to vanilla (disabled config, guard rejection, unknown node, etc.) |
| Handler has a `*Native.*` child; vanilla `self` is near zero | Native path took over |
| `*Native.*` is a leaf with no Java children | Normal; Spark cannot see Rust internals |
| Only the vanilla method appears, with no handler | Mixin may not be woven, or the handler was too short to sample; check metadata, logs, and other threads |
| No `crema` / `Native` frames at all | First suspect the instance, mod loading, or version mismatch |

### Step 6 - Cross-check config and runtime logs

A profile can show what happened at runtime, but not why. Cross-check at least:

1. `config/crema.toml` in the corresponding instance:
   - `master_enabled`;
   - module switches such as `noise_enabled`, `biome_enabled`, `lighting_enabled`;
   - `dynamic_mixin_enabled` (requires restart).
2. Config mtime versus profile `start` / `end`:
   - if the config was changed after sampling began, it cannot explain the whole
     profile;
   - if the module was already disabled before startup, the profile should show a
     vanilla fallback.
3. `logs/latest.log` from the same run:
   - mod list and versions;
   - instance directory;
   - whether Mixin loaded;
   - startup time.
4. Profile metadata:
   - instance path in JVM arguments;
   - mod list;
   - start/end time.

`latest.log` may have been overwritten by a later launch. If timestamps do not
match, prefer the profile metadata or find the rotated log for the same run.

### Step 7 - Write a conclusion with an evidence table

Do not write only "Noise is not active". Use a table such as:

| Evidence | Value | Meaning |
|---|---|---|
| `DensitySampler$Bound.sampleVolume` | incl `225.82s`, self `0.088s` | Density evaluation still runs through the vanilla tree |
| `PerlinNoise.addToVolume` | self `56.20s` | Vanilla Perlin remains a major cost |
| `PerlinNoise.handler$...$crema$add_to_volume` | `1.384s` | Handler was called, but spent very little time |
| `SmearedPerlinNoise.addToVolume` | self `40.67s` | Vanilla smeared path still executes |
| `SmearedPerlinNoise.handler$...` | `0.132s` | Also a quick return |
| `CompressionNative` / `LightingNative` / `BiomeNative` | present | Proves other native modules work in the same instance |
| `config/crema.toml` | `noise_enabled=false` at sample time | Explains the fallback |

---

## 6. Case study: why `chunky.sparkprofile` looked like Noise DAG was not active

### 6.1 Profile metadata

| Item | Value |
|---|---|
| Spark | `1.10.187` |
| Minecraft | `26.3` |
| NeoForge | `26.3.0.119` |
| Crema | `0.1.0-alpha.3` |
| Duration | `103.781s` |
| Interval | `4000 us` |
| Time windows | `3` |
| Threads / nodes | `33 / 39663` |

### 6.2 Key evidence

```text
225.82s  DensitySampler$Bound.sampleVolume        (frames=28, self=0.088s)
 56.20s  PerlinNoise.addToVolume                  (frames=38, self=56.20s)
 40.67s  SmearedPerlinNoise.addToVolume           (frames=6,  self=40.67s)
  1.384s PerlinNoise.handler$...$crema$add_to_volume
  0.132s SmearedPerlinNoise.handler$...$crema$add_smeared_to_volume
```

A typical `PerlinNoise.addToVolume` subtree:

```text
NoiseStack$Perlin.addToVolume
  PerlinNoise.addToVolume                              incl=9.00s  self=8.98s
    PerlinNoise.handler$zzk000$crema$add_to_volume     incl=20ms   self=20ms
```

This means:

- the Mixin handler was woven and called;
- the handler spent only tens of milliseconds, then the vanilla
  `PerlinNoise.addToVolume` body continued;
- the children of `DensitySampler$Bound.sampleVolume` are all vanilla density-tree
  nodes; no DAG native entry or `*Native.*` child appears.

Other native modules are clearly present in the same profile:

```text
CompressionNative.finish_deflate_stream              incl=25.69s
LightingNative.propagate_block_light_sources_object  incl=6.02s
BitStorageNative.prime_heightmaps_object             incl=3.67s
BiomeNative.create_chunk_biome_resolver_object       incl=3.35s
MeshingNative.resolve_vis_graph_object               incl=104ms
CremaHudOverlay.render_mc26                          incl=1.36s
```

This rules out "wrong instance / Mixin not loaded at all / Crema not started".

### 6.3 Root cause

At sample time the instance's `config/crema.toml` had:

```toml
noise_enabled = false
```

The config mtime was earlier than the profile `start`, so the whole sample must be
interpreted with `noise_enabled=false`: Mixin is still called, but
`CremaConfig::noise_enabled()` returns `false` and the handler immediately falls
back to vanilla.

> After analysis the config was changed to `true` (mtime later than the profile),
> so a new sample is required to verify the native path. The old profile cannot
> evaluate the new config.

### 6.4 Conclusion

The Noise DAG algorithm did not fail. **The Noise module was disabled in the
config at sample time.** The `handler` frame proves Mixin was active; the small
handler time and the large `self` time of `PerlinNoise` /
`SmearedPerlinNoise` prove the runtime used the vanilla fallback.

---

## 7. Reproduce and caveats

```powershell
python scripts/spark_profile/spark_profile.py summary chunky.sparkprofile
python scripts/spark_profile/spark_profile.py top chunky.sparkprofile `
  --thread "Worker-Main" --by self --limit 30
python scripts/spark_profile/spark_profile.py find chunky.sparkprofile `
  'PerlinNoise.addToVolume' --thread "Worker-Main" --children 4 --ancestors --times
```

Caveats:

- `.sparkprofile` is ignored by `.gitignore`; do not commit it.
- A Chunky pre-generation profile has a different thread shape from normal
  gameplay. Do not use it to infer normal frame rate.
- When comparing before/after, keep the same world, pre-generation radius, Spark
  sampling settings, and thread filter.
- Look at `self` first, then `inclusive`. `inclusive` is useful for finding call
  chain entry points, not for comparing two nested frames.
- If native frames disappear entirely, first check config, instance, mod version,
  and Mixin logs. Do not conclude that native code did not run just because Spark
  shows no Rust symbols.
