//! Version-specific dynamic optimization profiles (`src/versions/`).
//!
//! Crema targets explicitly supported Minecraft 26.x versions. At startup it detects the running version
//! from `/version.json` on the classpath and selects the matching
//! [`VersionProfile`] for runtime reporting.

pub mod v26_3;
pub mod v26_4;

use std::sync::OnceLock;

use mocha_jvm::jni::objects::{JByteArray, JValue};
use mocha_jvm::{NativeContext, mocha_native};

use crate::package::*;

const CORE_NATIVE: &str = pkg!("core/CremaNative");

/// Parsed Minecraft semantic version (for example `26.1` or `26.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub raw: String,
}

/// Linear memory layout used by Minecraft's `DensityVolume` / `DensityBuffer`.
///
/// Minecraft 26.3 stores columns as `(z * size_x + x)` while 26.4 stores them
/// as `(x * size_z + z)`. All native volume kernels read the active layout once
/// at their entry point and use the corresponding stride formulas instead of
/// branching per voxel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityLayout {
    /// MC 26.3: `index = (z * size_x + x) * size_y + y`.
    Zxy,
    /// MC 26.4: `index = (x * size_z + z) * size_y + y`.
    Xzy,
}

impl DensityLayout {
    /// Returns the `(x, z)` column strides in column units.
    #[inline(always)]
    pub const fn column_strides(self, size_x: usize, size_z: usize) -> (usize, usize) {
        match self {
            Self::Zxy => (1, size_x),
            Self::Xzy => (size_z, 1),
        }
    }

    #[inline(always)]
    pub const fn column_stride_x(self, size_z: usize) -> usize {
        match self {
            Self::Zxy => 1,
            Self::Xzy => size_z,
        }
    }

    #[inline(always)]
    pub const fn column_stride_z(self, size_x: usize) -> usize {
        match self {
            Self::Zxy => size_x,
            Self::Xzy => 1,
        }
    }

    /// Converts `(x, z)` within a volume to its column index.
    #[inline(always)]
    pub const fn column_index(
        self,
        x: usize,
        z: usize,
        size_x: usize,
        size_z: usize,
    ) -> usize {
        let (stride_x, stride_z) = self.column_strides(size_x, size_z);
        x * stride_x + z * stride_z
    }

    /// Converts a sequential column index back to `(x, z)`.
    #[inline(always)]
    pub const fn column_coords(
        self,
        column: usize,
        size_x: usize,
        size_z: usize,
    ) -> (usize, usize) {
        match self {
            Self::Zxy => (column % size_x, column / size_x),
            Self::Xzy => (column / size_z, column % size_z),
        }
    }

    /// Converts `(x, y, z)` within a volume to its linear buffer index.
    #[inline(always)]
    pub const fn volume_index(
        self,
        x: usize,
        y: usize,
        z: usize,
        size_x: usize,
        size_y: usize,
        size_z: usize,
    ) -> usize {
        let (stride_x, stride_z) = self.column_strides(size_x, size_z);
        (x * stride_x + z * stride_z) * size_y + y
    }
}

/// Distance formula used by `Climate$Parameter#distance(long)` when traversing
/// the biome climate search tree.
///
/// MC 26.4 adds `1` to the upper-bound branch (`target - max + 1`), while 26.3
/// uses `target - max`. The value is selected once from the active version and
/// folded into the BVH instead of branching per query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClimateDistanceMetric {
    Mc263,
    Mc264,
}

impl ClimateDistanceMetric {
    /// Offset added to the upper-bound branch of `Climate$Parameter.distance`.
    #[inline(always)]
    pub const fn upper_bound_shift(self) -> i32 {
        match self {
            Self::Mc263 => 0,
            Self::Mc264 => 1,
        }
    }
}

/// Interface flavor implemented by native biome resolvers.
///
/// MC 26.4 split `BiomeResolver` into `BiomeResolver` and
/// `NoiseBiomeResolver`. Internal callers select the generated subclass from
/// this active-version value so accessory caches never instantiate a 26.3
/// object while running on 26.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiomeResolverAbi {
    Mc263,
    Mc264,
}

/// Worldgen bytecode/flag flavor exposed by the active Minecraft version.
///
/// Minecraft 26.4 replaced `NoiseBasedChunkGenerator#doFill` and
/// `MaterialSystem` with `NoiseChunk#prepareColumn` and `ChunkTerrainBuilder`,
/// and renamed the worldgen debug flags (`DEBUG_AQUIFERS` became
/// `DEBUG_DISABLE_AQUIFERS`, the ore-vein debug flags were removed).
/// Setup paths read this once instead of probing version-specific fields on
/// every chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldgenAbi {
    Mc263,
    Mc264,
}

impl McVersion {
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Strip snapshot / pre-release suffix like "26.1-snapshot-1".
        let core = trimmed.split(['-', ' ', '_']).next().unwrap_or(trimmed);
        let mut nums = core.split('.').filter_map(|p| p.parse::<u32>().ok());
        let major = nums.next()?;
        let minor = nums.next().unwrap_or(0);
        let patch = nums.next().unwrap_or(0);
        Some(Self {
            major,
            minor,
            patch,
            raw: trimmed.to_string(),
        })
    }

    pub fn unknown() -> Self {
        Self {
            major: 0,
            minor: 0,
            patch: 0,
            raw: "unknown".to_string(),
        }
    }
}

/// Trait implemented by every version profile under `src/versions/`.
pub trait VersionProfile: Sync {
    /// Short identifier (for example `"26.3"`).
    fn id(&self) -> &'static str;

    /// Returns `true` if this profile applies to `version`.
    fn matches(&self, version: &McVersion) -> bool;

    /// Volume memory layout used by this version.
    fn density_layout(&self) -> DensityLayout {
        DensityLayout::Zxy
    }

    /// Distance metric used by the biome climate R-tree search.
    fn climate_distance_metric(&self) -> ClimateDistanceMetric {
        ClimateDistanceMetric::Mc263
    }

    /// Interface flavor implemented by generated biome resolver objects.
    fn biome_resolver_abi(&self) -> BiomeResolverAbi {
        BiomeResolverAbi::Mc263
    }

    /// Worldgen pipeline / debug flag flavor used by this version.
    fn worldgen_abi(&self) -> WorldgenAbi {
        WorldgenAbi::Mc263
    }
}

/// Ordered registry of built-in version profiles.
/// To add a new Minecraft version, create `src/versions/vX_Y_Z.rs` and add it here.
static PROFILES: &[&dyn VersionProfile] = &[
    &v26_3::Profile26_3,
    &v26_4::Profile26_4,
];

/// Snapshot of the active runtime version & profile selected at startup.
#[derive(Debug, Clone)]
pub struct ActiveVersionInfo {
    pub version: McVersion,
    pub profile_id: &'static str,
    pub density_layout: DensityLayout,
    pub climate_distance_metric: ClimateDistanceMetric,
    pub biome_resolver_abi: BiomeResolverAbi,
    pub worldgen_abi: WorldgenAbi,
}

static ACTIVE_VERSION: OnceLock<ActiveVersionInfo> = OnceLock::new();

/// Detects the running Minecraft version, selects the matching
/// [`VersionProfile`], and caches it for [`crate::mixin`] and [`crate::config_ui`].
pub fn init_version_profile(ctx: &mut NativeContext) -> &'static ActiveVersionInfo {
    ACTIVE_VERSION.get_or_init(|| {
        let version = detect_mc_version(ctx);
        let matched = PROFILES.iter().copied().find(|p| p.matches(&version));

        match matched {
            Some(profile) => ActiveVersionInfo {
                version,
                profile_id: profile.id(),
                density_layout: profile.density_layout(),
                climate_distance_metric: profile.climate_distance_metric(),
                biome_resolver_abi: profile.biome_resolver_abi(),
                worldgen_abi: profile.worldgen_abi(),
            },
            None => ActiveVersionInfo {
                version,
                profile_id: "generic",
                density_layout: DensityLayout::Zxy,
                climate_distance_metric: ClimateDistanceMetric::Mc263,
                biome_resolver_abi: BiomeResolverAbi::Mc263,
                worldgen_abi: WorldgenAbi::Mc263,
            },
        }
    })
}

/// Returns the active version info if initialized.
pub fn active_version() -> Option<&'static ActiveVersionInfo> {
    ACTIVE_VERSION.get()
}

/// Returns the active `DensityBuffer` layout. Falls back to the 26.3 layout
/// before loader initialization so early callers remain conservative.
#[inline]
pub fn density_layout() -> DensityLayout {
    ACTIVE_VERSION
        .get()
        .map_or(DensityLayout::Zxy, |info| info.density_layout)
}

/// Returns the active biome climate distance metric. Falls back to the 26.3
/// metric before loader initialization so early callers remain conservative.
#[inline]
pub fn climate_distance_metric() -> ClimateDistanceMetric {
    ACTIVE_VERSION
        .get()
        .map_or(ClimateDistanceMetric::Mc263, |info| {
            info.climate_distance_metric
        })
}

/// Returns the active biome resolver interface flavor. Falls back to the 26.3
/// ABI before loader initialization so early callers remain conservative.
#[inline]
pub fn biome_resolver_abi() -> BiomeResolverAbi {
    ACTIVE_VERSION
        .get()
        .map_or(BiomeResolverAbi::Mc263, |info| info.biome_resolver_abi)
}

/// Returns the active worldgen pipeline flavor. Falls back to the 26.3 flavor
/// before loader initialization so early callers remain conservative.
#[inline]
pub fn worldgen_abi() -> WorldgenAbi {
    ACTIVE_VERSION
        .get()
        .map_or(WorldgenAbi::Mc263, |info| info.worldgen_abi)
}

fn detect_mc_version(ctx: &mut NativeContext) -> McVersion {
    // 1. Explicit env override (useful for dev/testing or custom launchers).
    if let Ok(env_ver) = std::env::var("CREMA_MC_VERSION")
        && let Some(parsed) = McVersion::parse(&env_ver)
    {
        return parsed;
    }

    // 2. Query `net.minecraft.SharedConstants.getCurrentVersion()` (Mojmap / 26.x / dev).
    if let Some(id) = read_shared_constants_version(ctx)
        && let Some(parsed) = McVersion::parse(&id)
    {
        return parsed;
    }

    // 3. Read `/version.json` from the JVM classpath.
    if let Some(json) = read_classpath_version_json(ctx)
        && let Some(id) = extract_json_string_field(&json, "id")
        && let Some(parsed) = McVersion::parse(&id)
    {
        return parsed;
    }

    McVersion::unknown()
}

fn read_shared_constants_version(ctx: &mut NativeContext) -> Option<String> {
    let mut env = ctx.env().ok()?;
    let ver_obj = env
        .call_static_method(
            "net/minecraft/SharedConstants",
            "getCurrentVersion",
            "()Lnet/minecraft/WorldVersion;",
            &[],
        )
        .ok()
        .and_then(|v| v.l().ok());
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
    let ver_obj = ver_obj?;
    if ver_obj.is_null() {
        return None;
    }
    // MC 26.x uses record-style `id()` / `name()`.
    for method in ["id", "name"] {
        if let Ok(val) = env.call_method(&ver_obj, method, "()Ljava/lang/String;", &[])
            && let Ok(s_obj) = val.l()
            && !s_obj.is_null()
        {
            if let Ok(jstr) = env.get_string(&mocha_jvm::jni::objects::JString::from(s_obj)) {
                let s: String = jstr.into();
                if !s.is_empty() {
                    return Some(s);
                }
            }
        }
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
    }
    None
}

fn read_classpath_version_json(ctx: &mut NativeContext) -> Option<String> {
    let mut env = ctx.env().ok()?;
    let thread = env
        .call_static_method(
            "java/lang/Thread",
            "currentThread",
            "()Ljava/lang/Thread;",
            &[],
        )
        .ok()?
        .l()
        .ok()?;
    let loader = env
        .call_method(
            &thread,
            "getContextClassLoader",
            "()Ljava/lang/ClassLoader;",
            &[],
        )
        .ok()?
        .l()
        .ok()?;
    let path = env.new_string("version.json").ok()?;
    let stream = env
        .call_method(
            &loader,
            "getResourceAsStream",
            "(Ljava/lang/String;)Ljava/io/InputStream;",
            &[JValue::Object(&path)],
        )
        .ok()?
        .l()
        .ok()?;
    if stream.is_null() {
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        return None;
    }
    let bytes_obj = env
        .call_method(&stream, "readAllBytes", "()[B", &[])
        .ok()?
        .l()
        .ok()?;
    let _ = env.call_method(&stream, "close", "()V", &[]);
    if bytes_obj.is_null() {
        return None;
    }
    let jbytes = JByteArray::from(bytes_obj);
    let raw = env.convert_byte_array(&jbytes).ok()?;
    String::from_utf8(raw).ok()
}

/// Minimal zero-dependency extractor for `"id": "26.3"` inside `version.json`.
fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle)?;
    let rest = &json[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    let after_quote = after_colon.strip_prefix('"')?;
    let end = after_quote.find('"')?;
    Some(after_quote[..end].to_string())
}

/// Returns the detected Minecraft version string (for example `"26.3"` or `"unknown"`).
#[mocha_native(class = CORE_NATIVE)]
pub fn detected_mc_version() -> String {
    ACTIVE_VERSION
        .get()
        .map(|i| i.version.raw.clone())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Returns the active version profile ID (for example `"26.3"` or `"generic"`).
#[mocha_native(class = CORE_NATIVE)]
pub fn active_version_profile() -> String {
    ACTIVE_VERSION
        .get()
        .map(|i| i.profile_id.to_string())
        .unwrap_or_else(|| "generic".to_string())
}
