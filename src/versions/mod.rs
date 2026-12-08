//! Version-specific dynamic optimization profiles (`src/versions/`).
//!
//! Crema ships as a single universal JAR. At startup it detects the running
//! Minecraft version (from `/version.json` on the classpath, which exists across
//! MC 1.14–26.x without obfuscated symbols) and mapping namespace (Mojmap,
//! Intermediary, or SRG), then dynamically activates the matching
//! [`VersionProfile`] gated by [`crate::config::CremaConfig`].

pub mod v1_20_1;
pub mod v1_21_1;
pub mod v26_x;

use std::sync::OnceLock;

use mocha_jvm::jni::objects::{JByteArray, JValue};
use mocha_jvm::{NativeContext, mocha_native};

use crate::config::CremaModule;
use crate::package::{pkg, root};

const CORE_NATIVE: &str = pkg!("core/CremaNative");

/// Parsed Minecraft semantic version (supports classic `1.21.1` and calendar `26.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub raw: String,
}

impl McVersion {
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Strip snapshot / pre-release suffix like "26.1-snapshot-1" or "1.21.1-rc1".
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

/// Runtime symbol mapping environment detected inside the JVM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingKind {
    /// Official Mojang mappings (NeoForge 1.20.4+, MC 26.x unobfuscated, dev envs).
    Mojmap,
    /// Fabric / Quilt Intermediary mappings (`net/minecraft/class_*`).
    Intermediary,
    /// Legacy Forge SRG mappings (`f_*` / `m_*` with Mojang class names).
    Srg,
}

impl MappingKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mojmap => "mojmap",
            Self::Intermediary => "intermediary",
            Self::Srg => "srg",
        }
    }
}

/// A version-specific dynamic bytecode optimization target bound to a [`CremaModule`].
#[derive(Debug, Clone)]
pub struct VersionHookSpec {
    pub module: CremaModule,
    pub target_class: &'static str,
    pub target_method: &'static str,
    pub target_descriptor: &'static str,
    pub description: &'static str,
}

/// Trait implemented by every version profile under `src/versions/`.
pub trait VersionProfile: Sync {
    /// Short identifier (e.g. `"1.20.1"`, `"1.21.1"`, `"26.x"`).
    fn id(&self) -> &'static str;

    /// Returns `true` if this profile applies to `version`.
    fn matches(&self, version: &McVersion) -> bool;

    /// Whether this MC version series includes native Vulkan rendering hooks.
    fn vulkan_supported(&self) -> bool;

    /// Returns version-specific optimization hook targets for the active mapping.
    fn hooks(&self, mapping: MappingKind) -> Vec<VersionHookSpec>;
}

/// Ordered registry of built-in version profiles.
/// To add a new Minecraft version, create `src/versions/vX_Y_Z.rs` and add it here.
static PROFILES: &[&dyn VersionProfile] = &[
    &v26_x::Profile26X,
    &v1_21_1::Profile1_21_1,
    &v1_20_1::Profile1_20_1,
];

/// Snapshot of the active runtime version & profile selected at startup.
#[derive(Debug, Clone)]
pub struct ActiveVersionInfo {
    pub version: McVersion,
    pub mapping: MappingKind,
    pub profile_id: &'static str,
    pub vulkan_supported: bool,
    pub hooks: Vec<VersionHookSpec>,
}

static ACTIVE_VERSION: OnceLock<ActiveVersionInfo> = OnceLock::new();

/// Detects the running Minecraft version and mapping, selects the matching
/// [`VersionProfile`], and caches it for [`crate::mixin`] and [`crate::config_ui`].
pub fn init_version_profile(ctx: &mut NativeContext, loader: &str) -> &'static ActiveVersionInfo {
    ACTIVE_VERSION.get_or_init(|| {
        let version = detect_mc_version(ctx);
        let mapping = detect_mapping(ctx, loader, &version);
        let matched = PROFILES.iter().copied().find(|p| p.matches(&version));

        match matched {
            Some(profile) => ActiveVersionInfo {
                version,
                mapping,
                profile_id: profile.id(),
                vulkan_supported: profile.vulkan_supported(),
                hooks: profile.hooks(mapping),
            },
            None => ActiveVersionInfo {
                version,
                mapping,
                profile_id: "generic",
                vulkan_supported: false,
                hooks: Vec::new(),
            },
        }
    })
}

/// Returns the active version info if initialized.
pub fn active_version() -> Option<&'static ActiveVersionInfo> {
    ACTIVE_VERSION.get()
}

/// Returns only the hooks from the active version profile whose controlling
/// [`CremaModule`] is currently enabled in [`crate::config::CremaConfig`].
pub fn active_enabled_hooks() -> Vec<&'static VersionHookSpec> {
    let Some(info) = ACTIVE_VERSION.get() else {
        return Vec::new();
    };
    info.hooks
        .iter()
        .filter(|h| h.module.is_enabled())
        .collect()
}

/// Checks whether a class (internal name, e.g. `net/minecraft/...`) is targeted
/// by any currently enabled hook in the active version profile.
pub fn is_class_targeted(internal_class_name: &str) -> bool {
    let normalized = internal_class_name.replace('.', "/");
    active_enabled_hooks()
        .iter()
        .any(|h| h.target_class == normalized)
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

    // 3. Read `/version.json` from the JVM classpath (present in MC 1.14–26.x).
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
    // MC 26.x uses record-style `id()` / `name()`; older MC uses `getId()` / `getName()`.
    for method in ["id", "getId", "name", "getName"] {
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
        .call_static_method("java/lang/Thread", "currentThread", "()Ljava/lang/Thread;", &[])
        .ok()?
        .l()
        .ok()?;
    let loader = env
        .call_method(&thread, "getContextClassLoader", "()Ljava/lang/ClassLoader;", &[])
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

/// Minimal zero-dependency extractor for `"id": "1.21.1"` inside `version.json`.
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

fn detect_mapping(ctx: &mut NativeContext, loader: &str, version: &McVersion) -> MappingKind {
    // MC 26.x+ ships unobfuscated Mojang mappings across loaders.
    if version.major >= 26 {
        return MappingKind::Mojmap;
    }
    if let Ok(mut env) = ctx.env() {
        // Check if Intermediary `ImprovedNoise` (`net/minecraft/class_3756`) exists.
        if env.find_class("net/minecraft/class_3756").is_ok() {
            return MappingKind::Intermediary;
        }
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
    }
    match loader {
        "fabric" => MappingKind::Intermediary,
        "forge" if version.major == 1 && version.minor <= 20 => MappingKind::Srg,
        _ => MappingKind::Mojmap,
    }
}

/// Returns the detected Minecraft version string (e.g. `"1.21.1"`, `"26.1"`, or `"unknown"`).
#[mocha_native(class = CORE_NATIVE)]
pub fn detected_mc_version() -> String {
    ACTIVE_VERSION
        .get()
        .map(|i| i.version.raw.clone())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Returns the active version profile ID (e.g. `"1.20.1"`, `"1.21.1"`, `"26.x"`, or `"generic"`).
#[mocha_native(class = CORE_NATIVE)]
pub fn active_version_profile() -> String {
    ACTIVE_VERSION
        .get()
        .map(|i| i.profile_id.to_string())
        .unwrap_or_else(|| "generic".to_string())
}
