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
            },
            None => ActiveVersionInfo {
                version,
                profile_id: "generic",
            },
        }
    })
}

/// Returns the active version info if initialized.
pub fn active_version() -> Option<&'static ActiveVersionInfo> {
    ACTIVE_VERSION.get()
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
