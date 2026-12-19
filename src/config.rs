//! Modular runtime configuration for Crema.
//!
//! Every acceleration subsystem can be independently toggled at startup (via
//! `config/crema.toml` or `CREMA_CONFIG`) or dynamically at runtime via the
//! zero-JNI off-heap [`CremaConfig`] shared state.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use mocha_jvm::{mocha_native, mocha_shared};

use crate::package::*;

const CORE_NATIVE: &str = pkg!("core/CremaNative");

/// Zero-JNI off-heap module toggles shared between Rust and JVM bytecode.
///
/// Reading any flag from JVM bytecode compiles to a single direct memory load
/// (0 JNI overhead, 0 GC allocations), so hot-path guards cost ~1 ns.
#[mocha_shared(class = pkg!("core/CremaConfig"))]
pub struct CremaConfig {
    pub master_enabled: bool,
    pub noise_enabled: bool,
    pub biome_enabled: bool,
    pub lighting_enabled: bool,
    pub compression_enabled: bool,
    pub bitstorage_enabled: bool,
    pub meshing_enabled: bool,
    pub occlusion_enabled: bool,
    pub dynamic_mixin_enabled: bool,
    pub worker_threads: i32,
    pub trace_enabled: bool,
    pub scheduler_enabled: bool,
    pub scheduler_boot_enabled: bool,
    pub scheduler_threads: i32,
    pub ui_dark_enabled: bool,
}

static SCHEDULER_BOOT_ENABLED: OnceLock<bool> = OnceLock::new();

/// Captures the restart-scoped scheduler switch once, after the early config load.
pub fn capture_scheduler_boot_state() {
    let enabled = *SCHEDULER_BOOT_ENABLED.get_or_init(CremaConfig::scheduler_enabled);
    CremaConfig::set_scheduler_boot_enabled(enabled);
}

/// Whether the optional chunk scheduler was enabled when this JVM started.
pub fn scheduler_boot_enabled() -> bool {
    *SCHEDULER_BOOT_ENABLED.get().unwrap_or(&false)
}

/// Strongly-typed module identifier for config queries and dynamic Mixin gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CremaModule {
    Noise,
    Biome,
    Lighting,
    Compression,
    BitStorage,
    Meshing,
    Occlusion,
    DynamicMixin,
    Scheduler,
}

impl CremaModule {
    pub fn is_enabled(self) -> bool {
        if !CremaConfig::master_enabled() {
            return false;
        }
        match self {
            Self::Noise => CremaConfig::noise_enabled(),
            Self::Biome => CremaConfig::biome_enabled(),
            Self::Lighting => CremaConfig::lighting_enabled(),
            Self::Compression => CremaConfig::compression_enabled(),
            Self::BitStorage => CremaConfig::bitstorage_enabled(),
            Self::Meshing => CremaConfig::meshing_enabled(),
            Self::Occlusion => CremaConfig::occlusion_enabled(),
            Self::DynamicMixin => CremaConfig::dynamic_mixin_enabled(),
            Self::Scheduler => CremaConfig::scheduler_boot_enabled(),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "noise" => Some(Self::Noise),
            "biome" | "biomes" => Some(Self::Biome),
            "lighting" => Some(Self::Lighting),
            "compression" => Some(Self::Compression),
            "bitstorage" => Some(Self::BitStorage),
            "meshing" => Some(Self::Meshing),
            "occlusion" | "hiz" => Some(Self::Occlusion),
            "dynamic_mixin" | "mixin" => Some(Self::DynamicMixin),
            "scheduler" => Some(Self::Scheduler),
            _ => None,
        }
    }
}

const DEFAULT_CONFIG_TOML: &str = r#"# Crema modular acceleration configuration
# Every module can be toggled independently at runtime without removing the JAR.

master_enabled = true
noise_enabled = true
biome_enabled = true
lighting_enabled = true
compression_enabled = true
bitstorage_enabled = true
meshing_enabled = true
occlusion_enabled = true
# Requires restart: controls Mixin weaving at classload time
dynamic_mixin_enabled = true

# Requires restart: 0 = automatic (half of logical CPU cores, clamped to 2..=8)
worker_threads = 0

# Verbose diagnostics/trace logging across Crema (default false)
trace_enabled = false

# Requires restart: optional worldgen DAG scheduler (default false)
scheduler_enabled = false

# Requires restart: 0 = automatic (half of logical CPU cores, clamped to 2..=64)
scheduler_threads = 0

# Config screen theme: true = espresso dark, false = warm cream light
ui_dark_enabled = true
"#;

pub fn default_config_path() -> PathBuf {
    if let Ok(custom) = std::env::var("CREMA_CONFIG") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from("config").join("crema.toml")
}

/// Applies built-in defaults to off-heap [`CremaConfig`].
pub fn apply_defaults() {
    CremaConfig::set_master_enabled(true);
    CremaConfig::set_noise_enabled(true);
    CremaConfig::set_biome_enabled(true);
    CremaConfig::set_lighting_enabled(true);
    CremaConfig::set_compression_enabled(true);
    CremaConfig::set_bitstorage_enabled(true);
    CremaConfig::set_meshing_enabled(true);
    CremaConfig::set_occlusion_enabled(true);
    CremaConfig::set_dynamic_mixin_enabled(true);
    CremaConfig::set_worker_threads(0);
    CremaConfig::set_trace_enabled(false);
    CremaConfig::set_scheduler_enabled(false);
    CremaConfig::set_scheduler_threads(0);
    CremaConfig::set_ui_dark_enabled(true);
    // `scheduler_boot_enabled` is restart-scoped and is restored by
    // `capture_scheduler_boot_state` after every config (re)load.
}

/// Loads `config/crema.toml` if present, or creates it with defaults if the
/// parent directory is writable.
pub fn load_or_create_config(path: &Path) {
    apply_defaults();

    match fs::read_to_string(path) {
        Ok(contents) => parse_and_apply(&contents),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(path, DEFAULT_CONFIG_TOML);
        }
        Err(err) => {
            eprintln!(
                "[crema] failed to read config path={}: {err}; using defaults",
                path.display()
            );
        }
    }
}

fn parse_and_apply(contents: &str) {
    for raw_line in contents.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim();
        match key {
            "master_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_master_enabled(b);
                }
            }
            "noise_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_noise_enabled(b);
                }
            }
            "biome_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_biome_enabled(b);
                }
            }
            "lighting_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_lighting_enabled(b);
                }
            }
            "compression_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_compression_enabled(b);
                }
            }
            "bitstorage_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_bitstorage_enabled(b);
                }
            }
            "meshing_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_meshing_enabled(b);
                }
            }
            "occlusion_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_occlusion_enabled(b);
                }
            }
            "dynamic_mixin_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_dynamic_mixin_enabled(b);
                }
            }
            "worker_threads" => {
                if let Ok(n) = val.parse::<i32>() {
                    CremaConfig::set_worker_threads(n.max(0));
                }
            }
            "trace_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_trace_enabled(b);
                }
            }
            "scheduler_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_scheduler_enabled(b);
                }
            }
            "scheduler_threads" => {
                if let Ok(n) = val.parse::<i32>() {
                    CremaConfig::set_scheduler_threads(n.max(0));
                }
            }
            "ui_dark_enabled" => {
                if let Some(b) = parse_bool(val) {
                    CremaConfig::set_ui_dark_enabled(b);
                }
            }
            _ => {}
        }
    }
}

fn parse_bool(val: &str) -> Option<bool> {
    match val {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

/// Formats the current off-heap [`CremaConfig`] into `crema.toml` text.
pub fn serialize_current_config() -> String {
    format!(
        "# Crema modular acceleration configuration\n\
# Every module can be toggled independently at runtime or via in-game Mod Config.\n\n\
master_enabled = {}\n\
noise_enabled = {}\n\
biome_enabled = {}\n\
lighting_enabled = {}\n\
compression_enabled = {}\n\
bitstorage_enabled = {}\n\
meshing_enabled = {}\n\
occlusion_enabled = {}\n\
# Requires restart: controls Mixin weaving at classload time\n\
dynamic_mixin_enabled = {}\n\
# Requires restart: 0 = automatic (half of logical CPU cores, clamped to 2..=8)\n\
worker_threads = {}\n\
# Verbose diagnostics/trace logging across Crema (default false)\n\
trace_enabled = {}\n\
# Requires restart: optional worldgen DAG scheduler (default false)\n\
scheduler_enabled = {}\n\
# Requires restart: 0 = automatic (half of logical CPU cores, clamped to 2..=64)\n\
scheduler_threads = {}\n\
# Config screen theme: true = espresso dark, false = warm cream light\n\
ui_dark_enabled = {}\n",
        CremaConfig::master_enabled(),
        CremaConfig::noise_enabled(),
        CremaConfig::biome_enabled(),
        CremaConfig::lighting_enabled(),
        CremaConfig::compression_enabled(),
        CremaConfig::bitstorage_enabled(),
        CremaConfig::meshing_enabled(),
        CremaConfig::occlusion_enabled(),
        CremaConfig::dynamic_mixin_enabled(),
        CremaConfig::worker_threads(),
        CremaConfig::trace_enabled(),
        CremaConfig::scheduler_enabled(),
        CremaConfig::scheduler_threads(),
        CremaConfig::ui_dark_enabled(),
    )
}

/// Persists the current off-heap [`CremaConfig`] to `path`.
pub fn save_config_to_path(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create config dir {}: {e}", parent.display()))?;
    }
    fs::write(path, serialize_current_config())
        .map_err(|e| format!("failed to write config {}: {e}", path.display()))
}

/// Reloads configuration from disk at runtime (invocable from JVM commands/GUI).
#[mocha_native(class = CORE_NATIVE)]
pub fn reload_config() -> bool {
    let path = default_config_path();
    load_or_create_config(&path);
    CremaConfig::master_enabled()
}

/// Saves current off-heap configuration to `config/crema.toml`.
#[mocha_native(class = CORE_NATIVE)]
pub fn save_config() -> bool {
    let path = default_config_path();
    match save_config_to_path(&path) {
        Ok(()) => true,
        Err(err) => {
            eprintln!("[crema] {err}");
            false
        }
    }
}

/// Resets all module toggles to defaults and saves to `config/crema.toml`.
#[mocha_native(class = CORE_NATIVE)]
pub fn reset_config() -> bool {
    apply_defaults();
    save_config()
}

/// Queries whether a single module is currently enabled (ignoring master toggle).
#[mocha_native(class = CORE_NATIVE)]
pub fn get_module_enabled(module_name: String) -> bool {
    match module_name.trim().to_ascii_lowercase().as_str() {
        "master" => CremaConfig::master_enabled(),
        _ => match CremaModule::from_name(&module_name) {
            Some(CremaModule::Noise) => CremaConfig::noise_enabled(),
            Some(CremaModule::Biome) => CremaConfig::biome_enabled(),
            Some(CremaModule::Lighting) => CremaConfig::lighting_enabled(),
            Some(CremaModule::Compression) => CremaConfig::compression_enabled(),
            Some(CremaModule::BitStorage) => CremaConfig::bitstorage_enabled(),
            Some(CremaModule::Meshing) => CremaConfig::meshing_enabled(),
            Some(CremaModule::Occlusion) => CremaConfig::occlusion_enabled(),
            Some(CremaModule::DynamicMixin) => CremaConfig::dynamic_mixin_enabled(),
            Some(CremaModule::Scheduler) => CremaConfig::scheduler_enabled(),
            None => false,
        },
    }
}

/// Toggles a single module by name at runtime and persists to disk.
#[mocha_native(class = CORE_NATIVE)]
pub fn set_module_enabled(module_name: String, enabled: bool) -> bool {
    match module_name.trim().to_ascii_lowercase().as_str() {
        "master" => CremaConfig::set_master_enabled(enabled),
        _ => {
            let Some(module) = CremaModule::from_name(&module_name) else {
                return false;
            };
            match module {
                CremaModule::Noise => CremaConfig::set_noise_enabled(enabled),
                CremaModule::Biome => CremaConfig::set_biome_enabled(enabled),
                CremaModule::Lighting => CremaConfig::set_lighting_enabled(enabled),
                CremaModule::Compression => CremaConfig::set_compression_enabled(enabled),
                CremaModule::BitStorage => CremaConfig::set_bitstorage_enabled(enabled),
                CremaModule::Meshing => CremaConfig::set_meshing_enabled(enabled),
                CremaModule::Occlusion => CremaConfig::set_occlusion_enabled(enabled),
                CremaModule::DynamicMixin => CremaConfig::set_dynamic_mixin_enabled(enabled),
                CremaModule::Scheduler => CremaConfig::set_scheduler_enabled(enabled),
            }
        }
    }
    let _ = save_config_to_path(&default_config_path());
    true
}

/// Updates `worker_threads` (0 = auto) and persists to `config/crema.toml`.
#[mocha_native(class = CORE_NATIVE)]
pub fn set_worker_threads(threads: i32) {
    CremaConfig::set_worker_threads(threads.max(0));
    let _ = save_config_to_path(&default_config_path());
}

/// Switches the config screen between the espresso dark and cream light themes.
pub fn set_ui_theme_dark(dark: bool) {
    CremaConfig::set_ui_dark_enabled(dark);
    let _ = save_config_to_path(&default_config_path());
}
