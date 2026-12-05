//! Universal cross-loader, cross-version Minecraft performance mod authored in
//! Rust with Mocha.
//!
//! One `.jar` works across:
//! - **Fabric / Quilt** (`fabric.mod.json` → `dev.crema.fabric.CremaFabricMod`)
//! - **NeoForge** (`META-INF/neoforge.mods.toml` → `dev.crema.neoforge.CremaNeoForgeMod`)
//! - **Forge 1.13+** (`META-INF/mods.toml` → `dev.crema.forge.CremaForgeMod`)
//!
//! Every acceleration subsystem (`noise`, `lighting`, `collision`, `compression`,
//! `bitstorage`, `meshing`, `dynamic_mixin`) is modular and independently
//! toggleable via `config/crema.toml` or off-heap [`config::CremaConfig`].

pub mod bindings;
pub mod buffer;
pub mod config;
pub mod config_screen;
pub mod config_ui;
pub mod loaders;
pub mod mixin;
pub mod mixins;
pub mod modules;
pub mod stats;
pub mod versions;

use std::sync::atomic::{AtomicBool, Ordering};

use mocha_jvm::{NativeContext, mocha_native, mocha_shared};

use crate::config::{CremaConfig, CremaModule, default_config_path, load_or_create_config};

pub const MOD_ID: &str = "crema";

// Auto-exports `JNI_OnLoad` and `mocha_pack_jar_v1` for every item in this crate.
mocha_jvm::export!();

static INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Zero-JNI off-heap shared state accessible from both Rust and JVM bytecode.
#[mocha_shared(class = "dev/crema/core/CremaState")]
pub struct CremaState {
    pub initialized: bool,
    pub loader_kind: i32,
}

/// Loader IDs stored in `CremaState::loader_kind`.
pub const LOADER_FABRIC: i32 = 1;
pub const LOADER_NEOFORGE: i32 = 2;
pub const LOADER_FORGE: i32 = 3;

/// Universal Rust entrypoint invoked by whichever mod loader boots Crema.
#[mocha_native(class = "dev/crema/core/CremaNative")]
pub fn on_loader_init(ctx: &mut NativeContext, loader: String) {
    if INITIALIZED.swap(true, Ordering::SeqCst) {
        return;
    }

    let config_path = default_config_path();
    load_or_create_config(&config_path);

    let threads = CremaConfig::worker_threads();
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
            .build_global();
    }

    let kind = match loader.as_str() {
        "fabric" => LOADER_FABRIC,
        "neoforge" => LOADER_NEOFORGE,
        "forge" => LOADER_FORGE,
        _ => 0,
    };
    CremaState::set_loader_kind(kind);
    CremaState::set_initialized(true);

    // Detect running Minecraft version & mapping, then activate the matching
    // version-specific optimization profile under `src/versions/`.
    let ver_info = versions::init_version_profile(ctx, &loader);

    // Best-effort universal Mod Config screen registration (NeoForge / Forge).
    // Fabric / Quilt uses the isolated `dev.crema.fabric.CremaModMenu` entrypoint.
    config_ui::try_register_loader_config_screen(ctx, &loader);

    eprintln!(
        "[crema] initialized loader={loader} mc={} profile={} mapping={} vulkan={} hooks={} master={} noise={} lighting={} collision={} compression={} bitstorage={} meshing={} dynamic_mixin={}",
        ver_info.version.raw,
        ver_info.profile_id,
        ver_info.mapping.as_str(),
        ver_info.vulkan_supported,
        ver_info.hooks.len(),
        CremaConfig::master_enabled(),
        CremaModule::Noise.is_enabled(),
        CremaModule::Lighting.is_enabled(),
        CremaModule::Collision.is_enabled(),
        CremaModule::Compression.is_enabled(),
        CremaModule::BitStorage.is_enabled(),
        CremaModule::Meshing.is_enabled(),
        CremaModule::DynamicMixin.is_enabled(),
    );
}
