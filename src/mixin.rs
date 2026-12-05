//! Version-aware `IMixinConfigPlugin` and runtime bytecode transformer bridge.
//!
//! `dev.crema.core.CremaMixinPlugin` gates every Mixin by both:
//! 1. **Version / mapping namespace** (detected via `ClassLoader.getResource`,
//!    never loading Minecraft classes prematurely during Mixin preparation):
//!    - `dev.crema.mixin.mc26.*`         → MC 26.x (`GuiGraphicsExtractor.class` present)
//!    - `dev.crema.mixin.intermediary.*` → Fabric 1.20.x–1.21.x (`class_3508.class` present)
//!    - `dev.crema.mixin.mojmap121.*`    → NeoForge 1.21.x (`GuiGraphics.class` present)
//! 2. **Module toggle** in [`CremaConfig`] (loads `config/crema.toml` early so
//!    disabled modules are never woven into target classes).

use std::sync::OnceLock;

use mocha_jvm::jni::objects::JValue;
#[cfg(not(mocha_runtime))]
use mocha_jvm::{apply_inject_hooks_to_bytes, collect_all_inject_hooks};
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_jvm_class, mocha_native};

use crate::config::{CremaConfig, CremaModule, default_config_path, load_or_create_config};
use crate::versions;

/// Runtime Mixin namespace selected without loading any Minecraft classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixinNamespace {
    Mc26,
    Intermediary,
    Mojmap121,
    Unknown,
}

impl MixinNamespace {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mc26 => "mc26",
            Self::Intermediary => "intermediary",
            Self::Mojmap121 => "mojmap121",
            Self::Unknown => "unknown",
        }
    }
}

static MIXIN_NAMESPACE: OnceLock<MixinNamespace> = OnceLock::new();
static EARLY_CONFIG_LOADED: OnceLock<()> = OnceLock::new();

fn ensure_early_config() {
    EARLY_CONFIG_LOADED.get_or_init(|| {
        if !CremaConfig::master_enabled() && !CremaConfig::dynamic_mixin_enabled() {
            load_or_create_config(&default_config_path());
        }
    });
}

/// Checks if `resource_path` (e.g. `"net/minecraft/client/gui/GuiGraphicsExtractor.class"`)
/// exists on the classpath via `ClassLoader.getResource` — **never loads the class**.
fn classpath_resource_exists(ctx: &mut NativeContext, resource_path: &str) -> bool {
    let Ok(mut env) = ctx.env() else {
        return false;
    };
    let result = (|| -> Result<bool, NativeError> {
        let thread = env
            .call_static_method(
                "java/lang/Thread",
                "currentThread",
                "()Ljava/lang/Thread;",
                &[],
            )?
            .l()?;
        let loader = env
            .call_method(
                &thread,
                "getContextClassLoader",
                "()Ljava/lang/ClassLoader;",
                &[],
            )?
            .l()?;
        if loader.is_null() {
            return Ok(false);
        }
        let path = env.new_string(resource_path)?;
        let url = env
            .call_method(
                &loader,
                "getResource",
                "(Ljava/lang/String;)Ljava/net/URL;",
                &[JValue::Object(&path)],
            )?
            .l()?;
        Ok(!url.is_null())
    })();
    match result {
        Ok(found) => found,
        Err(_) => {
            if env.exception_check().unwrap_or(false) {
                let _ = env.exception_clear();
            }
            false
        }
    }
}

fn detect_mixin_namespace(ctx: &mut NativeContext) -> MixinNamespace {
    *MIXIN_NAMESPACE.get_or_init(|| {
        // Allow explicit env override for testing (`CREMA_MC_VERSION=26.3`, `1.21.1`, etc.).
        if let Ok(env_ver) = std::env::var("CREMA_MC_VERSION") {
            if let Some(parsed) = versions::McVersion::parse(&env_ver) {
                if parsed.major >= 26 {
                    return MixinNamespace::Mc26;
                }
            }
        }
        if classpath_resource_exists(ctx, "net/minecraft/client/gui/GuiGraphicsExtractor.class") {
            MixinNamespace::Mc26
        } else if classpath_resource_exists(ctx, "net/minecraft/class_3508.class") {
            MixinNamespace::Intermediary
        } else if classpath_resource_exists(ctx, "net/minecraft/client/gui/GuiGraphics.class")
            || classpath_resource_exists(ctx, "net/minecraft/util/SimpleBitStorage.class")
        {
            MixinNamespace::Mojmap121
        } else {
            MixinNamespace::Unknown
        }
    })
}

fn namespace_for_mixin_class(mixin_class: &str) -> Option<MixinNamespace> {
    if mixin_class.contains(".mc26.") {
        Some(MixinNamespace::Mc26)
    } else if mixin_class.contains(".intermediary.") {
        Some(MixinNamespace::Intermediary)
    } else if mixin_class.contains(".mojmap121.") {
        Some(MixinNamespace::Mojmap121)
    } else {
        None
    }
}

fn module_for_mixin_class(mixin_class: &str) -> Option<CremaModule> {
    let lower = mixin_class.to_ascii_lowercase();
    if lower.contains("noise") || lower.contains("interpolat") {
        Some(CremaModule::Noise)
    } else if lower.contains("light") {
        Some(CremaModule::Lighting)
    } else if lower.contains("collision") || lower.contains("entity") {
        Some(CremaModule::Collision)
    } else if lower.contains("compress") || lower.contains("zlib") || lower.contains("region") {
        Some(CremaModule::Compression)
    } else if lower.contains("bitstorage") || lower.contains("palette") {
        Some(CremaModule::BitStorage)
    } else if lower.contains("mesh") || lower.contains("vulkan") || lower.contains("visgraph") {
        Some(CremaModule::Meshing)
    } else if lower.contains("hud") || lower.contains("overlay") {
        Some(CremaModule::HudOverlay)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Declarative `IMixinConfigPlugin` (`dev.crema.core.CremaMixinPlugin`)
// ---------------------------------------------------------------------------

#[mocha_jvm_class(
    crate::package::CORE_MIXIN_PLUGIN,
    implements = [crate::bindings::mixin::IMixinConfigPlugin]
)]
pub mod crema_mixin_plugin {
    pub fn new() {}

    #[allow(non_snake_case)]
    pub fn onLoad(&self, mixin_package: String) {
        super::on_mixin_plugin_load(mixin_package);
    }

    #[allow(non_snake_case)]
    pub fn getRefMapperConfig(&self) -> String {
        super::null_string()
    }

    #[allow(non_snake_case)]
    pub fn shouldApplyMixin(&self, target_class: String, mixin_class: String) -> bool {
        super::should_apply_mixin(target_class, mixin_class)
    }

    #[allow(non_snake_case)]
    pub fn acceptTargets(
        &self,
        _my_targets: crate::bindings::mixin::JavaSet,
        _other_targets: crate::bindings::mixin::JavaSet,
    ) {
    }

    #[allow(non_snake_case)]
    pub fn getMixins(&self) -> crate::bindings::mixin::JavaList {
        super::null_list()
    }

    #[allow(non_snake_case)]
    pub fn preApply(
        &self,
        _target_class_name: String,
        _target_class: crate::bindings::mixin::AsmClassNode,
        _mixin_class_name: String,
        _mixin_info: crate::bindings::mixin::IMixinInfo,
    ) {
    }

    #[allow(non_snake_case)]
    pub fn postApply(
        &self,
        _target_class_name: String,
        _target_class: crate::bindings::mixin::AsmClassNode,
        _mixin_class_name: String,
        _mixin_info: crate::bindings::mixin::IMixinInfo,
    ) {
    }
}

/// Typed `null` return helpers for `IMixinConfigPlugin.getRefMapperConfig()` and `getMixins()`.
pub struct NullableString(JvmObject);
unsafe impl mocha_jvm::JvmType for NullableString {
    type Raw = mocha_jvm::jni::sys::jstring;
    const DESCRIPTOR: &'static str = "Ljava/lang/String;";
    const JAVA_VALUE_KIND: mocha_jvm::__private::JavaValueKind =
        mocha_jvm::__private::JavaValueKind::String;
    unsafe fn from_jvm(ctx: &mut NativeContext, raw: Self::Raw) -> Result<Self, NativeError> {
        Ok(Self(unsafe { JvmObject::from_jvm(ctx, raw as _)? }))
    }
    fn into_jvm(self, _ctx: &mut NativeContext) -> Result<Self::Raw, NativeError> {
        Ok(std::ptr::null_mut())
    }
}

pub struct NullableList(JvmObject);
unsafe impl mocha_jvm::JvmType for NullableList {
    type Raw = mocha_jvm::jni::sys::jobject;
    const DESCRIPTOR: &'static str = "Ljava/util/List;";
    const JAVA_VALUE_KIND: mocha_jvm::__private::JavaValueKind =
        mocha_jvm::__private::JavaValueKind::Object;
    unsafe fn from_jvm(ctx: &mut NativeContext, raw: Self::Raw) -> Result<Self, NativeError> {
        Ok(Self(unsafe { JvmObject::from_jvm(ctx, raw)? }))
    }
    fn into_jvm(self, _ctx: &mut NativeContext) -> Result<Self::Raw, NativeError> {
        Ok(std::ptr::null_mut())
    }
}

#[mocha_native(class = crate::package::CORE_TRANSFORMER)]
pub fn null_string() -> NullableString {
    NullableString(JvmObject::null())
}

#[mocha_native(class = crate::package::CORE_TRANSFORMER)]
pub fn null_list() -> NullableList {
    NullableList(JvmObject::null())
}

#[mocha_native(class = crate::package::CORE_TRANSFORMER)]
pub fn on_mixin_plugin_load(ctx: &mut NativeContext, mixin_package: String) {
    ensure_early_config();
    let ns = detect_mixin_namespace(ctx);
    eprintln!(
        "[crema] MixinPlugin loaded package={mixin_package} active_namespace={}",
        ns.as_str()
    );
}

/// Dynamic Mixin gate for `IMixinConfigPlugin.shouldApplyMixin(target, mixin)`.
///
/// Enforces both version-namespace isolation (`mc26` vs `intermediary` vs
/// `mojmap121`) and per-module `CremaConfig` toggles.
#[mocha_native(class = crate::package::CORE_TRANSFORMER)]
pub fn should_apply_mixin(
    ctx: &mut NativeContext,
    _target_class: String,
    mixin_class: String,
) -> bool {
    ensure_early_config();
    if !CremaModule::DynamicMixin.is_enabled() {
        return false;
    }
    if let Some(required_ns) = namespace_for_mixin_class(&mixin_class) {
        let active_ns = detect_mixin_namespace(ctx);
        if active_ns != required_ns {
            return false;
        }
    }
    match module_for_mixin_class(&mixin_class) {
        Some(module) => module.is_enabled(),
        None => true,
    }
}

/// Returns `true` if `class_name` is targeted by any enabled optimization hook
/// in the currently active [`crate::versions::VersionProfile`].
#[mocha_native(class = crate::package::CORE_TRANSFORMER)]
pub fn is_target_class(class_name: String) -> bool {
    if !CremaModule::DynamicMixin.is_enabled() {
        return false;
    }
    versions::is_class_targeted(&class_name)
}

/// Runtime bytecode transformer bridge for `IClassTransformer` / `ClassFileTransformer`.
#[mocha_native(class = crate::package::CORE_TRANSFORMER)]
pub fn transform_class_bytes(
    class_name: String,
    class_bytes: Vec<u8>,
) -> Result<Vec<u8>, NativeError> {
    #[cfg(mocha_runtime)]
    {
        let _ = class_name;
        Ok(class_bytes)
    }
    #[cfg(not(mocha_runtime))]
    {
        if !CremaModule::DynamicMixin.is_enabled() {
            return Ok(class_bytes);
        }
        let hooks = collect_all_inject_hooks();
        if hooks.is_empty() && !versions::is_class_targeted(&class_name) {
            return Ok(class_bytes);
        }
        if hooks.is_empty() {
            return Ok(class_bytes);
        }
        apply_inject_hooks_to_bytes(&class_bytes, &hooks)
            .map(|updated| updated.unwrap_or(class_bytes))
            .map_err(NativeError::runtime)
    }
}
