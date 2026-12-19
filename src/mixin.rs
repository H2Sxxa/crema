//! Version-aware `IMixinConfigPlugin` and runtime bytecode transformer bridge.
//!
//! `io.github.h2sxxa.crema.core.CremaMixinPlugin` gates every Mixin by both:
//! 1. **Version flavor** (detected via `ClassLoader.getResource`, never
//!    loading Minecraft classes prematurely during Mixin preparation).
//! 2. **Module toggle** in [`CremaConfig`] (loads `config/crema.toml` early so
//!    disabled modules are never woven into target classes).

use std::sync::OnceLock;

use mocha_jvm::jni::objects::JValue;
use mocha_jvm::{NativeContext, NativeError, mocha_class, mocha_class_impl, mocha_native};

use crate::bindings::mixin::{AsmClassNode, IMixinConfigPlugin, IMixinInfo, JavaList, JavaSet};
use crate::config::{
    CremaConfig, capture_scheduler_boot_state, default_config_path, load_or_create_config,
    scheduler_boot_enabled,
};
use crate::package::*;
use crate::versions;

const CORE_TRANSFORMER: &str = pkg!("core/CremaTransformer");

/// Runtime Minecraft flavor selected without loading any Minecraft classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixinFlavor {
    Mc263,
    Mc264,
    Unknown,
}

impl MixinFlavor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mc263 => "26.3",
            Self::Mc264 => "26.4",
            Self::Unknown => "unknown",
        }
    }
}

static MIXIN_FLAVOR: OnceLock<MixinFlavor> = OnceLock::new();
static EARLY_CONFIG_LOADED: OnceLock<()> = OnceLock::new();

fn ensure_early_config() {
    EARLY_CONFIG_LOADED.get_or_init(|| {
        load_or_create_config(&default_config_path());
        capture_scheduler_boot_state();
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

fn detect_mixin_flavor(ctx: &mut NativeContext) -> MixinFlavor {
    *MIXIN_FLAVOR.get_or_init(|| {
        // Allow explicit env override for testing (`CREMA_MC_VERSION=26.3`).
        if let Ok(env_ver) = std::env::var("CREMA_MC_VERSION") {
            if let Some(parsed) = versions::McVersion::parse(&env_ver) {
                if parsed.major == 26 && parsed.minor == 3 {
                    return MixinFlavor::Mc263;
                }
                if parsed.major == 26 && parsed.minor == 4 {
                    return MixinFlavor::Mc264;
                }
                return MixinFlavor::Unknown;
            }
        }
        if classpath_resource_exists(
            ctx,
            "net/minecraft/world/level/levelgen/densityfunction/op/upscale/Upscaler.class",
        ) {
            MixinFlavor::Mc264
        } else if classpath_resource_exists(
            ctx,
            "net/minecraft/world/level/levelgen/densityfunction/op/InterpolatedFunction$Sampler.class",
        ) {
            MixinFlavor::Mc263
        } else {
            MixinFlavor::Unknown
        }
    })
}

/// Mixins whose 26.3 targets were removed or replaced in 26.4. They stay in the
/// shared `mc26` namespace so 26.3 keeps its full weave, but are skipped on
/// 26.4 until a dedicated replacement is available.
const MC264_DISABLED_MC26_MIXINS: &[&str] = &[
    ".AquiferFillMixin",
    ".BiomeManagerMixin",
    ".CarverMixin",
    ".InterpolatedSamplerMixin",
    ".MaterialSystemColumnMixin",
    ".MaterialSystemMixin",
    ".MultiNoiseBiomeSourceMixin",
    ".WorldGenRegionMixin",
];

fn mixin_allowed_on_flavor(mixin_class: &str, flavor: MixinFlavor) -> bool {
    let shared = mixin_class.contains(".mc26.");
    let mc264 = mixin_class.contains(".mc264.");
    match flavor {
        MixinFlavor::Mc263 => shared,
        MixinFlavor::Mc264 => {
            mc264
                || (shared
                    && !MC264_DISABLED_MC26_MIXINS
                        .iter()
                        .any(|suffix| mixin_class.ends_with(suffix)))
        }
        MixinFlavor::Unknown => false,
    }
}

// ---------------------------------------------------------------------------
// Declarative `IMixinConfigPlugin` (`io.github.h2sxxa.crema.core.CremaMixinPlugin`)
// ---------------------------------------------------------------------------

#[mocha_class(pkg!("core/CremaMixinPlugin"), implements = [IMixinConfigPlugin])]
pub struct CremaMixinPlugin;

#[mocha_class_impl]
impl CremaMixinPlugin {
    pub fn new() -> Self {
        Self
    }

    #[rename("onLoad")]
    pub fn on_load(&self, mixin_package: String) {
        crate::mixin::on_mixin_plugin_load(mixin_package);
    }

    #[rename("getRefMapperConfig")]
    pub fn get_ref_mapper_config(&self) -> String {
        crate::mixin::null_string()
    }

    #[rename("shouldApplyMixin")]
    pub fn should_apply_mixin(&self, target_class: String, mixin_class: String) -> bool {
        crate::mixin::should_apply_mixin(target_class, mixin_class)
    }

    #[rename("acceptTargets")]
    pub fn accept_targets(&self, _my_targets: JavaSet, _other_targets: JavaSet) {}

    #[rename("getMixins")]
    pub fn get_mixins(&self) -> JavaList {
        crate::mixin::null_list()
    }

    #[rename("preApply")]
    pub fn pre_apply(
        &self,
        _target_class_name: String,
        _target_class: AsmClassNode,
        _mixin_class_name: String,
        _mixin_info: IMixinInfo,
    ) {
    }

    #[rename("postApply")]
    pub fn post_apply(
        &self,
        _target_class_name: String,
        _target_class: AsmClassNode,
        _mixin_class_name: String,
        _mixin_info: IMixinInfo,
    ) {
    }
}

#[mocha_native(class = CORE_TRANSFORMER)]
pub fn null_string() -> Option<String> {
    None
}

#[mocha_native(class = CORE_TRANSFORMER)]
pub fn null_list() -> crate::bindings::jdk::JavaUtilList {
    crate::bindings::jdk::JavaUtilList::null()
}

#[mocha_native(class = CORE_TRANSFORMER)]
pub fn on_mixin_plugin_load(ctx: &mut NativeContext, mixin_package: String) {
    ensure_early_config();
    let flavor = detect_mixin_flavor(ctx);
    eprintln!(
        "[crema] MixinPlugin loaded package={mixin_package} active_version={}",
        flavor.as_str()
    );
}

/// Dynamic Mixin gate for `IMixinConfigPlugin.shouldApplyMixin(target, mixin)`.
///
/// Enforces the supported Minecraft flavor gate and the `dynamic_mixin_enabled` master
/// weaving toggle. Individual module toggles
/// (including `master_enabled`) are NOT gated at classload time because every woven
/// Mixin checks `CremaConfig::master_enabled() && CremaConfig::<mod>_enabled()` in
/// ~1 ns zero-JNI off-heap bytecode, allowing live OFF → ON toggling without restart.
#[mocha_native(class = CORE_TRANSFORMER)]
pub fn should_apply_mixin(
    ctx: &mut NativeContext,
    _target_class: String,
    mixin_class: String,
) -> bool {
    ensure_early_config();
    if !CremaConfig::dynamic_mixin_enabled() {
        return false;
    }
    let flavor = detect_mixin_flavor(ctx);
    if !mixin_allowed_on_flavor(&mixin_class, flavor) {
        return false;
    }
    if mixin_class.contains(".Scheduler") && !scheduler_boot_enabled() {
        return false;
    }
    true
}
