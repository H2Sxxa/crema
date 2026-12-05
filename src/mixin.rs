//! Dynamic Mixin & runtime bytecode weaving bridge powered by Mocha.
//!
//! Supports two complementary dynamic Mixin workflows using the same Rust code:
//! 1. **Standalone Universal JAR (no `-agentpath` required)**:
//!    - [`transform_class_bytes`] weaves registered `#[mocha_inject]` /
//!      `#[mocha_jvm_inject]` hooks on the fly via `mocha_jvm::apply_inject_hooks_to_bytes`
//!      (recomputing `StackMapTable` natively in Rust) from any `IClassTransformer`
//!      or `ClassFileTransformer`.
//!    - [`should_apply_mixin`] gates SpongePowered Mixin classes dynamically per
//!      [`CremaConfig`] module toggle so disabled modules never touch target bytecode.
//! 2. **Live JVMTI Attach / Startup Agent (`mocha-agent` + `plugins/mixin`)**:
//!    - The same `#[mocha_native]` / `#[mocha_shared]` / `#[mocha_jvm_inject]`
//!      items work unchanged with `mocha-plugin-sdk` for live hot-patching.

use mocha_jvm::{
    NativeError, apply_inject_hooks_to_bytes, collect_all_inject_hooks, mocha_native,
};

use crate::config::CremaModule;
use crate::versions;

/// Maps a Mixin class name (e.g. `dev.crema.mixin.lighting.ChunkLightMixin`)
/// to its controlling [`CremaModule`].
fn module_for_mixin_class(mixin_class: &str) -> Option<CremaModule> {
    let lower = mixin_class.to_ascii_lowercase();
    if lower.contains("noise") {
        Some(CremaModule::Noise)
    } else if lower.contains("light") {
        Some(CremaModule::Lighting)
    } else if lower.contains("collision") || lower.contains("entity") {
        Some(CremaModule::Collision)
    } else if lower.contains("compress") || lower.contains("zlib") {
        Some(CremaModule::Compression)
    } else if lower.contains("bitstorage") || lower.contains("palette") {
        Some(CremaModule::BitStorage)
    } else if lower.contains("mesh") || lower.contains("vulkan") || lower.contains("render") {
        Some(CremaModule::Meshing)
    } else {
        None
    }
}

/// Dynamic Mixin gate for `IMixinConfigPlugin.shouldApplyMixin(target, mixin)`.
///
/// Returns `false` if `master_enabled`, `dynamic_mixin_enabled`, or the specific
/// module owning `mixin_class` is disabled in `CremaConfig`.
#[mocha_native(class = "dev/crema/core/CremaTransformer")]
pub fn should_apply_mixin(_target_class: String, mixin_class: String) -> bool {
    if !CremaModule::DynamicMixin.is_enabled() {
        return false;
    }
    match module_for_mixin_class(&mixin_class) {
        Some(module) => module.is_enabled(),
        None => true,
    }
}

/// Returns `true` if `class_name` is targeted by any enabled optimization hook
/// in the currently active [`crate::versions::VersionProfile`].
#[mocha_native(class = "dev/crema/core/CremaTransformer")]
pub fn is_target_class(class_name: String) -> bool {
    if !CremaModule::DynamicMixin.is_enabled() {
        return false;
    }
    versions::is_class_targeted(&class_name)
}

/// Runtime bytecode transformer bridge for `IClassTransformer` / `ClassFileTransformer`.
///
/// Fast-paths untouched classes outside the active version profile, and applies
/// registered Mocha `#[mocha_inject]` / `#[mocha_jvm_inject]` hooks when
/// `dynamic_mixin_enabled` is true.
#[mocha_native(class = "dev/crema/core/CremaTransformer")]
pub fn transform_class_bytes(
    class_name: String,
    class_bytes: Vec<u8>,
) -> Result<Vec<u8>, NativeError> {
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
