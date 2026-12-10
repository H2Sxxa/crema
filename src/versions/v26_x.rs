//! Version profile for Minecraft 26.x+ (unobfuscated + Vulkan era).

use super::{McVersion, VersionProfile};

pub struct Profile26X;

impl VersionProfile for Profile26X {
    fn id(&self) -> &'static str {
        "26.x"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major >= 26
    }
}
