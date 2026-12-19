//! Version profile for Minecraft 26.3.

use super::{DensityLayout, McVersion, VersionProfile};

pub struct Profile26_3;

impl VersionProfile for Profile26_3 {
    fn id(&self) -> &'static str {
        "26.3"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major == 26 && version.minor == 3
    }

    fn density_layout(&self) -> DensityLayout {
        DensityLayout::Zxy
    }
}
