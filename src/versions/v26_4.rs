//! Version profile for Minecraft 26.4.

use super::{McVersion, VersionProfile};

pub struct Profile26_4;

impl VersionProfile for Profile26_4 {
    fn id(&self) -> &'static str {
        "26.4"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major == 26 && version.minor == 4
    }
}
