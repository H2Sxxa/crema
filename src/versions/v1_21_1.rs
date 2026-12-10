//! Version profile for Minecraft 1.21.x (1.21.1 / 1.21.4).

use super::{McVersion, VersionProfile};

pub struct Profile1_21_1;

impl VersionProfile for Profile1_21_1 {
    fn id(&self) -> &'static str {
        "1.21.x"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major == 1 && version.minor == 21
    }
}
