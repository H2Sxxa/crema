//! Version profile for Minecraft 1.20.x (1.20.1 LTS).

use super::{McVersion, VersionProfile};

pub struct Profile1_20_1;

impl VersionProfile for Profile1_20_1 {
    fn id(&self) -> &'static str {
        "1.20.x"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major == 1 && version.minor == 20
    }
}
