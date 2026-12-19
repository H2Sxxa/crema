//! Version profile for Minecraft 26.4.

use super::{BiomeResolverAbi, ClimateDistanceMetric, DensityLayout, McVersion, VersionProfile};

pub struct Profile26_4;

impl VersionProfile for Profile26_4 {
    fn id(&self) -> &'static str {
        "26.4"
    }

    fn matches(&self, version: &McVersion) -> bool {
        version.major == 26 && version.minor == 4
    }

    fn density_layout(&self) -> DensityLayout {
        DensityLayout::Xzy
    }

    fn climate_distance_metric(&self) -> ClimateDistanceMetric {
        ClimateDistanceMetric::Mc264
    }

    fn biome_resolver_abi(&self) -> BiomeResolverAbi {
        BiomeResolverAbi::Mc264
    }
}
