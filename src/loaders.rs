//! Loader-isolated JVM entrypoints.
//!
//! Each mod loader gets its own dedicated class so that loader-specific
//! interfaces/annotations (`ModInitializer`, NeoForge `@Mod`, Forge `@Mod`)
//! are never resolved by other loaders at runtime.

use mocha_jvm::{mocha_class, mocha_class_impl};

use crate::bindings::loaders::{
    FabricConfigScreenFactory, FabricModInitializer, FabricModMenuApi, ForgeMod, NeoForgeMod,
};
use crate::package::*;

#[mocha_class(pkg!("fabric/CremaFabricMod"), implements = [FabricModInitializer])]
pub struct FabricMod;

#[mocha_class_impl]
impl FabricMod {
    pub fn new() -> Self {
        Self
    }

    #[rename("onInitialize")]
    pub fn on_initialize(&self) {
        crate::on_loader_init("fabric");
    }
}

/// Optional Fabric / Quilt Mod Menu entrypoint (loaded only when Mod Menu is present).
#[mocha_class(pkg!("fabric/CremaModMenu"), implements = [FabricModMenuApi])]
pub struct CremaModMenu;

#[mocha_class_impl]
impl CremaModMenu {
    pub fn new() -> Self {
        Self
    }

    #[rename("getModConfigScreenFactory")]
    pub fn get_mod_config_screen_factory(&self) -> FabricConfigScreenFactory {
        crate::config_ui::create_modmenu_factory()
    }
}

#[mocha_class(pkg!("neoforge/CremaNeoForgeMod"))]
#[annotate(NeoForgeMod(crate::package::MOD_ID))]
pub struct CremaNeoForgeMod;

#[mocha_class_impl]
impl CremaNeoForgeMod {
    pub fn new() -> Self {
        crate::on_loader_init("neoforge");
        Self
    }
}

#[mocha_class(pkg!("forge/CremaForgeMod"))]
#[annotate(ForgeMod(crate::package::MOD_ID))]
pub struct CremaForgeMod;

#[mocha_class_impl]
impl CremaForgeMod {
    pub fn new() -> Self {
        crate::on_loader_init("forge");
        Self
    }
}
