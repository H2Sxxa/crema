//! Loader-isolated JVM entrypoints.
//!
//! Each mod loader gets its own dedicated class so that loader-specific
//! interfaces/annotations (`ModInitializer`, NeoForge `@Mod`, Forge `@Mod`)
//! are never resolved by other loaders at runtime.

use mocha_jvm::mocha_jvm_class;

use crate::bindings::loaders::{
    FabricConfigScreenFactory, FabricModInitializer, FabricModMenuApi, ForgeMod, NeoForgeMod,
};

#[mocha_jvm_class(crate::package::FABRIC_MOD, implements = [FabricModInitializer])]
pub mod fabric_mod {
    pub fn new() {}

    #[allow(non_snake_case)]
    pub fn onInitialize(&self) {
        crate::on_loader_init("fabric");
    }
}

/// Optional Fabric / Quilt Mod Menu entrypoint (loaded only when Mod Menu is present).
#[mocha_jvm_class(crate::package::FABRIC_MODMENU, implements = [FabricModMenuApi])]
pub mod fabric_modmenu {
    pub fn new() {}

    #[allow(non_snake_case)]
    pub fn getModConfigScreenFactory(&self) -> super::FabricConfigScreenFactory {
        crate::config_ui::create_modmenu_factory()
    }
}

#[mocha_jvm_class(crate::package::NEOFORGE_MOD)]
#[jvm(NeoForgeMod(crate::package::MOD_ID))]
pub mod neoforge_mod {
    pub fn new() {
        crate::on_loader_init("neoforge");
    }
}

#[mocha_jvm_class(crate::package::FORGE_MOD)]
#[jvm(ForgeMod(crate::package::MOD_ID))]
pub mod forge_mod {
    pub fn new() {
        crate::on_loader_init("forge");
    }
}
