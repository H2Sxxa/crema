//! Loader-isolated JVM entrypoints.
//!
//! Each mod loader gets its own dedicated class so that loader-specific
//! interfaces/annotations (`ModInitializer`, NeoForge `@Mod`, Forge `@Mod`)
//! are never resolved by other loaders at runtime.

use mocha_jvm::mocha_class;

#[mocha_class(crate::package::FABRIC_MOD, implements = [FabricModInitializer])]
pub mod fabric_mod {
    use crate::bindings::loaders::FabricModInitializer;

    pub fn new() {}

    #[rename("onInitialize")]
    pub fn on_initialize(&self) {
        crate::on_loader_init("fabric");
    }
}

/// Optional Fabric / Quilt Mod Menu entrypoint (loaded only when Mod Menu is present).
#[mocha_class(crate::package::FABRIC_MODMENU, implements = [FabricModMenuApi])]
pub mod fabric_modmenu {
    use crate::bindings::loaders::{FabricConfigScreenFactory, FabricModMenuApi};

    pub fn new() {}

    #[rename("getModConfigScreenFactory")]
    pub fn get_mod_config_screen_factory(&self) -> FabricConfigScreenFactory {
        crate::config_ui::create_modmenu_factory()
    }
}

#[mocha_class(crate::package::NEOFORGE_MOD)]
#[annotate(NeoForgeMod(crate::package::MOD_ID))]
pub mod neoforge_mod {
    use crate::bindings::loaders::NeoForgeMod;

    pub fn new() {
        crate::on_loader_init("neoforge");
    }
}

#[mocha_class(crate::package::FORGE_MOD)]
#[annotate(ForgeMod(crate::package::MOD_ID))]
pub mod forge_mod {
    use crate::bindings::loaders::ForgeMod;

    pub fn new() {
        crate::on_loader_init("forge");
    }
}
