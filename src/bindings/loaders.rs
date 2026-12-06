//! Mod loader interface, annotation, and JNI type bindings
//! (Fabric / Quilt, NeoForge, Forge).

use mocha_jvm::{mocha_annotation, mocha_bind};

// ---------------------------------------------------------------------------
// Fabric / Quilt
// ---------------------------------------------------------------------------

#[mocha_bind(interface = "net/fabricmc/api/ModInitializer")]
pub trait FabricModInitializer {}

#[mocha_bind(interface = "com/terraformersmc/modmenu/api/ModMenuApi")]
pub trait FabricModMenuApi {}

#[mocha_bind(interface = "com/terraformersmc/modmenu/api/ConfigScreenFactory")]
pub trait FabricConfigScreenFactory {}

pub const MODMENU_FACTORY_CLASS: &str = "com.terraformersmc.modmenu.api.ConfigScreenFactory";

// ---------------------------------------------------------------------------
// NeoForge
// ---------------------------------------------------------------------------

#[mocha_annotation("net/neoforged/fml/common/Mod")]
pub struct NeoForgeMod(pub &'static str);

pub const NEOFORGE_CONFIG_FACTORY_CLASS: &str =
    "net.neoforged.neoforge.client.gui.IConfigScreenFactory";

// ---------------------------------------------------------------------------
// Forge
// ---------------------------------------------------------------------------

#[mocha_annotation("net/minecraftforge/fml/common/Mod")]
pub struct ForgeMod(pub &'static str);
