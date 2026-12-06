//! Mod loader interface, annotation, and JNI type bindings
//! (Fabric / Quilt, NeoForge, Forge).

use mocha_jvm::{JvmObject, JvmType, NativeContext, NativeError, mocha_annotation, mocha_bind};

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

/// Typed JNI wrapper whose JVM descriptor is `Lcom/terraformersmc/modmenu/api/ConfigScreenFactory;`
/// so `CremaModMenu.getModConfigScreenFactory()` passes strict JVM bytecode verification.
pub struct ModMenuFactoryObj(pub JvmObject);

unsafe impl JvmType for ModMenuFactoryObj {
    type Raw = mocha_jvm::jni::sys::jobject;
    const DESCRIPTOR: &'static str = "Lcom/terraformersmc/modmenu/api/ConfigScreenFactory;";
    const JAVA_VALUE_KIND: mocha_jvm::__private::JavaValueKind =
        mocha_jvm::__private::JavaValueKind::Object;

    unsafe fn from_jvm(ctx: &mut NativeContext, raw: Self::Raw) -> Result<Self, NativeError> {
        Ok(Self(unsafe { JvmObject::from_jvm(ctx, raw)? }))
    }

    fn into_jvm(self, ctx: &mut NativeContext) -> Result<Self::Raw, NativeError> {
        self.0.into_jvm(ctx)
    }
}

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
