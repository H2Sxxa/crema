//! Cross-loader in-game Mod Config Screen proxy bridge.
//!
//! Connects Fabric Mod Menu and NeoForge's Mods screen to Crema's native
//! in-game Minecraft `Screen` via `crate::bindings::jdk` proxies.

use mocha_jvm::jni::objects::JValue;
use mocha_jvm::{
    Array, JvmObject, NativeContext, NativeError, mocha_class, mocha_class_impl, mocha_native,
};

use crate::bindings::jdk::{self, JInvocationHandler, JMethod, JavaSupplier};
use crate::bindings::loaders::{
    FabricConfigScreenFactory, MODMENU_FACTORY_CLASS, NEOFORGE_CONFIG_FACTORY_CLASS,
};
use crate::package::*;

const CONFIG_UI: &str = pkg!("config/CremaConfigUi");
const PROXY_HANDLER_CLASS: &str = pkg!("config/CremaConfigProxyHandler");
const FORGE_SUPPLIER_CLASS: &str = pkg!("config/CremaForgeConfigSupplier");
const FORGE_CONFIG_FACTORY_CLASS: &str =
    "net.minecraftforge.client.ConfigScreenHandler$ConfigScreenFactory";

#[mocha_class(PROXY_HANDLER_CLASS, implements = [JInvocationHandler])]
pub struct ConfigProxyHandler;

#[mocha_class_impl]
impl ConfigProxyHandler {
    pub fn new() -> Self {
        Self
    }

    pub fn invoke(&self, _proxy: JvmObject, method: JMethod, args: Array<JvmObject>) -> JvmObject {
        crate::config_ui::handle_proxy_invoke(method, args)
    }
}

#[mocha_class(FORGE_SUPPLIER_CLASS, implements = [JavaSupplier])]
#[derive(Clone, Copy)]
pub struct ForgeConfigSupplier {
    value: JvmObject,
}

#[mocha_class_impl]
impl ForgeConfigSupplier {
    pub fn new(value: JvmObject) -> Self {
        Self { value }
    }

    pub fn get(&self) -> JvmObject {
        self.value
    }
}

#[mocha_native(class = CONFIG_UI)]
pub fn handle_proxy_invoke(
    ctx: &mut NativeContext,
    method: JvmObject,
    args: JvmObject,
) -> Result<JvmObject, NativeError> {
    let mut env = ctx.env()?;
    if let Some(res) = jdk::try_handle_object_method(
        &mut env,
        &method,
        "CremaUniversalConfigFactory",
        0x4352_454D,
    )? {
        return Ok(res);
    }

    let parent_screen = jdk::get_arg_element(&mut env, &args, 0, true)?;
    if let Some(screen) = crate::config_screen::try_create_in_game_screen(&mut env, &parent_screen)
    {
        return Ok(JvmObject::from_local(screen));
    }
    Ok(JvmObject::from_local(parent_screen))
}

#[mocha_native(class = CONFIG_UI)]
pub fn create_modmenu_factory(
    ctx: &mut NativeContext,
) -> Result<FabricConfigScreenFactory, NativeError> {
    let mut env = ctx.env()?;
    let proxy = jdk::new_proxy_instance(&mut env, MODMENU_FACTORY_CLASS, PROXY_HANDLER_CLASS)?;
    Ok(FabricConfigScreenFactory::from_local(proxy))
}

pub fn try_register_loader_config_screen(ctx: &mut NativeContext, loader: &str) {
    if loader != "neoforge" && loader != "forge" {
        return;
    }
    let Ok(mut env) = ctx.env() else {
        return;
    };
    let res = match loader {
        "neoforge" => register_neoforge_screen(&mut env),
        "forge" => register_forge_screen(&mut env),
        _ => return,
    };
    if let Err(err) = res {
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        eprintln!(
            "[crema] config screen hook skipped on {loader}: {}",
            err.message()
        );
    }
}

fn register_forge_screen(env: &mut mocha_jvm::jni::JNIEnv<'_>) -> Result<(), NativeError> {
    let ctx_obj = env
        .call_static_method(
            "net/minecraftforge/fml/ModLoadingContext",
            "get",
            "()Lnet/minecraftforge/fml/ModLoadingContext;",
            &[],
        )?
        .l()?;
    let factory_name = env.new_string(FORGE_CONFIG_FACTORY_CLASS)?;
    let factory_cls = env
        .call_static_method(
            "java/lang/Class",
            "forName",
            "(Ljava/lang/String;)Ljava/lang/Class;",
            &[JValue::Object(&factory_name)],
        )?
        .l()?;
    let bi_fn = jdk::new_proxy_instance(env, "java.util.function.BiFunction", PROXY_HANDLER_CLASS)?;
    let factory = env.new_object(
        "net/minecraftforge/client/ConfigScreenHandler$ConfigScreenFactory",
        "(Ljava/util/function/BiFunction;)V",
        &[JValue::Object(&bi_fn)],
    )?;
    let supplier = env.new_object(
        FORGE_SUPPLIER_CLASS,
        "(Ljava/lang/Object;)V",
        &[JValue::Object(&factory)],
    )?;
    env.call_method(
        &ctx_obj,
        "registerExtensionPoint",
        "(Ljava/lang/Class;Ljava/util/function/Supplier;)V",
        &[JValue::Object(&factory_cls), JValue::Object(&supplier)],
    )?;
    eprintln!("[crema] registered Forge Mods-list Config screen");
    Ok(())
}

fn register_neoforge_screen(env: &mut mocha_jvm::jni::JNIEnv<'_>) -> Result<(), NativeError> {
    let ctx_obj = env
        .call_static_method(
            "net/neoforged/fml/ModLoadingContext",
            "get",
            "()Lnet/neoforged/fml/ModLoadingContext;",
            &[],
        )?
        .l()?;
    let container = env
        .call_method(
            &ctx_obj,
            "getActiveContainer",
            "()Lnet/neoforged/fml/ModContainer;",
            &[],
        )?
        .l()?;
    let factory_name = env.new_string(NEOFORGE_CONFIG_FACTORY_CLASS)?;
    let factory_cls = env
        .call_static_method(
            "java/lang/Class",
            "forName",
            "(Ljava/lang/String;)Ljava/lang/Class;",
            &[JValue::Object(&factory_name)],
        )?
        .l()?;
    let proxy = jdk::new_proxy_instance(env, NEOFORGE_CONFIG_FACTORY_CLASS, PROXY_HANDLER_CLASS)?;
    env.call_method(
        &container,
        "registerExtensionPoint",
        "(Ljava/lang/Class;Lnet/neoforged/fml/IExtensionPoint;)V",
        &[JValue::Object(&factory_cls), JValue::Object(&proxy)],
    )?;
    eprintln!("[crema] registered NeoForge Mods-list Config screen");
    Ok(())
}
