//! Cross-loader in-game Mod Config Screen proxy bridge.
//!
//! Connects Fabric Mod Menu and NeoForge's Mods screen to Crema's native
//! in-game Minecraft `Screen` via `crate::bindings::jdk` proxies.

use mocha_jvm::jni::objects::JValue;
use mocha_jvm::{JvmObject, NativeContext, NativeError, mocha_class, mocha_native};

use crate::bindings::jdk;
mocha_jvm::if_pack! {
    use mocha_jvm::Object;
    use crate::bindings::jdk::{JInvocationHandler, JMethod};
}
use crate::bindings::loaders::{
    MODMENU_FACTORY_CLASS, ModMenuFactoryObj, NEOFORGE_CONFIG_FACTORY_CLASS,
};

const PROXY_HANDLER_CLASS: &str = crate::package::CONFIG_PROXY_HANDLER;

#[mocha_class(crate::package::CONFIG_PROXY_HANDLER, implements = [JInvocationHandler])]
pub mod config_proxy_handler {
    pub fn new() {}

    pub fn invoke(
        &self,
        _proxy: super::Object,
        method: super::JMethod,
        args: mocha_jvm::Array<super::Object>,
    ) -> super::Object {
        super::handle_proxy_invoke(method, args)
    }
}

#[mocha_native(class = crate::package::CONFIG_UI)]
pub fn handle_proxy_invoke(
    ctx: &mut NativeContext,
    method: JvmObject,
    args: JvmObject,
) -> Result<JvmObject, NativeError> {
    let mut env = ctx.env()?;
    if let Some(res) =
        jdk::try_handle_object_method(&mut env, &method, "CremaUniversalConfigFactory", 0x4352_454D)?
    {
        return Ok(res);
    }

    let parent_screen = jdk::get_arg_element(&mut env, &args, 0, true)?;
    if let Some(screen) =
        crate::config_screen::try_create_in_game_screen(&mut env, &parent_screen)
    {
        return Ok(unsafe { JvmObject::from_raw(screen.into_raw()) });
    }
    Ok(unsafe { JvmObject::from_raw(parent_screen.into_raw()) })
}

#[mocha_native(class = crate::package::CONFIG_UI)]
pub fn create_modmenu_factory(ctx: &mut NativeContext) -> Result<ModMenuFactoryObj, NativeError> {
    let mut env = ctx.env()?;
    let proxy = jdk::new_proxy_instance(&mut env, MODMENU_FACTORY_CLASS, PROXY_HANDLER_CLASS)?;
    Ok(ModMenuFactoryObj(unsafe {
        JvmObject::from_raw(proxy.into_raw())
    }))
}

pub fn try_register_loader_config_screen(ctx: &mut NativeContext, loader: &str) {
    if loader != "neoforge" {
        return;
    }
    let Ok(mut env) = ctx.env() else {
        return;
    };
    if let Err(err) = register_neoforge_screen(&mut env) {
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        eprintln!("[crema] config screen hook skipped on {loader}: {}", err.message());
    }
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
