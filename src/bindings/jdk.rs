//! Standard JDK reflection & proxy bindings shared across loaders and UI.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JClass, JObject, JObjectArray, JString, JValue};
use mocha_jvm::{JvmObject, NativeError, mocha_java};

#[mocha_java(interface = "java/lang/reflect/InvocationHandler")]
pub trait JInvocationHandler {}

#[mocha_java("java/lang/reflect/Method")]
pub trait JMethod {}

#[mocha_java("java/io/ByteArrayOutputStream")]
pub trait JavaByteArrayOutputStream {}

/// Creates a `java.lang.reflect.Proxy` implementing `interface_binary_name`
/// (e.g. `"com.terraformersmc.modmenu.api.ConfigScreenFactory"`) backed by a
/// zero-arg `InvocationHandler` class (`handler_internal_name`).
pub fn new_proxy_instance<'local>(
    env: &mut JNIEnv<'local>,
    interface_binary_name: &str,
    handler_internal_name: &str,
) -> Result<JObject<'local>, NativeError> {
    let iface_name = env.new_string(interface_binary_name)?;
    let iface_cls = env
        .call_static_method(
            "java/lang/Class",
            "forName",
            "(Ljava/lang/String;)Ljava/lang/Class;",
            &[JValue::Object(&iface_name)],
        )?
        .l()?;
    let class_loader = env
        .call_method(
            &iface_cls,
            "getClassLoader",
            "()Ljava/lang/ClassLoader;",
            &[],
        )?
        .l()?;
    let class_cls: JClass<'_> = env.find_class("java/lang/Class")?;
    let iface_array = env.new_object_array(1, class_cls, &iface_cls)?;
    let handler = env.new_object(handler_internal_name, "()V", &[])?;

    let proxy = env
        .call_static_method(
            "java/lang/reflect/Proxy",
            "newProxyInstance",
            "(Ljava/lang/ClassLoader;[Ljava/lang/Class;Ljava/lang/reflect/InvocationHandler;)Ljava/lang/Object;",
            &[
                JValue::Object(&class_loader),
                JValue::Object(&iface_array),
                JValue::Object(&handler),
            ],
        )?
        .l()?;
    Ok(proxy)
}

/// Handles standard `java.lang.Object` methods (`toString`, `hashCode`, `equals`)
/// inside a `java.lang.reflect.InvocationHandler`, returning `Some(result)` if handled.
pub fn try_handle_object_method(
    env: &mut JNIEnv<'_>,
    method: &JvmObject,
    to_string_label: &str,
    hash_code: i32,
) -> Result<Option<JvmObject>, NativeError> {
    let name: String = method.with_jobject(|m| {
        let name_obj = env
            .call_method(m, "getName", "()Ljava/lang/String;", &[])?
            .l()?;
        let s: String = env.get_string(&JString::from(name_obj))?.into();
        Ok::<_, NativeError>(s)
    })?;

    match name.as_str() {
        "toString" => {
            let s = env.new_string(to_string_label)?;
            Ok(Some(unsafe { JvmObject::from_raw(s.into_raw()) }))
        }
        "hashCode" => {
            let boxed = env
                .call_static_method(
                    "java/lang/Integer",
                    "valueOf",
                    "(I)Ljava/lang/Integer;",
                    &[JValue::Int(hash_code)],
                )?
                .l()?;
            Ok(Some(unsafe { JvmObject::from_raw(boxed.into_raw()) }))
        }
        "equals" => {
            let boxed = env
                .call_static_method(
                    "java/lang/Boolean",
                    "valueOf",
                    "(Z)Ljava/lang/Boolean;",
                    &[JValue::Bool(0)],
                )?
                .l()?;
            Ok(Some(unsafe { JvmObject::from_raw(boxed.into_raw()) }))
        }
        _ => Ok(None),
    }
}

/// Extracts element `index` (or last element when `from_end` is true) from an `Object[]`.
pub fn get_arg_element<'local>(
    env: &mut JNIEnv<'local>,
    args: &JvmObject,
    index: usize,
    from_end: bool,
) -> Result<JObject<'local>, NativeError> {
    args.with_jobject(|arr_obj| {
        if arr_obj.is_null() {
            return Ok::<_, NativeError>(JObject::null());
        }
        let jarr = <&JObjectArray>::from(arr_obj);
        let len = env.get_array_length(jarr)? as usize;
        if len == 0 || index >= len {
            return Ok(JObject::null());
        }
        let target = if from_end { len - 1 - index } else { index };
        Ok(env.get_object_array_element(jarr, target as i32)?)
    })
}

/// Calls `System.identityHashCode(obj)`.
pub fn identity_hash_code(env: &mut JNIEnv<'_>, obj: &JObject<'_>) -> Result<i32, NativeError> {
    Ok(env
        .call_static_method(
            "java/lang/System",
            "identityHashCode",
            "(Ljava/lang/Object;)I",
            &[JValue::Object(obj)],
        )?
        .i()?)
}

/// Checks if a class exists on the current classpath, clearing any `ClassNotFoundException`.
pub fn class_exists(env: &mut JNIEnv<'_>, internal_name: &str) -> bool {
    if env.find_class(internal_name).is_ok() {
        return true;
    }
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
    false
}
