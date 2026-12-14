//! Standard JDK reflection & proxy bindings shared across loaders and UI.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JObject, JObjectArray, JValue};
use mocha_jvm::{JvmObject, NativeError, mocha_bind};

#[mocha_bind("java/lang/Class")]
pub trait JavaClass {
    #[rename("getName")]
    fn get_name(&self) -> String;
}

#[mocha_bind("java/lang/Object")]
pub trait JavaObject {
    #[rename("getClass")]
    fn get_class(&self) -> JavaClass;
}

#[mocha_bind(interface = "java/lang/reflect/InvocationHandler")]
pub trait JInvocationHandler {}

#[mocha_bind("java/lang/reflect/Method")]
pub trait JMethod {
    #[rename("getName")]
    fn get_name(&self) -> String;
}

#[mocha_bind("java/io/InputStream")]
pub trait JavaInputStream {
    #[rename("readAllBytes")]
    fn read_all_bytes(&self) -> Array<i8>;

    fn close(&self);
}

#[mocha_bind("java/io/OutputStream")]
pub trait JavaOutputStream {
    fn write(&self, bytes: Array<i8>);

    fn close(&self);
}

#[mocha_bind("java/io/ByteArrayOutputStream")]
pub trait JavaByteArrayOutputStream {
    #[field("buf")]
    fn buf(&self) -> Array<i8>;

    #[field("count")]
    fn count(&self) -> i32;
}

#[mocha_bind(interface = "java/util/function/BiConsumer")]
pub trait JavaBiConsumer {
    fn accept(&self, a: Object, b: Object);
}

#[mocha_bind(interface = "java/util/function/Predicate")]
pub trait JavaPredicate {
    fn test(&self, value: Object) -> bool;
}

#[mocha_bind(interface = "java/util/function/Supplier")]
pub trait JavaSupplier {}

#[mocha_bind(interface = "java/util/Collection")]
pub trait JavaCollection {
    #[rename("toArray")]
    fn to_array(&self) -> Array<Object>;
}

#[mocha_bind("java/lang/System")]
pub trait JavaSystem {
    #[rename("identityHashCode")]
    fn identity_hash_code(obj: Object) -> i32;

    #[rename("currentTimeMillis")]
    fn current_time_millis() -> i64;
}

#[mocha_bind("java/util/BitSet")]
pub trait JavaBitSet {
    #[rename("toLongArray")]
    fn to_long_array(&self) -> Array<i64>;

    #[rename("valueOf")]
    fn value_of(words: Array<i64>) -> JavaBitSet;

    fn or(&self, other: JavaBitSet);
}

#[mocha_bind(interface = "java/util/List")]
pub trait JavaUtilList {
    fn size(&self) -> i32;
    fn get(&self, index: i32) -> Object;
}

#[mocha_bind("java/lang/Integer")]
pub trait JavaInteger {
    #[rename("valueOf")]
    fn value_of(val: i32) -> JavaInteger;

    #[rename("intValue")]
    fn int_value(&self) -> i32;
}

#[mocha_bind(interface = "java/util/Map")]
pub trait JavaMap {
    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
}

#[mocha_bind("java/lang/Boolean")]
pub trait JavaBoolean {
    #[rename("valueOf")]
    fn value_of(val: bool) -> JavaBoolean;
}

#[mocha_bind("java/lang/Math")]
pub trait JavaMath {
    #[rename("floorDiv")]
    fn floor_div(x: i32, y: i32) -> i32;

    #[rename("floorMod")]
    fn floor_mod(x: i32, y: i32) -> i32;
}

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
    let class_cls = JavaClass::jclass(env)?;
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
    let name = method.with_jobject(|m| JMethod::get_name(env, m))?;

    match name.as_str() {
        "toString" => {
            let s = env.new_string(to_string_label)?;
            Ok(Some(JvmObject::from_local(s.into())))
        }
        "hashCode" => {
            let boxed = JavaInteger::value_of(env, hash_code)?;
            Ok(Some(JvmObject::from_local(boxed)))
        }
        "equals" => {
            let boxed = JavaBoolean::value_of(env, false)?;
            Ok(Some(JvmObject::from_local(boxed)))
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
    JavaSystem::identity_hash_code(env, obj)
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
