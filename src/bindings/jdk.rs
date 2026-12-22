//! Standard JDK reflection & proxy bindings shared across loaders and UI.

use mocha_jvm::jni::JNIEnv;
use mocha_jvm::jni::objects::{JObject, JObjectArray, JValue};
use mocha_jvm::{Array, JvmObject, NativeError, mocha_bind};

/// `java.lang.String` methods used by scheduler bytecode.
#[mocha_bind("java/lang/String")]
pub trait JavaString {
    fn concat(&self, other: JavaString) -> JavaString;
}

/// `java.util.function.Function`.
#[mocha_bind(interface = "java/util/function/Function")]
pub trait JavaFunction {
    fn apply(&self, value: JvmObject) -> JvmObject;
}

/// `java.util.concurrent.Executor`.
#[mocha_bind(interface = "java/util/concurrent/Executor")]
pub trait JavaExecutor {
    fn execute(&self, command: crate::bindings::mc_scheduler::JRunnable);
}

/// `java.util.concurrent.CompletableFuture`.
#[mocha_bind("java/util/concurrent/CompletableFuture")]
pub trait JavaCompletableFuture {
    #[rename("supplyAsync")]
    fn supply_async(supplier: JavaSupplier, executor: JavaExecutor) -> JavaCompletableFuture;

    #[rename("thenCompose")]
    fn then_compose(&self, function: JavaFunction) -> JavaCompletableFuture;

    #[rename("whenComplete")]
    fn when_complete(&self, action: JavaBiConsumer) -> JavaCompletableFuture;

    #[rename("isDone")]
    fn is_done(&self) -> bool;

    fn join(&self) -> JvmObject;
}

/// `java.lang.ThreadLocal`.
#[mocha_bind("java/lang/ThreadLocal")]
pub trait JavaThreadLocal {
    #[ctor]
    fn new();

    fn get(&self) -> JvmObject;
    fn set(&self, value: JvmObject);
    fn remove(&self);
}

/// `java.util.concurrent.atomic.AtomicInteger`.
#[mocha_bind("java/util/concurrent/atomic/AtomicInteger")]
pub trait JavaAtomicInteger {
    #[rename("incrementAndGet")]
    fn increment_and_get(&self) -> i32;
}

/// `java.util.concurrent.Executors` static factories.
#[mocha_bind("java/util/concurrent/Executors")]
pub trait JavaExecutors {
    #[rename("newFixedThreadPool")]
    fn new_fixed_thread_pool(threads: i32, factory: JavaThreadFactory) -> JavaExecutorService;
}

/// `java.util.concurrent.ExecutorService`.
#[mocha_bind(interface = "java/util/concurrent/ExecutorService")]
pub trait JavaExecutorService {}

/// `java.util.concurrent.ThreadFactory`.
#[mocha_bind(interface = "java/util/concurrent/ThreadFactory")]
pub trait JavaThreadFactory {
    #[rename("newThread")]
    fn new_thread(&self, task: crate::bindings::mc_scheduler::JRunnable) -> JavaThread;
}

/// `java.lang.Thread`.
#[mocha_bind("java/lang/Thread")]
pub trait JavaThread {
    #[ctor]
    fn new(task: crate::bindings::mc_scheduler::JRunnable, name: JavaString);

    #[rename("setDaemon")]
    fn set_daemon(&self, daemon: bool);

    fn start(&self);
}

/// `java.lang.Runtime`.
#[mocha_bind("java/lang/Runtime")]
pub trait JavaRuntime {
    #[rename("getRuntime")]
    fn get_runtime() -> JavaRuntime;

    #[rename("availableProcessors")]
    fn available_processors(&self) -> i32;
}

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
    fn accept(&self, a: JvmObject, b: JvmObject);
}

#[mocha_bind(interface = "java/util/function/Predicate")]
pub trait JavaPredicate {
    fn test(&self, value: JvmObject) -> bool;
}

#[mocha_bind(interface = "java/util/function/Supplier")]
pub trait JavaSupplier {
    fn get(&self) -> JvmObject;
}

#[mocha_bind(interface = "java/util/Collection")]
pub trait JavaCollection {
    #[rename("toArray")]
    fn to_array(&self) -> Array<JvmObject>;
}

#[mocha_bind("java/lang/System")]
pub trait JavaSystem {
    #[rename("identityHashCode")]
    fn identity_hash_code(obj: JvmObject) -> i32;

    #[rename("currentTimeMillis")]
    fn current_time_millis() -> i64;
}

#[mocha_bind("java/util/BitSet")]
pub trait JavaBitSet {
    #[rename("toLongArray")]
    fn to_long_array(&self) -> Array<i64>;

    #[rename("valueOf")]
    fn value_of(words: Array<i64>) -> JavaBitSet;

    fn clear(&self);
    fn set(&self, bit: i32);
    fn or(&self, other: JavaBitSet);
}

#[mocha_bind("java/util/Optional")]
pub trait JavaOptional {
    #[rename("isPresent")]
    fn is_present(&self) -> bool;

    fn get(&self) -> JvmObject;
}

#[mocha_bind(interface = "java/util/List")]
pub trait JavaUtilList {
    fn size(&self) -> i32;
    fn get(&self, index: i32) -> JvmObject;
    fn set(&self, index: i32, elem: JvmObject) -> JvmObject;
    fn add(&self, item: JvmObject) -> bool;
    fn remove(&self, index: i32) -> JvmObject;
    #[rename("remove")]
    fn remove_item(&self, item: JvmObject) -> bool;
    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
    fn clear(&self);
    #[rename("contains")]
    fn contains_item(&self, item: JvmObject) -> bool;
    #[rename("toArray")]
    fn to_array(&self) -> Array<JvmObject>;
}

#[mocha_bind("java/util/Collections")]
pub trait JavaCollections {
    // `nCopies` is declared as returning `List`, not `Collection`.
    #[rename("nCopies")]
    fn n_copies(count: i32, element: JvmObject) -> JavaUtilList;

    #[rename("emptyList")]
    fn empty_list() -> JavaUtilList;
}

#[mocha_bind("java/util/Arrays")]
pub trait JavaArrays {
    #[rename("copyOf")]
    fn copy_of_objects(array: Array<JvmObject>, new_length: i32) -> Array<JvmObject>;
}

/// `java.util.ArrayList`.
#[mocha_bind("java/util/ArrayList")]
pub trait JavaArrayList {
    #[ctor]
    fn new();

    fn size(&self) -> i32;
    fn get(&self, index: i32) -> JvmObject;
    fn set(&self, index: i32, elem: JvmObject) -> JvmObject;
    fn add(&self, item: JvmObject) -> bool;
    fn remove(&self, index: i32) -> JvmObject;
    #[rename("remove")]
    fn remove_item(&self, item: JvmObject) -> bool;
    fn clear(&self);

    #[rename("contains")]
    fn contains_item(&self, item: JvmObject) -> bool;
}

#[mocha_bind("java/util/IdentityHashMap")]
pub trait JavaIdentityHashMap {
    #[ctor]
    fn new();

    fn get(&self, key: JvmObject) -> JvmObject;
    fn put(&self, key: JvmObject, value: JvmObject) -> JvmObject;
    fn remove(&self, key: JvmObject) -> JvmObject;
    #[rename("containsKey")]
    fn contains_key(&self, key: JvmObject) -> bool;
    fn clear(&self);
    fn size(&self) -> i32;
}

#[mocha_bind("java/util/HashMap")]
pub trait JavaHashMap {
    fn get(&self, key: JvmObject) -> JvmObject;
    fn put(&self, key: JvmObject, value: JvmObject) -> JvmObject;
    fn remove(&self, key: JvmObject) -> JvmObject;
    fn clear(&self);
}

#[mocha_bind("java/util/concurrent/ConcurrentHashMap")]
pub trait JavaConcurrentHashMap {
    fn get(&self, key: JvmObject) -> JvmObject;
    fn put(&self, key: JvmObject, value: JvmObject) -> JvmObject;
    #[rename("putIfAbsent")]
    fn put_if_absent(&self, key: JvmObject, value: JvmObject) -> JvmObject;
    fn remove(&self, key: JvmObject) -> JvmObject;
    fn clear(&self);
    fn size(&self) -> i32;
}

#[mocha_bind("java/util/concurrent/PriorityBlockingQueue")]
pub trait JavaPriorityBlockingQueue {
    fn offer(&self, item: JvmObject) -> bool;
    fn take(&self) -> JvmObject;
    #[rename("poll")]
    fn poll_item(&self) -> JvmObject;
    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
    fn clear(&self);
    fn size(&self) -> i32;
}

#[mocha_bind("java/util/concurrent/locks/ReentrantLock")]
pub trait JavaReentrantLock {
    #[ctor]
    fn new();

    fn lock(&self);
    fn unlock(&self);

    #[rename("tryLock")]
    fn try_lock(&self) -> bool;

    #[rename("newCondition")]
    fn new_condition(&self) -> JavaCondition;
}

/// `java.util.concurrent.ConcurrentLinkedQueue`.
#[mocha_bind("java/util/concurrent/ConcurrentLinkedQueue")]
pub trait JavaConcurrentLinkedQueue {
    #[ctor]
    fn new();

    fn offer(&self, item: JvmObject) -> bool;
    fn poll(&self) -> JvmObject;
    #[rename("isEmpty")]
    fn is_empty(&self) -> bool;
}

#[mocha_bind(interface = "java/util/concurrent/locks/Condition")]
pub trait JavaCondition {
    #[rename("await")]
    fn await_condition(&self);
    fn signal(&self);

    #[rename("signalAll")]
    fn signal_all(&self);
}

#[mocha_bind("java/lang/Long")]
pub trait JavaLong {
    #[rename("valueOf")]
    fn value_of(value: i64) -> JavaLong;

    #[rename("longValue")]
    fn long_value(&self) -> i64;
}

#[mocha_bind("java/lang/Integer")]
pub trait JavaInteger {
    #[rename("valueOf")]
    fn value_of(val: i32) -> JavaInteger;

    #[rename("intValue")]
    fn int_value(&self) -> i32;

    #[rename("toString")]
    fn to_string(value: i32) -> JavaString;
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

    fn abs(x: i32) -> i32;

    fn min(x: i32, y: i32) -> i32;
    fn max(x: i32, y: i32) -> i32;
}

#[mocha_bind("java/lang/Double")]
pub trait JavaDouble {
    #[rename("doubleToRawLongBits")]
    fn double_to_raw_long_bits(value: f64) -> i64;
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
