//! Centralized JVM, mod-loader, Mixin, and Minecraft type bindings.
//!
//! All external JVM class/interface declarations (`#[mocha_bind]`,
//! `#[mocha_annotation]`) and typed JNI wrappers live here so feature modules
//! stay focused on logic without duplicating raw JNI descriptors.

pub mod jdk;
pub mod loaders;
pub mod mc;
pub mod mc_gui;
pub mod mc_scheduler;
pub mod mc_surface;
pub mod mc_worldgen;
pub mod mixin;

/// Host-side type-check support for handle casts inside `#[mocha_class_impl]`.
/// Mocha's bytecode translator recognizes `.cast::<T>()` and `.is_instance::<T>()`
/// syntactically and emits `checkcast` / `instanceof`; typed Minecraft bindings
/// need this blanket shim so the generated Rust shadow still compiles.
pub trait TypedHandleExt {
    fn cast<T>(self) -> T;
    fn is_instance<T>(&self) -> bool;
}

impl<H> TypedHandleExt for H {
    fn cast<T>(self) -> T {
        unreachable!("handle casts are translated to JVM bytecode")
    }

    fn is_instance<T>(&self) -> bool {
        unreachable!("handle checks are translated to JVM bytecode")
    }
}
