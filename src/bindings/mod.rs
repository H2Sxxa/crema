//! Centralized JVM, mod-loader, Mixin, and Minecraft type bindings.
//!
//! All external JVM class/interface declarations (`#[mocha_java]`,
//! `#[mocha_annotation]`) and typed JNI wrappers live here so feature modules
//! stay focused on logic without duplicating raw JNI descriptors.

pub mod jdk;
pub mod loaders;
pub mod mc;
pub mod mc_gui;
pub mod mixin;
