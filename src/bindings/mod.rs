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
