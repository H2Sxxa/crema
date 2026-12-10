//! Global JVM package information and `pkg!` helpers for Crema.
//!
//! Define class names next to their `#[mocha_class]` / `#[mocha_native]` usage
//! with `pkg!`.
//!
//! To relocate the entire mod's JVM package (for example, `io/github/h2sxxa/crema` -> `io/github/example/crema`),
//! change the single string literal in `root!()` below.
//!
//! If you rename the root package, also update:
//! - `resources/fabric.mod.json`
//! - `resources/crema.intermediary.mixins.json`
//! - `resources/crema.mojmap121.mixins.json`
//! - `resources/crema.mc26.mixins.json`
//! - hard-coded `mocha_bind` class names and `bench/*.java` imports

macro_rules! root {
    () => {
        "io/github/h2sxxa/crema"
    };
}

macro_rules! pkg {
    ($sub:literal) => {
        concat!(root!(), "/", $sub)
    };
}

pub(crate) use pkg;
pub(crate) use root;

/// Root JVM package in internal slash-separated form (e.g. `"io/github/h2sxxa/crema"`).
pub const ROOT: &str = root!();

/// MODID
pub const MOD_ID: &str = "crema";
