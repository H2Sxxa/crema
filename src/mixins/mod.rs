//! Version-partitioned declarative SpongePowered Mixin classes.
//!
//! Every Mixin lives under an explicit version/mapping subpackage gated by
//! io.github.h2sxxa.crema.core.CremaMixinPlugin (IMixinConfigPlugin):
//! - [intermediary] — Fabric 1.20.x–1.21.x (io.github.h2sxxa.crema.mixin.intermediary.*)
//! - [mojmap121]    — NeoForge 1.21.x (io.github.h2sxxa.crema.mixin.mojmap121.*)
//! - [mc26]         — MC 26.x+ (io.github.h2sxxa.crema.mixin.mc26.*), split by subsystem

pub mod intermediary;
pub mod mc26;
pub mod mojmap121;

pub use intermediary::*;
pub use mc26::*;
pub use mojmap121::*;
