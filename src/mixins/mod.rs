//! Version-partitioned declarative SpongePowered Mixin classes.
//!
//! Every Mixin lives under an explicit version subpackage gated by
//! io.github.h2sxxa.crema.core.CremaMixinPlugin (IMixinConfigPlugin):
//! - [mc26]         — MC 26.x+ (io.github.h2sxxa.crema.mixin.mc26.*), split by subsystem

pub mod mc26;
pub mod mc264;

pub use mc26::*;
pub use mc264::*;
