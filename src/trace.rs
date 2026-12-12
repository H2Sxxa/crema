//! Shared switch for optional verbose diagnostics.

use crate::config::CremaConfig;

#[inline]
pub(crate) fn enabled() -> bool {
    CremaConfig::trace_enabled()
}
