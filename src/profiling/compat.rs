//! Former names of the profiling items at the crate root.

use std::fmt;
use std::path::Path;

use super::{SessionGuard, SpanGuard, SpanName};

/// Starts a session that lasts until [`shutdown`].
#[deprecated(since = "0.7.0", note = "use `syren::profiling::init`")]
pub fn init(path: impl AsRef<Path>) {
    let _ = super::init(path).map(std::mem::forget::<SessionGuard>);
}

/// Starts a session that lasts until [`shutdown`].
#[deprecated(since = "0.7.0", note = "use `syren::profiling::init`")]
pub fn try_init(path: impl AsRef<Path>) -> Result<(), super::ProfilingError> {
    super::init(path).map(std::mem::forget::<SessionGuard>)
}

/// See [`profiling::shutdown`](super::shutdown).
#[deprecated(since = "0.7.0", note = "use `syren::profiling::shutdown`")]
pub fn shutdown() {
    super::shutdown();
}

/// Does nothing: the events of every thread are written by [`shutdown`].
#[deprecated(since = "0.7.0", note = "threads need not be flushed")]
pub fn flush_thread() {}

/// See [`profiling::thread_name`](super::thread_name).
#[deprecated(since = "0.7.0", note = "use `syren::profiling::thread_name`")]
pub fn thread_name(name: impl Into<String>) {
    super::thread_name(name);
}

/// See [`profiling::span`](super::span).
#[deprecated(
    since = "0.7.0",
    note = "use `syren::profiling::span` or `syren::span!`"
)]
pub fn span(name: impl Into<SpanName>) -> SpanGuard {
    super::span(name)
}

/// See [`profiling::span_fmt`](super::span_fmt).
#[deprecated(
    since = "0.7.0",
    note = "use `syren::profiling::span_fmt` or `syren::span!`"
)]
pub fn span_fmt(args: fmt::Arguments<'_>) -> SpanGuard {
    super::span_fmt(args)
}

/// See [`profiling::Arg`](super::Arg).
#[deprecated(since = "0.7.0", note = "use `syren::profiling::Arg`")]
pub type Arg = super::Arg;

/// See [`profiling::ProfilingError`](super::ProfilingError).
#[deprecated(since = "0.7.0", note = "use `syren::profiling::ProfilingError`")]
pub type ProfilingError = super::ProfilingError;
