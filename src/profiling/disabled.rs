//! The profiling functions without the `profiling` feature.

use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::path::Path;

use super::{Arg, ProfilingError, SessionOptions, SpanName};

/// Session started by [`init`]; does nothing without the `profiling` feature.
#[must_use = "dropping the guard ends the profiling session"]
#[derive(Debug)]
pub struct SessionGuard {
    _private: (),
}

impl SessionGuard {
    /// Does nothing without the `profiling` feature.
    pub fn finish(self) -> io::Result<()> {
        Ok(())
    }
}

/// Does nothing without the `profiling` feature.
pub fn init(_path: impl AsRef<Path>) -> Result<SessionGuard, ProfilingError> {
    Ok(SessionGuard { _private: () })
}

/// Does nothing without the `profiling` feature.
pub fn init_with(
    path: impl AsRef<Path>,
    _options: SessionOptions,
) -> Result<SessionGuard, ProfilingError> {
    init(path)
}

/// Does nothing without the `profiling` feature.
pub fn shutdown() {}

/// Does nothing without the `profiling` feature.
pub fn try_shutdown() -> io::Result<()> {
    Ok(())
}

/// Does nothing without the `profiling` feature.
pub fn try_shutdown_to(_path: impl AsRef<Path>) -> io::Result<()> {
    Ok(())
}

/// Does nothing without the `profiling` feature.
pub fn thread_name(_name: impl Into<String>) {}

/// `false` without the `profiling` feature.
#[inline]
pub const fn is_active() -> bool {
    false
}

/// Returns a guard that records nothing without the `profiling` feature.
#[inline]
pub fn span(_name: impl Into<SpanName>) -> SpanGuard {
    SpanGuard::disabled()
}

/// Returns a guard that records nothing without the `profiling` feature.
#[inline]
pub fn span_fmt(_args: fmt::Arguments<'_>) -> SpanGuard {
    SpanGuard::disabled()
}

/// Guard of a span; records nothing without the `profiling` feature.
#[must_use = "the span ends when the guard is dropped"]
#[derive(Debug)]
pub struct SpanGuard {
    _not_send: PhantomData<*const ()>,
}

impl SpanGuard {
    /// Guard that records nothing.
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            _not_send: PhantomData,
        }
    }

    /// Does nothing without the `profiling` feature.
    #[inline]
    pub fn arg(self, _key: &'static str, _value: impl Into<Arg>) -> Self {
        self
    }
}

impl Drop for SpanGuard {
    // The guard implements `Drop` with and without the feature, so that code
    // that holds or drops one compiles the same way in both configurations.
    #[inline]
    fn drop(&mut self) {}
}
