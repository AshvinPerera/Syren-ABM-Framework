//! Timeline profiling with Chrome Trace output.
//!
//! The engine and model code open *spans* around their work. With the
//! `profiling` feature enabled and a session running, every span becomes one
//! event of a Chrome Trace JSON file, which `chrome://tracing` and
//! <https://ui.perfetto.dev> display. The functions exist without the feature
//! too; they then do nothing.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let session = syren::profiling::init("profile/trace.json")?;
//! {
//!     let _span = syren::span!("households", count = 1_000u64);
//!     // work that belongs to the span
//! }
//! session.finish()?;
//! # Ok(())
//! # }
//! ```
//!
//! # Cost
//!
//! - Without the feature, [`span!`](crate::span!) expands to a value that
//!   does nothing, and its arguments are not evaluated. The arguments of the
//!   functions [`span`] and [`SpanGuard::arg`] are ordinary function
//!   arguments: they are evaluated although nothing is recorded.
//! - With the feature but without a session, opening a span reads one atomic
//!   variable.
//! - During a session, every thread appends to a buffer of its own.
//!
//! # What is recorded
//!
//! A span is recorded when it ends. Spans that are still open when the session
//! ends are not in the file. A thread that waits for other work (for example
//! inside a parallel query) can run another system meanwhile; that system's
//! span then lies inside the waiting one and is part of its duration.
//! `GPU::execute_gpu_system` covers the CPU work of encoding and submitting a
//! dispatch, not its execution on the device.

use std::borrow::Cow;

pub(crate) mod compat;

#[cfg(feature = "profiling")]
mod enabled;
#[cfg(feature = "profiling")]
mod trace_file;
#[cfg(feature = "profiling")]
pub use enabled::{
    init, init_with, is_active, shutdown, span, span_fmt, thread_name, try_shutdown,
    try_shutdown_to, SessionGuard, SpanGuard,
};

#[cfg(not(feature = "profiling"))]
mod disabled;
#[cfg(not(feature = "profiling"))]
pub use disabled::{
    init, init_with, is_active, shutdown, span, span_fmt, thread_name, try_shutdown,
    try_shutdown_to, SessionGuard, SpanGuard,
};

/// Errors returned by [`init`] and [`init_with`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProfilingError {
    /// A session is already recording.
    #[error("a profiling session is already running")]
    AlreadyActive,
}

/// Settings of a profiling session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionOptions {
    /// Number of events after which further spans are counted but not
    /// recorded. The count is written to the trace as `dropped_events`.
    ///
    /// Threads reserve room for events in blocks, so the limit can be reached
    /// slightly earlier than this number.
    pub max_events: u64,
}

impl Default for SessionOptions {
    /// 16,777,216 events.
    fn default() -> Self {
        Self {
            max_events: 1 << 24,
        }
    }
}

/// Name of a span, built from `&'static str`, `String` or
/// `Cow<'static, str>`.
#[derive(Debug, Clone)]
pub struct SpanName(pub Cow<'static, str>);

impl<T: Into<Cow<'static, str>>> From<T> for SpanName {
    fn from(name: T) -> Self {
        SpanName(name.into())
    }
}

/// Value of a span argument, shown next to the span by trace viewers.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    /// Text.
    Str(Cow<'static, str>),
    /// Unsigned integer.
    U64(u64),
    /// Signed integer.
    I64(i64),
    /// Floating-point number; NaN and infinities are written as text.
    F64(f64),
    /// Boolean.
    Bool(bool),
}

impl From<&'static str> for Arg {
    fn from(value: &'static str) -> Self {
        Arg::Str(Cow::Borrowed(value))
    }
}

impl From<String> for Arg {
    fn from(value: String) -> Self {
        Arg::Str(Cow::Owned(value))
    }
}

macro_rules! arg_from_number {
    ($($number:ty => $variant:ident($target:ty)),* $(,)?) => {$(
        impl From<$number> for Arg {
            fn from(value: $number) -> Self {
                Arg::$variant(value as $target)
            }
        }
    )*};
}

arg_from_number!(
    u8 => U64(u64), u16 => U64(u64), u32 => U64(u64), u64 => U64(u64), usize => U64(u64),
    i8 => I64(i64), i16 => I64(i64), i32 => I64(i64), i64 => I64(i64),
    f32 => F64(f64), f64 => F64(f64),
);

impl From<bool> for Arg {
    fn from(value: bool) -> Self {
        Arg::Bool(value)
    }
}

/// Opens a span with optional arguments and evaluates to its
/// [`SpanGuard`](crate::profiling::SpanGuard).
///
/// The name and the arguments are evaluated only while a session is running;
/// without the `profiling` feature they are never evaluated.
///
/// ```
/// let rows = vec![1, 2, 3];
/// let _span = syren::span!("collect", rows = rows.len(), kind = "household");
/// ```
#[cfg(feature = "profiling")]
#[macro_export]
macro_rules! span {
    ($name:expr $(, $key:ident = $value:expr)* $(,)?) => {
        if $crate::profiling::is_active() {
            $crate::profiling::span($name)$(.arg(stringify!($key), $value))*
        } else {
            $crate::profiling::SpanGuard::disabled()
        }
    };
}

/// Opens a span with optional arguments and evaluates to its
/// [`SpanGuard`](crate::profiling::SpanGuard).
///
/// The name and the arguments are evaluated only while a session is running;
/// without the `profiling` feature they are never evaluated.
///
/// ```
/// let rows = vec![1, 2, 3];
/// let _span = syren::span!("collect", rows = rows.len(), kind = "household");
/// ```
#[cfg(not(feature = "profiling"))]
#[macro_export]
macro_rules! span {
    ($name:expr $(, $key:ident = $value:expr)* $(,)?) => {{
        // Never called: it only keeps the operands type-checked and used.
        let _ = || {
            let _ = &$name;
            $(let _ = &$value;)*
        };
        $crate::profiling::SpanGuard::disabled()
    }};
}
