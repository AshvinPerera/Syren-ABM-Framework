//! Profiling sessions and spans.
//!
//! At most one session records at a time. `ACTIVE` holds its number (0: none),
//! so a thread learns with one load whether to record and whether its buffer
//! belongs to the running session. Every thread appends to a buffer of its own;
//! the session keeps an `Arc` of each buffer, so the events of threads that
//! have exited are written as well.

use std::borrow::Cow;
use std::cell::RefCell;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;

use super::trace_file::{self, Args, Event, ThreadEvents};
use super::{Arg, ProfilingError, SessionOptions, SpanName};

/// Number of events a thread reserves from the session's limit at once.
const RESERVATION: u64 = 1_024;

/// Number of the recording session, or 0.
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
static NEXT_THREAD: AtomicU64 = AtomicU64::new(1);
static SESSION: Mutex<Option<Session>> = Mutex::new(None);

thread_local! {
    static THREAD: u64 = NEXT_THREAD.fetch_add(1, Ordering::Relaxed);
    /// The calling thread's buffer in the session it last recorded into.
    static BUFFER: RefCell<Option<LocalBuffer>> = const { RefCell::new(None) };
}

struct Session {
    number: u64,
    path: PathBuf,
    start: Instant,
    /// Events that may still be reserved.
    remaining: Arc<AtomicU64>,
    buffers: Vec<Arc<Mutex<ThreadBuffer>>>,
    /// Events taken from the buffers by a write that failed, and the number
    /// of dropped events.
    unwritten: Option<(Vec<ThreadEvents>, u64)>,
}

struct ThreadBuffer {
    thread: u64,
    name: String,
    events: Vec<Event>,
    /// Events this thread may still record before it reserves more.
    reserved: u64,
    dropped: u64,
}

struct LocalBuffer {
    session: u64,
    start: Instant,
    remaining: Arc<AtomicU64>,
    buffer: Arc<Mutex<ThreadBuffer>>,
}

impl ThreadBuffer {
    fn push(&mut self, event: Event, remaining: &AtomicU64) {
        if self.reserved == 0 {
            let take = |left: u64| (left > 0).then(|| left.saturating_sub(RESERVATION));
            let before = remaining
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, take)
                .unwrap_or(0);
            self.reserved = before.min(RESERVATION);
        }
        if self.reserved == 0 {
            self.dropped += 1;
            return;
        }
        self.reserved -= 1;
        self.events.push(event);
    }
}

/// Runs `f` with the calling thread's buffer in session `session`, unless that
/// session has ended or the thread is being torn down.
fn with_buffer(session: u64, f: impl FnOnce(&LocalBuffer, &mut ThreadBuffer)) {
    // `try_with` fails when a span is closed by the destructor of another
    // thread-local after this one was destroyed; such a span is not recorded.
    let _ = BUFFER.try_with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.as_ref().is_none_or(|local| local.session != session) {
            *slot = register_thread(session);
        }
        let Some(local) = slot.as_ref() else {
            return;
        };
        let mut buffer = local.buffer.lock();
        // Checked under the buffer's lock: ending a session clears `ACTIVE`
        // before it takes the events.
        if ACTIVE.load(Ordering::Acquire) == session {
            f(local, &mut buffer);
        }
    });
}

fn register_thread(number: u64) -> Option<LocalBuffer> {
    let mut session = SESSION.lock();
    let session = session.as_mut().filter(|s| s.number == number)?;
    let thread = THREAD.try_with(|thread| *thread).ok()?;
    let name = std::thread::current()
        .name()
        .map_or_else(|| format!("thread {thread}"), str::to_owned);
    let buffer = Arc::new(Mutex::new(ThreadBuffer {
        thread,
        name,
        events: Vec::new(),
        reserved: 0,
        dropped: 0,
    }));
    session.buffers.push(Arc::clone(&buffer));
    Some(LocalBuffer {
        session: number,
        start: session.start,
        remaining: Arc::clone(&session.remaining),
        buffer,
    })
}

/// Ends the session that [`init`] started when dropped.
///
/// Dropping the guard writes the trace like [`try_shutdown`] and prints an
/// error to standard error. [`SessionGuard::finish`] returns the error instead.
#[must_use = "dropping the guard ends the profiling session"]
#[derive(Debug)]
pub struct SessionGuard {
    number: u64,
}

impl SessionGuard {
    /// Ends the session and writes the trace.
    ///
    /// # Errors
    /// Returns the error of writing the file. The events are kept: call
    /// [`try_shutdown`] or [`try_shutdown_to`] to write them again.
    pub fn finish(self) -> io::Result<()> {
        let number = self.number;
        std::mem::forget(self);
        end_session(Some(number), None)
    }
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        report(end_session(Some(self.number), None));
    }
}

/// Starts a session that writes its trace to `path` when it ends.
///
/// # Errors
/// [`ProfilingError::AlreadyActive`] if a session is recording. A session that
/// ended but could not be written is discarded.
pub fn init(path: impl AsRef<Path>) -> Result<SessionGuard, ProfilingError> {
    init_with(path, SessionOptions::default())
}

/// Starts a session like [`init`], with explicit settings.
///
/// # Errors
/// See [`init`].
pub fn init_with(
    path: impl AsRef<Path>,
    options: SessionOptions,
) -> Result<SessionGuard, ProfilingError> {
    let mut session = SESSION.lock();
    if ACTIVE.load(Ordering::Relaxed) != 0 {
        return Err(ProfilingError::AlreadyActive);
    }
    let number = NEXT_SESSION.fetch_add(1, Ordering::Relaxed);
    *session = Some(Session {
        number,
        path: path.as_ref().to_path_buf(),
        start: Instant::now(),
        remaining: Arc::new(AtomicU64::new(options.max_events)),
        buffers: Vec::new(),
        unwritten: None,
    });
    ACTIVE.store(number, Ordering::Release);
    Ok(SessionGuard { number })
}

/// Ends the running session, writes its trace, and prints an error to standard
/// error. Does nothing without a session.
pub fn shutdown() {
    report(try_shutdown());
}

/// Ends the running session and writes its trace. Does nothing without a
/// session.
///
/// # Errors
/// Returns the error of writing the file. The events are kept, so the call can
/// be repeated, or the trace written elsewhere with [`try_shutdown_to`].
pub fn try_shutdown() -> io::Result<()> {
    end_session(None, None)
}

/// Ends the running session like [`try_shutdown`], but writes the trace to
/// `path` instead of the path given to [`init`].
///
/// # Errors
/// See [`try_shutdown`].
pub fn try_shutdown_to(path: impl AsRef<Path>) -> io::Result<()> {
    end_session(None, Some(path.as_ref()))
}

fn report(result: io::Result<()>) {
    if let Err(error) = result {
        eprintln!("could not write the profiling trace: {error}");
    }
}

/// Ends the session (only session `number`, if given) and writes its trace.
fn end_session(number: Option<u64>, path: Option<&Path>) -> io::Result<()> {
    let mut slot = SESSION.lock();
    let Some(session) = slot
        .as_mut()
        .filter(|session| number.is_none_or(|number| session.number == number))
    else {
        return Ok(());
    };
    ACTIVE.store(0, Ordering::Release);
    let buffers = std::mem::take(&mut session.buffers);
    let (events, dropped) = session.unwritten.get_or_insert_with(|| collect(&buffers));
    trace_file::write(path.unwrap_or(&session.path), events, *dropped)?;
    *slot = None;
    Ok(())
}

fn collect(buffers: &[Arc<Mutex<ThreadBuffer>>]) -> (Vec<ThreadEvents>, u64) {
    let mut dropped = 0;
    let events = buffers
        .iter()
        .map(|buffer| {
            let mut buffer = buffer.lock();
            dropped += buffer.dropped;
            ThreadEvents {
                thread: buffer.thread,
                name: buffer.name.clone(),
                events: std::mem::take(&mut buffer.events),
            }
        })
        .collect();
    (events, dropped)
}

/// Sets the calling thread's name in the trace of the running session.
pub fn thread_name(name: impl Into<String>) {
    let session = ACTIVE.load(Ordering::Relaxed);
    if session != 0 {
        let name = name.into();
        with_buffer(session, |_, buffer| buffer.name = name);
    }
}

/// Returns `true` while a session is recording.
#[inline]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed) != 0
}

/// Opens a span that ends when the returned guard is dropped.
#[inline]
pub fn span(name: impl Into<SpanName>) -> SpanGuard {
    match ACTIVE.load(Ordering::Relaxed) {
        0 => SpanGuard::disabled(),
        session => SpanGuard::open(session, name.into().0),
    }
}

/// Opens a span whose name is formatted only while a session is recording.
#[inline]
pub fn span_fmt(args: fmt::Arguments<'_>) -> SpanGuard {
    match ACTIVE.load(Ordering::Relaxed) {
        0 => SpanGuard::disabled(),
        session => SpanGuard::open(session, Cow::Owned(args.to_string())),
    }
}

/// Guard of an open span; the span ends when it is dropped.
///
/// The guard stays on the thread that opened the span (it is not `Send`).
#[must_use = "the span ends when the guard is dropped"]
#[derive(Debug)]
pub struct SpanGuard {
    open: Option<OpenSpan>,
    _not_send: PhantomData<*const ()>,
}

#[derive(Debug)]
struct OpenSpan {
    session: u64,
    start: Instant,
    name: Cow<'static, str>,
    args: Args,
}

impl SpanGuard {
    /// Guard that records nothing.
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            open: None,
            _not_send: PhantomData,
        }
    }

    fn open(session: u64, name: Cow<'static, str>) -> Self {
        Self {
            open: Some(OpenSpan {
                session,
                start: Instant::now(),
                name,
                args: Args::new(),
            }),
            _not_send: PhantomData,
        }
    }

    /// Adds an argument to the span.
    #[inline]
    pub fn arg(mut self, key: &'static str, value: impl Into<Arg>) -> Self {
        if let Some(span) = &mut self.open {
            span.args.push((key, value.into()));
        }
        self
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        let Some(span) = self.open.take() else {
            return;
        };
        let end = Instant::now();
        with_buffer(span.session, |local, buffer| {
            let event = Event {
                name: span.name,
                start: span.start.duration_since(local.start).as_nanos() as u64,
                duration: end.duration_since(span.start).as_nanos() as u64,
                args: span.args,
            };
            buffer.push(event, &local.remaining);
        });
    }
}
