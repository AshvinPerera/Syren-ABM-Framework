//! Writes recorded events as Chrome Trace JSON.

use std::borrow::Cow;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use smallvec::SmallVec;

use super::Arg;

/// Arguments of one span.
pub(super) type Args = SmallVec<[(&'static str, Arg); 2]>;

/// One recorded span. Times are nanoseconds since the start of the session.
#[derive(Debug)]
pub(super) struct Event {
    pub(super) name: Cow<'static, str>,
    pub(super) start: u64,
    pub(super) duration: u64,
    pub(super) args: Args,
}

/// The events of one thread.
#[derive(Debug)]
pub(super) struct ThreadEvents {
    pub(super) thread: u64,
    pub(super) name: String,
    pub(super) events: Vec<Event>,
}

/// Process id written to every event; a trace holds one process.
const PROCESS: u32 = 1;

/// Writes the trace to a temporary file next to `path` and renames it, so that
/// `path` either keeps its content or holds the complete trace.
pub(super) fn write(path: &Path, threads: &[ThreadEvents], dropped: u64) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = temporary_path(path);
    let result = File::create(&temporary)
        .and_then(|file| {
            let mut out = BufWriter::new(file);
            write_json(&mut out, threads, dropped)?;
            out.flush()
        })
        .and_then(|()| fs::rename(&temporary, path));
    if result.is_err() {
        // The write error is the one to report.
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().map_or_else(OsString::new, OsString::from);
    name.push(format!(".{}.tmp", std::process::id()));
    path.with_file_name(name)
}

fn write_json(out: &mut impl Write, threads: &[ThreadEvents], dropped: u64) -> io::Result<()> {
    write!(out, "{{\"traceEvents\":[")?;
    let mut separator = "";
    for thread in threads {
        write!(out, "{separator}")?;
        write_thread_name(out, thread)?;
        separator = ",\n";
        for event in &thread.events {
            write!(out, "{separator}")?;
            write_event(out, thread.thread, event)?;
        }
    }
    write!(out, "]")?;
    if dropped > 0 {
        write!(out, ",\"otherData\":{{\"dropped_events\":{dropped}}}")?;
    }
    writeln!(out, "}}")
}

fn write_thread_name(out: &mut impl Write, thread: &ThreadEvents) -> io::Result<()> {
    write!(
        out,
        "{{\"name\":\"thread_name\",\"ph\":\"M\",\"ts\":0,\"pid\":{PROCESS},\"tid\":{},\"args\":{{\"name\":",
        thread.thread
    )?;
    write_string(out, &thread.name)?;
    write!(out, "}}}}")
}

fn write_event(out: &mut impl Write, thread: u64, event: &Event) -> io::Result<()> {
    write!(out, "{{\"name\":")?;
    write_string(out, &event.name)?;
    write!(out, ",\"cat\":\"ecs\",\"ph\":\"X\",\"ts\":")?;
    write_microseconds(out, event.start)?;
    write!(out, ",\"dur\":")?;
    write_microseconds(out, event.duration)?;
    write!(out, ",\"pid\":{PROCESS},\"tid\":{thread}")?;
    if !event.args.is_empty() {
        write!(out, ",\"args\":{{")?;
        for (i, (key, value)) in event.args.iter().enumerate() {
            if i > 0 {
                write!(out, ",")?;
            }
            write_string(out, key)?;
            write!(out, ":")?;
            write_arg(out, value)?;
        }
        write!(out, "}}")?;
    }
    write!(out, "}}")
}

/// The trace format counts in microseconds and accepts fractions.
fn write_microseconds(out: &mut impl Write, nanoseconds: u64) -> io::Result<()> {
    write!(out, "{}.{:03}", nanoseconds / 1_000, nanoseconds % 1_000)
}

fn write_arg(out: &mut impl Write, value: &Arg) -> io::Result<()> {
    match value {
        Arg::Str(text) => write_string(out, text),
        Arg::U64(number) => write!(out, "{number}"),
        Arg::I64(number) => write!(out, "{number}"),
        Arg::F64(number) if number.is_finite() => write!(out, "{number}"),
        Arg::F64(number) => write_string(out, &number.to_string()),
        Arg::Bool(value) => write!(out, "{value}"),
    }
}

fn write_string(out: &mut impl Write, text: &str) -> io::Result<()> {
    write!(out, "\"")?;
    for c in text.chars() {
        match c {
            '"' => write!(out, "\\\"")?,
            '\\' => write!(out, "\\\\")?,
            c if c.is_control() => write!(out, "\\u{:04x}", c as u32)?,
            c => write!(out, "{c}")?,
        }
    }
    write!(out, "\"")
}
