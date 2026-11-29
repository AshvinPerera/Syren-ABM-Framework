//! Profiling sessions. A process runs at most one session at a time, so every
//! test runs its body in a process of its own.

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, Ordering};

use syren::advanced::EntityShards;
use syren::{AccessSets, ComponentRegistry, ECSManager, FnSystem, Scheduler};

/// Counts the bytes that are currently allocated.
struct CountingAllocator;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

// SAFETY: every call is forwarded unchanged to the system allocator; counting
// does not touch the memory.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: the caller upholds the contract of `alloc`.
        unsafe { SystemAllocator.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: the caller upholds the contract of `dealloc`.
        unsafe { SystemAllocator.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE_BYTES.fetch_add(
            new_size as isize - layout.size() as isize,
            Ordering::Relaxed,
        );
        // SAFETY: the caller upholds the contract of `realloc`.
        unsafe { SystemAllocator.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Runs `body` in a child process that executes only the test `name`. The body
/// receives a directory of its own.
fn isolated(name: &str, body: impl FnOnce(&Path)) {
    const CHILD: &str = "SYREN_PROFILING_TEST_DIRECTORY";
    if let Some(directory) = std::env::var_os(CHILD) {
        body(Path::new(&directory));
        return;
    }
    let directory = std::env::temp_dir().join(format!(
        "syren-profiling-{}-{}",
        std::process::id(),
        name.replace("::", "-")
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([name, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD, &directory)
        .output()
        .unwrap();
    std::fs::remove_dir_all(&directory).unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn world() -> ECSManager {
    let mut registry = ComponentRegistry::new();
    registry.freeze();
    let registry = std::sync::Arc::new(std::sync::RwLock::new(registry));
    ECSManager::with_registry(EntityShards::new(4).unwrap(), registry)
}

/// Scheduler with `count` independent systems that each sleep for `work`.
fn scheduler(count: u16, work: std::time::Duration) -> Scheduler {
    let mut scheduler = Scheduler::new();
    for id in 0..count {
        scheduler.add_system(FnSystem::new(
            id,
            "sleeper",
            AccessSets::default(),
            move |_| {
                if !work.is_zero() {
                    std::thread::sleep(work);
                }
                Ok(())
            },
        ));
    }
    scheduler
}

fn run_ticks(ticks: usize, systems: u16, work: std::time::Duration) {
    let world = world();
    let mut scheduler = scheduler(systems, work);
    for _ in 0..ticks {
        world.run(&mut scheduler).unwrap();
    }
}

#[cfg(feature = "profiling")]
mod recording {
    use super::*;
    use std::time::Duration;
    use syren::profiling::{self, ProfilingError, SessionOptions};

    const NO_WORK: Duration = Duration::ZERO;

    /// Number of spans called `name` in the trace file.
    fn spans(path: &Path, name: &str) -> usize {
        let text = std::fs::read_to_string(path).unwrap();
        json::validate(&text);
        text.matches(&format!("{{\"name\":\"{name}\",\"cat\""))
            .count()
    }

    fn trace(directory: &Path) -> PathBuf {
        directory.join("profile").join("trace.json")
    }

    #[test]
    fn every_system_of_a_tick_has_a_span() {
        let name = "recording::every_system_of_a_tick_has_a_span";
        isolated(name, |directory| {
            let path = trace(directory);
            let session = profiling::init(&path).unwrap();
            run_ticks(1, 16, Duration::from_millis(2));
            session.finish().unwrap();
            assert_eq!(spans(&path, "System::sleeper"), 16);
            assert_eq!(spans(&path, "Scheduler::run"), 1);
            for phase in [
                "ECS::begin_tick",
                "Stage::Cpu",
                "Stage::Boundary",
                "ECS::end_tick",
            ] {
                assert_eq!(spans(&path, phase), 1, "{phase}");
            }
            // One drain at the boundary stage, one at the end of the tick.
            assert_eq!(spans(&path, "ECS::apply_deferred_commands"), 2);
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains("\"args\":{\"tick\":0}"));
        });
    }

    #[test]
    fn events_of_exited_threads_are_written() {
        isolated(
            "recording::events_of_exited_threads_are_written",
            |directory| {
                let path = trace(directory);
                let session = profiling::init(&path).unwrap();
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(8)
                    .build()
                    .unwrap();
                pool.install(|| run_ticks(3, 16, Duration::from_millis(1)));
                pool.scope(|scope| {
                    for _ in 0..1000 {
                        scope.spawn(|_| drop(syren::span!("task")));
                    }
                });
                drop(pool);
                std::thread::spawn(|| {
                    profiling::thread_name("helper \"thread\"");
                    drop(profiling::span("helper"));
                })
                .join()
                .unwrap();
                session.finish().unwrap();
                assert_eq!(spans(&path, "System::sleeper"), 48);
                assert_eq!(spans(&path, "task"), 1000);
                assert_eq!(spans(&path, "helper"), 1);
                let text = std::fs::read_to_string(&path).unwrap();
                assert!(text.contains("helper \\\"thread\\\""));
            },
        );
    }

    #[test]
    fn nothing_accumulates_without_a_session() {
        let name = "recording::nothing_accumulates_without_a_session";
        isolated(name, |directory| {
            let world = world();
            let mut scheduler = scheduler(16, NO_WORK);
            let mut tick = || world.run(&mut scheduler).unwrap();
            (0..500).for_each(|_| tick());
            let before = LIVE_BYTES.load(Ordering::Relaxed);
            (0..2_000).for_each(|_| tick());
            let growth = LIVE_BYTES.load(Ordering::Relaxed) - before;
            assert!(growth < 4_096, "{growth} bytes after 2,000 ticks");

            let path = trace(directory);
            let session = profiling::init(&path).unwrap();
            tick();
            session.finish().unwrap();
            assert_eq!(spans(&path, "System::sleeper"), 16);
        });
    }

    #[test]
    fn a_second_shutdown_changes_nothing_and_a_second_session_records() {
        let name = "recording::a_second_shutdown_changes_nothing_and_a_second_session_records";
        isolated(name, |directory| {
            let first = directory.join("first.json");
            let guard = profiling::init(&first).unwrap();
            assert_eq!(
                profiling::init(directory.join("other.json")).unwrap_err(),
                ProfilingError::AlreadyActive
            );
            drop(profiling::span("a"));
            profiling::shutdown();
            assert_eq!(spans(&first, "a"), 1);
            profiling::shutdown();
            profiling::try_shutdown().unwrap();
            assert_eq!(spans(&first, "a"), 1);

            let second = directory.join("second.json");
            let second_guard = profiling::init(&second).unwrap();
            // The guard of the first session does not end the second one.
            drop(guard);
            drop(profiling::span("b"));
            drop(second_guard);
            assert_eq!(spans(&second, "a"), 0);
            assert_eq!(spans(&second, "b"), 1);
            assert_eq!(spans(&first, "b"), 0);
        });
    }

    #[test]
    fn a_failed_write_keeps_the_events() {
        isolated("recording::a_failed_write_keeps_the_events", |directory| {
            // A directory cannot be replaced by the trace file.
            let occupied = directory.join("occupied");
            std::fs::create_dir_all(occupied.join("child")).unwrap();
            let session = profiling::init(&occupied).unwrap();
            drop(profiling::span("a"));
            assert!(session.finish().is_err());
            assert!(profiling::try_shutdown().is_err());
            drop(profiling::span("after the end"));
            let path = directory.join("elsewhere.json");
            profiling::try_shutdown_to(&path).unwrap();
            assert_eq!(spans(&path, "a"), 1);
            assert_eq!(spans(&path, "after the end"), 0);
            let left: Vec<_> = std::fs::read_dir(directory).unwrap().collect();
            assert_eq!(left.len(), 2, "no temporary file is left");
        });
    }

    #[test]
    fn the_trace_is_written_when_the_run_panics() {
        let name = "recording::the_trace_is_written_when_the_run_panics";
        isolated(name, |directory| {
            let path = trace(directory);
            let run = std::panic::catch_unwind(|| {
                let _session = profiling::init(&path).unwrap();
                run_ticks(1, 1, NO_WORK);
                panic!("model failed");
            });
            assert!(run.is_err());
            assert_eq!(spans(&path, "System::sleeper"), 1);
        });
    }

    #[test]
    fn events_beyond_the_limit_are_counted() {
        let name = "recording::events_beyond_the_limit_are_counted";
        isolated(name, |directory| {
            let path = trace(directory);
            let options = SessionOptions { max_events: 10 };
            let session = profiling::init_with(&path, options).unwrap();
            for _ in 0..25 {
                drop(profiling::span("a"));
            }
            session.finish().unwrap();
            assert_eq!(spans(&path, "a"), 10);
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains("\"dropped_events\":15"));
        });
    }

    #[test]
    fn a_span_in_a_thread_local_destructor_does_not_abort() {
        struct SpanOnDrop;
        impl Drop for SpanOnDrop {
            fn drop(&mut self) {
                drop(syren::span!("late"));
            }
        }
        thread_local!(static LATE: SpanOnDrop = const { SpanOnDrop });

        let name = "recording::a_span_in_a_thread_local_destructor_does_not_abort";
        isolated(name, |directory| {
            let session = profiling::init(trace(directory)).unwrap();
            let early_then_late = std::thread::spawn(|| {
                LATE.with(|_| ());
                drop(syren::span!("early"));
            });
            early_then_late.join().unwrap();
            let late_only = std::thread::spawn(|| LATE.with(|_| ()));
            late_only.join().unwrap();
            session.finish().unwrap();
            assert_eq!(spans(&trace(directory), "early"), 1);
        });
    }

    #[test]
    fn names_and_arguments_are_escaped() {
        isolated("recording::names_and_arguments_are_escaped", |directory| {
            let path = trace(directory);
            let session = profiling::init(&path).unwrap();
            profiling::thread_name("ma\"in\\u{1}\u{7f}\u{85}\u{2028}é😀");
            for value in [0.0, -0.0, 1e300, 5e-324, f64::NAN, f64::INFINITY, 1.5] {
                let _span = syren::span!(
                    format!("q\"uo\te\n\r\t\u{0}\u{1f} {value}"),
                    f = value,
                    u = u64::MAX,
                    i = i64::MIN,
                    b = true,
                    s = "\u{8}\u{c}</script>"
                );
            }
            session.finish().unwrap();
            json::validate(&std::fs::read_to_string(&path).unwrap());
        });
    }

    #[cfg(feature = "model")]
    #[test]
    fn a_model_tick_has_spans_for_its_phases() {
        use syren::model::ModelBuilder;

        let name = "recording::a_model_tick_has_spans_for_its_phases";
        isolated(name, |directory| {
            let mut builder = ModelBuilder::new();
            let key = builder.register_environment::<u32>("value", 1).unwrap();
            let mut access = AccessSets::default();
            access.produces.insert(key.channel_id());
            let mut model = builder
                .with_system(FnSystem::new(1, "writer", access, |_| Ok(())))
                .build()
                .unwrap();
            let path = trace(directory);
            let session = profiling::init(&path).unwrap();
            model.tick().unwrap();
            session.finish().unwrap();
            for phase in [
                "Model::tick",
                "ECS::begin_tick",
                "Boundary::finalise",
                "ECS::end_tick",
            ] {
                assert_eq!(spans(&path, phase), 1, "{phase}");
            }
            assert!(spans(&path, "ECS::apply_deferred_commands") >= 2);
        });
    }

    /// Checks that a text is one JSON value.
    mod json {
        pub fn validate(text: &str) {
            let bytes = text.trim().as_bytes();
            assert_eq!(value(bytes, 0), bytes.len());
        }

        /// Index after the value that starts at `i`.
        fn value(b: &[u8], i: usize) -> usize {
            match b[i] {
                b'{' => list(b, i, b'}', |b, i| {
                    let i = skip(b, string(b, i));
                    assert_eq!(b[i], b':');
                    value(b, skip(b, i + 1))
                }),
                b'[' => list(b, i, b']', value),
                b'"' => string(b, i),
                b't' => literal(b, i, "true"),
                b'f' => literal(b, i, "false"),
                _ => number(b, i),
            }
        }

        fn skip(b: &[u8], mut i: usize) -> usize {
            while b[i].is_ascii_whitespace() {
                i += 1;
            }
            i
        }

        fn list(b: &[u8], i: usize, end: u8, item: fn(&[u8], usize) -> usize) -> usize {
            let mut i = skip(b, i + 1);
            if b[i] == end {
                return i + 1;
            }
            loop {
                i = skip(b, item(b, i));
                if b[i] == end {
                    return i + 1;
                }
                assert_eq!(b[i], b',');
                i = skip(b, i + 1);
            }
        }

        fn string(b: &[u8], i: usize) -> usize {
            assert_eq!(b[i], b'"');
            let mut i = i + 1;
            loop {
                match b[i] {
                    b'"' => return i + 1,
                    b'\\' if b[i + 1] == b'u' => {
                        assert!(b[i + 2..i + 6].iter().all(u8::is_ascii_hexdigit));
                        i += 6;
                    }
                    b'\\' => {
                        assert!(b"\"\\/bfnrt".contains(&b[i + 1]));
                        i += 2;
                    }
                    c => {
                        assert!(c >= 0x20);
                        i += 1;
                    }
                }
            }
        }

        fn literal(b: &[u8], i: usize, text: &str) -> usize {
            assert!(b[i..].starts_with(text.as_bytes()));
            i + text.len()
        }

        fn number(b: &[u8], i: usize) -> usize {
            let len = b[i..]
                .iter()
                .take_while(|c| b"+-.eE0123456789".contains(c))
                .count();
            let text = std::str::from_utf8(&b[i..i + len]).unwrap();
            assert!(text.parse::<f64>().is_ok(), "{text}");
            i + len
        }
    }
}

#[cfg(not(feature = "profiling"))]
#[test]
fn spans_cost_nothing_without_the_feature() {
    use syren::profiling;

    isolated("spans_cost_nothing_without_the_feature", |directory| {
        let session = profiling::init(directory.join("trace.json")).unwrap();
        let mut evaluated = false;
        let _span = syren::span!(
            "unused",
            value = {
                evaluated = true;
                1u64
            }
        );
        assert!(!evaluated);
        run_ticks(1, 1, std::time::Duration::ZERO);
        session.finish().unwrap();
        assert!(PathBuf::from(directory)
            .read_dir()
            .unwrap()
            .next()
            .is_none());
        assert_eq!(std::mem::size_of::<profiling::SpanGuard>(), 0);
    });
}
