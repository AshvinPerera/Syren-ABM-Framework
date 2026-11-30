# Profiling

_Requires the `profiling` feature._

Syren can emit a timeline of where a tick spends its time as a **Chrome Trace**
file, viewable in `chrome://tracing` or [Perfetto](https://ui.perfetto.dev).

## Spans and their cost

The framework and model code open spans around their work:

```rust,ignore
let _span = syren::span!("households", count = rows.len());
```

Without the `profiling` feature, the macro expands to a value that does nothing
and its arguments are not evaluated, so span annotations can stay in model code.
The functions `syren::profiling::span` and `SpanGuard::arg` are ordinary
functions: their arguments are evaluated in every build. With the feature but
without a session, opening a span reads one atomic variable.

## Capturing a trace

Start a session with an output path before running and finish it afterwards:

```rust,ignore
let session = syren::profiling::init("profile/run.json")?;
// ... run the model ...
session.finish()?;
```

Dropping the session guard also writes the trace, so a run that fails or panics
leaves one. If the file cannot be written, `finish` returns the error and keeps
the events; `syren::profiling::try_shutdown_to(path)` writes them elsewhere.
After a session has ended, a new one can be started.

A session records at most `SessionOptions::max_events` events (16,777,216 by
default); the number of events beyond that is stored in the trace as
`dropped_events`.

The framework opens spans for `Model::tick`, the begin and end of a tick, every
stage, every system, command drains, channel finalisation and agent hooks.
`Scheduler::run` and `Model::tick` carry the tick number. Add spans in your
systems to attribute time to specific model phases.

## Reading a trace

Open the JSON file in `chrome://tracing` or Perfetto. Each tick appears as a run
of stages, with the systems in a stage executing in parallel. A trace shows
whether time is spent in one system, in a stage that parallelises poorly, or in
structural mutation at a scheduler boundary.

- A worker that waits for other work can run another system in the meantime.
  That system's span lies inside the waiting system's span and is part of its
  duration.
- `GPU::execute_gpu_system` covers the CPU work of encoding and submitting a
  dispatch, not its execution on the device.
- Spans that are open when the session ends are not recorded.

See [collect results and profiles](../how-to/results-profiles.md) and
[performance methodology](../reference/performance.md).
