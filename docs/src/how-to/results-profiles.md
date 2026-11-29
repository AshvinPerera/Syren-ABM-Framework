# Collect results and profiles

## Collect results

Read per-agent data with a reduction and model-wide data from the environment;
both are covered in [reading and recording results](../getting-started/results.md).
To record a trajectory, read after each tick and append a row.

Define each output schema's column names once, next to the function that formats
a row, and derive the header from the same list. The macroeconomy example does
this in `examples/macroeconomy/output.rs`: the headline, aggregate-trace, and
firm-trace schemas each have a column list and a row builder in one place, and a
test asserts that each header is a single line, has unique names, and has the
same field count as its row.

A sketch:

```rust,ignore
const COLUMNS: &[&str] = &["tick", "mean", "variance"];

fn header() -> String {
    COLUMNS.join(",")
}

fn row(tick: u64, stats: &Welford) -> String {
    format!("{},{:.6},{:.6}", tick, stats.mean, stats.variance())
}
```

Deriving the header and the row from the same list keeps them aligned and lets a
test check that the header and its row have the same number of fields.

## Collect a profile

_Requires the `profiling` feature._

Capture where a tick spends its time as a Chrome Trace:

```rust,ignore
let session = syren::profiling::init("profile/run.json")?;
model.run(ticks)?;
session.finish()?;
```

Open the JSON in `chrome://tracing` or [Perfetto](https://ui.perfetto.dev). The
framework's stages and boundaries already have spans; add `syren::span!` in your
systems to attribute time to model phases. Without the `profiling` feature the
macro does nothing and does not evaluate its arguments.

See [profiling](../concepts/profiling.md) and [performance
methodology](../reference/performance.md).
