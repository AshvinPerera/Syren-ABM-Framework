# Use environment values

_Requires the `environment` feature (implied by `model`)._

The environment holds model-wide state, keyed by name and type. Use it for
values that are not per-agent: a price index, a policy rate, a set of parameters,
or a per-tick audit record.

## Register a key

Register each value on the builder before building the model. Registration sets
the initial value and returns a typed [`EnvKey`]. Registering the same key again
with the same type returns the same key and replaces the initial value.

## Read and write from a system

A system declares the keys it reads and writes, and accesses them through
`ecs.env()`:

```rust
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use syren::model::ModelBuilder;
use syren::{AccessSets, FnSystem};

let mut builder = ModelBuilder::new();
let price = builder.register_environment("price", 1.0_f64)?;
let history = builder.register_environment("history", Vec::<f64>::new())?;

let mut model = builder
    .with_system(
        FnSystem::new(1, "inflation", AccessSets::default(), move |ecs| {
            let env = ecs.env()?;
            env.set(price, env.get(price)? * 1.02)?;
            Ok(())
        })
        .writes_env(price.channel_id()),
    )
    .with_system(
        FnSystem::new(2, "record", AccessSets::default(), move |ecs| {
            let env = ecs.env()?;
            let current = env.get(price)?;
            env.update(history, |history| history.push(current))?;
            Ok(())
        })
        .reads_env(price.channel_id())
        .writes_env(history.channel_id()),
    )
    .build()?;

model.run(3)?;
let history: Vec<f64> = model.environment().get("history")?;
assert_eq!(history.len(), 3);
# Ok(())
# }
```

- Declaring a write includes the right to read. An access that is not declared
  returns `EnvironmentError::UndeclaredAccess`.
- `get` returns a copy and may be called in a query closure. For values other
  than numbers and `bool`, call `read` once before the query: it returns a
  snapshot without copying the value, and holding it blocks nobody. In a loop,
  borrow the value once (`let table: &Vec<f64> = &snapshot;`).
- `set` and `update` belong in the system's own body. A call in a query closure
  returns `EnvironmentError::WriteOutsideSystemBody`, because the last of many
  writes would depend on thread timing. A call from a `rayon` task is not
  allowed either, but is detected only when the task runs on another thread than
  the body. To combine values of many agents, use a reduction and write its
  result.

Code outside systems (setup, analysis, agent hooks, bridges of nested models)
uses `model.environment().get` and `set` with the key's name. Inside a system of
the model these return `EnvironmentError::UseEnvView`. The check does not cover
tasks and threads that a system starts itself.

## Ordering around environment values

Two systems that access the same key, at least one of them writing, run in
different stages in the order of their ids. A write takes effect immediately, so
in the example above `record` (id 2) sees the price that `inflation` (id 1) wrote
in the same tick. A reader with a lower id than the writer sees the value of the
previous tick.

To run a writer before a reader with a lower id, put the key's channel into
`produces` of the writer and `consumes` of the reader. The scheduler then places
the writer in an earlier stage, with a boundary in between. These sets only order
systems; the access itself is declared with `reads_env` and `writes_env`.

Writes are not undone when a system or its stage fails.

## Aggregates and audits

A common pattern is to compute a per-tick aggregate (say, a price index) into an
environment value in one system, and read it in later systems and after the tick.
The macroeconomy example keeps its whole aggregate and audit state in one
environment value updated each quarter.

[`EnvKey`]: https://docs.rs/syren/latest/syren/environment/struct.EnvKey.html
