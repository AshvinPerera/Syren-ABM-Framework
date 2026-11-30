# Benchmarks

The benchmarks in `benches/` use [Criterion]. Each target covers one area:

| Target | Measures |
|---|---|
| `iterate`, `reduce`, `tick` | Steady-state queries, reductions and ticks over 1M agents. |
| `core_paths` | Many partly filled archetypes, shuffled iteration, deferred commands, worker staging, component reads by entity. |
| `spawn`, `structural` | Populating a world; draining structural commands. |
| `scheduler` | Plan construction and the cost per system of running a plan. |
| `messaging` | Emitting, finalising and reading messages. |
| `environment`, `space` | Environment values; spatial index construction and queries. |
| `model_agent` | Spawning, despawning and nested models through `Model`. |
| `gpu` | Ticks with GPU systems and GPU messages; skipped without an adapter. |

Benchmarks of parallel code run in thread pools of fixed size. The number of
threads is the last part of the benchmark id (`iterate/for_each_w1_1M/8t`).

## Running

Compile all benchmarks without running (this is what CI checks):

```bash
cargo bench --no-run --all-features
```

Measure with the features a model uses. `--all-features` also enables
`profiling`, which adds work to every system run, so use it only to check that
the benchmarks compile:

```bash
cargo bench --features "model messaging_gpu" --bench iterate
```

Save a baseline and compare against it later. Criterion identifies a saved
baseline by name only, so both runs must use the same features, toolchain and
machine:

```bash
cargo bench --features "model messaging_gpu" -- --save-baseline before
cargo bench --features "model messaging_gpu" -- --baseline before
```

Some benchmark targets declare required features (for example, the environment,
messaging, model, and GPU benchmarks); Cargo only builds a target when its
features are enabled.

## Measuring a change

When a change is meant to affect performance:

1. Measure the relevant benchmark before and after, on the same machine, in
   release.
2. Report the numbers with their full context — hardware, features, build
   profile, population, and command — as described in [performance
   methodology](../reference/performance.md).
3. Confirm the change did not alter a trajectory for a fixed seed unless that was
   the intent; a performance change should not be a behavioural change by
   accident.

## Attributing time

Use the [profiler](../concepts/profiling.md) to see where a tick spends its time
before optimising. A benchmark shows whether a change helped; the profiler shows
where the time goes.

[Criterion]: https://docs.rs/criterion
