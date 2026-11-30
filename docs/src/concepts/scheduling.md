# Scheduling, stages, and channels

The **scheduler** compiles a set of systems into an ordered execution plan and
runs it each tick. It packs systems that declare non-conflicting access into
stages that run in parallel.

## Stages

The scheduler packs systems into **stages**. A stage is a group of systems with
no conflicting access; the systems in a stage run in parallel, and stages run in
sequence. Packing is driven by:

- **Access conflicts** — a write to a component that another system reads or
  writes places the two in different stages, and the lower system id runs
  first unless a channel or an explicit ordering orders them the other way.
  No command boundary is needed between them. The same holds for environment
  values, and for GPU resources that GPU systems share.
- **Channel ordering** — a consumer of a channel runs in a later stage than the
  channel's producers, with a boundary in between where the channel is
  finalised.
- **Explicit ordering** — `Scheduler::add_ordering(dependent, dependency)` runs
  the dependency in an earlier stage, with a boundary in between, so the
  dependent sees the dependency's deferred commands.

Among the systems that are ready, those on the longest remaining dependency
chain are placed first (ties by system id). The plan is deterministic: the same
set of systems and constraints produces the same stages every run.

If a system fails, the error of the lowest-id failing system in its stage is
returned, the commands deferred by the stage's systems are discarded (earlier
ones stay queued), and later stages do not run.

## Channels

A **channel** is a named ordering edge. A system declares that it produces or
consumes a channel, and the scheduler runs producers before consumers. A channel
orders two systems that have no shared component access. Environment values,
message types and spaces each own a channel. Accessing an environment value orders
systems by id; to run a writer before a reader with a lower id, put the value's
channel into `produces` and `consumes`.

## Boundaries

A **boundary** is a model-owned resource written during a stage and made visible
at the stage edge; message buffers and spaces are boundaries.
Boundary writes are staged per worker during parallel execution and merged at the
stage edge in the order of where they were made (system, query, data block), so
concurrent writers do not contend and the merge does not depend on the thread
count.

## Activation order and the seed

A system's **activation order** decides how its queries visit entities:
`Sequential` (storage order), `ShuffleChunks`, or `ShuffleFull`. The shuffles
draw a new order every tick from the seed, the tick, the system, the archetype
and the chunk, so they are reproducible and independent of the thread count.
The seed set with `ModelBuilder::with_seed` feeds both the activation order and
each system's run context. See
[reproducibility](../reproducibility/guarantees.md).

## Inspecting the plan

A built [`Model`] prints its execution plan as text or as a Graphviz DOT graph,
which shows the stage each system is placed in:

```rust,ignore
println!("{}", model.execution_plan_text());
```

[`Model`]: https://docs.rs/syren/latest/syren/model/struct.Model.html
