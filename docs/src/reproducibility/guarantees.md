# Reproducibility

A Syren model run with the same inputs produces the same outputs, bit for bit,
regardless of the number of threads.

## What the framework guarantees

Given the same crate version, feature set, seed, shard count, and initial state:

- **Thread-count invariance.** The trajectory is identical on one worker or many.
  Every query cuts its rows into blocks that depend only on the data (see
  [execution blocks](#execution-blocks)); the thread count only decides which
  worker runs which block.
- **Deterministic reductions.** `reduce_read`, `reduce_read2` and
  `reduce_abstraction` fold each block into its own partial and combine the
  partials in block order, so a floating-point `Sum` is bit-identical at any
  thread count. They always visit storage order, whatever the activation order.
- **Deterministic structural changes.** Deferred commands are applied in the
  order of where they were issued: by system id, then by query within the
  system's run, then by block, and within a block in program order. Spawned
  entities, their ids, and their storage order are therefore the same at any
  thread count. When two commands conflict, the later one wins. Commands of a
  query issued inside another query's closure are ordered at that point of the
  outer block, and commands issued outside any system keep program order.
  Commands deferred with `defer_keyed` apply after the other commands of their
  system, in ascending key order, whichever query, block or thread issued them.
- **Deterministic message delivery.** Messages are delivered in the same order
  as commands are applied, and keyed specialisations keep that order inside
  each bucket, cell and inbox. Messages emitted with `emit_keyed` are delivered
  after all other messages of their type, in ascending key order.
- **Deterministic entity ids.** Spawns are striped across a fixed number of
  shards. Models that do not set a shard count use `DEFAULT_SHARDS` (64), which
  does not depend on the thread pool. The shard count is part of a run's
  provenance.
- **Deterministic scheduling.** The scheduler produces the same stages every
  run. Conflicting systems keep system-id order unless an explicit ordering says
  otherwise. When a stage fails, the error of the lowest system id is reported
  and the commands its systems deferred are discarded. A panicking system
  discards them too, and the panic propagates.
- **Deterministic environment values.** Systems that access the same
  environment key run in system-id order when at least one of them writes it, and
  a value can be written only from a system's own body, not from a query closure.
  Writes are immediate and are kept when the stage fails, like component writes.
- **Deterministic activation order.** `ShuffleChunks` and `ShuffleFull` draw a
  new visit order every tick from `(seed, tick, system, archetype, chunk)`, the
  same for a given tick in every run.
- **Deterministic randomness.** Draws taken through `DetRng::from_context` depend
  only on `(seed, tick, system_id, salt)`.
- **Deterministic lifecycle hooks and spaces.** Hooks run in the order in which
  commands created and removed agents. Space queries return agents by cell and
  within a cell by entity id.
- **Deterministic errors.** A fallible query reports the error of the lowest
  failing block. Blocks that ran before or alongside it keep their writes.

The macroeconomy example's test suite checks this directly: the same seed
produces an identical trajectory at one and eight threads, and distinct seeds
diverge. The crate's `determinism_invariance` tests check each mechanism at
1, 2, 4 and 8 threads.

## Execution blocks

A query visits its matched archetypes in ascending id order, each archetype's
chunks in storage order (or the activation order), and each chunk in blocks of
`REDUCTION_BLOCK_ROWS = 2048` rows. The block size is part of the numerical
contract: changing it changes the low bits of floating-point reductions, so it
is fixed and never derived from the machine. The minimum number of rows given
to one parallel task is a separate tuning constant that does not affect
results.

## What is outside the guarantee

- **Unkeyed commands and messages of tasks the model spawns itself.** Code the
  model runs in its own tasks or threads (for example a `par_iter`, a
  `rayon::join` or a `std::thread::scope` within a system or a query closure)
  has no position the data defines, so where its commands and messages sort is
  unspecified. Commands deferred through the handle the system received still
  belong to that system. Queries issued from such tasks use the system's
  activation order and declared access.
- **Unkeyed commands and messages of concurrent queries.** Two queries one
  system issues at the same time (for example in the arms of a `rayon::join`)
  have no defined order relative to each other. Commands the system defers after
  both follow both; where unkeyed messages it emits after them sort is
  unspecified until its next query. Queries issued one after another are
  ordered.

  For both, use `ECSReference::defer_keyed` and `MessageBufferSet::emit_keyed`
  with distinct keys derived from the data; their order is inside the guarantee.
  Items that share a key keep program order when a single task or query block
  issued them; the order between different tasks, or between concurrent queries,
  is unspecified.
- **Per-worker scratch state.** `worker_id()` selects a scratch slot; it is not
  an order. Combining per-worker partial results in worker order is not
  reproducible. Combine per-entity values in entity order, or use a reduction.
- **GPU execution.** What a shader computes depends on the adapter and driver; see
  [sources of nondeterminism](nondeterminism.md). Which systems are dispatched in
  which order, and the order of the messages they emit into fixed slots, do not.
  Where a channel is finalised affects timing only. Messages appended with
  `AppendUnordered` have no defined order.
- **Environment writes from tasks a system spawns.** `EnvView::set` called from
  a `rayon` task or a thread of the system's own is not allowed and not always
  detected.

## What the model must do

The guarantee holds only if model code follows these rules:

- **Draw randomness through `DetRng`**, keyed on the run context. A thread-local
  or shared mutable generator produces draws in an order that changes with the
  thread count.
- **Salt per-agent draws with the agent's identity** (`entity.to_raw()` or a
  model id), not with the loop index, so a draw does not depend on the order the
  agent is visited in.
- **Keep parallel accumulations order-independent.** Use the reduction APIs for
  sums. Floating-point addition is not associative, so summing into shared or
  per-worker accumulators in completion order drifts with the thread count.
  Order-independent operations, such as maxima, are already safe.
- **Collect order-sensitive sets by a stable key.** When a system gathers rows
  whose order matters, sort by a model identifier rather than the order they were
  produced in.

## Setting the seed

Set the seed once, on the builder:

```rust,ignore
let model = ModelBuilder::new().with_seed(config.seed) /* ... */ .build()?;
```

The seed reaches every system as `RunContext::simulation_seed`. A run is
described by its seed together with the version, features, shard count, and
initial state; see [run provenance](provenance.md).
