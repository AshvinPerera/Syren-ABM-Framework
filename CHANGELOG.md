# Changelog

## Unreleased (0.7.0)

This release makes model results independent of the thread count in every
mechanism the engine controls, closes several ways safe code could corrupt
memory, and makes fragmented and structurally busy models much faster.
**Trajectories change once** for most models (see *Results that change*);
after this release they are bit-identical at any thread count.

### Results that change

Every change below alters trajectories of existing models, once. Re-check
calibrated numbers after upgrading.

- **Reductions** fold fixed blocks of 2048 rows and combine the block partials
  in order, so a floating-point `Sum` differs in its low bits from earlier
  releases but is now identical at any thread count.
- **Deferred commands** are applied in the order of where they were issued
  (system id, query, data block, program order) instead of arrival order;
  commands of a query nested in another query's closure apply at that point
  of the outer block. Spawn order, entity ids, and storage order change.
- **Messages** are delivered in that same order instead of worker order.
- **Default shard count.** `ModelBuilder` without `with_shards` uses the fixed
  `DEFAULT_SHARDS` (64) instead of the Rayon pool size, so entity ids (and any
  `DetRng` salted with `to_raw()`) no longer depend on the thread count. Fresh
  entity slots are allocated in ascending index order.
- **Shuffled activation orders** (`ShuffleChunks`, `ShuffleFull`) draw a new
  order every tick, mixing the tick into the seed, instead of repeating one
  order for the whole run. Reductions always visit storage order.
- **Scheduler packing.** Systems whose component access conflicts always run
  in system-id order (unless a channel or `add_ordering` orders them the other
  way), and ready systems on the longest dependency chain are packed first.
  Some stage compositions change.
- **Commands on dead entities** are no-ops instead of aborting the drain (see
  *Changed*).

### Added

- `ECSReference::defer_keyed` and `MessageBufferSet::emit_keyed` /
  `MessageEmitter::emit_keyed`: order commands or messages by a caller-chosen
  key, identically at any thread count, also when they come from tasks a system
  spawns or from queries it issues concurrently. The keyed commands of a system
  apply after its other commands; the keyed messages of a type are delivered
  after its other messages. The order of unkeyed commands and messages from
  such tasks and queries is unspecified.
- `ECSReference::for_each_fallible::<P, _>`, the fallible form of `for_each`.
- `Scheduler::allow_undeclared_access(bool)` (see *Breaking changes*).
- `Scheduler::set_seed` (replacing `seed`) and
  `Scheduler::unproduced_consumed_channels`.
- `CommandEvents::stale` (`StaleCommands`): per-kind counts of commands that
  targeted dead entities. `ECSData::set_strict_commands(true)` turns those
  into `StaleEntity` errors.
- `ComponentRegistry::mark_gpu_safe::<T: GPUPod>()` (replacing the id-based
  form).
- `advanced::DEFAULT_SHARDS`; `AccessKind`, `InvalidAccessReason`,
  `CommandEvents`, `SpawnEvent`, `DespawnEvent` and `StaleCommands` at the
  crate root; public `AccessSets::component_conflict`.
- `BoundaryContext::empty`, for driving a boundary resource directly in tests
  and benchmarks.
- `SpatialConfig::validate`; `as_slice()` and an exact `len()` on every
  message iterator.
- Errors: `ExecutionError::UndeclaredAccess`, `ExecutionError::RowOutOfRange`,
  `SpawnError::ArchetypeCapacityExceeded`,
  `MoveError::UnexpectedAddedComponent`, `MessagingError::ZeroSizedMessage`,
  `MessagingError::CapacityOverflow`.

### Breaking changes and migration

- **Declared access is enforced.** Every query a scheduled system issues, and
  every `read_entity_component`, must stay within the system's `AccessSets`
  (a write declared as a write; a read declared as a read or a write).
  Otherwise the call returns `ExecutionError::UndeclaredAccess`. Fix the
  declaration (prefer `FnSystem::from_queries`), or call
  `scheduler.allow_undeclared_access(true)` while migrating.
- **Conflicting borrows fail immediately.** The borrow tracker's default spin
  limit is 0, so two conflicting queries running at once (only possible
  inside one system, or with undeclared access allowed) return
  `BorrowConflict` at once instead of after a timing-dependent wait.
- **Structural changes never wait for readers.** `with_exclusive` and
  `apply_deferred_commands` return `StructuralMutationDuringIteration` if any
  query or read phase is active, including on the calling thread, instead of
  blocking.
- **`mark_gpu_safe(id)` is now `mark_gpu_safe::<T>()`** and requires
  `T: GPUPod`.
- **`Scheduler::run()` advances its tick.** Systems see tick `0, 1, 2, …` on
  successive `run()` calls instead of `0` every time.
- **Worker ids are process-unique, not pool-relative.** `worker_id()` values
  can exceed `max_workers()` and are never an order; index per-worker state
  by them only as scratch slots.
- **Zero-sized message types are rejected** at registration
  (`ZeroSizedMessage`); use a one-byte payload. Capacities that cannot be
  allocated are rejected (`CapacityOverflow`), as are spatial grids with
  non-finite or non-positive dimensions, no cells, or more than `u32::MAX`
  cells.
- **Reading a message type with the wrong specialisation** returns
  `WrongSpecialisation` instead of an empty iterator.
- `TypeErasedAttribute` is sealed and gains `element_size`, `empty_like`,
  `swap_remove_held_dyn` and `drop_held_dyn`; `extend_from_rows_dyn` and
  `swap_remove_forgotten_dyn` are `unsafe`; `extend_permuted_from_vec_any` takes
  the values by mutable reference with their count, and leaves values the order
  does not name in place.
  `advanced::ChunkBorrow::writes` holds `(ptr, len)` pairs.
  `LockedAttribute::try_read` returns an `Option`.
  `Archetype::update_entity_on_row_move` is removed.
- **Error payloads are boxed**, so results stay small. Code that constructs
  them, or destructures a payload by value, needs a dereference:
  - `ECSError::{Environment, Messaging, Agent}` hold a `Box` of the layer's
    error;
  - `AttributeError::{Position, TypeMismatch}`,
    `SpawnError::{Registry, StoragePushFailedWith, StorageSwapRemoveFailed}` and
    the `source_error` of `MoveError::{PushFailed, PushFromFailed,
    SwapRemoveError}` hold a `Box`;
  - `ExecutionError::SystemRuntime` and the `message` of
    `ExecutionError::{GpuInitFailed, GpuDispatchFailed}` are `Box<str>`;
  - `ExecutionError::QueryTypeMismatch` is a tuple variant holding a
    `Box<QueryTypeMismatchError>` with the former fields.
- `AttributeError` is no longer `Copy`; clone it.
- `SpawnError::InvalidShardCount::requested` is a `usize`, and
  `SpawnError::MissingComponent` has no `type_id`.
- `MoveError::BatchWouldEmptyEntity` (see *Changed*) and
  `MoveError::MetadataFailure` are removed.
- `Archetype` is no longer `UnwindSafe`; wrap it in `AssertUnwindSafe` to move
  it through `catch_unwind`.
- `CommandEvents` has a new public field; construct it with
  `..Default::default()`.
- `Scheduler::seed` is deprecated in favour of `set_seed`.

### Changed

- **Commands on dead entities are counted no-ops.** `Despawn`,
  `DespawnTagged`, `Add`, `Remove` and `Set` on an entity that is already
  dead, and dead entities in `DespawnBatchTagged`, `AddComponentBatch` (with
  their values) and `RemoveComponentBatch`, no longer abort the drain; they are
  counted in `CommandEvents::stale`.
- **Removing an entity's last component** despawns it and reports a
  `DespawnEvent`, per entity and in `RemoveComponentBatch` (an error in 0.6.0).
- **`RemoveComponentBatch` is atomic:** a duplicate entity in any archetype
  group fails the command before anything changes.
- **A failing stage** reports the error of the lowest system id and discards
  the commands its systems deferred; commands deferred earlier stay queued. A
  stage in which a system panics discards its commands too, and the panic
  propagates. Discarding needs no exclusive access, so it also holds while
  another thread reads the world, and it covers exactly the failed run.
- Fallible queries report the error of the lowest failing data block, the
  same at any thread count.
- Queries issued from threads a system spawns use the system's activation
  order, run context and declared access.
- Spatial queries no longer include the row and column of cells just beyond
  the query's bounding box.
- Panics inside a query closure no longer poison component columns.

### Fixed

- A `BuiltQuery` built from a forged `ComponentDesc`, or from another world's
  registry, is rejected with `QueryTypeMismatch` instead of reading and
  writing out of bounds.
- `WorkerStage` (and every per-worker staging buffer) is sound when threads
  from several Rayon pools push concurrently.
- A component whose `Drop` panics is never dropped twice by removal,
  truncation, clearing, `Set`, despawn or batch migration, and a despawn leaves
  columns, metadata and entity locations consistent when it does.
- Commands deferred by tasks a system spawns belong to that system, whichever
  thread executes the task: they are ordered and discarded with it.
- A value of the wrong type supplied to a component move is reported with its
  real type.
- Impure `bucket_key`/`position` implementations can no longer write outside
  the message buffer; keys are evaluated once.
- Message buffer arithmetic is overflow-checked; zero-sized message types can
  no longer reach the allocator.
- GPU message bytes are copied only for GPU-backed (`Pod`) message types.
- The 65,537th archetype returns `ArchetypeCapacityExceeded` instead of
  silently aliasing archetype 0.
- `Archetype::chunk_valid_length` returns `0` for chunks past the end,
  including on an empty archetype.
- A nested read phase on a thread that already holds it can no longer
  deadlock behind a structural change.
- A spawn batch that fails on a shard lock releases every entity it
  allocated.

### Performance

- Queries plan rows across all matched archetypes and run them in one
  parallel scope: 64 archetypes of 1,500 rows scale about 6.5-7× at 8 threads
  (about 1× in 0.6.0).
- Entity-aware queries borrow entity slices instead of copying them
  (1M rows: the cost of a plain query, where 0.6.0 took at least 7× as long).
- Per-entity `Spawn`/`Add`/`Remove` runs are applied as batches: about 300 ns
  per entity, 1.2× (spawn) to 2.5× or more (add, remove) faster than 0.6.0.
- Targeted message finalisation uses a radix sort and a sorted recipient
  list (1M messages to 100k recipients: 205 → 19 ms); bucket and spatial
  finalisation evaluate keys once and use a parallel counting sort above 64k
  messages. Channels finalised at the same boundary are processed in parallel.
- `emit` no longer looks up a global registry per message (39 → 8 ns).
- `ShuffleFull` builds each chunk's permutation once per query.
- Column storage starts small and grows to full chunks, and an emptied
  column keeps one chunk for reuse: 60 one-entity archetypes use 0.3 MiB
  instead of 45 MiB.
- `WorkerStage` slots are cache-line aligned and need no mutex.

## 0.6.0 — 2026-08-15

First release under the crate name `syren`. It renames the crate, adds
a model-wide seed API, migrates the macroeconomy example onto it, introduces an
introductory example and a full documentation system, and establishes CI,
governance, and packaging. See the migration notes at the end of this section.

### Added

- **Introductory example `first_model`** (`cargo run --example first_model
  --features model`): a population of random walkers that demonstrates the
  smallest end-to-end path — component registration, `ModelBuilder`, a system
  whose access is derived from its query, per-entity deterministic RNG from the
  run context, and a `Welford` reduction for count, mean, and variance. Its
  source is marked with `ANCHOR` comments so the guide includes compiled code.
- **Model-wide seed API.** `ModelBuilder::with_seed(u64)` sets a global RNG
  seed and `Model::seed()` returns it. The seed is applied to the root
  scheduler and every shared sub-scheduler at build time, reaching systems as
  `RunContext::simulation_seed`; combined with `DetRng::from_context`, model
  draws are reproducible for a given seed independently of the thread count.
  Nested models are isolated worlds and keep the seed configured by their own
  builders. The default seed is `0`.

### Breaking changes and migration

- **Crate renamed `abm_framework` → `syren`.** Update dependency declarations
  and imports: `use abm_framework::…` becomes `use syren::…`. The library name,
  the public module paths, and the documentation URL all change accordingly.
  The crate was not previously published to crates.io, so no released version
  is affected.

### Changed

- Renamed the Sugarscape example source `sugarscape_v2.rs` to `sugarscape.rs`
  and corrected the target name in its usage text and README. The Cargo example
  target remains `sugarscape` (`cargo run --example sugarscape`).
- Migrated the macroeconomy example onto `ModelBuilder::with_seed(config.seed)`,
  removing its manual `MacroRng` seed fold. The model seed now reaches the draw
  sites through `RunContext::simulation_seed`. **This changes the trajectory
  produced for a given numeric seed** versus 0.5.0; determinism is unchanged
  (a fixed seed reproduces exactly at any thread count, and distinct seeds
  diverge). The measured 40-quarter fixture figures in the example docs were
  regenerated.

### Fixed

- A model with no GPU systems no longer initialises a GPU adapter during
  `tick`. The per-stage GPU download step returned early only after opening the
  device; it now returns before touching the device when there is no GPU work,
  so CPU-only models run under the `gpu` feature on machines without an adapter.
- Updated `crossbeam-epoch` to 0.9.20 to resolve RUSTSEC-2026-0204.
- The macroeconomy stdout CSV header no longer contains an embedded newline; it
  prints as a single physical line. The headline, aggregate-trace, and
  firm-trace column names are each defined once and shared with their row
  builders (`examples/macroeconomy/output.rs`), and the example tests assert
  every header is one line, has unique names, and matches its row's field count.

### Documentation

- Rewrote the README as a project landing page (purpose, status, capabilities,
  installation, a short example, and links) and moved the architecture,
  performance, testing, benchmarking, profiling, and layout material into the
  guide.
- Added an mdBook user and contributor guide under `docs/`: getting started,
  core concepts, how-to recipes, the science of reproducibility and provenance,
  a reference section, and contributor documentation. Getting-started code is
  included from the compiled `first_model` example.
- Rewrote the crate-level rustdoc page around installation, features, the
  first-model path, determinism, and stability.

### Internal

- Added community and governance files: `CONTRIBUTING.md` (setup, checks,
  documentation, pull-request process, and the API-stability and release
  policies), `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `SECURITY.md`
  (private vulnerability reporting), `CITATION.cff`, `CODEOWNERS`, issue forms,
  and a pull-request template.
- Added GitHub Actions CI (third-party actions pinned to commit SHA):
  formatting, clippy, the explicit feature matrix, MSRV checks on Rust 1.87
  (library, no-features and all-features), benchmark compilation, strict
  rustdoc, `cargo package` with content assertions, and an external-consumer
  smoke build against the packaged artifact. A manual workflow runs the GPU
  tests on a self-hosted runner.
- Added a Pages workflow that builds the mdBook guide, checks internal links,
  and deploys it to GitHub Pages on the default branch; a weekly RustSec audit
  workflow; and Dependabot updates for Cargo and GitHub Actions.
- Pinned the development toolchain to Rust 1.91.1 (`rust-toolchain.toml`) with
  `rustfmt` and `clippy`; the library MSRV remains 1.87.
- Resolved strict `clippy` (`--all-targets --all-features -D warnings`) and
  strict rustdoc findings without relying on APIs newer than the MSRV.
- Replaced the packaging `exclude` list with an `include` allow-list and added
  crates.io `keywords`/`categories` and docs.rs metadata.

## 0.5.0 — 2026-07-05

Performance-focused release following a full code review. Steady-state
iteration, parallel scaling for mid-sized populations, bulk spawning,
despawn batching, message emission, and metadata memory were all reworked.
Several APIs changed shape; migration notes below.

Reference numbers from a 24-thread machine (release builds):

| Path | 0.4.0 | 0.5.0 |
| --- | --- | --- |
| 100k-agent compute-heavy system pass | 18.0 ms (single-threaded) | 2.4 ms (7.7× vs single thread) |
| 1M-agent trivial pass, generic `for_each` | 0.85 ms | 0.26 ms |
| 1M-agent trivial pass, `for_each_r1w1` | 0.14 ms | 0.10 ms |
| Spawn 1M agents × 3 components | 795 ms | 34.7 ms |
| Despawn 4096 agents (batched command) | 818 µs | 358 µs |
| Emit 1M brute-force messages | 28.5 ms | 2.4 ms (via `MessageEmitter`) |
| Entity back-map metadata per chunk | 256 KiB | 128 KiB |

### Performance

- **Row-range work planner.** Parallel iteration no longer floors task
  granularity at 8 chunks (131,072 rows). Chunks are split into row ranges
  targeting `2 × threads` tasks with a 2,048-row minimum, so populations from
  ~10k agents up scale across all cores. Applies to all `for_each` variants
  and reductions; activation-order semantics and fallible error determinism
  are unchanged.
- **Columnar bulk spawn.** `SpawnBatch` columns are single type-erased
  `Vec<T>`s copied into chunk storage in runs; entities are allocated in bulk
  (one lock per shard) and metadata committed in one pass. Batch application
  is atomic: any failure truncates appended columns and releases allocated
  handles.
- **Batched despawn.** `Command::DespawnBatchTagged` resolves and validates
  every handle up front, then removes rows per archetype in descending row
  order under once-per-batch column locks, with shard operations grouped.
- **`MessageEmitter`.** `MessageBufferSet::emitter(handle)` resolves the
  calling thread's staging slot once; `emit()` on the returned (`!Send`)
  emitter is a direct buffer push.
- **Static-dispatch `for_each`.** The generic tuple API now takes the closure
  by value with a `Fn(P::Item<'_>)` bound (GATs) instead of `&dyn Fn`,
  letting the compiler inline and vectorise per-row bodies.
- **Entity back-map halved.** Archetype row→entity metadata stores `Entity`
  with a placeholder sentinel instead of `Option<Entity>` (8 bytes/slot
  instead of 16). The sentinel bit pattern is made unreachable by skipping
  `VersionID::MAX` during handle recycling.
- **Chunk hysteresis.** Component columns keep one retired chunk as a spare,
  eliminating alloc/free churn when populations oscillate across a chunk
  boundary.
- **GPU dirty precision.** Structural commands invalidate only the archetypes
  they touched instead of every archetype.
- Query-match cache hands out `Arc<[ArchetypeID]>`; boundary handles cache
  their typed pointer at construction.

### Fixed

- `Attribute::swap_remove` / `take_swap_remove` return
  `AttributeError::Position` instead of panicking when `row >= CHUNK_CAP`
  aliases past the bounds check.
- Spatial queries whose circle lies entirely outside the grid return no
  messages instead of aliasing into unrelated rows through the flat cell
  index.
- `QueryBuilder::read_id` / `write_id` reject descriptors with no assigned
  `ComponentID` instead of silently querying component `0`.
- Borrow-conflict diagnostics report the actual holder under CAS contention.
- Reduction partials no longer `unwrap()` a possibly poisoned mutex.
- The `tick` benchmark no longer times world teardown; a steady-state
  variant was added for regression tracking.

### Added

- `DetRng`: deterministic, seed-keyed RNG for model systems
  (`DetRng::from_context(run_context, salt)`), replacing the orphaned and
  never-compiled thread-local RNG the docs used to describe. Thread-local
  RNGs are not reproducible under Rayon work stealing; `DetRng` is.
- Tuple iteration now covers every arity up to four reads and four writes
  (previously capped at two of each, with gaps such as 3-read + 1-write).
- `SpawnBatch` / `BatchColumn` re-exported at the crate root.
- Benchmarks: `parallel_scaling`, `spawn_batch_*`, `despawn_batch_4096`,
  `emit_per_call_1M` / `emit_cached_emitter_1M`.

### Breaking changes and migration

- **Generic `for_each` family** (`for_each`, `for_each_entity`,
  `for_each_entity_fallible`): closures are passed by value and the closure
  type is a second inferred parameter.

  ```rust
  // 0.4.0
  world.for_each::<(Read<Prod>, Write<Wealth>)>(q, &|(p, w)| { w.value += p.rate; })?;
  // 0.5.0
  world.for_each::<(Read<Prod>, Write<Wealth>), _>(q, |(p, w)| { w.value += p.rate; })?;
  ```

  Item shapes are unchanged (bare `Read<A>` yields `&A`; tuples yield tuples,
  including 1-tuples for `(Read<A>,)`).
- **`QueryBuilder::read_id` / `write_id`** return `ECSResult<Self>`; add `?`.
  `QueryComponent::from_desc` likewise returns a `Result`.
- **`AgentTemplateBuilder::with_component_factory`** is typed:
  `with_component_factory<T>(id, || T { .. })` instead of passing a boxed
  `DefaultFactory`. This lets templates derive columnar defaults for batch
  spawns.
- **`BatchColumn`** now carries `values: Box<dyn Any + Send>` (one `Vec<T>`
  per column) plus `len`, instead of `Vec<Box<dyn Any + Send>>`.
  `AgentBatch::set_column::<T>(id, Vec<T>)` is unchanged at the call site and
  is the recommended way to build batches.
- **`Command::DespawnBatchTagged`** is atomic: a stale or duplicate handle
  fails the whole batch before any despawn (previously it failed midway,
  leaving earlier despawns applied).
- `Entity` version space excludes `VersionID::MAX` (handles recycle through
  it transparently; only code that fabricated raw all-ones handles could
  notice).

## 0.4.0

Prior release. See git history.
