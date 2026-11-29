# Safety invariants

Syren uses `unsafe` in a small number of places to get columnar storage and
lock-free per-worker staging. Each use rests on an invariant that the surrounding
safe API upholds. This chapter records those invariants so that changes near them
are made deliberately.

## Type-erased columns

Component columns are stored type-erased and cast back to their concrete type
during iteration. The invariant: a column is only ever read as the type it
stores, and slices are sized from the column itself. Registration records the
type for each `ComponentID`, and the registry is frozen before the world runs.
Typed iteration validates the requested Rust types against the query; when the
query runs, every locked column is checked against the query's recorded element
type *and* size, so a query built from a forged descriptor or from another
world's registry is rejected with `QueryTypeMismatch` instead of being trusted.
`TypeErasedAttribute` is sealed, so only the crate's own columns can report
these properties.

## Columnar storage

A column (`Attribute<T>`) stores its values in chunks: every chunk except the
last holds `CHUNK_CAP` initialised rows, the last holds `last_chunk_length`, and
only the first chunk may be smaller than `CHUNK_CAP` (it grows geometrically
while it is the only chunk). The invariants:

- `length` always equals the number of initialised values, and nothing outside
  the initialised prefix is ever read as `T`.
- Every removal moves the value out first and updates `length` before any drop
  glue runs. A component whose `Drop` panics can therefore leak values, but no
  value is ever dropped twice, and the column stays consistent for the queries
  that follow.
- Batch migrations copy rows bitwise before committing. Until the commit, the
  source owns the values; the commit removes the source rows without dropping
  them, and values of removed components are dropped only after the world's
  metadata is consistent again.

## Phases and structural changes

Queries hold the world's read phase for their whole duration; structural
changes (`with_exclusive`, command drains) need the exclusive phase. The
invariant: no structural change overlaps a query. A structural change never
waits for readers - it fails with `StructuralMutationDuringIteration` - and the
read phase is re-entrant on the thread that holds it, so a nested read can never
deadlock behind a pending writer. The active-iteration counter is raised before
the read phase is taken, so no structural change can start in between.

## Runtime borrow checking

Because the compiler cannot see which components a query touches, aliasing is
enforced at runtime. The invariant: no two live borrows alias a component
incompatibly (two writes, or a read overlapping a write). Scheduled systems are
checked against their declared access on every query, and the scheduler never
runs conflicting declarations together; the borrow tracker is the backstop,
turning a conflicting borrow into an immediate `BorrowConflict` instead of a
data race. Borrows are released by RAII guards, including on unwind.

## Per-worker staging

Values produced inside a parallel stage (deferred commands, messages, space
reindexing) are written to per-worker slots without locking. Worker ids are
unique among live threads across every Rayon pool, and slots are allocated
lazily and never moved. The invariants: each slot is written only by the thread
whose id selects it, the write does not re-enter the slot table, and slots are
drained only while every writer is excluded - by `&mut` access, or for deferred
commands by the exclusive phase. A command is staged while its thread is in the
read phase of *that* world: inside a block of one of the world's queries, whose
query holds it, or by taking it for the duration of the call. While another
thread holds the exclusive phase, the command goes to a locked overflow list
instead.

## Batch atomicity

Batch spawn, despawn and component changes validate everything before they
mutate, and roll back appended data on a storage error. The invariant: a batch
either applies in full or leaves storage exactly as it was, so a failure never
exposes a partially constructed cohort.

## GPU byte copies

GPU components are copied to and from device buffers as raw bytes. The invariant:
only `GPUPod` types — fixed-layout, plain-old-data — are mirrored, so a byte copy
reconstructs a valid value. A component is marked GPU-safe only through
`register_gpu_component`, `ComponentRegistry::register_gpu::<T>` or
`ComponentRegistry::mark_gpu_safe::<T>`, and all three require `T: GPUPod`.
Message bytes are copied to the GPU only for GPU-registered message types, which
are `bytemuck::Pod` and so have no padding.

## When editing near unsafe

Each `unsafe` block in the source carries a comment stating the invariant it
relies on. A change near one must re-establish that the invariant still holds; the
surrounding safe API maintains it.
