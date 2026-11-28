# Queries and borrows

A **query** selects the entities that have a set of components and declares
whether each is read or written. Build one with [`QueryBuilder`], giving the
registry it resolves component types against:

```rust,ignore
let query = QueryBuilder::with_registry(registry)
    .read::<Position>()?
    .write::<Velocity>()?
    .build()?;
```

The result is a [`BuiltQuery`]: a resolved signature of component identifiers and
access modes. A built query is cheap to clone and can be reused across ticks.

## Iterating

A query runs against an [`ECSReference`], the handle to the world for the current
system. The `for_each` family walks every matching chunk:

- `for_each` iterates the declared components.
- The `for_each_entity_*` variants also pass the [`Entity`] for each row, for a
  per-agent computation that needs the entity's identity (for example, to salt a
  deterministic RNG).
- The `reduce_read` family folds a read query into an accumulator; see [reading
  results](../getting-started/results.md).

Iteration parallelises across chunks. Each closure sees only the rows in one
chunk, and reductions combine per-block partials in block order, so the work distributes across
threads without changing the result.

## Declared access and runtime borrow checks

A scheduled system declares the components it reads and writes in its
`AccessSets` (best derived from its queries with `FnSystem::from_queries`).
Every query the system issues, and every `read_entity_component`, is checked
against that declaration: a written component must be declared as a write, a
read one as a read or a write. An undeclared access returns
`ExecutionError::UndeclaredAccess` before anything is locked. Because the
scheduler never runs conflicting declarations together, this keeps systems from
racing on undeclared components. `Scheduler::allow_undeclared_access(true)`
switches the check off while a model's declarations are being corrected.

The compile-time borrow checker cannot see which components a query touches, so
Syren also enforces the aliasing rules at runtime. A borrow tracker records the
read and write borrows of every running query and rejects a conflicting one —
two writes to the same component, or a read overlapping a write — immediately
with `BorrowConflict`. With declarations enforced this only happens when one
system runs two conflicting queries at the same time.

## Errors in fallible queries

A fallible query (`for_each_fallible`, `for_each_*_fallible`) stops at the first
error of each block and reports the error of the lowest failing block in the
plan's data order, so the same error is reported at any thread count. Blocks
that ran before or alongside it keep their writes.

## Query shape and reductions

Some methods require a particular query shape. `reduce_read` expects exactly one
read component and no writes, and returns a shape error otherwise. This check
prevents a mis-built query from reading the wrong column.

[`QueryBuilder`]: https://docs.rs/syren/latest/syren/struct.QueryBuilder.html
[`BuiltQuery`]: https://docs.rs/syren/latest/syren/struct.BuiltQuery.html
[`ECSReference`]: https://docs.rs/syren/latest/syren/struct.ECSReference.html
[`Entity`]: https://docs.rs/syren/latest/syren/struct.Entity.html
