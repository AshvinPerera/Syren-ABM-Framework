# Engine architecture

Syren is layered. The **engine** is the core ECS; the optional layers (model,
agents, environment, messaging, space, GPU, profiling) build on it behind
features. The ownership model — who holds what, and when it is fixed — is the
main thing to understand when reading the code.

## Ownership

- **`ComponentRegistry`** maps component types to identifiers and is **frozen**
  before the world runs. Freezing fixes storage layouts and query resolution
  once.
- **`EntityShards`** owns entity allocation, partitioned into shards that each
  have their own index space. It changes only in the exclusive phase; lookups take
  no lock.
- **Archetypes** own the columnar storage: one chunked attribute per component.
  An entity's components live in the archetype for its exact component set;
  changing that set migrates the entity.
- **`ECSManager`** ties these together into the world and exposes an
  `ECSReference` to systems.
- **`Scheduler`** owns the execution plan: it packs systems into stages from
  their declared access and channel constraints, and runs them.
- **Boundaries** (message buffers, spaces) are model-owned resources written
  during a stage and finalised at the stage edge.

## The tick

A tick runs sub-schedulers, then nested models, then the root scheduler. Within a
scheduler, stages run in sequence and the systems in a stage run in parallel over
Rayon. Structural mutation (spawns, despawns, migrations) is deferred and applied
at the scheduler boundary, keeping it out of the parallel region.

## Determinism

The framework is designed to be deterministic. Three mechanisms provide this:

- The scheduler produces the same stages and activation order every run.
- `DetRng` keys draws on `(seed, tick, system_id, salt)` rather than a shared
  stream, so work stealing does not change results.
- Parallel accumulation combines the partials of data blocks in block order.

The reproducibility guarantee rests on these invariants; see
[reproducibility](../reproducibility/guarantees.md) and [safety
invariants](../reference/safety.md).

## The model layer

The `model` layer wraps the engine: `ModelBuilder` registers components, agent
templates, environment keys, message types, sub-schedulers, and nested models,
validates them, and constructs a `Model`. It is where the seed is applied to the
root scheduler and shared sub-schedulers. The engine has no notion of agents or
environments; the model layer provides those on top of entities, components, and
boundaries.
