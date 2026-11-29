# Environments and space

## Environments

_Requires the `environment` feature (implied by `model`)._

An **environment** holds model-wide values — state that is not per-agent, such as
a price index, a policy rate, or an audit record. Values are keyed by name and
type. Register a key up front to get a typed handle ([`EnvKey`]):

```rust,ignore
let prices = builder.register_environment("prices", Prices::default())?;
```

A system declares the keys it reads and writes and accesses them through
`ecs.env()?`; an undeclared access is an error. Systems that access the same key
run in system-id order when at least one of them writes it (see
[scheduling](scheduling.md)). Writes take effect immediately and are kept when the
stage fails, like writes to components. See [use environment
values](../how-to/environment.md).

## Space

_Requires the `environment` feature (implied by `model`)._

The **space** layer provides spatial structure — a discrete grid and a continuous
2-D space — for models where agents have positions and interact by locality. A space
is a boundary resource with a channel: a system stages the agents' positions, the
index is built at the next boundary, and systems that consume the channel query a
complete, unchanging snapshot. `ModelBuilder::register_continuous_space` and
`register_grid_space` register a space and return its handle.

Within a cell, agents are ordered by entity id, so query results and their order are
the same at any thread count.

See [use grids and continuous space](../how-to/space.md).

[`EnvKey`]: https://docs.rs/syren/latest/syren/environment/struct.EnvKey.html
