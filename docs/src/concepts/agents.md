# Agents and lifecycle hooks

_Requires the `agents` feature (implied by `model`)._

At the ECS level, every agent is an entity with components. The **agent** layer
adds a naming and templating convention on top: a named kind of agent with a
fixed set of components, and bulk creation and destruction of that kind.

## Agent templates

An [`AgentTemplate`] names a kind of agent and lists its components. Build one
with the fluent builder and register it with the model:

```rust,ignore
AgentTemplate::builder("walker")
    .with_component::<Position>(position_id)?
    .with_capacity(count)
    .build()
```

Storage for the capacity is reserved when the first agent of the template is
spawned. `ModelBuilder::build` checks every template against the component
registry: each component id must be registered with the template's type, and a
template must have at least one component.

`ModelBuilder::register_agent_template` returns an [`AgentTemplateHandle`], which
is cheap to clone and can be moved into systems to spawn and despawn agents during
a tick. `with_agent_template` registers a template without returning the handle.

## Populations

For an initial population, use the bulk path:
`ModelBuilder::with_agent_population` materialises a whole component column at
once rather than spawning agents individually. See [initialise and mutate
populations](../how-to/populations.md).

At runtime, systems spawn agents through a template handle, one at a time
(`spawner`) or as a batch (`batch`). Code outside systems can also use
`Model::spawn_agent_batch` and `Model::despawn_agent_batch`, which apply at once.
A batch is atomic: it applies in full or, on error, not at all.

`Model::agents` lists the live agents of each template. It is updated after every
drain of deferred commands, whichever command created or removed the agent.

## Lifecycle hooks

A template can carry **lifecycle hooks** that fire when agents of that kind are
spawned or despawned. Hooks do not run inside a system; they fire at the
**scheduler boundary**, after the drain of deferred commands that spawned or removed
the agent. A despawn hook runs whichever command removed the agent.

In a hook, `ecs.run_context()` holds the model's seed, the current tick, and a
reserved system id (`SPAWN_HOOK_SYSTEM_ID` or `DESPAWN_HOOK_SYSTEM_ID`), so draws
through `DetRng::from_context` depend on the model's seed. Commands deferred by a
hook are applied by the next drain.

To apply deferred commands between ticks, call `Model::apply_deferred_commands`.
After `model.ecs().apply_deferred_commands()` the hooks run only at the model's
next drain.

## Agents versus raw entities

A model can also drop to the raw ECS and spawn entities directly. The agent layer
is optional and does not change how storage or scheduling work.

[`AgentTemplateHandle`]: https://docs.rs/syren/latest/syren/agents/struct.AgentTemplateHandle.html
[`AgentTemplate`]: https://docs.rs/syren/latest/syren/agents/struct.AgentTemplate.html
