# Initialise and mutate populations

## Build an initial population in bulk

Build the starting population in bulk: build a `Vec` per component column and
pass each to `with_agent_population`. This materialises the columns once instead
of spawning agents individually.

```rust,ignore
let population: Vec<Position> = vec![Position { x: 0 }; 10_000];

let model = ModelBuilder::new()
    .with_component_registry(Arc::clone(&registry))
    .with_shards(EntityShards::new(1)?)
    .with_agent_template(
        AgentTemplate::builder("walker")
            .with_component::<Position>(position_id)?
            .with_capacity(population.len())
            .build(),
    )?
    .with_agent_population("walker", position_id, population)?
    .build()?;
```

For a multi-component template, call `with_agent_population` once per component,
each with a `Vec` of the same length. The builder groups columns by template name
and spawns each agent once with all of its columns. A second population for the
same component of a template is an error.

## Spawn and despawn at runtime

In a system, spawn agents through the handle that `register_agent_template`
returns. The agents exist after the next scheduler boundary, which is also where
lifecycle hooks run:

```rust,ignore
let person = builder.register_agent_template(template)?;
// in a system:
person.batch(births)?.set_column(age, vec![0u32; births])?.spawn(ecs)?;
person.despawn(ecs, entity)?;
```

Between ticks, `Model::spawn_agent_batch` and `Model::despawn_agent_batch` apply a
batch at once. An error means that the batch was not applied.

A batch is atomic: on error nothing of it remains. Prefer one batch over many
single spawns.

## Choosing shard count

`EntityShards::new(n)` fixes the number of shards. A shard addresses a bounded
number of entities, so size the shard count for the largest population the model
will hold. The macroeconomy example derives its shard count from the population;
see its `shards_for_population` for a worked rule.
