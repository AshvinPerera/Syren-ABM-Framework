//! Draining structural commands: one command per entity, batch commands,
//! batches over several archetypes, and interleaved command kinds.

use std::sync::{Arc, RwLock};

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use syren::{advanced::EntityShards, Command, ComponentID, ComponentRegistry, ECSManager, Entity};

mod common;
use common::column;

const SMALL: usize = 4_096;
const LARGE: usize = 65_536;
const ARCHETYPES: usize = 4;

#[derive(Clone, Copy)]
struct Core {
    _value: u32,
}

#[derive(Clone, Copy)]
struct Added {
    _value: u32,
}

#[derive(Clone, Copy)]
struct Kind<const N: usize> {
    _kind: u8,
}

struct Setup {
    registry: Arc<RwLock<ComponentRegistry>>,
    core: ComponentID,
    added: ComponentID,
    kinds: [ComponentID; ARCHETYPES],
}

impl Setup {
    fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let core = registry.register::<Core>().unwrap();
        let added = registry.register::<Added>().unwrap();
        let kinds = [
            registry.register::<Kind<0>>().unwrap(),
            registry.register::<Kind<1>>().unwrap(),
            registry.register::<Kind<2>>().unwrap(),
            registry.register::<Kind<3>>().unwrap(),
        ];
        registry.freeze();
        Self {
            registry: Arc::new(RwLock::new(registry)),
            core,
            added,
            kinds,
        }
    }

    /// World whose entities have `Core` and one of four marker components, so
    /// that consecutive entities of the returned list are in different
    /// archetypes.
    fn world(&self, entities: usize) -> (ECSManager, Vec<Entity>) {
        let world =
            ECSManager::with_registry(EntityShards::new(4).unwrap(), Arc::clone(&self.registry));
        let ecs = world.world_ref();
        for i in 0..entities {
            let mut bundle = syren::Bundle::new();
            bundle.insert(self.core, Core { _value: i as u32 });
            let kind = i % ARCHETYPES;
            match kind {
                0 => bundle.insert(self.kinds[0], Kind::<0> { _kind: 0 }),
                1 => bundle.insert(self.kinds[1], Kind::<1> { _kind: 0 }),
                2 => bundle.insert(self.kinds[2], Kind::<2> { _kind: 0 }),
                _ => bundle.insert(self.kinds[3], Kind::<3> { _kind: 0 }),
            }
            ecs.defer(Command::Spawn { bundle }).unwrap();
        }
        let events = world.apply_deferred_commands().unwrap();
        let entities = events.spawned.iter().map(|event| event.entity).collect();
        (world, entities)
    }

    fn add_one(&self, entity: Entity) -> Command {
        Command::Add {
            entity,
            component_id: self.added,
            value: Box::new(Added { _value: 1 }),
        }
    }

    fn add_batch(&self, entities: Vec<Entity>) -> Command {
        let values = column(self.added, vec![Added { _value: 1 }; entities.len()]);
        Command::AddComponentBatch {
            entities,
            component_id: self.added,
            values: values.values,
            len: values.len,
        }
    }
}

fn drain(world: &ECSManager, commands: impl IntoIterator<Item = Command>) {
    let ecs = world.world_ref();
    for command in commands {
        ecs.defer(command).unwrap();
    }
    world.apply_deferred_commands().unwrap();
}

/// Times deferring and draining the commands that `commands` builds for a
/// fresh world; `prepare` runs before the timed region.
fn bench_drain(
    c: &mut Criterion,
    group: &str,
    name: &str,
    entities: usize,
    prepare: impl Fn(&Setup, &ECSManager, &[Entity]),
    commands: impl Fn(&Setup, Vec<Entity>) -> Vec<Command>,
) {
    let setup = Setup::new();
    let mut group = c.benchmark_group(group);
    group.throughput(Throughput::Elements(entities as u64));
    group.sample_size(30);
    group.bench_function(format!("{name}/{entities}"), |b| {
        b.iter_batched(
            || {
                let (world, entities) = setup.world(entities);
                prepare(&setup, &world, &entities);
                let commands = commands(&setup, entities);
                (world, commands)
            },
            |(world, commands)| {
                drain(&world, commands);
                world
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

fn per_entity_commands(c: &mut Criterion) {
    let nothing = |_: &Setup, _: &ECSManager, _: &[Entity]| {};
    let add_all = |setup: &Setup, world: &ECSManager, entities: &[Entity]| {
        drain(world, entities.iter().map(|&entity| setup.add_one(entity)));
    };
    for entities in [SMALL, LARGE] {
        bench_drain(c, "structural", "add", entities, nothing, |setup, list| {
            list.into_iter().map(|e| setup.add_one(e)).collect()
        });
        bench_drain(
            c,
            "structural",
            "remove",
            entities,
            add_all,
            |setup, list| {
                list.into_iter()
                    .map(|entity| Command::Remove {
                        entity,
                        component_id: setup.added,
                    })
                    .collect()
            },
        );
        bench_drain(c, "structural", "set", entities, nothing, |setup, list| {
            list.into_iter()
                .map(|entity| Command::Set {
                    entity,
                    component_id: setup.core,
                    value: Box::new(Core { _value: 1 }),
                })
                .collect()
        });
        bench_drain(c, "structural", "despawn", entities, nothing, |_, list| {
            list.into_iter()
                .map(|entity| Command::Despawn { entity })
                .collect()
        });
        bench_drain(
            c,
            "structural",
            "interleaved_add_set_despawn",
            entities,
            nothing,
            |setup, list| {
                list.into_iter()
                    .enumerate()
                    .map(|(i, entity)| match i % 3 {
                        0 => setup.add_one(entity),
                        1 => Command::Set {
                            entity,
                            component_id: setup.core,
                            value: Box::new(Core { _value: 1 }),
                        },
                        _ => Command::Despawn { entity },
                    })
                    .collect()
            },
        );
    }
}

fn batch_commands(c: &mut Criterion) {
    let nothing = |_: &Setup, _: &ECSManager, _: &[Entity]| {};
    let add_all = |setup: &Setup, world: &ECSManager, entities: &[Entity]| {
        drain(world, [setup.add_batch(entities.to_vec())]);
    };
    for entities in [SMALL, LARGE] {
        bench_drain(
            c,
            "structural",
            "add_batch",
            entities,
            nothing,
            |setup, list| vec![setup.add_batch(list)],
        );
        bench_drain(
            c,
            "structural",
            "remove_batch",
            entities,
            add_all,
            |setup, entities| {
                vec![Command::RemoveComponentBatch {
                    entities,
                    component_id: setup.added,
                }]
            },
        );
        bench_drain(
            c,
            "structural",
            "despawn_batch",
            entities,
            nothing,
            |_, entities| {
                vec![Command::DespawnBatchTagged {
                    entities,
                    template_id: syren::AgentTemplateId(0),
                }]
            },
        );
    }
}

criterion_group!(benches, per_entity_commands, batch_commands);
criterion_main!(benches);
