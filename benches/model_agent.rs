//! Agent populations through the model layer: spawning, despawning and nested
//! models.

use std::hint::black_box;
use std::sync::{Arc, RwLock};

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use syren::advanced::EntityShards;
use syren::agents::AgentTemplate;
use syren::model::{Model, ModelBuilder, NestedModel};
use syren::{AccessSets, Command, ComponentID, ComponentRegistry, Entity, FnSystem};

const SMALL: usize = 4_096;
const LARGE: usize = 1_000_000;
const DEATHS: usize = 1_000;

#[derive(Clone, Copy, Default)]
struct Agent {
    _value: u32,
}

const TEMPLATE: &str = "agent";

/// Builder with one agent template, and the id of its component.
fn builder() -> (ModelBuilder, ComponentID) {
    let mut registry = ComponentRegistry::new();
    let component = registry.register::<Agent>().unwrap();
    registry.freeze();
    let template = AgentTemplate::builder(TEMPLATE)
        .with_component::<Agent>(component)
        .unwrap()
        .build();
    let builder = ModelBuilder::new()
        .with_component_registry(Arc::new(RwLock::new(registry)))
        .with_shards(EntityShards::new(4).unwrap())
        .with_agent_template(template)
        .unwrap();
    (builder, component)
}

fn empty_model() -> (Model, ComponentID) {
    let (builder, component) = builder();
    (builder.build().unwrap(), component)
}

fn populated_model(agents: usize) -> (Model, Vec<Entity>) {
    let (mut model, component) = empty_model();
    let entities = model
        .spawn_agent_batch(TEMPLATE, component, values(agents))
        .unwrap();
    (model, entities)
}

fn values(count: usize) -> Vec<Agent> {
    (0..count).map(|i| Agent { _value: i as u32 }).collect()
}

fn spawn_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("model_spawn");
    group.sample_size(20);
    group.throughput(Throughput::Elements(SMALL as u64));
    group.bench_function("spawner_and_tick_4096", |b| {
        b.iter_batched(
            empty_model,
            |(mut model, component)| {
                let template = model.agents().get(TEMPLATE).unwrap();
                for value in 0..SMALL as u32 {
                    template
                        .spawner()
                        .set(component, Agent { _value: value })
                        .unwrap()
                        .spawn(model.ecs().world_ref())
                        .unwrap();
                }
                model.tick().unwrap();
                model
            },
            BatchSize::SmallInput,
        );
    });
    for agents in [SMALL, LARGE] {
        group.throughput(Throughput::Elements(agents as u64));
        group.bench_function(format!("spawn_agent_batch/{agents}"), |b| {
            b.iter_batched(
                || (empty_model(), values(agents)),
                |((mut model, component), values)| {
                    let entities = model
                        .spawn_agent_batch(TEMPLATE, component, values)
                        .unwrap();
                    (model, entities)
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.bench_function("builder_population_1M", |b| {
        b.iter_batched(
            || (builder(), values(LARGE)),
            |((builder, component), values)| {
                builder
                    .with_agent_population(TEMPLATE, component, values)
                    .unwrap()
                    .build()
                    .unwrap()
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

fn despawn_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("model_despawn");
    group.sample_size(20);
    for agents in [SMALL, 65_536] {
        group.throughput(Throughput::Elements(agents as u64));
        group.bench_function(format!("despawn_agent_batch/{agents}"), |b| {
            b.iter_batched(
                || populated_model(agents),
                |(mut model, entities)| {
                    model.despawn_agent_batch(TEMPLATE, entities).unwrap();
                    model
                },
                BatchSize::PerIteration,
            );
        });
    }

    // A tick that applies 1,000 individual deaths, spread over the population.
    group.throughput(Throughput::Elements(DEATHS as u64));
    for agents in [50_000, 200_000] {
        for tagged in [false, true] {
            let name = if tagged { "template" } else { "untagged" };
            group.bench_function(format!("{name}_1000_deaths_of/{agents}"), |b| {
                b.iter_batched(
                    || {
                        let (model, entities) = populated_model(agents);
                        let ecs = model.ecs().world_ref();
                        let template = model.agents().get(TEMPLATE).unwrap();
                        for &entity in entities.iter().step_by(agents / DEATHS) {
                            if tagged {
                                template.despawn(ecs, entity).unwrap();
                            } else {
                                ecs.defer(Command::Despawn { entity }).unwrap();
                            }
                        }
                        model
                    },
                    |mut model| {
                        model.tick().unwrap();
                        model
                    },
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

/// Model whose only system computes for a few milliseconds on one thread.
fn busy_child(seed: u64) -> Model {
    ModelBuilder::new()
        .with_seed(seed)
        .with_system(FnSystem::new(0, "busy", AccessSets::default(), |_| {
            let sum = (0..4_000_000u64).fold(0u64, |acc, i| acc.rotate_left(5) ^ black_box(i));
            black_box(sum);
            Ok(())
        }))
        .build()
        .unwrap()
}

fn tick_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("model_tick");
    group.bench_function("empty_model", |b| {
        let mut model = ModelBuilder::new().build().unwrap();
        model.tick().unwrap();
        b.iter(|| model.tick().unwrap());
    });
    group.sample_size(20);
    for children in [1u64, 8] {
        group.bench_function(format!("nested_busy_children/{children}"), |b| {
            let mut builder = ModelBuilder::new();
            for child in 0..children {
                let name = format!("child{child}");
                builder = builder.with_nested_model(NestedModel::new(name, busy_child(child + 1)));
            }
            let mut model = builder.build().unwrap();
            model.tick().unwrap();
            b.iter(|| model.tick().unwrap());
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    spawn_benchmarks,
    despawn_benchmarks,
    tick_benchmarks
);
criterion_main!(benches);
