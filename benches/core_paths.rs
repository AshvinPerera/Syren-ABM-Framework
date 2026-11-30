//! Engine paths that no other target covers: many partly filled archetypes,
//! shuffled iteration, deferring commands from systems and queries, worker
//! staging, and component reads by entity.

use std::hint::black_box;
use std::sync::{Arc, RwLock};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use rayon::prelude::*;
use syren::advanced::{EntityShards, WorkerStage};
use syren::{
    ActivationOrder, BatchColumn, BuiltQuery, Bundle, Command, ComponentID, ComponentRegistry,
    ECSManager, Entity, QueryBuilder, Read, Scheduler, Write,
};

mod common;
use common::*;

const ARCHETYPES: usize = 64;
const ROWS_PER_ARCHETYPE: usize = 1_500;

struct Tag<const BIT: usize> {
    _tag: u8,
}

fn tags<const BIT: usize>(id: ComponentID) -> BatchColumn {
    column(
        id,
        (0..ROWS_PER_ARCHETYPE)
            .map(|_| Tag::<BIT> { _tag: 0 })
            .collect::<Vec<_>>(),
    )
}

/// World with 64 archetypes of 1,500 rows that all hold `Wealth`, and the query
/// that writes `Wealth`.
fn many_archetypes() -> (ECSManager, BuiltQuery) {
    let mut registry = ComponentRegistry::new();
    let wealth = registry.register::<Wealth>().unwrap();
    let tag_ids = [
        registry.register::<Tag<0>>().unwrap(),
        registry.register::<Tag<1>>().unwrap(),
        registry.register::<Tag<2>>().unwrap(),
        registry.register::<Tag<3>>().unwrap(),
        registry.register::<Tag<4>>().unwrap(),
        registry.register::<Tag<5>>().unwrap(),
    ];
    let tag_columns = [
        tags::<0>, tags::<1>, tags::<2>, tags::<3>, tags::<4>, tags::<5>,
    ];
    registry.freeze();
    let registry = Arc::new(RwLock::new(registry));
    let world = ECSManager::with_registry(EntityShards::new(4).unwrap(), Arc::clone(&registry));

    for mask in 0..ARCHETYPES {
        let mut columns = vec![column(
            wealth,
            vec![Wealth { value: 1.0 }; ROWS_PER_ARCHETYPE],
        )];
        for (bit, make) in tag_columns.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                columns.push(make(tag_ids[bit]));
            }
        }
        spawn_columns(&world, columns).unwrap();
    }
    let query = QueryBuilder::with_registry(registry)
        .write::<Wealth>()
        .unwrap()
        .build()
        .unwrap();
    (world, query)
}

fn archetype_benchmarks(c: &mut Criterion) {
    let (world, query) = many_archetypes();
    let mut group = c.benchmark_group("many_archetypes");
    group.throughput(Throughput::Elements(
        (ARCHETYPES * ROWS_PER_ARCHETYPE) as u64,
    ));
    bench_threads(&mut group, "for_each_64x1500", &thread_counts(), |b| {
        b.iter(|| {
            world
                .world_ref()
                .for_each::<(Write<Wealth>,), _>(query.clone(), |(w,)| w.value += 1.0)
                .unwrap();
        });
    });
    bench_threads(
        &mut group,
        "for_each_entity_64x1500",
        &thread_counts(),
        |b| {
            b.iter(|| {
                world
                    .world_ref()
                    .for_each_entity::<(Write<Wealth>,), _>(query.clone(), |(entity, w)| {
                        w.value += entity.index() as f32;
                    })
                    .unwrap();
            });
        },
    );
    group.finish();
}

fn shuffle_benchmark(c: &mut Criterion) {
    let components = Components::new();
    let world = components.world(AGENTS);
    let mut group = c.benchmark_group("shuffle_full");
    group.throughput(Throughput::Elements(AGENTS as u64));
    bench_threads(&mut group, "for_each_w1_1M", &thread_counts(), |b| {
        let query = components
            .query()
            .write::<Wealth>()
            .unwrap()
            .build()
            .unwrap();
        let mut scheduler = single_system(1, query.access_sets(), move |ecs| {
            ecs.for_each::<(Write<Wealth>,), _>(query.clone(), |(w,)| w.value += 1.0)
        });
        scheduler.set_activation_order(1, ActivationOrder::ShuffleFull);
        world.run(&mut scheduler).unwrap();
        b.iter(|| world.run(&mut scheduler).unwrap());
    });
    group.finish();
}

/// Entity that was despawned: commands on it are ordered and drained like any
/// other, but change nothing.
fn dead_entity(world: &ECSManager, component: ComponentID) -> Entity {
    let ecs = world.world_ref();
    let mut bundle = Bundle::new();
    bundle.insert(component, Position { x: 0.0, y: 0.0 });
    ecs.defer(Command::Spawn { bundle }).unwrap();
    let entity = world.apply_deferred_commands().unwrap().spawned[0].entity;
    ecs.defer(Command::Despawn { entity }).unwrap();
    world.apply_deferred_commands().unwrap();
    entity
}

/// A system that defers one command per agent, drained by the same tick.
fn defer_benchmarks(c: &mut Criterion) {
    let components = Components::new();
    let world = components.world(AGENTS_SMALL);
    let entity = dead_entity(&world, components.position);
    let query = components
        .query()
        .read::<Wealth>()
        .unwrap()
        .build()
        .unwrap();

    let from_body = || {
        single_system(1, Default::default(), move |ecs| {
            for _ in 0..AGENTS_SMALL {
                ecs.defer(Command::Despawn { entity })?;
            }
            Ok(())
        })
    };
    let from_query = || {
        let query = query.clone();
        single_system(1, query.access_sets(), move |ecs| {
            ecs.for_each::<(Read<Wealth>,), _>(query.clone(), |_| {
                ecs.defer(Command::Despawn { entity }).unwrap();
            })
        })
    };
    let keyed = || {
        let query = query.clone();
        single_system(1, query.access_sets(), move |ecs| {
            ecs.for_each_entity::<(Read<Wealth>,), _>(query.clone(), |(agent, _)| {
                ecs.defer_keyed(agent.to_raw(), Command::Despawn { entity })
                    .unwrap();
            })
        })
    };

    let mut group = c.benchmark_group("defer_and_drain");
    group.throughput(Throughput::Elements(AGENTS_SMALL as u64));
    let cases: [(&str, &(dyn Fn() -> Scheduler + Sync)); 3] = [
        ("from_system_body_100k", &from_body),
        ("from_query_100k", &from_query),
        ("keyed_from_query_100k", &keyed),
    ];
    for (name, make) in cases {
        bench_threads(&mut group, name, &thread_counts(), |b| {
            let mut scheduler = make();
            world.run(&mut scheduler).unwrap();
            b.iter(|| world.run(&mut scheduler).unwrap());
        });
    }
    group.finish();
}

fn push_all(stage: &WorkerStage<u64>) {
    (0..AGENTS)
        .into_par_iter()
        .with_min_len(2048)
        .for_each(|i| stage.push(i as u64));
}

fn worker_stage_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("worker_stage");
    group.throughput(Throughput::Elements(AGENTS as u64));
    bench_threads(&mut group, "push_1M", &thread_counts(), |b| {
        let mut stage = WorkerStage::new();
        b.iter(|| {
            push_all(&stage);
            stage.clear();
        });
    });
    bench_threads(&mut group, "push_and_drain_1M", &thread_counts(), |b| {
        let mut stage = WorkerStage::new();
        let mut out = Vec::with_capacity(AGENTS);
        b.iter(|| {
            push_all(&stage);
            out.clear();
            stage.drain_into(&mut out);
            assert_eq!(out.len(), AGENTS);
        });
    });
    group.finish();
}

fn entity_read_benchmark(c: &mut Criterion) {
    const ENTITIES: usize = 400_000;
    let components = Components::new();
    let wealth = components.wealth;
    let world = ECSManager::with_registry(
        EntityShards::new(64).unwrap(),
        Arc::clone(&components.registry),
    );
    spawn_columns(&world, components.columns(ENTITIES)).unwrap();
    let query = components
        .query()
        .read::<Productivity>()
        .unwrap()
        .build()
        .unwrap();

    let mut group = c.benchmark_group("component_of_entity");
    group.throughput(Throughput::Elements(ENTITIES as u64));
    bench_threads(
        &mut group,
        "read_entity_component_400k",
        &thread_counts(),
        |b| {
            let ecs = world.world_ref();
            b.iter(|| {
                ecs.for_each_entity::<(Read<Productivity>,), _>(query.clone(), |(entity, _)| {
                    let value = ecs.read_entity_component::<Wealth>(entity, wealth).unwrap();
                    black_box(value.value);
                })
                .unwrap();
            });
        },
    );
    bench_threads(&mut group, "component_reader_400k", &thread_counts(), |b| {
        let ecs = world.world_ref();
        b.iter(|| {
            ecs.with_component_reader::<Wealth, _>(wealth, |reader| {
                ecs.for_each_entity::<(Read<Productivity>,), _>(query.clone(), |(entity, _)| {
                    black_box(reader.get(entity).unwrap().value);
                })
            })
            .unwrap();
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    archetype_benchmarks,
    shuffle_benchmark,
    defer_benchmarks,
    worker_stage_benchmark,
    entity_read_benchmark
);
criterion_main!(benches);
