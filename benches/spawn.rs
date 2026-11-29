//! Populating an empty world.

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use syren::{Bundle, Command};

mod common;
use common::*;

fn spawn_benchmark(c: &mut Criterion) {
    let components = Components::new();
    let mut group = c.benchmark_group("spawn");
    group.sample_size(15);

    for agents in [AGENTS_SMALL, AGENTS] {
        group.throughput(Throughput::Elements(agents as u64));
        group.bench_function(format!("one_command_per_agent/{agents}"), |b| {
            b.iter_batched(
                || components.empty_world(),
                |world| {
                    let ecs = world.world_ref();
                    for _ in 0..agents {
                        let mut bundle = Bundle::new();
                        bundle.insert(components.position, Position { x: 0.0, y: 0.0 });
                        bundle.insert(components.wealth, Wealth { value: 100.0 });
                        bundle.insert(components.productivity, Productivity { rate: 1.0 });
                        ecs.defer(Command::Spawn { bundle }).unwrap();
                    }
                    let events = world.apply_deferred_commands().unwrap();
                    (world, events)
                },
                BatchSize::PerIteration,
            );
        });
        group.bench_function(format!("one_batch/{agents}"), |b| {
            b.iter_batched(
                || (components.empty_world(), components.columns(agents)),
                |(world, columns)| {
                    spawn_columns(&world, columns).unwrap();
                    world
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, spawn_benchmark);
criterion_main!(benches);
