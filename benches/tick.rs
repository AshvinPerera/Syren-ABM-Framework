//! Whole ticks of a small model.

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use syren::{FnSystem, Read, Scheduler, Write};

mod common;
use common::*;

/// Two systems that write `Wealth`, so they run in two stages.
fn scheduler(components: &Components) -> Scheduler {
    let production = components
        .query()
        .read::<Productivity>()
        .unwrap()
        .write::<Wealth>()
        .unwrap()
        .build()
        .unwrap();
    let decay = components
        .query()
        .write::<Wealth>()
        .unwrap()
        .build()
        .unwrap();

    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(
        1,
        "production",
        production.access_sets(),
        move |ecs| {
            ecs.for_each::<(Read<Productivity>, Write<Wealth>), _>(production.clone(), |(p, w)| {
                w.value += p.rate
            })
        },
    ));
    scheduler.add_system(FnSystem::new(2, "decay", decay.access_sets(), move |ecs| {
        ecs.for_each::<(Write<Wealth>,), _>(decay.clone(), |(w,)| w.value *= 0.999_9)
    }));
    scheduler
}

fn tick_benchmark(c: &mut Criterion) {
    let components = Components::new();
    let world = components.world(AGENTS);

    let mut group = c.benchmark_group("tick");
    group.throughput(Throughput::Elements(AGENTS as u64));
    bench_threads(&mut group, "2_systems_1M", &thread_counts(), |b| {
        let mut scheduler = scheduler(&components);
        world.run(&mut scheduler).unwrap();
        b.iter(|| world.run(&mut scheduler).unwrap());
    });
    group.finish();
}

criterion_group!(benches, tick_benchmark);
criterion_main!(benches);
