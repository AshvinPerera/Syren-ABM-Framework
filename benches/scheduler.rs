//! Plan construction and the per-system cost of running a plan.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use syren::{AccessSets, FnSystem, Scheduler};

mod common;
use common::*;

const PLAN_SYSTEMS: usize = 1_000;

/// Systems with component conflicts and producer/consumer pairs.
fn mixed_graph() -> Scheduler {
    let mut scheduler = Scheduler::new();
    for i in 0..PLAN_SYSTEMS {
        let mut access = AccessSets::default();
        access.write.set((i % 64) as u16);
        access.read.set(((i + 1) % 64) as u16);
        match i % 4 {
            0 => access.produces.insert((i / 4) as u32),
            1 => access.consumes.insert((i / 4) as u32),
            _ => {}
        }
        scheduler.add_system(FnSystem::new(i as u16, "node", access, |_| Ok(())));
    }
    scheduler
}

/// `count` systems with empty bodies: one stage, or one stage per system when
/// `chained` (every system writes the same component).
fn empty_systems(count: usize, chained: bool) -> Scheduler {
    let mut scheduler = Scheduler::new();
    for i in 0..count {
        let mut access = AccessSets::default();
        if chained {
            access.write.set(0);
        }
        scheduler.add_system(FnSystem::new(i as u16, "empty", access, |_| Ok(())));
    }
    scheduler
}

fn plan_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("scheduler_plan");
    group.bench_function("rebuild_1000_systems", |b| {
        b.iter_batched(
            mixed_graph,
            |mut scheduler| {
                scheduler.try_rebuild().unwrap();
                assert!(!scheduler.plan().is_empty());
                scheduler
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

fn run_benchmarks(c: &mut Criterion) {
    let components = Components::new();
    let world = components.empty_world();

    let mut group = c.benchmark_group("scheduler_run");
    group.bench_function("first_run_256_systems", |b| {
        b.iter_batched(
            || empty_systems(256, false),
            |mut scheduler| {
                world.run(&mut scheduler).unwrap();
                scheduler
            },
            BatchSize::SmallInput,
        );
    });
    for (name, systems, chained) in [
        ("40_empty_systems_one_stage", 40, false),
        ("256_empty_systems_one_stage", 256, false),
        ("256_empty_systems_chain", 256, true),
    ] {
        group.throughput(Throughput::Elements(systems as u64));
        bench_threads(&mut group, name, &thread_counts(), |b| {
            let mut scheduler = empty_systems(systems, chained);
            world.run(&mut scheduler).unwrap();
            b.iter(|| world.run(black_box(&mut scheduler)).unwrap());
        });
    }
    group.finish();
}

criterion_group!(benches, plan_benchmarks, run_benchmarks);
criterion_main!(benches);
