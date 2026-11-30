//! Steady-state reductions over one large archetype.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};

mod common;
use common::*;

fn reduce_benchmark(c: &mut Criterion) {
    let components = Components::new();
    let world = components.world(AGENTS);
    let query = components
        .query()
        .read::<Wealth>()
        .unwrap()
        .build()
        .unwrap();

    let mut group = c.benchmark_group("reduce");
    group.throughput(Throughput::Elements(AGENTS as u64));
    bench_threads(&mut group, "sum_wealth_1M", &thread_counts(), |b| {
        b.iter(|| {
            let total = world
                .world_ref()
                .reduce_read::<Wealth, f32>(
                    query.clone(),
                    || 0.0,
                    |acc, w| *acc += w.value,
                    |acc, other| *acc += other,
                )
                .unwrap();
            assert!(total > 0.0);
            black_box(total)
        });
    });
    group.finish();
}

criterion_group!(benches, reduce_benchmark);
criterion_main!(benches);
