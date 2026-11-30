//! Steady-state iteration over one large archetype.

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use syren::{Read, Write};

mod common;
use common::*;

/// Dependent floating-point kernel of 64 steps per agent.
#[inline]
fn heavy(x: f32) -> f32 {
    let mut acc = x;
    for _ in 0..64 {
        acc = acc.mul_add(1.000_1, 0.000_3).sqrt().max(0.01);
    }
    acc
}

fn light_kernels(c: &mut Criterion) {
    let components = Components::new();
    let world = components.world(AGENTS);
    let write = components
        .query()
        .write::<Wealth>()
        .unwrap()
        .build()
        .unwrap();
    let read_write = components
        .query()
        .read::<Productivity>()
        .unwrap()
        .write::<Wealth>()
        .unwrap()
        .build()
        .unwrap();

    let mut group = c.benchmark_group("iterate");
    group.throughput(Throughput::Elements(AGENTS as u64));
    bench_threads(&mut group, "for_each_w1_1M", &thread_counts(), |b| {
        b.iter(|| {
            world
                .world_ref()
                .for_each::<(Write<Wealth>,), _>(write.clone(), |(w,)| w.value *= 1.000_1)
                .unwrap();
        });
    });
    bench_threads(&mut group, "for_each_r1w1_1M", &thread_counts(), |b| {
        b.iter(|| {
            world
                .world_ref()
                .for_each::<(Read<Productivity>, Write<Wealth>), _>(read_write.clone(), |(p, w)| {
                    w.value += p.rate
                })
                .unwrap();
        });
    });
    bench_threads(
        &mut group,
        "for_each_entity_r1w1_1M",
        &thread_counts(),
        |b| {
            b.iter(|| {
                world
                    .world_ref()
                    .for_each_entity::<(Read<Productivity>, Write<Wealth>), _>(
                        read_write.clone(),
                        |(entity, p, w)| w.value += p.rate + entity.index() as f32,
                    )
                    .unwrap();
            });
        },
    );
    group.finish();
}

fn heavy_kernel(c: &mut Criterion) {
    let components = Components::new();
    let query = components
        .query()
        .read::<Productivity>()
        .unwrap()
        .write::<Wealth>()
        .unwrap()
        .build()
        .unwrap();

    let mut group = c.benchmark_group("iterate_heavy");
    group.sample_size(20);
    for agents in [AGENTS_SMALL, AGENTS] {
        let world = components.world(agents);
        group.throughput(Throughput::Elements(agents as u64));
        bench_threads(&mut group, &agents.to_string(), &thread_counts(), |b| {
            b.iter(|| {
                world
                    .world_ref()
                    .for_each_r1w1::<Productivity, Wealth>(query.clone(), |p, w| {
                        w.value = heavy(w.value + p.rate);
                    })
                    .unwrap();
            });
        });
    }
    group.finish();
}

criterion_group!(benches, light_kernels, heavy_kernel);
criterion_main!(benches);
