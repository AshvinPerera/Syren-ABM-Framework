//! Reads and writes of environment values.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use rayon::prelude::*;
use syren::environment::{Environment, EnvironmentBuilder};

mod common;
use common::*;

const READS: usize = 1_000_000;
const WRITES: usize = 100_000;

fn environment() -> Arc<Environment> {
    EnvironmentBuilder::new()
        .register::<f64>("rate", 0.5)
        .unwrap()
        .register::<f64>("width", 128.0)
        .unwrap()
        .register::<Vec<f64>>("table", vec![1.0; 64])
        .unwrap()
        .build()
        .unwrap()
}

fn environment_benchmark(c: &mut Criterion) {
    let env = environment();
    let world = bare_world();
    let rate = env.env_key::<f64>("rate").unwrap();
    let width = env.env_key::<f64>("width").unwrap();
    let table = env.env_key::<Vec<f64>>("table").unwrap();

    let mut group = c.benchmark_group("environment");
    group.throughput(Throughput::Elements(READS as u64));
    bench_threads(&mut group, "get_key_1M", &thread_counts(), |b| {
        let view = env.view(world.world_ref());
        b.iter(|| {
            let sum: f64 = (0..READS)
                .into_par_iter()
                .with_min_len(2048)
                .map(|_| view.get(rate).unwrap())
                .sum();
            assert!(sum > 0.0);
            black_box(sum)
        });
    });
    bench_threads(
        &mut group,
        "read_table_once_index_1M",
        &thread_counts(),
        |b| {
            let view = env.view(world.world_ref());
            b.iter(|| {
                let snapshot = view.read(table).unwrap();
                let table: &Vec<f64> = &snapshot;
                let sum: f64 = (0..READS)
                    .into_par_iter()
                    .with_min_len(2048)
                    .map(|i| table[i % 64])
                    .sum();
                assert!(sum > 0.0);
                black_box(sum)
            });
        },
    );
    group.throughput(Throughput::Elements(WRITES as u64));
    bench_threads(&mut group, "set_two_keys_100k", &thread_counts(), |b| {
        let view = env.view(world.world_ref());
        b.iter(|| {
            (0..WRITES)
                .into_par_iter()
                .with_min_len(2048)
                .for_each(|i| {
                    let key = if i % 2 == 0 { rate } else { width };
                    view.set(key, 0.25 + i as f64).unwrap();
                });
        });
    });
    group.finish();
}

criterion_group!(benches, environment_benchmark);
criterion_main!(benches);
