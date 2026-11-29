//! Spatial index construction and queries over agents.

use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use rayon::prelude::*;
use syren::space::{ContinuousSpace2D, GridGeometry, GridSpace2D};
use syren::{BoundaryContext, BoundaryResource, Entity};

mod common;
use common::*;

const CHANNEL: u32 = 7;
const CLAIMS: u32 = 8;
const EXTENT: u32 = 1_000;
const QUERIES: usize = 20_000;

fn geometry() -> GridGeometry {
    GridGeometry::cells(EXTENT, EXTENT, true).unwrap()
}

/// Position of agent `i`, spread over the whole plane in an order unrelated to
/// the agent's id.
fn position(i: usize) -> (f32, f32) {
    let bits = scatter(i);
    let coordinate = |part: u32| part as f32 * (EXTENT as f32 / 65_536.0);
    (coordinate(bits & 0xffff), coordinate(bits >> 16))
}

fn stage_continuous(space: &ContinuousSpace2D, agents: usize) {
    (0..agents)
        .into_par_iter()
        .with_min_len(2048)
        .for_each(|i| {
            let (x, y) = position(i);
            space.stage(Entity::from_raw(i as u64), x, y);
        });
}

fn stage_grid(space: &GridSpace2D, agents: usize) {
    (0..agents)
        .into_par_iter()
        .with_min_len(2048)
        .for_each(|i| {
            let (x, y) = position(i);
            space.stage(Entity::from_raw(i as u64), x as u32, y as u32);
        });
}

/// Time of `finalise` alone; staging happens before each measurement.
fn time_finalise<S: BoundaryResource>(
    space: &mut S,
    iterations: u64,
    stage: impl Fn(&S),
) -> Duration {
    let mut context = BoundaryContext::empty();
    let mut total = Duration::ZERO;
    for _ in 0..iterations {
        stage(space);
        let start = Instant::now();
        space.finalise(&mut context, &[CHANNEL]).unwrap();
        total += start.elapsed();
    }
    total
}

fn build_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("space_build");
    group.sample_size(20);
    group.throughput(Throughput::Elements(AGENTS as u64));
    bench_threads(&mut group, "continuous_1M", &thread_counts(), |b| {
        let mut space = ContinuousSpace2D::new(geometry(), CHANNEL);
        b.iter_custom(|n| time_finalise(&mut space, n, |s| stage_continuous(s, AGENTS)));
        assert_eq!(space.len(), AGENTS);
    });
    bench_threads(&mut group, "grid_1M", &thread_counts(), |b| {
        let mut space = GridSpace2D::new(geometry(), CHANNEL, CLAIMS);
        b.iter_custom(|n| time_finalise(&mut space, n, |s| stage_grid(s, AGENTS)));
        assert_eq!(space.len(), AGENTS);
    });
    group.throughput(Throughput::Elements(1_000));
    group.bench_function("continuous_1k_agents_1M_cells", |b| {
        let mut space = ContinuousSpace2D::new(geometry(), CHANNEL);
        b.iter_custom(|n| time_finalise(&mut space, n, |s| stage_continuous(s, 1_000)));
        assert_eq!(space.len(), 1_000);
    });
    group.finish();
}

fn query_benchmarks(c: &mut Criterion) {
    let mut space = ContinuousSpace2D::new(geometry(), CHANNEL);
    stage_continuous(&space, AGENTS);
    space
        .finalise(&mut BoundaryContext::empty(), &[CHANNEL])
        .unwrap();

    let mut group = c.benchmark_group("space_query");
    group.throughput(Throughput::Elements(QUERIES as u64));
    group.bench_function("radius_3_x20k", |b| {
        b.iter(|| {
            let found: usize = (0..QUERIES)
                .map(|i| {
                    let (x, y) = position(i);
                    space.neighbors_within(x, y, 3.0).count()
                })
                .sum();
            assert!(found > QUERIES);
            black_box(found)
        });
    });
    group.bench_function("nearest_8_x20k", |b| {
        let mut out = Vec::new();
        b.iter(|| {
            let mut found = 0;
            for i in 0..QUERIES {
                let (x, y) = position(i);
                out.clear();
                space.nearest_k(x, y, 8, &mut out);
                found += out.len();
            }
            assert_eq!(found, 8 * QUERIES);
            black_box(found)
        });
    });

    let mut grid = GridSpace2D::new(geometry(), CHANNEL, CLAIMS);
    stage_grid(&grid, AGENTS);
    grid.finalise(&mut BoundaryContext::empty(), &[CHANNEL])
        .unwrap();
    group.bench_function("moore_2_x20k", |b| {
        b.iter(|| {
            let found: usize = (0..QUERIES)
                .map(|i| {
                    let (x, y) = position(i);
                    grid.moore_neighborhood(x as u32, y as u32, 2)
                        .map(|(col, row)| grid.count(col, row))
                        .sum::<usize>()
                })
                .sum();
            assert!(found > QUERIES);
            black_box(found)
        });
    });
    group.finish();

    let mut group = c.benchmark_group("space_claims");
    group.bench_function("begin_tick_16M_cells", |b| {
        let geometry = GridGeometry::cells(4_096, 4_096, false).unwrap();
        let mut grid = GridSpace2D::new(geometry, CHANNEL, CLAIMS);
        let mut context = BoundaryContext::empty();
        b.iter(|| grid.begin_tick(&mut context).unwrap());
    });
    group.finish();
}

criterion_group!(benches, build_benchmarks, query_benchmarks);
criterion_main!(benches);
