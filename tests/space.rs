//! Queries of the continuous and grid spaces against brute force, and their
//! independence of the thread count.

#![cfg(feature = "environment")]

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use syren::space::{ContinuousSpace2D, GridGeometry, GridSpace2D};
use syren::{BoundaryContext, BoundaryResource, DetRng, Entity};

const CHANNEL: u32 = 7;
const CLAIMS: u32 = 8;

fn geometry(width: f32, height: f32, cell_size: f32, torus: bool) -> GridGeometry {
    GridGeometry::new(width, height, cell_size, torus).unwrap()
}

/// Ten plane and ten torus geometries: exact multiples of the cell size,
/// remainders, cells larger than the extent, and very flat grids.
fn geometries() -> Vec<GridGeometry> {
    let shapes = [
        (100.0, 100.0, 10.0),
        (95.0, 95.0, 10.0),
        (100.0, 100.0, 30.0),
        (100.0, 30.0, 7.0),
        (1.0, 1.0, 0.1),
        (0.3, 0.3, 0.1),
        (10.0, 10.0, 25.0),
        (1000.0, 3.0, 1.0),
        (100.1, 100.1, 10.0),
        (21.0, 21.0, 10.0),
    ];
    [false, true]
        .into_iter()
        .flat_map(|torus| shapes.map(|(w, h, c)| geometry(w, h, c, torus)))
        .collect()
}

fn continuous(geometry: GridGeometry, points: &[(f32, f32)]) -> ContinuousSpace2D {
    let mut space = ContinuousSpace2D::new(geometry, CHANNEL);
    for (i, &(x, y)) in points.iter().enumerate() {
        space.stage(Entity::from_raw(i as u64), x, y);
    }
    finalise(&mut space);
    space
}

fn grid(cols: u32, rows: u32, torus: bool) -> GridSpace2D {
    let geometry = GridGeometry::cells(cols, rows, torus).unwrap();
    GridSpace2D::new(geometry, CHANNEL, CLAIMS)
}

fn finalise(space: &mut impl BoundaryResource) {
    space
        .finalise(&mut BoundaryContext::empty(), &[CHANNEL])
        .unwrap();
}

fn extent(space: &ContinuousSpace2D) -> (f32, f32) {
    (space.geometry().width(), space.geometry().height())
}

fn within(space: &ContinuousSpace2D, (x, y): (f32, f32), radius: f32) -> Vec<u64> {
    let mut ids: Vec<u64> = space
        .neighbors_within(x, y, radius)
        .map(|(entity, _)| entity.to_raw())
        .collect();
    ids.sort_unstable();
    ids
}

fn brute_within(
    geometry: &GridGeometry,
    points: &[(f32, f32)],
    query: (f32, f32),
    radius: f32,
) -> Vec<u64> {
    brute_distances(geometry, points, query)
        .into_iter()
        .filter(|&(_, distance)| radius >= 0.0 && distance <= radius * radius)
        .map(|(id, _)| id)
        .collect()
}

fn brute_nearest(
    geometry: &GridGeometry,
    points: &[(f32, f32)],
    query: (f32, f32),
    k: usize,
) -> Vec<(u64, f32)> {
    let mut all = brute_distances(geometry, points, query);
    all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

/// Squared distance of every point, by id. On a plane the query point is not
/// moved onto the plane.
fn brute_distances(
    geometry: &GridGeometry,
    points: &[(f32, f32)],
    query: (f32, f32),
) -> Vec<(u64, f32)> {
    let query = if geometry.is_torus() {
        geometry.normalise(query.0, query.1)
    } else {
        query
    };
    points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let p = geometry.normalise(p.0, p.1);
            (i as u64, geometry.distance2(query.0, query.1, p.0, p.1))
        })
        .collect()
}

fn nearest(space: &ContinuousSpace2D, (x, y): (f32, f32), k: usize) -> Vec<(u64, f32)> {
    let mut out = Vec::new();
    space.nearest_k(x, y, k, &mut out);
    out.iter().map(|&(e, d)| (e.to_raw(), d)).collect()
}

#[test]
fn radius_queries_match_brute_force() {
    let mut rng = DetRng::from_seed(1);
    for geometry in geometries() {
        for _ in 0..40 {
            let mut points = Vec::new();
            let (w, h) = extent(&continuous(geometry, &[]));
            for _ in 0..60 {
                points.push((rng.next_f32() * w, rng.next_f32() * h));
            }
            let space = continuous(geometry, &points);
            for _ in 0..50 {
                let query = (rng.next_f32() * w, rng.next_f32() * h);
                let scale = if rng.next_f32() < 0.5 { 0.2 } else { 1.5 };
                let radius = rng.next_f32() * w * scale;
                assert_eq!(
                    within(&space, query, radius),
                    brute_within(&geometry, &points, query, radius),
                    "{geometry:?} query {query:?} radius {radius}"
                );
            }
        }
    }
}

/// Points, queries and radii on cell borders and one unit in the last place to
/// either side of them.
#[test]
fn radius_queries_match_brute_force_at_cell_borders() {
    let mut rng = DetRng::from_seed(3);
    for (w, h, cell, torus) in [
        (100.0f32, 100.0f32, 10.0f32, false),
        (0.3, 0.3, 0.1, false),
        (1.0, 1.0, 0.1, false),
        (100.1, 100.1, 10.0, false),
        (100.0, 100.0, 10.0, true),
        (1.0, 1.0, 0.1, true),
        (95.0, 95.0, 10.0, true),
    ] {
        let geometry = geometry(w, h, cell, torus);
        let borders = (w / cell).ceil() + 1.0;
        let mut coordinate = || {
            let value = (rng.next_f32() * borders).floor() * cell;
            match (rng.next_f32() * 3.0) as u32 {
                0 => value,
                1 => value.next_up(),
                _ if value > 0.0 => value.next_down(),
                _ => value,
            }
        };
        for _ in 0..60 {
            let points: Vec<_> = (0..60).map(|_| (coordinate(), coordinate())).collect();
            let space = continuous(geometry, &points);
            for _ in 0..50 {
                let query = (coordinate(), coordinate());
                let radius = coordinate();
                assert_eq!(
                    within(&space, query, radius),
                    brute_within(&geometry, &points, query, radius),
                    "{geometry:?} query {query:?} radius {radius}"
                );
            }
        }
    }
}

#[test]
fn nearest_k_matches_brute_force() {
    let mut rng = DetRng::from_seed(2);
    for geometry in geometries() {
        let (w, h) = extent(&continuous(geometry, &[]));
        for agents in [5usize, 20, 200, 1000] {
            let points: Vec<_> = (0..agents)
                .map(|_| (rng.next_f32() * w, rng.next_f32() * h))
                .collect();
            let space = continuous(geometry, &points);
            for k in [1usize, 3, 8] {
                for _ in 0..150 {
                    let query = (rng.next_f32() * w, rng.next_f32() * h);
                    assert_eq!(
                        nearest(&space, query, k),
                        brute_nearest(&geometry, &points, query, k),
                        "{geometry:?} query {query:?} k {k} agents {agents}"
                    );
                }
            }
        }
    }
}

#[test]
fn nearest_k_looks_across_the_seam_of_a_torus() {
    let space = continuous(
        geometry(95.0, 95.0, 10.0, true),
        &[(8.5, 50.0), (89.9, 50.0)],
    );
    assert_eq!(nearest(&space, (0.5, 50.0), 1)[0].0, 1);
}

#[test]
fn nearest_k_of_a_long_torus_is_fast() {
    let space = continuous(geometry(20_000.0, 1.0, 1.0, true), &[(3.0, 0.5)]);
    let start = Instant::now();
    assert_eq!(nearest(&space, (10_000.0, 0.5), 2).len(), 1);
    assert!(start.elapsed() < Duration::from_millis(50));
}

#[test]
fn every_radius_gives_a_result() {
    let points: Vec<_> = (0..100).map(|i| (i as f32, (i * 7 % 100) as f32)).collect();
    for torus in [false, true] {
        let space = continuous(geometry(100.0, 100.0, 10.0, torus), &points);
        for radius in [
            1e3f32,
            1e10,
            1e18,
            9.3e19,
            1e20,
            1e30,
            f32::MAX,
            f32::INFINITY,
        ] {
            assert_eq!(
                within(&space, (50.0, 50.0), radius).len(),
                100,
                "torus {torus} radius {radius}"
            );
        }
        for radius in [-20.0, f32::NAN, f32::NEG_INFINITY] {
            assert!(within(&space, (50.0, 50.0), radius).is_empty());
        }
    }
}

#[test]
fn queries_outside_a_plane_are_not_moved_onto_it() {
    let space = continuous(geometry(100.0, 100.0, 10.0, false), &[(99.0, 25.0)]);
    assert!(within(&space, (150.0, 25.0), 5.0).is_empty());
    assert_eq!(within(&space, (103.0, 25.0), 5.0), [0]);
    assert_eq!(nearest(&space, (150.0, 25.0), 1), [(0, 51.0 * 51.0)]);
}

#[test]
fn infinite_positions_are_indexed_at_the_edge_they_point_to() {
    let space = continuous(
        geometry(100.0, 100.0, 10.0, false),
        &[(f32::INFINITY, 50.0), (f32::NEG_INFINITY, 50.0)],
    );
    assert_eq!(within(&space, (100.0, 50.0), 1.0), [0]);
    assert_eq!(within(&space, (0.0, 50.0), 1.0), [1]);
}

#[test]
fn grids_wrap_cells_on_a_torus_and_clamp_staged_cells_on_a_plane() {
    let entity = Entity::from_raw(1);
    let mut torus = grid(10, 10, true);
    torus.stage(entity, 10, 12);
    torus.claims().bid(11, 0, entity);
    finalise(&mut torus);
    assert_eq!(torus.count(0, 2), 1);
    assert_eq!(torus.occupants(10, 12), [entity]);
    assert_eq!(torus.claims().winner(1, 0), Some(entity));
    assert!(torus.claims().won(11, 10, entity));

    let mut plane = grid(10, 10, false);
    plane.stage(entity, 10, 12);
    plane.claims().bid(11, 0, entity);
    finalise(&mut plane);
    assert_eq!(plane.count(9, 9), 1);
    assert!(plane.occupants(10, 12).is_empty());
    assert_eq!(plane.count(10, 12), 0);
    assert_eq!(plane.claims().winner(9, 0), None);
    assert_eq!(plane.claims().winner(11, 0), None);
}

#[test]
fn neighbourhoods_visit_each_cell_once_and_skip_the_centre() {
    for (cols, rows, radius) in [
        (1u32, 1u32, 1u32),
        (2, 2, 1),
        (3, 3, 1),
        (3, 3, 2),
        (5, 5, 3),
        (10, 10, 2),
    ] {
        for torus in [false, true] {
            let grid = grid(cols, rows, torus);
            for (col, row) in [(0, 0), (cols - 1, rows / 2)] {
                let axis_distance = |a: u32, b: u32, extent: u32| {
                    let d = a.abs_diff(b);
                    if torus {
                        d.min(extent - d)
                    } else {
                        d
                    }
                };
                let expected = |inside: &dyn Fn(u32, u32) -> bool| -> BTreeSet<(u32, u32)> {
                    (0..cols)
                        .flat_map(|c| (0..rows).map(move |r| (c, r)))
                        .filter(|&cell| cell != (col, row))
                        .filter(|&(c, r)| {
                            inside(axis_distance(c, col, cols), axis_distance(r, row, rows))
                        })
                        .collect()
                };
                let moore: Vec<_> = grid.moore_neighborhood(col, row, radius).collect();
                let distinct: BTreeSet<_> = moore.iter().copied().collect();
                assert_eq!(moore.len(), distinct.len());
                assert_eq!(distinct, expected(&|dx, dy| dx.max(dy) <= radius));

                let neumann: Vec<_> = grid.von_neumann_neighborhood(col, row, radius).collect();
                let distinct: BTreeSet<_> = neumann.iter().copied().collect();
                assert_eq!(neumann.len(), distinct.len());
                assert_eq!(distinct, expected(&|dx, dy| dx + dy <= radius));
            }
        }
    }
}

#[test]
fn neighbourhoods_larger_than_the_grid_cost_no_more_than_the_grid() {
    for torus in [false, true] {
        let grid = grid(10, 10, torus);
        let start = Instant::now();
        assert_eq!(grid.moore_neighborhood(5, 5, 20_000).count(), 99);
        assert_eq!(grid.von_neumann_neighborhood(5, 5, 20_000).count(), 99);
        assert!(start.elapsed() < Duration::from_millis(20));
    }
}

#[test]
fn a_grid_keeps_column_counts_that_f32_cannot_represent() {
    let cols = (1 << 24) + 1;
    let geometry = GridGeometry::cells(cols, 1, false).unwrap();
    assert_eq!(geometry.cols(), cols);
    let mut grid = GridSpace2D::new(geometry, CHANNEL, CLAIMS);
    let entity = Entity::from_raw(1);
    grid.stage(entity, cols - 1, 0);
    grid.claims().bid(cols - 1, 0, entity);
    finalise(&mut grid);
    assert_eq!(grid.occupants(cols - 1, 0), [entity]);
    assert_eq!(grid.claims().winner(cols - 1, 0), Some(entity));
}

#[test]
fn geometries_with_too_many_cells_are_rejected() {
    for (extent, cell) in [(1e30, 1.0), (70_000.0, 1.0), (100.0, 1e-10)] {
        for torus in [false, true] {
            assert!(GridGeometry::new(extent, extent, cell, torus).is_err());
        }
    }
}

#[test]
fn an_agent_staged_twice_is_counted_by_both_queries() {
    let mut space = ContinuousSpace2D::new(geometry(100.0, 100.0, 10.0, true), CHANNEL);
    let entity = Entity::from_raw(1);
    space.stage(entity, 1.0, 1.0);
    space.stage(entity, 50.0, 50.0);
    finalise(&mut space);
    assert_eq!(within(&space, (0.0, 0.0), 80.0), [1, 1]);
    assert_eq!(nearest(&space, (0.0, 0.0), 2).len(), 2);
}

/// The order of query results is the same at any thread count, also when an
/// agent was staged at two positions in one cell.
#[test]
fn indexes_are_identical_at_any_thread_count() {
    let mut rng = DetRng::from_seed(9);
    let mut points: Vec<(u64, f32, f32)> = (0..20_000)
        .map(|i| (i, rng.next_f32() * 100.0, rng.next_f32() * 100.0))
        .collect();
    points.extend((0..200).map(|i| (i % 7, (i % 3) as f32 * 0.5, 1.0)));

    let index = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut space = ContinuousSpace2D::new(geometry(100.0, 100.0, 3.0, true), CHANNEL);
            let mut grid = grid(50, 50, true);
            points.par_iter().for_each(|&(id, x, y)| {
                let entity = Entity::from_raw(id);
                space.stage(entity, x, y);
                grid.stage(entity, x as u32, y as u32);
            });
            finalise(&mut space);
            finalise(&mut grid);
            let near: Vec<_> = (0..200)
                .flat_map(|i| {
                    space
                        .neighbors_within(i as f32 * 0.5, 50.0, 9.0)
                        .chain(space.neighbors_within(i as f32 * 0.01, 1.0, 2.0))
                        .map(|(e, (x, y))| (e.to_raw(), x.to_bits(), y.to_bits()))
                        .collect::<Vec<_>>()
                })
                .collect();
            let cells: Vec<_> = (0..50)
                .flat_map(|col| grid.occupants(col, 25).to_vec())
                .map(Entity::to_raw)
                .collect();
            (near, cells)
        })
    };
    let expected = index(1);
    assert!(!expected.0.is_empty() && !expected.1.is_empty());
    for threads in [2, 4, 8] {
        assert!(index(threads) == expected, "{threads} threads");
    }
}

/// Cells that a radius query visits along one axis of a torus, in order.
fn wrapped_cells(centre: i64, reach: i64, count: i64) -> Vec<i64> {
    if 2 * reach + 1 >= count {
        (0..count).collect()
    } else if centre < reach {
        (0..=centre + reach)
            .chain(centre - reach + count..count)
            .collect()
    } else if centre + reach >= count {
        (centre - reach..count)
            .chain(0..=centre + reach - count)
            .collect()
    } else {
        (centre - reach..=centre + reach).collect()
    }
}

/// Order of `neighbors_within` on planes, and on tori whose extent is a multiple
/// of the cell size: by the part of the wrapped range, by row, by column, by
/// entity, with cells of exactly the requested size.
#[test]
fn radius_queries_visit_cells_of_the_requested_size_in_a_fixed_order() {
    let mut rng = DetRng::from_seed(5);
    for (w, h, cell, torus) in [
        (100.0f32, 60.0f32, 10.0f32, true),
        (30.0, 30.0, 3.0, true),
        (8.0, 4.0, 0.5, true),
        (100.0, 100.0, 10.0, false),
        (95.0, 33.0, 10.0, false),
        (100.1, 100.1, 7.0, false),
        (1.0, 1.0, 0.1, false),
    ] {
        let geometry = geometry(w, h, cell, torus);
        let points: Vec<_> = (0..400)
            .map(|_| (rng.next_f32() * w, rng.next_f32() * h))
            .collect();
        let space = continuous(geometry, &points);
        let axis_cell = |v: f32, extent: f32| {
            let count = (extent / cell).ceil() as u32;
            i64::from(((v / cell) as u32).min(count - 1))
        };
        for _ in 0..200 {
            let query = (rng.next_f32() * w, rng.next_f32() * h);
            let radius = rng.next_f32() * w * 0.4;
            let reach = (radius / cell).ceil() as i64 + 1;
            let visited = |v: f32, extent: f32| -> Vec<Vec<i64>> {
                let count = (extent / cell).ceil() as i64;
                let cells = if torus {
                    wrapped_cells(axis_cell(v, extent), reach, count)
                } else {
                    (0..count).collect()
                };
                cells
                    .chunk_by(|a, b| a + 1 == *b)
                    .map(<[i64]>::to_vec)
                    .collect()
            };
            let mut expected = Vec::new();
            let near = brute_within(&geometry, &points, query, radius);
            for cols in visited(query.0, w) {
                for rows in visited(query.1, h) {
                    for &row in &rows {
                        for &col in &cols {
                            expected.extend(near.iter().copied().filter(|&id| {
                                let (x, y) = points[id as usize];
                                (axis_cell(x, w), axis_cell(y, h)) == (col, row)
                            }));
                        }
                    }
                }
            }
            let found: Vec<u64> = space
                .neighbors_within(query.0, query.1, radius)
                .map(|(entity, _)| entity.to_raw())
                .collect();
            assert_eq!(found, expected, "{geometry:?} {query:?} {radius}");
        }
    }
}

#[cfg(feature = "model")]
mod in_a_model {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, RwLock};

    use syren::agents::AgentTemplate;
    use syren::model::{Model, ModelBuilder};
    use syren::space::{GridPosition, SpacePosition};
    use syren::{
        AccessSets, Command, ComponentID, ComponentRegistry, ECSError, ExecutionError, FnSystem,
    };

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Walker {
        x: f32,
        y: f32,
        neighbours: u32,
    }

    impl SpacePosition for Walker {
        fn xy(&self) -> (f32, f32) {
            (self.x, self.y)
        }
    }

    impl GridPosition for Walker {
        fn cell(&self) -> (u32, u32) {
            (self.x as u32, self.y as u32)
        }
    }

    fn builder() -> (ModelBuilder, ComponentID) {
        let mut registry = ComponentRegistry::new();
        let walker = registry.register::<Walker>().unwrap();
        let registry = Arc::new(RwLock::new(registry));
        let builder = ModelBuilder::new()
            .with_seed(4)
            .with_component_registry(registry)
            .with_agent_template(
                AgentTemplate::builder("walker")
                    .with_component::<Walker>(walker)
                    .unwrap()
                    .build(),
            )
            .unwrap();
        (builder, walker)
    }

    fn walkers(count: usize) -> Vec<Walker> {
        let mut rng = DetRng::from_seed(8);
        let mut coordinate = || rng.next_f32() * 100.0;
        (0..count)
            .map(|_| Walker {
                x: coordinate(),
                y: coordinate(),
                neighbours: 0,
            })
            .collect()
    }

    fn state(model: &Model, walker: ComponentID) -> Vec<(u64, Walker)> {
        let ecs = model.ecs().world_ref();
        let id = model.agents().id("walker").unwrap();
        model
            .agents()
            .entities(id)
            .map(|e| (e.to_raw(), ecs.read_entity_component(e, walker).unwrap()))
            .collect()
    }

    fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(f)
    }

    /// Walkers count their neighbours, move, and die in crowds. One tick fails
    /// after the positions were staged.
    fn run_walkers(threads: usize) -> Vec<(u64, Walker)> {
        let (mut builder, walker) = builder();
        let geometry = GridGeometry::new(100.0, 100.0, 3.0, true).unwrap();
        let space = builder.register_continuous_space(geometry).unwrap();
        let mut access = AccessSets::default();
        access.write.set(walker);
        access.consumes.insert(space.channel());
        let fail = Arc::new(AtomicBool::new(false));
        let fail_in_system = Arc::clone(&fail);
        let mut model = builder
            .with_agent_population("walker", walker, walkers(5_000))
            .unwrap()
            .with_system(space.reindex_system::<Walker>(1, walker))
            .with_system(FnSystem::new(2, "count and move", access, move |ecs| {
                if fail_in_system.swap(false, Ordering::SeqCst) {
                    return Err(ECSError::from(ExecutionError::SchedulerInvariantViolation));
                }
                let index = ecs.boundary_resource(space.boundary())?;
                let query = ecs.query()?.write::<Walker>()?.build()?;
                ecs.for_each_entity_w1::<Walker>(query, |entity, w| {
                    let near = index.neighbors_within(w.x, w.y, 2.0);
                    w.neighbours = near.filter(|(other, _)| *other != entity).count() as u32;
                    if w.neighbours > 8 {
                        ecs.defer(Command::Despawn { entity }).unwrap();
                    }
                    let mut nearest = Vec::new();
                    index.nearest_k(w.x, w.y, 2, &mut nearest);
                    let other = nearest.iter().find(|(other, _)| *other != entity);
                    let distance = other.map_or(0.0, |(_, d)| d.sqrt());
                    w.x = (w.x + distance) % 100.0;
                })
            }))
            .build()
            .unwrap();
        in_pool(threads, || {
            model.run(2).unwrap();
            fail.store(true, Ordering::SeqCst);
            assert!(model.tick().is_err());
            model.run(3).unwrap();
        });
        state(&model, walker)
    }

    #[test]
    fn a_model_with_a_continuous_space_is_identical_at_any_thread_count() {
        let expected = run_walkers(1);
        assert!(expected.len() < 5_000, "some walkers died");
        assert!(expected.iter().any(|(_, w)| w.neighbours > 0));
        for threads in [2, 4, 8] {
            assert!(run_walkers(threads) == expected, "{threads} threads");
        }
    }

    /// The resolving system has the lower id, and still runs after the bidding
    /// system.
    fn resolve_claims(threads: usize) -> Vec<u64> {
        let (mut builder, walker) = builder();
        let geometry = GridGeometry::cells(100, 100, true).unwrap();
        let space = builder.register_grid_space(geometry).unwrap();
        let mut bids = AccessSets::default();
        bids.read.set(walker);
        bids.consumes.insert(space.channel());
        bids.produces.insert(space.claims_channel());
        let mut resolves = AccessSets::default();
        resolves.read.set(walker);
        resolves.consumes.insert(space.claims_channel());
        let winners = Arc::new(Mutex::new(Vec::new()));
        let winners_in_system = Arc::clone(&winners);
        let mut model = builder
            .with_agent_population("walker", walker, walkers(20_000))
            .unwrap()
            .with_system(FnSystem::new(1, "resolve", resolves, move |ecs| {
                let grid = ecs.boundary_resource(space.boundary())?;
                let query = ecs.query()?.read::<Walker>()?.build()?;
                ecs.for_each_entity_r1::<Walker>(query, |entity, w| {
                    let (col, row) = w.cell();
                    if grid.claims().won(col + 1, row, entity) {
                        winners_in_system.lock().unwrap().push(entity.to_raw());
                    }
                })
            }))
            .with_system(FnSystem::new(2, "bid", bids, move |ecs| {
                let grid = ecs.boundary_resource(space.boundary())?;
                let query = ecs.query()?.read::<Walker>()?.build()?;
                ecs.for_each_entity_r1::<Walker>(query, |entity, w| {
                    let (col, row) = w.cell();
                    assert!(grid.occupants(col, row).contains(&entity));
                    grid.claims().bid(col + 1, row, entity);
                })
            }))
            .with_system(space.reindex_system::<Walker>(3, walker))
            .build()
            .unwrap();
        in_pool(threads, || model.run(2).unwrap());
        let mut winners = winners.lock().unwrap().clone();
        winners.sort_unstable();
        let cells: BTreeSet<(u32, u32)> = state(&model, walker)
            .iter()
            .map(|(_, w)| w.cell())
            .collect();
        // One winner per cell and tick.
        assert_eq!(winners.len(), 2 * cells.len());
        winners
    }

    #[test]
    fn claims_are_resolved_after_every_bid() {
        let expected = resolve_claims(1);
        for threads in [2, 4, 8] {
            assert!(resolve_claims(threads) == expected, "{threads} threads");
        }
    }

    #[test]
    fn boundary_resources_are_registered_in_order() {
        let (mut builder, _) = builder();
        let geometry = GridGeometry::cells(4, 4, false).unwrap();
        let first = builder.register_grid_space(geometry).unwrap();
        let second = builder.register_continuous_space(geometry).unwrap();
        let model = builder.build().unwrap();
        let ecs = model.ecs().world_ref();
        let grid = ecs.boundary_resource(first.boundary()).unwrap();
        assert_eq!(grid.channel(), first.channel());
        assert_eq!(grid.claims_channel(), first.claims_channel());
        let space = ecs.boundary_resource(second.boundary()).unwrap();
        assert_eq!(space.channel(), second.channel());
    }
}
