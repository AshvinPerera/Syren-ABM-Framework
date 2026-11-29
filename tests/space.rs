//! Queries of the continuous and grid spaces against brute force, and their
//! independence of the thread count.

#![cfg(feature = "environment")]

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use syren::space::{ContinuousSpace2D, GridGeometry, GridSpace2D};
use syren::{BoundaryContext, BoundaryResource, DetRng, Entity};

const CHANNEL: u32 = 7;

fn geometry(width: f32, height: f32, cell_size: f32, torus: bool) -> GridGeometry {
    GridGeometry {
        width,
        height,
        cell_size,
        torus,
    }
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
    let mut space = ContinuousSpace2D::new(geometry, CHANNEL).unwrap();
    for (i, &(x, y)) in points.iter().enumerate() {
        space.stage(Entity::from_raw(i as u64), x, y);
    }
    finalise(&mut space);
    space
}

fn finalise(space: &mut impl BoundaryResource) {
    space
        .finalise(&mut BoundaryContext::empty(), &[CHANNEL])
        .unwrap();
}

fn extent(space: &ContinuousSpace2D) -> (f32, f32) {
    (space.geometry().width, space.geometry().height)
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
    let query = if geometry.torus {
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
#[ignore = "agents on cell borders are missed"]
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
#[ignore = "nearer agents across the seam of a torus are missed"]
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
                for _ in 0..500 {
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
#[ignore = "the nearer agent across the seam is missed"]
fn nearest_k_looks_across_the_seam_of_a_torus() {
    let space = continuous(
        geometry(95.0, 95.0, 10.0, true),
        &[(8.5, 50.0), (89.9, 50.0)],
    );
    assert_eq!(nearest(&space, (0.5, 50.0), 1)[0].0, 1);
}

#[test]
#[ignore = "every ring of the torus is visited"]
fn nearest_k_of_a_long_torus_is_fast() {
    let space = continuous(geometry(20_000.0, 1.0, 1.0, true), &[(3.0, 0.5)]);
    let start = Instant::now();
    assert_eq!(nearest(&space, (10_000.0, 0.5), 2).len(), 1);
    assert!(start.elapsed() < Duration::from_millis(50));
}

#[test]
#[ignore = "very large radii overflow"]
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
#[ignore = "query points are clamped onto the plane"]
fn queries_outside_a_plane_are_not_moved_onto_it() {
    let space = continuous(geometry(100.0, 100.0, 10.0, false), &[(99.0, 25.0)]);
    assert!(within(&space, (150.0, 25.0), 5.0).is_empty());
    assert_eq!(within(&space, (103.0, 25.0), 5.0), [0]);
    assert_eq!(nearest(&space, (150.0, 25.0), 1), [(0, 51.0 * 51.0)]);
}

#[test]
#[ignore = "infinite positions are indexed at the origin"]
fn infinite_positions_are_indexed_at_the_edge_they_point_to() {
    let space = continuous(
        geometry(100.0, 100.0, 10.0, false),
        &[(f32::INFINITY, 50.0), (f32::NEG_INFINITY, 50.0)],
    );
    assert_eq!(within(&space, (100.0, 50.0), 1.0), [0]);
    assert_eq!(within(&space, (0.0, 50.0), 1.0), [1]);
}

#[test]
#[ignore = "cells outside a torus are clamped"]
fn grids_wrap_cells_on_a_torus_and_clamp_staged_cells_on_a_plane() {
    let entity = Entity::from_raw(1);
    let mut torus = GridSpace2D::new(GridGeometry::cells(10, 10, true), CHANNEL).unwrap();
    torus.stage(entity, 10, 12);
    torus.claims().bid(11, 0, entity);
    finalise(&mut torus);
    assert_eq!(torus.count(0, 2), 1);
    assert_eq!(torus.occupants(10, 12), [entity]);
    assert_eq!(torus.claims().winner(1, 0), Some(entity));
    assert!(torus.claims().won(11, 10, entity));

    let mut plane = GridSpace2D::new(GridGeometry::cells(10, 10, false), CHANNEL).unwrap();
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
#[ignore = "cells of small tori are visited repeatedly"]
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
            let grid = GridSpace2D::new(GridGeometry::cells(cols, rows, torus), CHANNEL).unwrap();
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
#[ignore = "cells outside the grid are visited"]
fn neighbourhoods_larger_than_the_grid_cost_no_more_than_the_grid() {
    for torus in [false, true] {
        let grid = GridSpace2D::new(GridGeometry::cells(10, 10, torus), CHANNEL).unwrap();
        let start = Instant::now();
        assert_eq!(grid.moore_neighborhood(5, 5, 20_000).count(), 99);
        assert_eq!(grid.von_neumann_neighborhood(5, 5, 20_000).count(), 99);
        assert!(start.elapsed() < Duration::from_millis(20));
    }
}

#[test]
#[ignore = "cell counts pass through f32"]
fn a_grid_keeps_column_counts_that_f32_cannot_represent() {
    let cols = (1 << 24) + 1;
    let geometry = GridGeometry::cells(cols, 1, false);
    assert_eq!(geometry.cols(), cols);
    let mut grid = GridSpace2D::new(geometry, CHANNEL).unwrap();
    let entity = Entity::from_raw(1);
    grid.stage(entity, cols - 1, 0);
    grid.claims().bid(cols - 1, 0, entity);
    finalise(&mut grid);
    assert_eq!(grid.occupants(cols - 1, 0), [entity]);
    assert_eq!(grid.claims().winner(cols - 1, 0), Some(entity));
}

#[test]
#[ignore = "the number of cells is not limited"]
fn geometries_with_too_many_cells_are_rejected() {
    for (extent, cell) in [(1e30, 1.0), (70_000.0, 1.0), (100.0, 1e-10)] {
        for torus in [false, true] {
            let geometry = geometry(extent, extent, cell, torus);
            assert!(geometry.validate().is_err(), "{geometry:?}");
            assert!(ContinuousSpace2D::new(geometry, CHANNEL).is_err());
        }
    }
}

#[test]
#[ignore = "nearest_k drops the second entry"]
fn an_agent_staged_twice_is_counted_by_both_queries() {
    let mut space = ContinuousSpace2D::new(geometry(100.0, 100.0, 10.0, true), CHANNEL).unwrap();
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
#[ignore = "the order of two entries of one agent in one cell depends on threads"]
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
            let mut space =
                ContinuousSpace2D::new(geometry(100.0, 100.0, 3.0, true), CHANNEL).unwrap();
            let mut grid = GridSpace2D::new(GridGeometry::cells(50, 50, true), CHANNEL).unwrap();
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
