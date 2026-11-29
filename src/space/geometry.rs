//! Grid geometry shared by the discrete and continuous spaces.
//!
//! # Coordinates outside the space
//!
//! | Input | Torus | Plane |
//! |---|---|---|
//! | staged position | wrapped; non-finite becomes 0 | moved to the nearest edge; NaN becomes 0 |
//! | query point | wrapped | used as it is |
//! | staged cell | wrapped | moved to the nearest edge cell |
//! | queried or claimed cell | wrapped | no such cell |

use smallvec::SmallVec;

use crate::engine::cell_grid::CellAxis;

use super::SpaceError;

/// Rectangular cell range, inclusive on all four bounds:
/// `(col_lo, col_hi, row_lo, row_hi)`.
pub(crate) type CellRect = (u32, u32, u32, u32);

/// Geometry of a 2-D cell grid: extent, cell size, and edge topology.
///
/// On a torus the cells are stretched to fill the extent exactly, so a cell can
/// be up to the requested size smaller than it. On a plane the last cell of an
/// axis can reach beyond the extent.
#[derive(Clone, Copy, Debug)]
pub struct GridGeometry {
    x: CellAxis,
    y: CellAxis,
    torus: bool,
}

impl GridGeometry {
    /// Geometry with the given extent and cell size in world units. Edges wrap
    /// if `torus` is set.
    ///
    /// # Errors
    /// [`SpaceError::InvalidGeometry`] if a size is not positive and finite, or
    /// there are more than `u32::MAX` cells.
    pub fn new(width: f32, height: f32, cell_size: f32, torus: bool) -> Result<Self, SpaceError> {
        let axis = if torus {
            CellAxis::stretched
        } else {
            CellAxis::bounded
        };
        Self::from_axes(axis(width, cell_size), axis(height, cell_size), torus).ok_or(
            SpaceError::InvalidGeometry {
                width,
                height,
                cell_size,
            },
        )
    }

    /// Geometry of a discrete `cols x rows` grid (cell size 1).
    ///
    /// # Errors
    /// [`SpaceError::InvalidGeometry`] if there is no cell or there are more
    /// than `u32::MAX`.
    pub fn cells(cols: u32, rows: u32, torus: bool) -> Result<Self, SpaceError> {
        Self::from_axes(CellAxis::unit(cols), CellAxis::unit(rows), torus).ok_or(
            SpaceError::InvalidGeometry {
                width: cols as f32,
                height: rows as f32,
                cell_size: 1.0,
            },
        )
    }

    fn from_axes(x: Option<CellAxis>, y: Option<CellAxis>, torus: bool) -> Option<Self> {
        let (x, y) = (x?, y?);
        x.count().checked_mul(y.count())?;
        Some(Self { x, y, torus })
    }

    /// Width in world units.
    #[inline]
    pub fn width(&self) -> f32 {
        self.x.extent()
    }

    /// Height in world units.
    #[inline]
    pub fn height(&self) -> f32 {
        self.y.extent()
    }

    /// Width of a cell in world units.
    #[inline]
    pub fn cell_width(&self) -> f32 {
        self.x.cell()
    }

    /// Height of a cell in world units.
    #[inline]
    pub fn cell_height(&self) -> f32 {
        self.y.cell()
    }

    /// Whether edges wrap.
    #[inline]
    pub fn is_torus(&self) -> bool {
        self.torus
    }

    /// Number of cells along the X axis.
    #[inline]
    pub fn cols(&self) -> u32 {
        self.x.count()
    }

    /// Number of cells along the Y axis.
    #[inline]
    pub fn rows(&self) -> u32 {
        self.y.count()
    }

    /// Total cell count.
    #[inline]
    pub fn total_cells(&self) -> usize {
        self.cols() as usize * self.rows() as usize
    }

    /// Flat index of a cell.
    #[inline]
    pub fn cell_index(&self, col: u32, row: u32) -> u32 {
        row * self.cols() + col
    }

    /// Position as it is indexed: wrapped into the extent on a torus, moved
    /// just inside the nearest edge on a plane. NaN becomes 0, and so does an
    /// infinite coordinate on a torus.
    #[inline]
    pub fn normalise(&self, x: f32, y: f32) -> (f32, f32) {
        let axis = if self.torus { wrap } else { clamp };
        (axis(x, self.width()), axis(y, self.height()))
    }

    /// Point from which a query measures distances.
    #[inline]
    pub(crate) fn query_point(&self, x: f32, y: f32) -> (f32, f32) {
        if self.torus {
            self.normalise(x, y)
        } else {
            (x, y)
        }
    }

    /// Cell of a position.
    #[inline]
    pub fn cell_of(&self, x: f32, y: f32) -> (u32, u32) {
        let (x, y) = self.normalise(x, y);
        (self.x.cell_of(x), self.y.cell_of(y))
    }

    /// The cell that `(col, row)` denotes in a query: wrapped on a torus, `None`
    /// outside a plane.
    #[inline]
    pub fn find_cell(&self, col: u32, row: u32) -> Option<(u32, u32)> {
        if self.torus {
            Some((col % self.cols(), row % self.rows()))
        } else {
            (col < self.cols() && row < self.rows()).then_some((col, row))
        }
    }

    /// The cell in which an agent staged at `(col, row)` is indexed: wrapped on
    /// a torus, the nearest edge cell on a plane.
    #[inline]
    pub(crate) fn staged_cell(&self, col: u32, row: u32) -> (u32, u32) {
        if self.torus {
            (col % self.cols(), row % self.rows())
        } else {
            (col.min(self.cols() - 1), row.min(self.rows() - 1))
        }
    }

    /// Squared distance between two points, the shortest way around on a
    /// torus, where both must be normalised.
    #[inline]
    pub fn distance2(&self, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
        let mut dx = (ax - bx).abs();
        let mut dy = (ay - by).abs();
        if self.torus {
            dx = dx.min(self.width() - dx);
            dy = dy.min(self.height() - dy);
        }
        dx * dx + dy * dy
    }

    /// Cells that can hold a point within `radius` of a query point, as at most
    /// four rectangles (wrapping splits each axis at most once). Empty for a
    /// negative or NaN radius.
    pub(crate) fn candidate_rects(&self, x: f32, y: f32, radius: f32) -> SmallVec<[CellRect; 4]> {
        let mut rects = SmallVec::new();
        if radius.is_nan() || radius < 0.0 {
            return rects;
        }
        let (cols, rows) = if self.torus {
            (
                wrapped_ranges(self.x, x, radius),
                wrapped_ranges(self.y, y, radius),
            )
        } else {
            (
                clipped_range(self.x, x, radius),
                clipped_range(self.y, y, radius),
            )
        };
        for &(col_lo, col_hi) in &cols {
            for &(row_lo, row_hi) in &rows {
                rects.push((col_lo, col_hi, row_lo, row_hi));
            }
        }
        rects
    }

    /// Cells around `(col, row)` by their offset; see [`AxisOffsets`].
    #[inline]
    pub(crate) fn around(&self, col: u32, row: u32) -> (AxisOffsets, AxisOffsets) {
        (
            AxisOffsets::new(self.x.count(), col, self.torus),
            AxisOffsets::new(self.y.count(), row, self.torus),
        )
    }

    /// Lower bound of the distance from a point to the cells at Chebyshev
    /// distance `ring` from the point's cell.
    #[inline]
    pub(crate) fn ring_distance(&self, ring: i64) -> f32 {
        let cell = self.cell_width().min(self.cell_height());
        let slack = 4.0 * f32::EPSILON * self.width().max(self.height());
        ((ring - 1).max(0) as f32 * cell - slack).max(0.0)
    }
}

/// Cells of one axis by their signed offset from a centre cell.
///
/// On a torus every cell has exactly one offset, the one with the smaller
/// absolute value (the positive one of two equal ones).
#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisOffsets {
    count: i64,
    centre: i64,
    lo: i64,
    hi: i64,
}

impl AxisOffsets {
    fn new(count: u32, centre: u32, torus: bool) -> Self {
        let (count, centre) = (i64::from(count), i64::from(centre));
        let (lo, hi) = if torus {
            (-((count - 1) / 2), count / 2)
        } else {
            (-centre, count - 1 - centre)
        };
        Self {
            count,
            centre,
            lo,
            hi,
        }
    }

    /// Offsets with an absolute value of at most `radius`.
    pub(crate) fn within(self, radius: i64) -> std::ops::RangeInclusive<i64> {
        self.lo.max(-radius)..=self.hi.min(radius)
    }

    /// Offsets with an absolute value of `ring`.
    pub(crate) fn at(self, ring: i64) -> impl Iterator<Item = i64> {
        let negative = (ring > 0 && -ring >= self.lo).then_some(-ring);
        let positive = (ring <= self.hi).then_some(ring);
        negative.into_iter().chain(positive)
    }

    /// Largest absolute offset.
    pub(crate) fn max_distance(self) -> i64 {
        self.hi.max(-self.lo)
    }

    /// Cell at `offset`, which must be one of the axis.
    pub(crate) fn cell(self, offset: i64) -> u32 {
        (self.centre + offset).rem_euclid(self.count) as u32
    }
}

type Ranges = SmallVec<[(u32, u32); 2]>;

/// Cells of a bounded axis that can hold a point within `radius` of `x`.
fn clipped_range(axis: CellAxis, x: f32, radius: f32) -> Ranges {
    // Covers the rounding of `x - radius`, of the difference between `x` and a
    // point, and of its square.
    let slack = 4.0 * f32::EPSILON * (x.abs() + radius);
    let (lo, hi) = (x - radius - slack, x + radius + slack);
    let mut ranges = Ranges::new();
    if hi >= 0.0 && lo < axis.extent() {
        ranges.push((axis.cell_of(lo), axis.cell_of(hi)));
    }
    ranges
}

/// Cells of a wrapped axis that can hold a point within `radius` of `x`.
fn wrapped_ranges(axis: CellAxis, x: f32, radius: f32) -> Ranges {
    // No point is farther away than the extent.
    let radius = radius.min(axis.extent());
    let reach = (radius / axis.cell()).ceil() as i64 + 1;
    let (count, centre) = (i64::from(axis.count()), i64::from(axis.cell_of(x)));
    let (lo, hi) = (centre - reach, centre + reach);
    let mut ranges = Ranges::new();
    let mut push = |lo: i64, hi: i64| ranges.push((lo as u32, hi as u32));
    if 2 * reach + 1 >= count {
        push(0, count - 1);
    } else if lo < 0 {
        push(0, hi);
        push(lo + count, count - 1);
    } else if hi >= count {
        push(lo, count - 1);
        push(0, hi - count);
    } else {
        push(lo, hi);
    }
    ranges
}

#[inline]
fn wrap(value: f32, extent: f32) -> f32 {
    let wrapped = value.rem_euclid(extent);
    // `rem_euclid` returns `extent` itself for tiny negative values and NaN
    // for non-finite ones.
    if wrapped < extent {
        wrapped
    } else {
        0.0
    }
}

#[inline]
fn clamp(value: f32, extent: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        // Just inside the extent, so the position is in the last cell.
        value.clamp(0.0, extent.next_down())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(torus: bool) -> GridGeometry {
        GridGeometry::new(100.0, 50.0, 10.0, torus).unwrap()
    }

    #[test]
    fn degenerate_geometries_are_rejected() {
        for (width, height, cell) in [
            (0.0, 50.0, 10.0),
            (100.0, 50.0, -1.0),
            (100.0, f32::NAN, 10.0),
            (70_000.0, 70_000.0, 1.0),
        ] {
            assert!(GridGeometry::new(width, height, cell, false).is_err());
            assert!(GridGeometry::new(width, height, cell, true).is_err());
        }
        assert!(GridGeometry::cells(0, 5, true).is_err());
        assert!(GridGeometry::cells(1 << 16, 1 << 16, true).is_err());
        assert!(GridGeometry::cells(1 << 16, (1 << 16) - 1, true).is_ok());
    }

    #[test]
    fn positions_wrap_on_a_torus_and_move_to_the_edge_of_a_plane() {
        let (x, y) = geometry(true).normalise(-5.0, 55.0);
        assert!((x - 95.0).abs() < 1e-4 && (y - 5.0).abs() < 1e-4);
        assert_eq!(
            geometry(true).normalise(f32::NAN, f32::INFINITY),
            (0.0, 0.0)
        );
        let (x, y) = geometry(false).normalise(-5.0, f32::INFINITY);
        assert_eq!(x, 0.0);
        assert!(y < 50.0 && y > 49.9);
        assert_eq!(geometry(false).normalise(f32::NAN, 1.0), (0.0, 1.0));
    }

    #[test]
    fn distances_on_a_torus_go_the_shortest_way() {
        assert!((geometry(true).distance2(1.0, 0.0, 99.0, 0.0) - 4.0).abs() < 1e-3);
        assert!((geometry(false).distance2(1.0, 0.0, 99.0, 0.0) - 98.0 * 98.0).abs() < 1e-1);
    }

    #[test]
    fn candidates_wrap_across_the_seam() {
        let rects = geometry(true).candidate_rects(1.0, 25.0, 10.0);
        let cols: Vec<u32> = rects.iter().flat_map(|r| r.0..=r.1).collect();
        assert!(cols.contains(&0) && cols.contains(&9), "{cols:?}");
    }

    #[test]
    fn queries_that_miss_a_plane_have_no_candidates() {
        let plane = geometry(false);
        assert!(plane.candidate_rects(150.0, 25.0, 5.0).is_empty());
        assert!(plane.candidate_rects(-20.0, 25.0, 5.0).is_empty());
        assert!(!plane.candidate_rects(99.0, 25.0, 5.0).is_empty());
        assert!(plane.candidate_rects(99.0, 25.0, -1.0).is_empty());
        assert!(plane.candidate_rects(99.0, 25.0, f32::NAN).is_empty());
    }

    #[test]
    fn every_cell_of_an_axis_has_one_offset() {
        for torus in [false, true] {
            for count in 1..8 {
                for centre in 0..count {
                    let axis = AxisOffsets::new(count, centre, torus);
                    let mut cells: Vec<u32> = axis
                        .within(axis.max_distance())
                        .map(|offset| axis.cell(offset))
                        .collect();
                    cells.sort_unstable();
                    assert_eq!(cells, (0..count).collect::<Vec<_>>());
                    assert_eq!(axis.cell(0), centre);
                }
            }
        }
    }
}
