//! Cells along one axis of a uniform grid.

/// Division of `0..extent` into equal cells.
///
/// The cell of a coordinate is its quotient by the cell size, truncated and
/// limited to the last cell; negative and NaN coordinates are in cell 0. The
/// mapping is monotone, so the cells of an interval are the ones from its lower
/// to its upper bound's cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CellAxis {
    count: u32,
    cell: f32,
    extent: f32,
}

impl CellAxis {
    /// Axis whose last cell may reach beyond the extent. `None` if an argument
    /// is not positive and finite or there are more than `u32::MAX` cells.
    pub(crate) fn bounded(extent: f32, cell: f32) -> Option<Self> {
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if !positive(extent) || !positive(cell) {
            return None;
        }
        // Rounding the quotient down to 0 leaves one cell.
        let count = f64::from((extent / cell).ceil()).max(1.0);
        (count <= f64::from(u32::MAX)).then_some(Self {
            count: count as u32,
            cell,
            extent,
        })
    }

    /// Axis whose cells are enlarged or shrunk to fill the extent exactly, with
    /// as many cells as [`bounded`](Self::bounded). The cell size is unchanged
    /// if the extent is a multiple of it.
    #[cfg(feature = "environment")]
    pub(crate) fn stretched(extent: f32, cell: f32) -> Option<Self> {
        let bounded = Self::bounded(extent, cell)?;
        let count = bounded.count as f32;
        let cell = if extent / cell == count {
            cell
        } else {
            extent / count
        };
        Some(Self { cell, ..bounded })
    }

    /// Axis of `count` cells of size 1. `None` if `count` is 0.
    #[cfg(feature = "environment")]
    pub(crate) fn unit(count: u32) -> Option<Self> {
        (count > 0).then_some(Self {
            count,
            cell: 1.0,
            extent: count as f32,
        })
    }

    /// Number of cells.
    #[inline]
    pub(crate) fn count(self) -> u32 {
        self.count
    }

    /// Cell size.
    #[cfg(feature = "environment")]
    #[inline]
    pub(crate) fn cell(self) -> f32 {
        self.cell
    }

    /// Length of the axis.
    #[cfg(feature = "environment")]
    #[inline]
    pub(crate) fn extent(self) -> f32 {
        self.extent
    }

    /// Bits of the smallest coordinate of every cell, where those of cell 0 are 0.
    ///
    /// The coordinates above 0 are ordered like their bits, so a coordinate is in
    /// the last cell whose entry its bits reach.
    #[cfg(feature = "messaging_gpu")]
    pub(crate) fn edges(self) -> Vec<u32> {
        let first_of = |cell: u32| {
            // Smallest bits in `0..=infinity` whose cell is not below `cell`. The
            // mapping is monotone and infinity is in the last cell.
            let (mut low, mut high) = (0, f32::INFINITY.to_bits());
            while low < high {
                let middle = low + (high - low) / 2;
                if self.cell_of(f32::from_bits(middle)) < cell {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low
        };
        (0..self.count).map(first_of).collect()
    }

    /// Cell of a coordinate.
    #[inline]
    pub(crate) fn cell_of(self, x: f32) -> u32 {
        ((x / self.cell) as u32).min(self.count - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_axes_are_rejected() {
        for (extent, cell) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (f32::NAN, 1.0),
            (f32::INFINITY, 1.0),
            (1.0, 0.0),
            (1.0, f32::NAN),
            (1e30, 1.0),
        ] {
            assert_eq!(CellAxis::bounded(extent, cell), None, "{extent} {cell}");
        }
        assert_eq!(CellAxis::bounded(10.0, 25.0).unwrap().count(), 1);
        assert_eq!(CellAxis::bounded(95.0, 10.0).unwrap().count(), 10);
        assert_eq!(
            CellAxis::bounded(f32::MIN_POSITIVE, 1e30).unwrap().count(),
            1
        );
    }

    #[test]
    fn coordinates_outside_the_axis_are_in_the_edge_cells() {
        let axis = CellAxis::bounded(95.0, 10.0).unwrap();
        assert_eq!(axis.cell_of(-5.0), 0);
        assert_eq!(axis.cell_of(f32::NAN), 0);
        assert_eq!(axis.cell_of(9.99), 0);
        assert_eq!(axis.cell_of(10.0), 1);
        assert_eq!(axis.cell_of(94.0), 9);
        assert_eq!(axis.cell_of(1e30), 9);
        assert_eq!(axis.cell_of(f32::INFINITY), 9);
    }

    #[cfg(feature = "messaging_gpu")]
    #[test]
    fn edges_separate_the_cells() {
        for (extent, cell) in [
            (30.0, 0.1),
            (90.0, 0.3),
            (7.0, 0.7),
            (30.0, 3.0),
            (1e-39, 1e-41),
        ] {
            let axis = CellAxis::bounded(extent, cell).unwrap();
            let edges = axis.edges();
            assert_eq!(edges[0], 0);
            for (cell, &edge) in (0..).zip(&edges).skip(1) {
                assert_eq!(axis.cell_of(f32::from_bits(edge)), cell);
                assert_eq!(axis.cell_of(f32::from_bits(edge - 1)), cell - 1);
            }
        }
    }

    #[cfg(feature = "environment")]
    #[test]
    fn stretched_cells_fill_the_extent() {
        let axis = CellAxis::stretched(95.0, 10.0).unwrap();
        assert_eq!((axis.count(), axis.cell(), axis.extent()), (10, 9.5, 95.0));
        assert_eq!(axis.cell_of(94.9), 9);
        for (extent, cell) in [(100.0, 10.0), (1.0, 0.1), (21.0, 3.0)] {
            assert_eq!(CellAxis::stretched(extent, cell).unwrap().cell(), cell);
        }
        assert_eq!(CellAxis::unit(u32::MAX).unwrap().count(), u32::MAX);
        assert_eq!(CellAxis::unit(0), None);
    }
}
