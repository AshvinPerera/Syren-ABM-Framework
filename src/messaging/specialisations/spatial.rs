//! [`SpatialBuffer`] - a counting-sort index over 2-D grid cells.
//!
//! Each message's `position()` is evaluated exactly once and mapped to a grid
//! cell; a stable counting sort then places each cell's messages in one
//! contiguous slice, enabling radius queries in
//! O(cells_in_bounding_box x occupancy) with no per-query allocation.
//!
//! # Query semantics
//!
//! [`SpatialQueryIter`] yields every message in the cells that intersect the
//! query circle's bounding box, cell by cell (row-major), and within a cell
//! in delivery order. It does not filter by exact distance. Positions outside
//! the grid are clamped into the nearest edge cell, so edge cells also hold
//! off-grid messages; a NaN position lands in cell `(0, 0)`.

use crate::messaging::aligned_buffer::AlignedBuffer;
use crate::messaging::error::MessagingError;
use crate::messaging::message::Message;
use crate::messaging::registry::{cell_id, ErasedFns, SpatialConfig};
use crate::ECSResult;

use super::sort::{counting_scatter, fill_keys};

/// Stores all messages for a `Spatial`-specialised type, sorted by grid cell.
pub(crate) struct SpatialBuffer {
    /// Sorted message storage.
    pub(crate) data: AlignedBuffer,
    /// `cell_starts[c]` = index of the first message in cell `c`; length
    /// `total_cells + 1`.
    pub(crate) cell_starts: Vec<u32>,
    /// Grid configuration.
    pub(crate) config: SpatialConfig,
    /// One cell id per raw message, reused across ticks.
    scratch_cells: Vec<u32>,
}

impl SpatialBuffer {
    pub(crate) fn new(
        item_size: usize,
        item_align: usize,
        config: SpatialConfig,
        capacity: usize,
    ) -> Self {
        SpatialBuffer {
            data: AlignedBuffer::with_capacity(item_size, item_align, capacity),
            cell_starts: vec![0u32; config.total_cells() + 1],
            config,
            scratch_cells: Vec::new(),
        }
    }

    /// Clears for a new tick.
    pub(crate) fn begin_tick(&mut self) {
        self.data.clear();
        self.cell_starts.fill(0);
    }

    /// Sorts `raw` (messages in delivery order) into `self.data` by cell.
    ///
    /// # Safety
    /// `fns.position` must read items of the registered type.
    pub(crate) unsafe fn finalise(
        &mut self,
        raw: &AlignedBuffer,
        fns: &ErasedFns,
    ) -> ECSResult<()> {
        let position_fn = fns.position.ok_or(MessagingError::MissingErasedFunction {
            specialisation: "Spatial",
            function: "position",
        })?;
        let (columns, rows) = self.config.axes().ok_or_else(|| self.config.invalid())?;
        fill_keys(raw.len(), &mut self.scratch_cells, |i| {
            // SAFETY: `i < raw.len()`, so the pointer addresses a valid item.
            let (x, y) = unsafe { position_fn(raw.as_ptr_at(i)) };
            cell_id(columns, rows, x, y)
        });
        counting_scatter(
            raw,
            &self.scratch_cells,
            self.config.total_cells(),
            &mut self.cell_starts,
            &mut self.data,
        );
        Ok(())
    }
}

/// An iterator over the messages whose grid cell intersects a query circle's
/// bounding box. See the module documentation for the exact semantics.
///
/// Produced by [`MessageBufferSet::spatial`](crate::messaging::MessageBufferSet::spatial).
pub struct SpatialQueryIter<'a, M> {
    data: &'a [M],
    cell_starts: &'a [u32],
    cols: usize,
    col_lo: usize,
    col_hi: usize,
    row_hi: usize,
    cur_col: usize,
    cur_row: usize,
    cell: std::slice::Iter<'a, M>,
    done: bool,
}

impl<'a, M: Message> SpatialQueryIter<'a, M> {
    pub(crate) fn new(buf: &'a SpatialBuffer, cx: f32, cy: f32, r: f32) -> Self {
        let (col_lo, col_hi, row_lo, row_hi) = buf.config.cell_range_for_radius(cx, cy, r);
        if buf.data.is_empty() || col_lo > col_hi || row_lo > row_hi {
            return Self::empty();
        }
        // SAFETY: `M` matches the buffer's type (checked by the buffer set).
        let data: &'a [M] = unsafe { buf.data.as_slice() };
        let mut iter = SpatialQueryIter {
            data,
            cell_starts: &buf.cell_starts,
            cols: buf.config.cols() as usize,
            col_lo: col_lo as usize,
            col_hi: col_hi as usize,
            row_hi: row_hi as usize,
            cur_col: col_lo as usize,
            cur_row: row_lo as usize,
            cell: [].iter(),
            done: false,
        };
        iter.load_cell();
        iter
    }

    pub(crate) fn empty() -> Self {
        SpatialQueryIter {
            data: &[],
            cell_starts: &[],
            cols: 0,
            col_lo: 0,
            col_hi: 0,
            row_hi: 0,
            cur_col: 0,
            cur_row: 0,
            cell: [].iter(),
            done: true,
        }
    }

    fn load_cell(&mut self) {
        let cell = self.cur_row * self.cols + self.cur_col;
        let (start, end) = (
            self.cell_starts[cell] as usize,
            self.cell_starts[cell + 1] as usize,
        );
        self.cell = self.data[start..end].iter();
    }

    /// Moves to the next cell of the bounding box, or sets `done`.
    fn advance_cell(&mut self) {
        if self.cur_col < self.col_hi {
            self.cur_col += 1;
        } else if self.cur_row < self.row_hi {
            self.cur_col = self.col_lo;
            self.cur_row += 1;
        } else {
            self.done = true;
            return;
        }
        self.load_cell();
    }

    /// Number of messages not yet yielded.
    fn remaining(&self) -> usize {
        if self.done {
            return 0;
        }
        let mut total = self.cell.len();
        let mut row = self.cur_row;
        let mut first_col = self.cur_col + 1;
        while row <= self.row_hi {
            if first_col <= self.col_hi {
                let a = row * self.cols + first_col;
                let b = row * self.cols + self.col_hi + 1;
                total += (self.cell_starts[b] - self.cell_starts[a]) as usize;
            }
            row += 1;
            first_col = self.col_lo;
        }
        total
    }
}

impl<M: Message> Iterator for SpatialQueryIter<'_, M> {
    type Item = M;

    #[inline]
    fn next(&mut self) -> Option<M> {
        loop {
            if self.done {
                return None;
            }
            if let Some(item) = self.cell.next() {
                return Some(*item);
            }
            self.advance_cell();
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.remaining();
        (n, Some(n))
    }
}

impl<M: Message> ExactSizeIterator for SpatialQueryIter<'_, M> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::error::ECSError;
    use crate::messaging::registry::ErasedFns;

    #[derive(Clone, Copy)]
    struct TestMsg {
        _value: u32,
    }

    #[test]
    fn missing_position_accessor_returns_error() {
        let mut raw = AlignedBuffer::with_capacity(
            std::mem::size_of::<TestMsg>(),
            std::mem::align_of::<TestMsg>(),
            1,
        );
        unsafe { raw.push(TestMsg { _value: 1 }) };
        let mut buf = SpatialBuffer::new(
            std::mem::size_of::<TestMsg>(),
            std::mem::align_of::<TestMsg>(),
            SpatialConfig {
                width: 10.0,
                height: 10.0,
                cell_size: 1.0,
            },
            1,
        );
        let fns = ErasedFns {
            bucket_key: None,
            position: None,
            recipient: None,
        };

        let err = unsafe { buf.finalise(&raw, &fns) }.unwrap_err();
        assert!(matches!(
            err,
            ECSError::Messaging(ref inner) if matches!(**inner, MessagingError::MissingErasedFunction {
                specialisation: "Spatial",
                function: "position"
            })
        ));
    }

    // -------------------------------------------------------------------
    // Regression: query circles entirely outside the grid must yield no
    // messages instead of aliasing into unrelated rows through the flat
    // `row * cols + col` cell index.
    // -------------------------------------------------------------------

    #[derive(Clone, Copy)]
    struct PosMsg {
        x: f32,
        y: f32,
    }

    impl crate::messaging::message::Message for PosMsg {}
    impl crate::messaging::message::SpatialMessage for PosMsg {
        fn position(&self) -> (f32, f32) {
            (self.x, self.y)
        }
    }

    /// Type-erased position accessor matching `PositionFn`.
    ///
    /// # Safety
    /// `ptr` must point to a valid `PosMsg`.
    unsafe fn pos_of(ptr: *const u8) -> (f32, f32) {
        let msg = unsafe { &*(ptr as *const PosMsg) };
        (msg.x, msg.y)
    }

    fn populated_grid() -> SpatialBuffer {
        let config = SpatialConfig {
            width: 10.0,
            height: 10.0,
            cell_size: 1.0,
        };
        let (size, align) = (
            std::mem::size_of::<PosMsg>(),
            std::mem::align_of::<PosMsg>(),
        );
        let mut raw = AlignedBuffer::with_capacity(size, align, 16);
        // One message per row of column 5, so every row has content that a
        // column-aliasing bug would leak into out-of-grid queries.
        for row in 0..10 {
            unsafe {
                raw.push(PosMsg {
                    x: 5.5,
                    y: row as f32 + 0.5,
                })
            };
        }
        let mut buf = SpatialBuffer::new(size, align, config, 16);
        let fns = ErasedFns {
            bucket_key: None,
            position: Some(pos_of),
            recipient: None,
        };
        unsafe { buf.finalise(&raw, &fns) }.unwrap();
        buf
    }

    #[test]
    fn queries_fully_outside_grid_yield_no_messages() {
        let buf = populated_grid();
        // East, west, north, south of the 10x10 grid, radius 1.
        for (cx, cy) in [(15.0, 5.0), (-5.0, 5.0), (5.0, 15.0), (5.0, -5.0)] {
            let hits: Vec<PosMsg> = SpatialQueryIter::<PosMsg>::new(&buf, cx, cy, 1.0).collect();
            assert!(
                hits.is_empty(),
                "query at ({cx}, {cy}) returned {} phantom messages",
                hits.len()
            );
        }
    }

    #[test]
    fn edge_overlapping_query_still_returns_messages() {
        let buf = populated_grid();
        // Circle centred just outside the east edge but overlapping column 9;
        // it must yield nothing from column 5 (bounding box covers cols 8..=9)
        // and iterate without panicking.
        let hits: Vec<PosMsg> = SpatialQueryIter::<PosMsg>::new(&buf, 10.5, 5.0, 1.0).collect();
        assert!(hits.is_empty());

        // Circle covering the whole grid sees all ten messages.
        let iter = SpatialQueryIter::<PosMsg>::new(&buf, 5.0, 5.0, 20.0);
        assert_eq!(iter.len(), 10);
        let hits: Vec<PosMsg> = iter.collect();
        assert_eq!(hits.len(), 10);
    }
}
