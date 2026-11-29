//! Items grouped by grid cell.

use rayon::prelude::*;

use crate::engine::worker_stage::WorkerStage;

/// A grid with more than this many cells per item is stored sparsely.
const SPARSE_CELLS_PER_ITEM: usize = 8;

/// Smallest number of items given to one parallel task.
const MIN_ITEMS_PER_TASK: usize = 4_096;

/// Number of cells whose starts one parallel task computes.
const STARTS_PER_TASK: usize = 65_536;

/// An item that a [`CellIndex`] holds.
pub(super) trait CellItem: Copy + Send + Sync {
    /// Value that fills storage before it is overwritten.
    const EMPTY: Self;

    /// Order of items within a cell. Items with equal keys are equal.
    fn key(&self) -> (u64, u64);
}

/// Start of each cell's run of items.
enum Starts {
    /// `starts[c]..starts[c + 1]` is cell `c`.
    Dense(Vec<u32>),
    /// `(cell, start)` of the cells that hold items, in ascending order.
    Sparse(Vec<(u32, u32)>),
}

/// Items sorted by cell, and by key within a cell.
///
/// The order is the unique order of `(cell, key)`, so it does not depend on
/// threads or on the order in which the items were staged.
pub(super) struct CellIndex<T> {
    starts: Starts,
    items: Vec<T>,
    /// Reused by [`rebuild`](Self::rebuild).
    records: Vec<(u32, T)>,
}

impl<T: CellItem> CellIndex<T> {
    pub(super) fn new() -> Self {
        Self {
            starts: Starts::Sparse(Vec::new()),
            items: Vec::new(),
            records: Vec::new(),
        }
    }

    /// Number of items.
    pub(super) fn len(&self) -> usize {
        self.items.len()
    }

    /// Items of one cell.
    #[inline]
    pub(super) fn cell(&self, cell: u32) -> &[T] {
        let range = match &self.starts {
            Starts::Dense(starts) => {
                starts[cell as usize] as usize..starts[cell as usize + 1] as usize
            }
            Starts::Sparse(starts) => {
                let Ok(i) = starts.binary_search_by_key(&cell, |&(c, _)| c) else {
                    return &[];
                };
                let end = starts
                    .get(i + 1)
                    .map_or(self.items.len(), |&(_, start)| start as usize);
                starts[i].1 as usize..end
            }
        };
        &self.items[range]
    }

    /// Replaces the items by the staged ones. `place` returns the cell (below
    /// `cells`) and the item of a staged value.
    pub(super) fn rebuild<S: Copy + Send + Sync>(
        &mut self,
        cells: usize,
        staged: &mut WorkerStage<S>,
        place: impl Fn(S) -> (u32, T) + Sync,
    ) {
        let slots: Vec<&mut Vec<S>> = staged.slots_mut().filter(|s| !s.is_empty()).collect();
        let count = slots.iter().map(|slot| slot.len()).sum();
        // Every record is overwritten below.
        self.records.resize(count, (0, T::EMPTY));
        let mut rest = self.records.as_mut_slice();
        let mut tasks = Vec::with_capacity(slots.len());
        for slot in slots {
            let (records, tail) = rest.split_at_mut(slot.len());
            rest = tail;
            tasks.push((slot, records));
        }
        tasks.into_par_iter().for_each(|(slot, records)| {
            records
                .par_iter_mut()
                .with_min_len(MIN_ITEMS_PER_TASK)
                .zip(slot.par_iter())
                .for_each(|(record, &value)| *record = place(value));
            slot.clear();
        });
        self.records
            .par_sort_unstable_by_key(|(cell, item)| (*cell, item.key()));

        self.records
            .par_iter()
            .with_min_len(MIN_ITEMS_PER_TASK)
            .map(|&(_, item)| item)
            .collect_into_vec(&mut self.items);
        self.set_starts(cells);
    }

    fn set_starts(&mut self, cells: usize) {
        let records = &self.records;
        if cells > records.len().saturating_mul(SPARSE_CELLS_PER_ITEM) {
            let mut starts = Vec::new();
            let mut start = 0;
            for run in records.chunk_by(|a, b| a.0 == b.0) {
                starts.push((run[0].0, start));
                start += run.len() as u32;
            }
            self.starts = Starts::Sparse(starts);
        } else {
            let mut starts = match std::mem::replace(&mut self.starts, Starts::Sparse(Vec::new())) {
                Starts::Dense(starts) => starts,
                Starts::Sparse(_) => Vec::new(),
            };
            starts.resize(cells + 1, 0);
            let fill = |(task, starts): (usize, &mut [u32])| {
                let first = task * STARTS_PER_TASK;
                let mut end = records.partition_point(|r| (r.0 as usize) < first);
                for (i, start) in starts.iter_mut().enumerate() {
                    while records.get(end).is_some_and(|r| (r.0 as usize) < first + i) {
                        end += 1;
                    }
                    *start = end as u32;
                }
            };
            starts
                .par_chunks_mut(STARTS_PER_TASK)
                .enumerate()
                .for_each(fill);
            self.starts = Starts::Dense(starts);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl CellItem for u64 {
        const EMPTY: Self = 0;

        fn key(&self) -> (u64, u64) {
            (*self, 0)
        }
    }

    /// Dense and sparse indexes agree with grouping by cell.
    #[test]
    fn cells_hold_their_items_in_key_order() {
        let shapes = [
            (10usize, 1_000u64),
            (10_000, 1_000),
            (150_000, 30_000),
            (7, 0),
            (1, 5),
        ];
        for (cells, items) in shapes {
            let mut index = CellIndex::new();
            for round in 0..2 {
                let mut staged = WorkerStage::new();
                let cell_of = |v: u64| (v.wrapping_mul(0x9E37_79B9) >> 7) as usize % cells;
                for value in (0..items + round).rev() {
                    staged.push(value);
                }
                let place = |value: u64| (cell_of(value) as u32, value);
                index.rebuild(cells, &mut staged, place);
                assert_eq!(index.len() as u64, items + round);
                let mut expected: Vec<(u32, u64)> = (0..items + round)
                    .map(|value| (cell_of(value) as u32, value))
                    .collect();
                expected.sort_unstable();
                let found: Vec<(u32, u64)> = (0..cells as u32)
                    .flat_map(|cell| index.cell(cell).iter().map(move |&value| (cell, value)))
                    .collect();
                assert_eq!(found, expected);
            }
        }
    }
}
