//! Items grouped by grid cell.

use rayon::prelude::*;

use crate::engine::worker_stage::WorkerStage;

/// A grid with more than this many cells per item is stored sparsely.
const SPARSE_CELLS_PER_ITEM: usize = 16;

/// An index of fewer items is built by one task.
const MIN_PARALLEL_ITEMS: usize = 16_384;

/// Number of cell ranges per task of a dense build.
const RANGES_PER_TASK: usize = 4;

/// An item that a [`CellIndex`] holds.
pub(super) trait CellItem: Copy + Send + Sync {
    /// Value that fills storage before it is overwritten.
    const EMPTY: Self;

    /// Order of items within a cell. Items with equal keys are equal.
    fn key(&self) -> (u64, u64);
}

/// Items sorted by cell, and by key within a cell.
///
/// The order is the unique order of `(cell, key)`, so it does not depend on
/// threads or on the order in which the items were staged.
pub(super) struct CellIndex<T> {
    is_sparse: bool,
    /// Of a dense index: `starts[c]..starts[c + 1]` is cell `c`.
    starts: Vec<u32>,
    /// Of a sparse index: `(cell, start)` of the cells that hold items, in
    /// ascending order.
    sparse_starts: Vec<(u32, u32)>,
    items: Vec<T>,
    /// Reused by [`rebuild`](Self::rebuild).
    records: Vec<(u32, T)>,
}

impl<T: CellItem> CellIndex<T> {
    pub(super) fn new() -> Self {
        Self {
            is_sparse: true,
            starts: Vec::new(),
            sparse_starts: Vec::new(),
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
        let range = if self.is_sparse {
            let starts = &self.sparse_starts;
            let Ok(i) = starts.binary_search_by_key(&cell, |&(c, _)| c) else {
                return &[];
            };
            let end = starts
                .get(i + 1)
                .map_or(self.items.len(), |&(_, start)| start as usize);
            starts[i].1 as usize..end
        } else {
            self.starts[cell as usize] as usize..self.starts[cell as usize + 1] as usize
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
        let slots: Vec<&mut Vec<S>> = staged.slots_mut().collect();
        let count: usize = slots.iter().map(|slot| slot.len()).sum();
        let tasks = if count < MIN_PARALLEL_ITEMS {
            1
        } else {
            rayon::current_num_threads()
        };
        let chunk_len = count.div_ceil(tasks).max(1);
        let chunks: Vec<&[S]> = slots
            .iter()
            .flat_map(|slot| slot.chunks(chunk_len))
            .collect();

        // All records and items are overwritten.
        self.records.resize(count, (0, T::EMPTY));
        self.items.resize(count, T::EMPTY);
        self.is_sparse = cells > count.saturating_mul(SPARSE_CELLS_PER_ITEM);
        if self.is_sparse {
            self.build_sparse(chunks, place);
        } else {
            self.build_dense(cells, tasks, chunks, place);
        }
        slots.into_iter().for_each(Vec::clear);
    }

    /// Sorts the records by cell and key.
    fn build_sparse<S: Copy + Send + Sync>(
        &mut self,
        chunks: Vec<&[S]>,
        place: impl Fn(S) -> (u32, T) + Sync,
    ) {
        let mut rest = self.records.as_mut_slice();
        let tasks: Vec<_> = chunks
            .into_iter()
            .map(|chunk| (chunk, take_front(&mut rest, chunk.len())))
            .collect();
        tasks.into_par_iter().for_each(|(chunk, records)| {
            for (record, &value) in records.iter_mut().zip(chunk) {
                *record = place(value);
            }
        });
        self.records
            .par_sort_unstable_by_key(|(cell, item)| (*cell, item.key()));

        self.sparse_starts.clear();
        let mut start = 0;
        for run in self.records.chunk_by(|a, b| a.0 == b.0) {
            self.sparse_starts.push((run[0].0, start));
            start += run.len() as u32;
        }
        self.items
            .par_iter_mut()
            .with_min_len(MIN_PARALLEL_ITEMS)
            .zip(&self.records)
            .for_each(|(item, record)| *item = record.1);
    }

    /// Groups the records by ranges of cells. Within each range it counts the
    /// items of every cell, writes them to their cells, and sorts the cells by
    /// key.
    fn build_dense<S: Copy + Send + Sync>(
        &mut self,
        cells: usize,
        tasks: usize,
        chunks: Vec<&[S]>,
        place: impl Fn(S) -> (u32, T) + Sync,
    ) {
        // Range `r` has the cells `c` with `c >> shift == r`.
        let max_ranges = if tasks == 1 {
            1
        } else {
            tasks * RANGES_PER_TASK
        };
        let mut shift = 0;
        while (cells - 1) >> shift >= max_ranges {
            shift += 1;
        }
        let range_count = ((cells - 1) >> shift) + 1;
        let counts: Vec<Vec<u32>> = chunks
            .par_iter()
            .map(|chunk| {
                if range_count == 1 {
                    return vec![chunk.len() as u32];
                }
                let mut counts = vec![0; range_count];
                for &value in *chunk {
                    counts[(place(value).0 >> shift) as usize] += 1;
                }
                counts
            })
            .collect();

        // Each chunk writes its own part of each range.
        let mut rest = self.records.as_mut_slice();
        let mut parts: Vec<Vec<_>> = chunks.iter().map(|_| Vec::new()).collect();
        for range in 0..range_count {
            for (parts, counts) in parts.iter_mut().zip(&counts) {
                parts.push(take_front(&mut rest, counts[range] as usize).iter_mut());
            }
        }
        let tasks: Vec<_> = chunks.into_iter().zip(parts).collect();
        tasks.into_par_iter().for_each(|(chunk, mut parts)| {
            for &value in chunk {
                let record = place(value);
                let part = &mut parts[(record.0 >> shift) as usize];
                *part.next().expect("counted above") = record;
            }
        });

        self.starts.resize(cells + 1, 0);
        self.starts[cells] = self.records.len() as u32;
        let (mut records, mut items) = (self.records.as_slice(), self.items.as_mut_slice());
        let mut tasks = Vec::with_capacity(range_count);
        let mut first_item = 0;
        for (range, starts) in self.starts[..cells].chunks_mut(1 << shift).enumerate() {
            let len: u32 = counts.iter().map(|counts| counts[range]).sum();
            let (head, tail) = records.split_at(len as usize);
            records = tail;
            tasks.push(CellRange {
                first_cell: (range << shift) as u32,
                first_item,
                records: head,
                starts,
                items: take_front(&mut items, len as usize),
            });
            first_item += len;
        }
        tasks.into_par_iter().for_each(CellRange::fill);
    }
}

/// Splits the first `len` elements off `rest`.
fn take_front<'a, V>(rest: &mut &'a mut [V], len: usize) -> &'a mut [V] {
    let (front, back) = std::mem::take(rest).split_at_mut(len);
    *rest = back;
    front
}

/// Records of consecutive cells, and the parts of a dense index to fill with
/// them.
struct CellRange<'a, T> {
    first_cell: u32,
    /// Position of the first item in the index.
    first_item: u32,
    records: &'a [(u32, T)],
    starts: &'a mut [u32],
    items: &'a mut [T],
}

impl<T: CellItem> CellRange<'_, T> {
    /// Fills `starts` and `items`.
    fn fill(self) {
        let cell = |record: &(u32, T)| (record.0 - self.first_cell) as usize;
        self.starts.fill(0);
        for record in self.records {
            self.starts[cell(record)] += 1;
        }
        let mut end = 0;
        for start in self.starts.iter_mut() {
            end += *start;
            *start = end;
        }
        // Moves the entry of each cell from the end of the cell to its start.
        for record in self.records.iter().rev() {
            let start = &mut self.starts[cell(record)];
            *start -= 1;
            self.items[*start as usize] = record.1;
        }
        let mut end = self.items.len();
        for start in self.starts.iter_mut().rev() {
            let items = &mut self.items[*start as usize..end];
            end = *start as usize;
            *start += self.first_item;
            match items.len() {
                0 | 1 => (),
                2..MIN_PARALLEL_ITEMS => items.sort_unstable_by_key(T::key),
                _ => items.par_sort_unstable_by_key(T::key),
            }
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

    /// Dense and sparse indexes are sorted by cell and key, whatever the number
    /// of threads, with empty cells and with a cell that holds half of the items.
    #[test]
    fn cells_hold_their_items_in_key_order() {
        let shapes = [
            (10usize, 1_000u64),
            (10_000, 1_000),
            (7, 0),
            (1, 5),
            (1, 40_000),
            (1_000, 40_000),
            (150_000, 40_000),
            (1 << 20, 40_000),
            (1 << 21, 40_000),
        ];
        // The large shapes take too long under Miri.
        let shapes = &shapes[..if cfg!(miri) { 4 } else { shapes.len() }];
        for threads in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
            let pool = pool.unwrap();
            for &(cells, items) in shapes {
                let mut index = CellIndex::new();
                for has_full_cell in [true, false] {
                    let cell_of = |v: u64| {
                        let is_full = has_full_cell && v & 1 == 0;
                        let cell = (v.wrapping_mul(0x9E37_79B9) >> 7) as usize % cells;
                        (if is_full { cells / 2 } else { cell }) as u32
                    };
                    let items = items + u64::from(has_full_cell);
                    // Every value is staged twice.
                    let mut staged = WorkerStage::new();
                    let stage = |value| staged.push((2 * items - 1 - value) % items);
                    pool.install(|| (0..2 * items).into_par_iter().for_each(stage));
                    pool.install(|| index.rebuild(cells, &mut staged, |v| (cell_of(v), v)));

                    assert_eq!(index.len() as u64, 2 * items);
                    let mut expected: Vec<(u32, u64)> = (0..2 * items)
                        .map(|value| (cell_of(value % items), value % items))
                        .collect();
                    expected.sort_unstable();
                    let found: Vec<(u32, u64)> = (0..cells as u32)
                        .flat_map(|cell| index.cell(cell).iter().map(move |&v| (cell, v)))
                        .collect();
                    assert!(found == expected, "{cells} cells, {items} items");
                }
            }
        }
    }
}
