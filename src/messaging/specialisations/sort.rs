//! Stable counting sort shared by the keyed specialisations, and the slice
//! iterator type their readers return.

use rayon::prelude::*;

use crate::messaging::aligned_buffer::AlignedBuffer;

/// Messages per block of the parallel counting sort. Blocks are a fixed size,
/// so the output never depends on the thread count.
const SORT_BLOCK: usize = 16_384;

/// Inputs larger than this use the parallel histogram and scatter.
const PARALLEL_THRESHOLD: usize = 65_536;

/// Upper bound on `blocks * buckets` histogram entries for the parallel path,
/// so very fine grids do not allocate a huge histogram table.
const MAX_HISTOGRAM_ENTRIES: usize = 1 << 22;

/// Raw pointer that may cross threads; each task writes a disjoint set of
/// destination slots.
#[derive(Clone, Copy)]
struct SendPtr(*mut u8);

impl SendPtr {
    /// Returns the pointer; a method call makes closures capture the whole
    /// `Send` wrapper rather than the raw pointer field.
    #[inline]
    fn get(self) -> *mut u8 {
        self.0
    }
}
// SAFETY: see the scatter below - destinations written by different tasks
// never overlap.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Evaluates `key` for every item index into `keys`, in index order.
pub(crate) fn fill_keys<K: Send>(
    n: usize,
    keys: &mut Vec<K>,
    key: impl Fn(usize) -> K + Send + Sync,
) {
    if n <= PARALLEL_THRESHOLD {
        keys.clear();
        keys.extend((0..n).map(key));
    } else {
        (0..n)
            .into_par_iter()
            .with_min_len(SORT_BLOCK)
            .map(key)
            .collect_into_vec(keys);
    }
}

/// Copies item `source(k)` of `raw` to position `k` of `out`, for every `k`
/// in `0..raw.len()`. `out` is cleared first.
pub(crate) fn gather(
    raw: &AlignedBuffer,
    out: &mut AlignedBuffer,
    source: impl Fn(usize) -> usize + Send + Sync,
) {
    let n = raw.len();
    out.clear();
    out.reserve(n);
    let item_size = raw.item_size();
    let dst = SendPtr(out.as_mut_base_ptr());
    let copy = |k: usize| {
        let from = source(k);
        assert!(from < n);
        // SAFETY: `from < n` and `k < n <= capacity`; every `k` is a distinct
        // destination; source and destination are distinct allocations.
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw.as_ptr_at(from),
                dst.get().add(k * item_size),
                item_size,
            );
        }
    };
    if n <= PARALLEL_THRESHOLD {
        (0..n).for_each(copy);
    } else {
        (0..n)
            .into_par_iter()
            .with_min_len(SORT_BLOCK)
            .for_each(copy);
    }
    // SAFETY: every slot in `0..n` was written above.
    unsafe { out.set_len(n) };
}

/// Stably sorts the items of `raw` into `out` by `keys[i] < buckets`, and
/// writes `buckets + 1` exclusive prefix sums into `starts`.
///
/// Items with equal keys keep their order in `raw`. `out` is cleared first.
pub(crate) fn counting_scatter(
    raw: &AlignedBuffer,
    keys: &[u32],
    buckets: usize,
    starts: &mut Vec<u32>,
    out: &mut AlignedBuffer,
) {
    let n = raw.len();
    debug_assert_eq!(keys.len(), n);
    starts.clear();
    starts.resize(buckets + 1, 0);
    out.clear();
    if n == 0 {
        return;
    }
    out.reserve(n);
    let item_size = raw.item_size();
    let blocks = n.div_ceil(SORT_BLOCK);

    if n <= PARALLEL_THRESHOLD || blocks.saturating_mul(buckets) > MAX_HISTOGRAM_ENTRIES {
        for &key in keys {
            starts[key as usize + 1] += 1;
        }
        for k in 0..buckets {
            starts[k + 1] += starts[k];
        }
        let mut cursor: Vec<u32> = starts[..buckets].to_vec();
        let dst = out.as_mut_base_ptr();
        for (i, &key) in keys.iter().enumerate() {
            let slot = &mut cursor[key as usize];
            // SAFETY: `i < n`; `*slot < n` because the prefix sums partition
            // `0..n`; source and destination are distinct allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr_at(i),
                    dst.add(*slot as usize * item_size),
                    item_size,
                );
            }
            *slot += 1;
        }
    } else {
        // Per-block histograms, an exclusive scan in (bucket, block) order,
        // then a per-block scatter. Equivalent to the sequential pass.
        let mut table: Vec<u32> = vec![0; blocks * buckets];
        table
            .par_chunks_mut(buckets)
            .zip(keys.par_chunks(SORT_BLOCK))
            .for_each(|(hist, block)| {
                for &key in block {
                    hist[key as usize] += 1;
                }
            });
        let mut running = 0u32;
        for k in 0..buckets {
            starts[k] = running;
            for b in 0..blocks {
                let count = table[b * buckets + k];
                table[b * buckets + k] = running;
                running += count;
            }
        }
        starts[buckets] = running;
        let dst = SendPtr(out.as_mut_base_ptr());
        table
            .par_chunks_mut(buckets)
            .zip(keys.par_chunks(SORT_BLOCK))
            .enumerate()
            .for_each(|(b, (cursor, block))| {
                for (j, &key) in block.iter().enumerate() {
                    let slot = &mut cursor[key as usize];
                    // SAFETY: the scan gives every (bucket, block) pair a
                    // disjoint destination range inside `0..n`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            raw.as_ptr_at(b * SORT_BLOCK + j),
                            dst.get().add(*slot as usize * item_size),
                            item_size,
                        );
                    }
                    *slot += 1;
                }
            });
    }
    // SAFETY: every slot in `0..n` was written exactly once above.
    unsafe { out.set_len(n) };
}

/// Sorts `pairs` by key with a stable LSD radix sort on bytes, skipping
/// bytes on which every key agrees.
pub(crate) fn radix_sort_by_key(pairs: &mut Vec<(u64, u32)>, scratch: &mut Vec<(u64, u32)>) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    let (mut or_all, mut and_all) = (0u64, u64::MAX);
    for &(key, _) in pairs.iter() {
        or_all |= key;
        and_all &= key;
    }
    let varying = or_all ^ and_all;
    scratch.clear();
    scratch.resize(n, (0, 0));
    // One block covers small inputs, so they are sorted on this thread.
    let block = if n <= PARALLEL_THRESHOLD {
        n
    } else {
        SORT_BLOCK
    };
    let mut table: Vec<[u32; 256]> = vec![[0; 256]; n.div_ceil(block)];
    for byte in 0..8 {
        let shift = byte * 8;
        if (varying >> shift) & 0xff == 0 {
            continue;
        }
        let digit = |key: u64| ((key >> shift) & 0xff) as usize;
        // Per-block histograms, an exclusive scan in (digit, block) order,
        // then a per-block scatter.
        for_each_block(pairs, block, &mut table, |hist, items| {
            hist.fill(0);
            for &(key, _) in items {
                hist[digit(key)] += 1;
            }
        });
        let mut running = 0u32;
        for d in 0..256 {
            for hist in table.iter_mut() {
                running += std::mem::replace(&mut hist[d], running);
            }
        }
        let dst = SendPtr(scratch.as_mut_ptr().cast());
        for_each_block(pairs, block, &mut table, |cursor, items| {
            let dst = dst.get().cast::<(u64, u32)>();
            for &pair in items {
                let slot = &mut cursor[digit(pair.0)];
                // SAFETY: the scan gives every (digit, block) pair a disjoint
                // destination range inside `0..n`.
                unsafe { dst.add(*slot as usize).write(pair) };
                *slot += 1;
            }
        });
        std::mem::swap(pairs, scratch);
    }
}

/// Runs `f` on each `block`-sized stretch of `pairs` with its table entry, in
/// parallel when there is more than one.
fn for_each_block(
    pairs: &[(u64, u32)],
    block: usize,
    table: &mut [[u32; 256]],
    f: impl Fn(&mut [u32; 256], &[(u64, u32)]) + Sync,
) {
    if let [entry] = table {
        f(entry, pairs);
    } else {
        table
            .par_iter_mut()
            .zip(pairs.par_chunks(block))
            .for_each(|(entry, items)| f(entry, items));
    }
}

macro_rules! slice_iter {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        pub struct $name<'a, M> {
            inner: std::iter::Copied<std::slice::Iter<'a, M>>,
            slice: &'a [M],
        }

        impl<'a, M: Copy> $name<'a, M> {
            pub(crate) fn from_slice(slice: &'a [M]) -> Self {
                Self {
                    inner: slice.iter().copied(),
                    slice,
                }
            }

            /// Returns every message this iterator yields, as one slice.
            #[inline]
            pub fn as_slice(&self) -> &'a [M] {
                self.slice
            }
        }

        impl<M: Copy> Iterator for $name<'_, M> {
            type Item = M;

            #[inline]
            fn next(&mut self) -> Option<M> {
                self.inner.next()
            }

            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                self.inner.size_hint()
            }
        }

        impl<M: Copy> ExactSizeIterator for $name<'_, M> {}

        impl<M: Copy> DoubleEndedIterator for $name<'_, M> {
            #[inline]
            fn next_back(&mut self) -> Option<M> {
                self.inner.next_back()
            }
        }
    };
}

pub(crate) use slice_iter;

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer_of(values: &[u32]) -> AlignedBuffer {
        let mut raw = AlignedBuffer::with_capacity(4, 4, values.len());
        for &v in values {
            unsafe { raw.push(v) };
        }
        raw
    }

    fn sort_with(values: &[u32], buckets: usize) -> (Vec<u32>, Vec<u32>) {
        let raw = buffer_of(values);
        let keys: Vec<u32> = values.iter().map(|v| v % buckets as u32).collect();
        let mut starts = Vec::new();
        let mut out = AlignedBuffer::new(4, 4);
        counting_scatter(&raw, &keys, buckets, &mut starts, &mut out);
        (unsafe { out.as_slice::<u32>() }.to_vec(), starts)
    }

    #[test]
    fn parallel_and_sequential_sorts_agree() {
        let values: Vec<u32> = (0..200_000u32)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect();
        let (sorted, starts) = sort_with(&values, 97);
        let mut expected: Vec<(u32, usize, u32)> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| (v % 97, i, v))
            .collect();
        expected.sort_unstable();
        assert_eq!(
            sorted,
            expected.iter().map(|&(_, _, v)| v).collect::<Vec<_>>()
        );
        assert_eq!(starts[97] as usize, values.len());
    }

    #[test]
    fn radix_sort_is_stable() {
        for n in [10_000u32, 200_001] {
            let mut pairs: Vec<(u64, u32)> = (0..n)
                .map(|i| (((i as u64 * 7919) % 101) << 40 | (i as u64 % 3), i))
                .collect();
            let mut expected = pairs.clone();
            expected.sort_by_key(|p| p.0);
            radix_sort_by_key(&mut pairs, &mut Vec::new());
            assert_eq!(pairs, expected);
        }
    }

    #[test]
    fn gather_copies_every_item_to_its_position() {
        for n in [1_000u32, 100_000] {
            let values: Vec<u32> = (0..n).collect();
            let raw = buffer_of(&values);
            let mut out = AlignedBuffer::new(4, 4);
            gather(&raw, &mut out, |k| n as usize - 1 - k);
            let expected: Vec<u32> = (0..n).rev().collect();
            assert_eq!(unsafe { out.as_slice::<u32>() }, &expected[..]);
        }
    }
}
