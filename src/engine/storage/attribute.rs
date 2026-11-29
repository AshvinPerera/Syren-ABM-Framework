//! Typed chunked column storage.

use std::{convert::TryInto, fmt, mem::MaybeUninit, ptr};

use crate::engine::error::{AttributeError, AttributeInvariantViolation, PositionOutOfBoundsError};
use crate::engine::storage::PushFromOutcome;
use crate::engine::types::{ChunkID, RowID, CHUNK_CAP};

/// Row capacity of a freshly allocated first chunk.
///
/// The first chunk of a column starts this small and doubles until it reaches
/// [`CHUNK_CAP`], so a column holding a handful of rows costs a few hundred
/// bytes rather than a whole chunk. Every later chunk is allocated at full
/// capacity.
pub(crate) const FIRST_CHUNK_ROWS: usize = 64;

type Chunk<T> = Box<[MaybeUninit<T>]>;

/// A value moved out by `swap_remove_raw`, and the position of the row that
/// back-filled its slot, if any.
pub(crate) type RawRemoval<T> = (MaybeUninit<T>, Option<(ChunkID, RowID)>);

/// A chunked, contiguous, column-oriented storage container for elements of
/// type `T`.
///
/// Elements are stored densely in chunks addressed by `(ChunkID, RowID)`.
/// Every chunk except the last holds exactly [`CHUNK_CAP`] initialised rows;
/// the last chunk holds `last_chunk_length` initialised rows followed by
/// uninitialised capacity.
///
/// ```text
/// Chunk 0: [ T, T, T, T ]   (full)
/// Chunk 1: [ T, T, -, - ]   (last chunk, last_chunk_length = 2)
/// ```
///
/// # Invariants
///
/// - `length` is the number of initialised elements and equals
///   `(chunks.len() - 1) * CHUNK_CAP + last_chunk_length` (or `0` with no
///   chunks).
/// - Only chunk 0 may have a capacity below `CHUNK_CAP`, and only while it is
///   the sole chunk. Its capacity grows geometrically from
///   64 rows as rows are appended.
/// - Slots at or beyond the initialised prefix are never read as `T`.
/// - `length` is updated **before** any drop glue runs. A panicking `Drop`
///   therefore leaks the values that were not yet dropped but never drops a
///   value twice.
///
/// # Performance
///
/// Appending is amortised O(1), swap-remove is O(1), and iteration is
/// chunk-contiguous. Removal does not preserve element order.
pub struct Attribute<T> {
    pub(crate) chunks: Vec<Chunk<T>>,
    /// Number of initialised elements in the last chunk.
    pub(crate) last_chunk_length: usize,
    /// Total number of initialised elements.
    pub(crate) length: usize,
    /// One retired chunk kept for reuse, so a population oscillating across a
    /// chunk boundary does not free and reallocate a chunk per oscillation.
    /// When the column empties, its first chunk takes this slot instead.
    pub(crate) spare_chunk: Option<Chunk<T>>,
    /// Values taken out by [`swap_remove_held`](Self::swap_remove_held) and
    /// not dropped yet.
    held: Vec<T>,
}

impl<T: 'static + Send + Sync> fmt::Debug for Attribute<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Attribute")
            .field("length", &self.length)
            .field("chunk_count", &self.chunks.len())
            .field("last_chunk_length", &self.last_chunk_length)
            .finish()
    }
}

#[inline]
fn split_index(index: usize) -> (usize, usize) {
    (index / CHUNK_CAP, index % CHUNK_CAP)
}

fn position_ids(chunk: usize, row: usize) -> Result<(ChunkID, RowID), AttributeError> {
    Ok((
        chunk
            .try_into()
            .map_err(|_| AttributeError::IndexOverflow("ChunkID"))?,
        row.try_into()
            .map_err(|_| AttributeError::IndexOverflow("RowID"))?,
    ))
}

/// Drops the first `length` elements stored across `chunks`.
///
/// # Safety
/// The first `length` slots (in chunk order) must be initialised and must not
/// be dropped again by anyone else.
unsafe fn drop_prefix<T>(chunks: &mut [Chunk<T>], length: usize) {
    let mut remaining = length;
    for chunk in chunks.iter_mut() {
        if remaining == 0 {
            break;
        }
        let n = remaining.min(chunk.len());
        // SAFETY: the caller guarantees these `n` slots are initialised.
        // `drop_in_place` on a slice keeps dropping the rest if one panics.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                chunk.as_mut_ptr().cast::<T>(),
                n,
            ));
        }
        remaining -= n;
    }
}

impl<T> Attribute<T> {
    /// Returns the number of allocated chunks in this attribute.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Returns the row capacity of the last chunk (`0` with no chunks).
    #[inline]
    fn last_chunk_capacity(&self) -> usize {
        self.chunks.last().map_or(0, |chunk| chunk.len())
    }

    /// Raw pointer to slot `(chunk, row)`.
    ///
    /// # Safety
    /// `chunk < self.chunks.len()` and `row < self.chunks[chunk].len()`.
    #[inline]
    unsafe fn slot_ptr(&self, chunk: usize, row: usize) -> *const T {
        debug_assert!(chunk < self.chunks.len());
        debug_assert!(row < self.chunks[chunk].len());
        // SAFETY: bounds guaranteed by the caller.
        unsafe {
            self.chunks
                .get_unchecked(chunk)
                .as_ptr()
                .add(row)
                .cast::<T>()
        }
    }

    /// Mutable raw pointer to slot `(chunk, row)`.
    ///
    /// # Safety
    /// `chunk < self.chunks.len()` and `row < self.chunks[chunk].len()`.
    #[inline]
    unsafe fn slot_ptr_mut(&mut self, chunk: usize, row: usize) -> *mut T {
        debug_assert!(chunk < self.chunks.len());
        debug_assert!(row < self.chunks[chunk].len());
        // SAFETY: bounds guaranteed by the caller.
        unsafe {
            self.chunks
                .get_unchecked_mut(chunk)
                .as_mut_ptr()
                .add(row)
                .cast::<T>()
        }
    }

    /// Guarantees that the slot at `length` is writable, with room for at
    /// least `min(wanted, CHUNK_CAP - row)` rows in the last chunk.
    ///
    /// Appends a chunk when the last one is full, or grows chunk 0 in place
    /// (doubling, at least to the wanted size) while it is below
    /// [`CHUNK_CAP`]. Does not change `length`.
    fn ensure_writable(&mut self, wanted: usize) {
        let wanted = wanted.max(1);
        if self.chunks.is_empty() || self.last_chunk_length == CHUNK_CAP {
            let index = self.chunks.len();
            let chunk = if index == 0 {
                let target = wanted
                    .next_power_of_two()
                    .clamp(FIRST_CHUNK_ROWS, CHUNK_CAP);
                // Any retained chunk can serve as chunk 0; it grows on demand.
                self.spare_chunk
                    .take()
                    .unwrap_or_else(|| Box::new_uninit_slice(target))
            } else {
                match self.spare_chunk.take() {
                    Some(spare) if spare.len() == CHUNK_CAP => spare,
                    other => {
                        self.spare_chunk = other;
                        Box::new_uninit_slice(CHUNK_CAP)
                    }
                }
            };
            self.chunks.push(chunk);
            self.last_chunk_length = 0;
            return;
        }

        let capacity = self.last_chunk_capacity();
        if self.last_chunk_length < capacity {
            return;
        }
        // Only chunk 0 can be below full capacity.
        debug_assert_eq!(self.chunks.len(), 1);
        let needed = self.last_chunk_length + wanted;
        let target = needed.next_power_of_two().max(capacity * 2).min(CHUNK_CAP);
        let mut grown: Chunk<T> = Box::new_uninit_slice(target);
        // SAFETY: copies the initialised prefix bitwise into fresh storage;
        // the old chunk is then freed without running drop glue
        // (`MaybeUninit` has none), so ownership moves exactly once.
        unsafe {
            ptr::copy_nonoverlapping(
                self.chunks[0].as_ptr(),
                grown.as_mut_ptr(),
                self.last_chunk_length,
            );
        }
        self.chunks[0] = grown;
    }

    /// Returns `true` if `(chunk, row)` refers to an initialised element.
    #[inline]
    pub(crate) fn valid_position(&self, chunk: ChunkID, row: RowID) -> bool {
        let chunk = chunk as usize;
        let row = row as usize;
        if chunk >= self.chunk_count() {
            return false;
        }
        if chunk + 1 == self.chunk_count() {
            row < self.last_chunk_length
        } else {
            row < CHUNK_CAP
        }
    }

    fn position_error(&self, chunk: ChunkID, row: RowID) -> AttributeError {
        AttributeError::from(PositionOutOfBoundsError {
            chunk,
            row,
            chunks: self.chunks.len(),
            capacity: CHUNK_CAP,
            last_chunk_length: self.last_chunk_length,
        })
    }

    fn next_push_position(&self) -> Result<(ChunkID, RowID), AttributeError> {
        let (chunk, row) = split_index(self.length);
        position_ids(chunk, row)
    }

    /// Validates that `additional` more rows stay addressable.
    fn check_addressable(&self, additional: usize) -> Result<(), AttributeError> {
        if additional == 0 {
            return Ok(());
        }
        let last = self.length + additional - 1;
        let _: ChunkID = (last / CHUNK_CAP)
            .try_into()
            .map_err(|_| AttributeError::IndexOverflow("ChunkID"))?;
        Ok(())
    }

    /// Reserves space in the chunk list for `additional` more chunks.
    ///
    /// Chunk storage itself is allocated lazily when rows are appended.
    pub fn reserve_chunks(&mut self, additional: usize) {
        self.chunks.reserve(additional);
    }

    /// Recomputes chunk bookkeeping after `length` decreased and returns the
    /// chunks that no longer hold any initialised row.
    ///
    /// The caller decides when those chunks are released: values that still
    /// live in them must be dropped first.
    fn detach_unused_chunks(&mut self) -> Vec<Chunk<T>> {
        let needed = self.length.div_ceil(CHUNK_CAP);
        let detached = self.chunks.split_off(needed.min(self.chunks.len()));
        self.last_chunk_length = if self.length == 0 {
            0
        } else {
            (self.length - 1) % CHUNK_CAP + 1
        };
        detached
    }

    /// Keeps one detached chunk as the spare and frees the rest.
    ///
    /// An emptied column keeps its first chunk (whatever its size) so an
    /// archetype that empties and refills every tick does not reallocate.
    fn retire(&mut self, detached: Vec<Chunk<T>>) {
        let mut detached = detached.into_iter();
        if self.length == 0 {
            if let Some(first) = detached.next() {
                self.spare_chunk = Some(first);
            }
        } else if self.spare_chunk.is_none() {
            self.spare_chunk = detached.next();
        }
    }

    /// Returns a shared reference to the element at `(chunk, row)`, or
    /// `None` if the position is not initialised.
    pub fn get(&self, chunk: ChunkID, row: RowID) -> Option<&T> {
        if !self.valid_position(chunk, row) {
            return None;
        }
        // SAFETY: `valid_position` guarantees an initialised, in-bounds slot.
        Some(unsafe { &*self.slot_ptr(chunk as usize, row as usize) })
    }

    /// Returns a mutable reference to the element at `(chunk, row)`, or
    /// `None` if the position is not initialised.
    pub fn get_mut(&mut self, chunk: ChunkID, row: RowID) -> Option<&mut T> {
        if !self.valid_position(chunk, row) {
            return None;
        }
        // SAFETY: as in `get`; `&mut self` excludes aliasing.
        Some(unsafe { &mut *self.slot_ptr_mut(chunk as usize, row as usize) })
    }

    /// Returns an iterator over all elements in storage order.
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        let last_chunk_length = self.last_chunk_length;
        let chunk_count = self.chunks.len();
        self.chunks.iter().enumerate().flat_map(move |(i, chunk)| {
            let initialised = if i + 1 == chunk_count {
                last_chunk_length
            } else {
                CHUNK_CAP
            };
            // SAFETY: only the initialised prefix of each chunk is visited.
            chunk[..initialised]
                .iter()
                .map(|slot| unsafe { slot.assume_init_ref() })
        })
    }

    /// Writes `value` at the append position.
    ///
    /// # Safety
    /// The append position must be addressable (checked by the caller with
    /// `next_push_position`).
    #[inline]
    unsafe fn push_unchecked(&mut self, value: T) {
        self.ensure_writable(1);
        let chunk = self.chunks.len() - 1;
        let row = self.last_chunk_length;
        // SAFETY: `ensure_writable` made `(chunk, row)` an in-bounds,
        // uninitialised slot.
        unsafe { self.slot_ptr_mut(chunk, row).write(value) };
        self.last_chunk_length += 1;
        self.length += 1;
    }

    /// Appends an element and returns the `(ChunkID, RowID)` it was stored at.
    ///
    /// # Errors
    /// [`AttributeError::IndexOverflow`] if the position is not addressable;
    /// the attribute is unchanged and `value` is dropped.
    pub fn push(&mut self, value: T) -> Result<(ChunkID, RowID), AttributeError> {
        let position = self.next_push_position()?;
        // SAFETY: addressability was checked above.
        unsafe { self.push_unchecked(value) };
        Ok(position)
    }

    /// Moves the value at `(chunk, row)` out, back-fills the hole from the
    /// last row, and shrinks the attribute. No drop glue runs.
    ///
    /// Returns the removed value and, when a row was moved into the hole, the
    /// position it was moved from. Every removal path builds on this.
    pub(crate) fn swap_remove_raw(
        &mut self,
        chunk: ChunkID,
        row: RowID,
    ) -> Result<RawRemoval<T>, AttributeError> {
        if !self.valid_position(chunk, row) {
            return Err(self.position_error(chunk, row));
        }
        let (last_chunk, last_row) = split_index(self.length - 1);
        let (chunk, row) = (chunk as usize, row as usize);
        let is_last = chunk == last_chunk && row == last_row;
        let moved_from = if is_last {
            None
        } else {
            Some(position_ids(last_chunk, last_row)?)
        };

        // SAFETY: both slots are initialised and in bounds. The removed value
        // is read out as `MaybeUninit`, so it is owned by the caller; the last
        // value is then moved bitwise into the hole and its old slot becomes
        // logically uninitialised once `length` shrinks.
        let removed = unsafe {
            let hole = self.slot_ptr_mut(chunk, row);
            let removed = ptr::read(hole.cast::<MaybeUninit<T>>());
            if !is_last {
                // Borrowing the hole's own chunk again would invalidate `hole`.
                let last = if chunk == last_chunk {
                    hole.sub(row).add(last_row).cast_const()
                } else {
                    self.slot_ptr(last_chunk, last_row)
                };
                ptr::copy_nonoverlapping(last, hole, 1);
            }
            removed
        };
        self.length -= 1;
        let detached = self.detach_unused_chunks();
        self.retire(detached);
        Ok((removed, moved_from))
    }

    /// Removes the element at `(chunk, row)` by swap-remove and drops it.
    ///
    /// Returns the position of the element moved into the hole, if any.
    ///
    /// # Errors
    /// [`AttributeError::Position`] if `(chunk, row)` is not initialised.
    pub fn swap_remove(
        &mut self,
        chunk: ChunkID,
        row: RowID,
    ) -> Result<Option<(ChunkID, RowID)>, AttributeError> {
        let (removed, moved_from) = self.swap_remove_raw(chunk, row)?;
        // SAFETY: `swap_remove_raw` hands over an initialised value; the
        // attribute is already consistent, so a panicking drop leaks nothing
        // twice.
        drop(unsafe { removed.assume_init() });
        Ok(moved_from)
    }

    /// Removes the element at `(chunk, row)` by swap-remove and keeps it until
    /// [`drop_held`](Self::drop_held), so a caller can make several columns
    /// and the metadata consistent before any drop glue runs.
    ///
    /// Returns the position of the element moved into the hole, if any.
    ///
    /// # Errors
    /// [`AttributeError::Position`] if `(chunk, row)` is not initialised.
    pub(crate) fn swap_remove_held(
        &mut self,
        chunk: ChunkID,
        row: RowID,
    ) -> Result<Option<(ChunkID, RowID)>, AttributeError> {
        let (removed, moved_from) = self.swap_remove_raw(chunk, row)?;
        if std::mem::needs_drop::<T>() {
            // SAFETY: as in `swap_remove`.
            self.held.push(unsafe { removed.assume_init() });
        }
        Ok(moved_from)
    }

    /// Drops the values kept by [`swap_remove_held`](Self::swap_remove_held).
    ///
    /// A small buffer is kept for reuse, so removing rows one at a time does
    /// not allocate per row.
    pub(crate) fn drop_held(&mut self) {
        if self.held.is_empty() {
            return;
        }
        let mut held = std::mem::take(&mut self.held);
        held.clear();
        if held.capacity() <= FIRST_CHUNK_ROWS {
            self.held = held;
        }
    }

    /// Removes a value with swap-remove and returns ownership of it.
    pub(crate) fn take_swap_remove(
        &mut self,
        chunk: ChunkID,
        row: RowID,
    ) -> Result<(T, Option<(ChunkID, RowID)>), AttributeError> {
        let (removed, moved_from) = self.swap_remove_raw(chunk, row)?;
        // SAFETY: as in `swap_remove`.
        Ok((unsafe { removed.assume_init() }, moved_from))
    }

    /// Swap-removes `(chunk, row)` without dropping the removed value.
    ///
    /// # Safety
    /// The removed value's bytes must already be owned elsewhere (copied out
    /// by [`extend_from_rows`](Self::extend_from_rows)); otherwise it leaks.
    pub(crate) unsafe fn swap_remove_forgotten(
        &mut self,
        chunk: ChunkID,
        row: RowID,
    ) -> Result<Option<(ChunkID, RowID)>, AttributeError> {
        self.swap_remove_raw(chunk, row)
            .map(|(_forgotten, moved_from)| moved_from)
    }

    /// Restores a value removed by [`take_swap_remove`](Self::take_swap_remove).
    pub(crate) fn restore_swap_removed(
        &mut self,
        chunk: ChunkID,
        row: RowID,
        value: T,
        moved_from: Option<(ChunkID, RowID)>,
    ) -> Result<(), AttributeError> {
        match moved_from {
            Some(expected_append) => {
                if self.next_push_position()? != expected_append || !self.valid_position(chunk, row)
                {
                    return Err(AttributeError::InternalInvariant(
                        AttributeInvariantViolation::LengthMismatch,
                    ));
                }
                // SAFETY: `(chunk, row)` is initialised; the displaced value
                // moves back to the tail and `value` takes its slot.
                let displaced =
                    unsafe { ptr::replace(self.slot_ptr_mut(chunk as usize, row as usize), value) };
                // SAFETY: the append position was validated above.
                unsafe { self.push_unchecked(displaced) };
                Ok(())
            }
            None => {
                if self.next_push_position()? != (chunk, row) {
                    return Err(AttributeError::InternalInvariant(
                        AttributeInvariantViolation::LengthMismatch,
                    ));
                }
                // SAFETY: the append position was validated above.
                unsafe { self.push_unchecked(value) };
                Ok(())
            }
        }
    }

    /// Pops and returns the last value, verifying its position first.
    pub(crate) fn pop_last_at(&mut self, expected: (ChunkID, RowID)) -> Result<T, AttributeError> {
        if self.length == 0 {
            return Err(AttributeError::InternalInvariant(
                AttributeInvariantViolation::SwapRemoveOnEmpty,
            ));
        }
        let (chunk, row) = split_index(self.length - 1);
        if position_ids(chunk, row)? != expected {
            return Err(AttributeError::InternalInvariant(
                AttributeInvariantViolation::LengthMismatch,
            ));
        }
        self.take_swap_remove(expected.0, expected.1)
            .map(|(value, _)| value)
    }

    /// Moves the value at `(source_chunk, source_row)` from `source` onto the
    /// end of this attribute, swap-removing it from `source`.
    ///
    /// Returns the destination position and the source position of the row
    /// moved into the hole, if any.
    ///
    /// # Errors
    /// [`AttributeError::Position`] for an invalid source position and
    /// [`AttributeError::IndexOverflow`] if the destination is full. Both are
    /// checked before anything moves, so on error neither attribute changes.
    pub fn push_from(
        &mut self,
        source: &mut Attribute<T>,
        source_chunk: ChunkID,
        source_row: RowID,
    ) -> Result<PushFromOutcome, AttributeError> {
        let destination = self.next_push_position()?;
        let (value, moved_from) = source.swap_remove_raw(source_chunk, source_row)?;
        // SAFETY: `value` is initialised and owned; the append position was
        // validated above.
        unsafe { self.push_unchecked(value.assume_init()) };
        Ok((destination, moved_from))
    }

    /// Appends every element of the iterator.
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, iterator: I) -> Result<(), AttributeError> {
        for v in iterator {
            self.push(v)?;
        }
        Ok(())
    }

    /// Appends every element of `values` in order with chunk-sized copies.
    ///
    /// Returns `(start, count)`: the length before the append and
    /// `values.len()`.
    ///
    /// # Errors
    /// [`AttributeError::IndexOverflow`] if the result is not addressable;
    /// the attribute is unchanged.
    pub fn extend_from_vec(
        &mut self,
        mut values: Vec<T>,
    ) -> Result<(usize, usize), AttributeError> {
        let count = values.len();
        let start = self.length;
        self.check_addressable(count)?;
        self.chunks.reserve(
            (start + count)
                .div_ceil(CHUNK_CAP)
                .saturating_sub(self.chunks.len()),
        );

        // SAFETY: ownership of the elements transfers to chunk storage below;
        // the vector forgets them first so a panic cannot drop them twice.
        unsafe { values.set_len(0) };
        let source = values.as_ptr();
        let mut copied = 0usize;
        while copied < count {
            self.ensure_writable(count - copied);
            let chunk = self.chunks.len() - 1;
            let row = self.last_chunk_length;
            let run = (self.last_chunk_capacity() - row).min(count - copied);
            // SAFETY: the source range holds initialised elements we own; the
            // destination range is uninitialised capacity of the last chunk.
            unsafe {
                ptr::copy_nonoverlapping(source.add(copied), self.slot_ptr_mut(chunk, row), run);
            }
            self.last_chunk_length += run;
            self.length += run;
            copied += run;
        }
        Ok((start, count))
    }

    /// Bitwise gather-copies `rows` of `source` onto this attribute's tail,
    /// in `rows` order (the copy phase of a batched migration).
    ///
    /// Ownership does not transfer: afterwards the caller must either remove
    /// every copied source row with
    /// [`swap_remove_forgotten`](Self::swap_remove_forgotten) (commit) or
    /// discard the copies with [`truncate_forgotten`](Self::truncate_forgotten)
    /// (rollback).
    ///
    /// # Safety
    /// `rows` must be unique: each source value may be copied at most once,
    /// or the commit would leave two owners.
    ///
    /// # Errors
    /// Positions and addressability are validated before any mutation.
    pub(crate) unsafe fn extend_from_rows(
        &mut self,
        source: &Attribute<T>,
        rows: &[(ChunkID, RowID)],
    ) -> Result<(usize, usize), AttributeError> {
        debug_assert!(
            {
                let mut sorted = rows.to_vec();
                sorted.sort_unstable();
                sorted.windows(2).all(|w| w[0] != w[1])
            },
            "rows must be unique"
        );
        let count = rows.len();
        let start = self.length;
        self.check_addressable(count)?;
        for &(chunk, row) in rows {
            if !source.valid_position(chunk, row) {
                return Err(source.position_error(chunk, row));
            }
        }
        self.chunks.reserve(
            (start + count)
                .div_ceil(CHUNK_CAP)
                .saturating_sub(self.chunks.len()),
        );

        let mut done = 0usize;
        while done < count {
            self.ensure_writable(count - done);
            let chunk = self.chunks.len() - 1;
            let row = self.last_chunk_length;
            let run = (self.last_chunk_capacity() - row).min(count - done);
            // SAFETY: the destination run is uninitialised capacity; every
            // source slot was validated as initialised above.
            unsafe {
                let destination = self.slot_ptr_mut(chunk, row);
                for (k, &(src_chunk, src_row)) in rows[done..done + run].iter().enumerate() {
                    let src = source.slot_ptr(src_chunk as usize, src_row as usize);
                    ptr::copy_nonoverlapping(src, destination.add(k), 1);
                }
            }
            self.last_chunk_length += run;
            self.length += run;
            done += run;
        }
        Ok((start, count))
    }

    /// Moves `values[order[k]]` to the end of the column for each `k`; the
    /// elements `order` does not name stay in `values`.
    ///
    /// `values` must hold exactly `supplied` elements and `order` distinct
    /// indices into it; both are validated before any element moves.
    pub(crate) fn extend_permuted_from_vec(
        &mut self,
        values: &mut Vec<T>,
        supplied: usize,
        order: &[usize],
    ) -> Result<(usize, usize), AttributeError> {
        let count = order.len();
        let start = self.length;
        if values.len() != supplied {
            return Err(AttributeError::InternalInvariant(
                AttributeInvariantViolation::LengthMismatch,
            ));
        }
        self.check_addressable(count)?;
        let mut moved = vec![false; supplied];
        for &index in order {
            if index >= supplied || std::mem::replace(&mut moved[index], true) {
                return Err(AttributeError::InternalInvariant(
                    AttributeInvariantViolation::LengthMismatch,
                ));
            }
        }
        self.chunks.reserve(
            (start + count)
                .div_ceil(CHUNK_CAP)
                .saturating_sub(self.chunks.len()),
        );

        // SAFETY: as in `extend_from_vec`; the indices in `order` are in
        // bounds and distinct, so every named element moves exactly once.
        unsafe { values.set_len(0) };
        let base = values.as_mut_ptr();
        let mut done = 0usize;
        while done < count {
            self.ensure_writable(count - done);
            let chunk = self.chunks.len() - 1;
            let row = self.last_chunk_length;
            let run = (self.last_chunk_capacity() - row).min(count - done);
            unsafe {
                let destination = self.slot_ptr_mut(chunk, row);
                for (k, &index) in order[done..done + run].iter().enumerate() {
                    ptr::copy_nonoverlapping(base.add(index), destination.add(k), 1);
                }
            }
            self.last_chunk_length += run;
            self.length += run;
            done += run;
        }

        // Close the gaps between the elements that did not move.
        let mut kept = 0usize;
        for index in (0..supplied).filter(|&index| !moved[index]) {
            // SAFETY: `index` was initialised and did not move out; `kept` is
            // at most `index`, so it is in bounds and already vacated.
            unsafe { ptr::copy(base.add(index), base.add(kept), 1) };
            kept += 1;
        }
        // SAFETY: exactly the first `kept` elements are initialised.
        unsafe { values.set_len(kept) };
        Ok((start, count))
    }

    /// Resets the length to `new_length` without dropping the abandoned tail
    /// (rollback of [`extend_from_rows`](Self::extend_from_rows), whose
    /// copies are still owned by their source).
    pub(crate) fn truncate_forgotten(&mut self, new_length: usize) -> Result<(), AttributeError> {
        if new_length > self.length {
            return Err(AttributeError::InternalInvariant(
                AttributeInvariantViolation::LengthMismatch,
            ));
        }
        self.length = new_length;
        let detached = self.detach_unused_chunks();
        self.retire(detached);
        Ok(())
    }

    /// Drops every element at index `>= new_length`, keeping the prefix.
    ///
    /// The length shrinks before any element is dropped.
    pub(crate) fn truncate_to(&mut self, new_length: usize) -> Result<(), AttributeError> {
        if new_length > self.length {
            return Err(AttributeError::InternalInvariant(
                AttributeInvariantViolation::LengthMismatch,
            ));
        }
        let old_length = self.length;
        self.length = new_length;
        let mut detached = self.detach_unused_chunks();
        let kept = self.chunks.len();
        for index in new_length..old_length {
            let (chunk, row) = split_index(index);
            let slot = if chunk < kept {
                &mut self.chunks[chunk][row]
            } else {
                &mut detached[chunk - kept][row]
            };
            // SAFETY: `index` was below the old length, so the slot is
            // initialised; it is outside the new length, so nothing else
            // drops it.
            unsafe { slot.assume_init_drop() };
        }
        self.retire(detached);
        Ok(())
    }

    /// Drops every element and frees every chunk.
    pub fn clear(&mut self) {
        let mut chunks = std::mem::take(&mut self.chunks);
        let length = std::mem::replace(&mut self.length, 0);
        self.last_chunk_length = 0;
        self.spare_chunk = None;
        // SAFETY: the attribute no longer refers to these elements, so each
        // is dropped exactly once.
        unsafe { drop_prefix(&mut chunks, length) };
    }
}

impl<T> Default for Attribute<T> {
    fn default() -> Self {
        Self {
            chunks: Vec::new(),
            last_chunk_length: 0,
            length: 0,
            spare_chunk: None,
            held: Vec::new(),
        }
    }
}

impl<T> Drop for Attribute<T> {
    fn drop(&mut self) {
        let length = std::mem::replace(&mut self.length, 0);
        // SAFETY: the first `length` slots are initialised and are dropped
        // exactly once here.
        unsafe { drop_prefix(&mut self.chunks, length) };
    }
}
