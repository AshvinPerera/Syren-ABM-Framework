//! Per-worker staging buffers for parallel accumulation.
//!
//! Extension modules that collect items from inside parallel `for_each`
//! bodies (space reindexing, network mutation deltas, deferred commands,
//! message staging) need a place to write without locks. [`WorkerSlots`]
//! gives every live thread its own cache-line-aligned slot, selected by
//! [`worker_id`](crate::engine::workers::worker_id), which is unique among
//! live threads across every Rayon pool. Slots are allocated lazily in
//! segments the first time an id is seen and are never moved or freed until
//! the structure is dropped, so a push never depends on how many threads
//! existed when the structure was built.
//!
//! The access discipline is the same everywhere: while systems run, a thread
//! writes only its own slot; draining takes `&mut self`, which excludes every
//! writer.
//!
//! Which worker stages which item depends on Rayon's work stealing, so the
//! slot order of a drain is not reproducible. Consumers that need
//! run-to-run stable output impose an order after draining (the space index
//! sorts each cell's occupants by entity id, the network store sorts its
//! deltas, commands and messages are ordered by their logical position).

use std::cell::UnsafeCell;
use std::sync::OnceLock;

use crate::engine::workers::worker_id;

/// Worker ids per lazily allocated segment.
const SEGMENT_SLOTS: usize = 64;
/// Number of segments; `SEGMENT_SLOTS * SEGMENTS` live threads are supported.
const SEGMENTS: usize = 256;

/// One worker's slot, padded to its own pair of cache lines so pushes from
/// different threads never share a line.
#[repr(align(128))]
struct Slot<S>(UnsafeCell<S>);

/// One lazily allocated run of `SEGMENT_SLOTS` slots.
type Segment<S> = OnceLock<Box<[Slot<S>]>>;

/// Lazily grown, append-only table of per-worker slots.
pub(crate) struct WorkerSlots<S> {
    segments: Box<[Segment<S>]>,
}

// SAFETY: each slot is written only by the thread whose live worker id
// selects it (ids are unique among live threads), and every whole-table
// access takes `&mut self`.
unsafe impl<S: Send> Send for WorkerSlots<S> {}
unsafe impl<S: Send> Sync for WorkerSlots<S> {}

impl<S: Default> Default for WorkerSlots<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Default> WorkerSlots<S> {
    /// Creates an empty table; no slot is allocated yet.
    pub(crate) fn new() -> Self {
        Self {
            segments: (0..SEGMENTS).map(|_| OnceLock::new()).collect(),
        }
    }

    /// Returns a pointer to the calling thread's slot, allocating its segment
    /// on first use.
    ///
    /// The pointer stays valid until `self` is dropped. Dereferencing it
    /// mutably is sound only on the calling thread, only while no `&mut self`
    /// method runs, and only without overlapping another live reference to
    /// the same slot (callers never re-enter while holding one).
    ///
    /// # Panics
    /// Panics if more than `SEGMENT_SLOTS * SEGMENTS` threads are alive.
    #[inline]
    pub(crate) fn local_ptr(&self) -> *mut S {
        let id = worker_id() as usize;
        let (segment, index) = (id / SEGMENT_SLOTS, id % SEGMENT_SLOTS);
        let segment = self
            .segments
            .get(segment)
            .unwrap_or_else(|| panic!("worker id {id} exceeds the per-worker slot table"))
            .get_or_init(|| {
                (0..SEGMENT_SLOTS)
                    .map(|_| Slot(UnsafeCell::new(S::default())))
                    .collect()
            });
        segment[index].0.get()
    }

    /// Runs `f` on the calling thread's slot.
    ///
    /// `f` must not access this table again.
    #[inline]
    pub(crate) fn with_local<R>(&self, f: impl FnOnce(&mut S) -> R) -> R {
        // SAFETY: the slot belongs to the calling thread (unique live worker
        // id), `&self` excludes the `&mut self` drain methods, and `f` does
        // not re-enter, so this is the only reference to the slot.
        f(unsafe { &mut *self.local_ptr() })
    }

    /// Returns pointers to every allocated slot, in worker-id order.
    ///
    /// Dereferencing them is sound only while the caller excludes every
    /// writer by other means (for example an exclusive phase lock that every
    /// writer's access is nested inside).
    pub(crate) fn all_ptrs(&self) -> impl Iterator<Item = *mut S> + '_ {
        self.segments
            .iter()
            .filter_map(|segment| segment.get())
            .flat_map(|segment| segment.iter().map(|slot| slot.0.get()))
    }

    /// Visits every allocated slot, in worker-id order.
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut S> {
        self.segments
            .iter_mut()
            .filter_map(|segment| segment.get_mut())
            .flat_map(|segment| segment.iter_mut().map(|slot| slot.0.get_mut()))
    }
}

/// Lock-free per-worker staging for values produced inside parallel stages.
pub struct WorkerStage<T> {
    slots: WorkerSlots<Vec<T>>,
}

impl<T: Send> Default for WorkerStage<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send> WorkerStage<T> {
    /// Creates an empty stage. Slots are allocated on first use by each
    /// thread.
    pub fn new() -> Self {
        Self {
            slots: WorkerSlots::new(),
        }
    }

    /// Appends `value` to the calling thread's slot.
    #[inline]
    pub fn push(&self, value: T) {
        self.slots.with_local(|items| items.push(value));
    }

    /// Moves every staged item into `out`, in worker-id slot order.
    pub fn drain_into(&mut self, out: &mut Vec<T>) {
        for items in self.slots.iter_mut() {
            out.append(items);
        }
    }

    /// The staged items of every thread, in worker-id slot order.
    #[cfg(feature = "environment")]
    pub(crate) fn slots_mut(&mut self) -> impl Iterator<Item = &mut Vec<T>> {
        self.slots.iter_mut()
    }

    /// Discards every staged item without deallocating slot capacity.
    pub fn clear(&mut self) {
        for items in self.slots.iter_mut() {
            items.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_pushes_all_arrive() {
        let stage = WorkerStage::<usize>::new();
        rayon::scope(|s| {
            for task in 0..64usize {
                let stage = &stage;
                s.spawn(move |_| {
                    for i in 0..100 {
                        stage.push(task * 100 + i);
                    }
                });
            }
        });

        let mut stage = stage;
        let mut out = Vec::new();
        stage.drain_into(&mut out);
        out.sort_unstable();
        assert_eq!(out, (0..6_400).collect::<Vec<_>>());

        let mut again = Vec::new();
        stage.drain_into(&mut again);
        assert!(again.is_empty());
    }

    #[test]
    fn foreign_threads_get_their_own_slots() {
        let stage = WorkerStage::<usize>::new();
        std::thread::scope(|scope| {
            for t in 0..8 {
                let stage = &stage;
                scope.spawn(move || {
                    for i in 0..1_000 {
                        stage.push(t * 1_000 + i);
                    }
                });
            }
        });
        let mut stage = stage;
        let mut out = Vec::new();
        stage.drain_into(&mut out);
        out.sort_unstable();
        assert_eq!(out, (0..8_000).collect::<Vec<_>>());
    }

    #[test]
    fn slots_are_cache_line_aligned() {
        assert_eq!(std::mem::align_of::<Slot<Vec<u8>>>(), 128);
    }
}
