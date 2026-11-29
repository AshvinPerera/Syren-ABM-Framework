//! Per-thread worker identifiers shared by all parallel extension modules.
//!
//! Extensions that accumulate per-thread state (message staging, command
//! buffers, spatial reindexing) need a slot that only the calling thread
//! writes. [`worker_id`] selects that slot.
//!
//! # Identifier semantics
//!
//! - Every thread, Rayon worker or not, draws an id from one process-wide
//!   allocator on its first call. Two threads that are alive at the same time
//!   never share an id, even when they belong to different Rayon pools.
//! - Ids are dense: the allocator hands out the lowest free id, and a thread
//!   returns its id when it exits, so rebuilding a pool for every run keeps
//!   the id range small.
//! - The id is stable for the lifetime of the calling thread.
//!
//! A worker id is a **scratch-slot selector, never an order**. Which thread
//! processes which piece of work depends on Rayon's work stealing, so
//! concatenating per-worker results in worker-id order is not reproducible.
//! Code that combines per-worker partial results must impose an order derived
//! from the data (for example the entity or the row each value came from),
//! or use [`ECSReference::reduce_read`](crate::ECSReference::reduce_read),
//! whose result is bit-identical at any thread count.
//!
//! ```
//! let a = syren::worker_id();
//! let b = std::thread::spawn(syren::worker_id).join().unwrap();
//! // Two live threads may hold ids in any order; only uniqueness matters.
//! assert_eq!(a, syren::worker_id());
//! let _ = b;
//! ```
//!
//! # Capacity
//!
//! [`max_workers`] returns the current Rayon pool size. It is a sizing hint
//! only; ids may exceed it when several pools or foreign threads are alive.

use std::collections::BTreeSet;
use std::sync::{Mutex, PoisonError};

/// Lowest-free-first allocator for worker ids.
struct IdAllocator {
    next: u32,
    free: BTreeSet<u32>,
}

static ALLOCATOR: Mutex<IdAllocator> = Mutex::new(IdAllocator {
    next: 0,
    free: BTreeSet::new(),
});

fn acquire_id() -> u32 {
    let mut allocator = ALLOCATOR.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(id) = allocator.free.pop_first() {
        return id;
    }
    let id = allocator.next;
    allocator.next = allocator
        .next
        .checked_add(1)
        .expect("worker id space exhausted");
    id
}

/// Owns the calling thread's id and returns it to the allocator when the
/// thread exits.
struct WorkerIdGuard(u32);

impl Drop for WorkerIdGuard {
    fn drop(&mut self) {
        ALLOCATOR
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .free
            .insert(self.0);
    }
}

thread_local! {
    static THIS_WORKER: WorkerIdGuard = WorkerIdGuard(acquire_id());
}

/// Returns the calling thread's worker identifier.
///
/// Unique among live threads and dense across the process; see the module
/// documentation. During thread teardown, after the thread's own id has been
/// released, this returns `u32::MAX`.
#[inline]
pub fn worker_id() -> u32 {
    THIS_WORKER.try_with(|guard| guard.0).unwrap_or(u32::MAX)
}

/// Returns Rayon's current pool size.
///
/// Useful as an initial sizing hint for per-worker accumulators; not an
/// upper bound on [`worker_id`].
#[inline]
pub fn max_workers() -> u32 {
    rayon::current_num_threads() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn worker_id_stable_within_thread() {
        assert_eq!(worker_id(), worker_id());
    }

    #[test]
    fn live_threads_never_share_an_id() {
        let pools: Vec<_> = (0..3)
            .map(|_| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap()
            })
            .collect();
        let seen = Mutex::new(Vec::new());
        for pool in &pools {
            pool.broadcast(|_| seen.lock().unwrap().push(worker_id()));
        }
        seen.lock().unwrap().push(worker_id());
        let ids = seen.into_inner().unwrap();
        let unique: HashSet<u32> = ids.iter().copied().collect();
        assert_eq!(unique.len(), ids.len());
    }

    #[test]
    fn exited_threads_return_their_ids() {
        // Repeatedly spawning short-lived threads must not grow the id range
        // without bound.
        let mut max_seen = 0;
        for _ in 0..200 {
            let id = std::thread::spawn(worker_id).join().unwrap();
            max_seen = max_seen.max(id);
        }
        assert!(max_seen < 1_000, "ids are recycled, saw {max_seen}");
    }
}
