//! Runtime borrow tracking for ECS component access.
//!
//! This module implements [`BorrowTracker`], a lock-free spinlock-based
//! structure that enforces Rust's aliasing rules across systems executing
//! in parallel during a single scheduler stage.
//!
//! # Borrow State Model
//!
//! Each component slot is represented by an [`AtomicUsize`] encoding one
//! of three states:
//!
//! | Value | Meaning                                      |
//! |-------|----------------------------------------------|
//! | `0`   | Unlocked - no active borrows                 |
//! | `1`   | Write-locked - one exclusive writer          |
//! | `>= 2` | Read-locked - `state - 1` concurrent readers |
//!
//! This encoding ensures that the transient value `1` is never produced
//! during read-lock transitions, keeping write-lock detection unambiguous.
//!
//! # Contention Handling
//!
//! Only a conflicting borrow (a writer while reading, anything while
//! writing) counts toward the [`spin_limit`](BorrowTracker::with_spin_limit);
//! retries caused by other readers updating the count never fail. With the
//! default limit of `0` a conflict fails at once with
//! [`ExecutionError::BorrowConflict`]; with a larger limit acquisition spins
//! with [`std::hint::spin_loop`], yielding every 1 024 iterations.
//!
//! # Lifetime
//!
//! Borrows are released by their [`BorrowGuard`](super::BorrowGuard) when it
//! drops, so the tracker needs no reset between stages.

use crate::engine::error::{AccessKind, ExecutionError};
use crate::engine::types::{ComponentID, COMPONENT_CAP};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Default number of conflicting spins before `acquire_read` or
/// `acquire_write` returns `Err(ExecutionError::BorrowConflict)`.
///
/// `0`: declared access keeps conflicting systems apart, so a conflict is a
/// caller bug and is reported immediately instead of after a timing-dependent
/// wait.
pub const DEFAULT_SPIN_LIMIT: u32 = 0;

/// Tracks runtime read/write borrows for each component type.
///
/// Each component has an associated atomic state encoding whether it is:
/// - Unborrowed (`0`)
/// - Borrowed mutably / write-locked (`1`)
/// - Borrowed immutably by one or more readers (`>= 2`, with `state - 1` readers)
///
/// A configurable `spin_limit` controls how many iterations the acquire
/// methods will attempt before returning an error.
pub struct BorrowTracker {
    /// Per-component atomic borrow state (`COMPONENT_CAP` slots).
    pub(super) states: Box<[AtomicUsize; COMPONENT_CAP]>,

    /// Maximum spin iterations before acquisition fails with
    /// [`ExecutionError::BorrowConflict`].
    spin_limit: u32,
}

impl BorrowTracker {
    /// Creates a new `BorrowTracker` with all components unlocked and the
    /// default spin limit ([`DEFAULT_SPIN_LIMIT`]).
    pub fn new() -> Self {
        Self::with_spin_limit(DEFAULT_SPIN_LIMIT)
    }

    /// Creates a new `BorrowTracker` with a custom spin limit.
    ///
    /// ## Parameters
    ///
    /// - `spin_limit`: Number of conflicting spins before `acquire_read` or
    ///   `acquire_write` returns `Err(ExecutionError::BorrowConflict)`. With
    ///   `0` a conflict fails at once.
    pub fn with_spin_limit(spin_limit: u32) -> Self {
        // Allocate `states` directly on the heap.
        //
        // SAFETY: The layout is valid (non-zero size - COMPONENT_CAP > 0 and
        // AtomicUsize is at least 1 word).  `alloc_zeroed` returns zeroed
        // memory, which is a valid bit pattern for `AtomicUsize` (represents 0,
        // the "unlocked" state).  `Box::from_raw` takes ownership and will
        // deallocate with the matching layout on drop.
        let states: Box<[AtomicUsize; COMPONENT_CAP]> = unsafe {
            let layout = std::alloc::Layout::new::<[AtomicUsize; COMPONENT_CAP]>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut [AtomicUsize; COMPONENT_CAP];
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        };

        Self { states, spin_limit }
    }

    /// Acquires a **shared (read) borrow** for the given component.
    ///
    /// Spins until no writer is present, then atomically increments the
    /// reader count. Returns `Err(ExecutionError::BorrowConflict)` if the
    /// spin limit is exceeded, which typically indicates a scheduling bug
    /// (e.g., two systems with conflicting access placed in the same stage).
    ///
    /// ## Behaviour
    ///
    /// - Spins while the component is write-locked (state == `1`).
    /// - Allows multiple concurrent readers.
    ///
    /// ## State Transitions
    ///
    /// - `0 -> 2` : first reader
    /// - `N -> N+1` : additional reader (where `N >= 2`)
    pub fn acquire_read(&self, component_id: ComponentID) -> Result<(), ExecutionError> {
        let state = &self.states[component_id as usize];
        let mut spins = 0u32;

        loop {
            let current = state.load(Ordering::Acquire);

            // State 1 means write-locked - spin or bail.
            if current == 1 {
                spins += 1;
                if spins > self.spin_limit {
                    return Err(ExecutionError::BorrowConflict {
                        component_id,
                        held: AccessKind::Write,
                        requested: AccessKind::Read,
                    });
                }
                if spins.is_multiple_of(1024) {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
                continue;
            }

            // 0 -> 2 (first reader) or N -> N+1 (additional reader).
            let next = if current == 0 { 2 } else { current + 1 };

            if state
                .compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(());
            }

            // Another reader changed the count; retry without counting it as
            // a conflict.
            std::hint::spin_loop();
        }
    }

    /// Releases a previously acquired **shared (read) borrow**.
    ///
    /// ## Behaviour
    ///
    /// Uses a `compare_exchange` loop to atomically transition:
    /// - `2 -> 0` when this is the last reader (avoids the transient state `1`
    ///   which is indistinguishable from a write lock).
    /// - `N -> N-1` when other readers remain (where `N > 2`).
    ///
    /// ## Errors
    ///
    /// [`ExecutionError::InternalExecutionError`] if no read borrow is held;
    /// the state is left unchanged.
    pub fn release_read(&self, component_id: ComponentID) -> Result<(), ExecutionError> {
        let state = &self.states[component_id as usize];

        loop {
            let current = state.load(Ordering::Acquire);
            if current < 2 {
                return Err(ExecutionError::InternalExecutionError);
            }

            // If exactly one reader (state == 2), go straight to 0 (unlocked).
            // If multiple readers (state > 2), decrement by 1.
            // Both transitions are done atomically via compare_exchange to avoid
            // the race where fetch_sub(1) would produce transient state 1.
            let next = if current == 2 { 0 } else { current - 1 };

            if state
                .compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(());
            }

            // Another reader released concurrently - retry with fresh state.
            std::hint::spin_loop();
        }
    }

    /// Acquires an **exclusive (write) borrow** for the given component.
    ///
    /// Spins until the component is fully unlocked (`0`), then atomically
    /// transitions to write-locked (`1`). Returns
    /// `Err(ExecutionError::BorrowConflict)` if the spin limit is exceeded.
    ///
    /// ## Behaviour
    ///
    /// - Spins while any readers or another writer are present.
    /// - Only one writer may hold the lock at a time.
    ///
    /// ## State Transition
    ///
    /// - `0 -> 1`
    pub fn acquire_write(&self, component_id: ComponentID) -> Result<(), ExecutionError> {
        let state = &self.states[component_id as usize];
        let mut spins = 0u32;

        loop {
            let current = state.load(Ordering::Acquire);

            if current != 0 {
                spins += 1;
                if spins > self.spin_limit {
                    let held = if current == 1 {
                        AccessKind::Write
                    } else {
                        AccessKind::Read
                    };
                    return Err(ExecutionError::BorrowConflict {
                        component_id,
                        held,
                        requested: AccessKind::Write,
                    });
                }
                if spins.is_multiple_of(1024) {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
                continue;
            }

            if state
                .compare_exchange_weak(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(());
            }

            // The state changed between the load and the exchange; reload.
            std::hint::spin_loop();
        }
    }

    /// Releases a previously acquired **exclusive (write) borrow**.
    ///
    /// ## Safety
    ///
    /// This must only be called by the thread that successfully
    /// acquired the write lock.
    pub fn release_write(&self, component_id: ComponentID) {
        let state = &self.states[component_id as usize];
        let previous = state.swap(0, Ordering::AcqRel);
        debug_assert!(
            previous == 1,
            "release_write called with state {} for component {}; expected 1",
            previous,
            component_id
        );
    }
}
