//! RAII phase guards for the ECS read/write phase lock.
//!
//! These token types prove at compile time that the caller holds the
//! appropriate phase lock before accessing `ECSData`.
//!
//! The read phase is re-entrant per thread: a thread that already holds the
//! read phase of a world (for example inside a query closure that runs on
//! the query's own thread) reuses it instead of locking again. Writers never
//! wait for readers - they fail with
//! `StructuralMutationDuringIteration` instead - so a nested read can never
//! deadlock behind a queued writer.

use std::cell::Cell;
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

thread_local! {
    /// `(world address, depth)` of the read phase held by this thread.
    static READ_DEPTH: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// RAII guard representing the ECS read phase.
/// Holding this guard guarantees that no exclusive (structural) access exists.
pub struct PhaseRead<'a> {
    _guard: Option<RwLockReadGuard<'a, ()>>,
    world: usize,
}

impl<'a> PhaseRead<'a> {
    /// Returns a nested token if this thread already holds `world`'s read
    /// phase.
    pub(super) fn nested(world: usize) -> Option<Self> {
        READ_DEPTH.with(|depth| {
            let (held, n) = depth.get();
            (held == world && n > 0).then(|| {
                depth.set((held, n + 1));
                Self {
                    _guard: None,
                    world,
                }
            })
        })
    }

    /// Wraps a freshly acquired read guard and records it for this thread.
    pub(super) fn outer(guard: RwLockReadGuard<'a, ()>, world: usize) -> Self {
        READ_DEPTH.with(|depth| {
            let (held, n) = depth.get();
            if n == 0 || held == world {
                depth.set((world, n + 1));
                Self {
                    _guard: Some(guard),
                    world,
                }
            } else {
                // Another world's phase is held on this thread; this guard is
                // simply not tracked.
                Self {
                    _guard: Some(guard),
                    world: 0,
                }
            }
        })
    }
}

impl Drop for PhaseRead<'_> {
    fn drop(&mut self) {
        if self.world != 0 {
            READ_DEPTH.with(|depth| {
                let (held, n) = depth.get();
                if held == self.world && n > 0 {
                    depth.set(if n == 1 { (0, 0) } else { (held, n - 1) });
                }
            });
        }
    }
}

/// Marks the calling thread as running inside the read phase of `world` while
/// it executes a block of one of that world's queries; restores the thread's
/// previous state on drop.
///
/// The query that owns the block holds the phase for at least the block's
/// whole execution, so nested reads and command staging on this thread need
/// no lock of their own.
pub(super) struct BlockPhase {
    previous: (usize, usize),
}

impl BlockPhase {
    #[inline]
    pub(super) fn enter(world: usize) -> Self {
        Self {
            previous: READ_DEPTH.with(|depth| depth.replace((world, 1))),
        }
    }
}

impl Drop for BlockPhase {
    #[inline]
    fn drop(&mut self) {
        READ_DEPTH.with(|depth| depth.set(self.previous));
    }
}

thread_local! {
    /// Address of the world whose exclusive phase this thread holds.
    static WRITE_HELD: Cell<usize> = const { Cell::new(0) };
}

/// RAII guard representing the ECS write (exclusive) phase.
/// Holding this guard guarantees no other readers or writers exist.
pub struct PhaseWrite<'a> {
    _guard: RwLockWriteGuard<'a, ()>,
    previous: usize,
}

impl<'a> PhaseWrite<'a> {
    /// Wraps a freshly acquired write guard and records it for this thread.
    pub(super) fn new(guard: RwLockWriteGuard<'a, ()>, world: usize) -> Self {
        let previous = WRITE_HELD.with(|held| held.replace(world));
        Self {
            _guard: guard,
            previous,
        }
    }

    /// Returns `true` if the calling thread holds `world`'s exclusive phase.
    pub(super) fn held_by_current_thread(world: usize) -> bool {
        WRITE_HELD.with(|held| held.get() == world)
    }
}

impl Drop for PhaseWrite<'_> {
    fn drop(&mut self) {
        WRITE_HELD.with(|held| held.set(self.previous));
    }
}
