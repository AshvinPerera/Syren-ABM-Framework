//! Agent activation order for per-system iteration.
//!
//! In Agent-Based Models, the order in which agents (entities) are processed
//! within a system tick can significantly affect emergent behaviour. This module
//! provides [`ActivationOrder`], an enum that controls how a system visits
//! entities during [`ECSReference::for_each`] execution.
//!
//! ## Variants
//!
//! | Variant | Behaviour | Overhead |
//! |---------|-----------|----------|
//! | [`Sequential`](ActivationOrder::Sequential) | Natural archetype/chunk order | Zero |
//! | [`ShuffleChunks`](ActivationOrder::ShuffleChunks) | Chunks shuffled; rows within each chunk remain sequential | One Fisher-Yates pass over chunk list |
//! | [`ShuffleFull`](ActivationOrder::ShuffleFull) | Individual rows shuffled within each chunk | One Fisher-Yates pass per chunk |
//!
//! `Sequential` is the default and incurs no cost. The shuffle variants use
//! a Fisher-Yates pass driven by a `splitmix64` stream keyed on the global
//! seed, the tick, the system id, the archetype id, and the chunk index -
//! deliberately *not* a thread-local RNG. The visit order is therefore
//! different on every tick, and reproducible for a fixed seed (set via
//! [`Scheduler::set_seed`](crate::engine::scheduler::Scheduler::set_seed))
//! regardless of the thread count. The order belongs to the system: queries
//! the system issues from threads it spawns itself use it too. Model code
//! that needs per-agent randomness should use [`DetRng`](crate::DetRng) for
//! the same reason.
//!
//! ## Integration with the scheduler
//!
//! Activation orders are stored in the [`Scheduler`] and applied at iteration
//! time inside the `for_each` dispatch path. They are per-system, not global:
//! different systems in the same tick may use different activation orders.
//!
//! The scheduler exposes:
//! - [`Scheduler::set_activation_order`](crate::engine::scheduler::Scheduler::set_activation_order)
//! - [`Scheduler::activation_order`](crate::engine::scheduler::Scheduler::activation_order)

use crate::engine::systems::AccessSets;

/// Controls the order in which entities are visited by a system's iteration.
///
/// See the module-level documentation for a comparison of variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ActivationOrder {
    /// Entities are processed in natural archetype/chunk storage order.
    ///
    /// This is the default. It incurs zero overhead and produces the same
    /// ordering across all ticks for a given world state.
    #[default]
    Sequential,

    /// Chunks are shuffled, but rows within each chunk remain sequential.
    ///
    /// Provides coarse-grained randomisation at low cost. Useful when the
    /// aggregate behaviour is sensitive to which chunk of agents acts first,
    /// but not to the within-chunk ordering.
    ShuffleChunks,

    /// Individual rows within every chunk are shuffled.
    ///
    /// Provides fine-grained randomisation at the cost of one Fisher-Yates
    /// pass per chunk per query. Appropriate when within-chunk ordering
    /// would introduce systematic bias.
    ShuffleFull,
}

/// Deterministic execution context for the system currently running on this
/// thread.
///
/// The scheduler installs this context before calling `System::run`. Code
/// running outside a scheduled system observes the zero-valued default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunContext {
    /// Global simulation seed selected by the model or generated crate.
    pub simulation_seed: u64,
    /// Current model tick.
    pub tick: u64,
    /// Stable identifier of the system currently executing.
    pub system_id: crate::engine::types::SystemID,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ActivationContext {
    pub(crate) order: ActivationOrder,
    pub(crate) seed: u64,
    pub(crate) tick: u64,
    pub(crate) system_id: crate::engine::types::SystemID,
}

impl Default for ActivationContext {
    fn default() -> Self {
        Self {
            order: ActivationOrder::Sequential,
            seed: 0,
            tick: 0,
            system_id: 0,
        }
    }
}

/// Everything a running system's queries need to know about the system,
/// carried in the [`ECSReference`](crate::ECSReference) the system receives
/// so that queries issued from threads the system spawns see it too.
#[derive(Debug)]
pub(crate) struct SystemContext<'s> {
    pub(crate) activation: ActivationContext,
    pub(crate) run: RunContext,
    /// Declared access, when the scheduler enforces it.
    pub(crate) declared: Option<&'s AccessSets>,
    owner: Owner,
    /// World whose scheduler runs the system.
    world: WorldId,
    /// Index of the next query the system issues.
    next_query: std::sync::atomic::AtomicU32,
}

impl<'s> SystemContext<'s> {
    pub(crate) fn new(
        activation: ActivationContext,
        run: RunContext,
        declared: Option<&'s AccessSets>,
        owner: Owner,
        world: WorldId,
    ) -> Self {
        Self {
            activation,
            run,
            declared,
            owner,
            world,
            next_query: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Claims the index of the next query.
    pub(crate) fn next_query(&self) -> u32 {
        self.next_query
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// Identifies this run of the system among all running systems.
    #[inline]
    pub(crate) fn owner(&self) -> Owner {
        self.owner
    }

    /// Position of the system's code between queries: after every query it
    /// has issued so far.
    #[inline]
    pub(crate) fn body_position(&self) -> ThreadPosition {
        ThreadPosition {
            key: OrderKey::system_body(self.run.system_id, self.peek_query()),
            owner: self.owner(),
            world: self.world,
        }
    }

    /// Whether the system declared access of `kind` to the environment key
    /// with channel `key`.
    #[cfg(feature = "environment")]
    #[inline]
    pub(crate) fn allows_env(&self, key: crate::ChannelID, kind: crate::AccessKind) -> bool {
        self.declared.is_none_or(|access| {
            access.env_write.contains(key)
                || (kind == crate::AccessKind::Read && access.env_read.contains(key))
        })
    }

    /// Index the next query will receive.
    fn peek_query(&self) -> u32 {
        self.next_query.load(std::sync::atomic::Ordering::Relaxed)
    }
}

thread_local! {
    static CURRENT_ACTIVATION: std::cell::Cell<ActivationContext> =
        const { std::cell::Cell::new(ActivationContext {
            order: ActivationOrder::Sequential,
            seed: 0,
            tick: 0,
            system_id: 0,
        }) };
    static CURRENT_RUN_CONTEXT: std::cell::Cell<RunContext> =
        const { std::cell::Cell::new(RunContext {
            simulation_seed: 0,
            tick: 0,
            system_id: 0,
        }) };
}

pub(crate) fn current_activation_context() -> ActivationContext {
    CURRENT_ACTIVATION.with(std::cell::Cell::get)
}

/// Puts a thread-local `Cell` back to its previous value on drop.
///
/// Restoring after the closure returns is not enough. Rayon catches a panicking
/// task, propagates it to the caller, and returns the *worker* to the pool, so
/// a system that panics would otherwise leave its context installed for
/// whatever that worker runs next - and `RunContext`'s contract is that code
/// outside a scheduled system observes the zero-valued default. Unwinding
/// through the guard restores it.
struct RestoreOnDrop<'a, T: Copy + 'static> {
    cell: &'a std::cell::Cell<T>,
    previous: T,
}

impl<'a, T: Copy + 'static> RestoreOnDrop<'a, T> {
    /// Installs `context` and captures what it replaced.
    fn install(cell: &'a std::cell::Cell<T>, context: T) -> Self {
        let previous = cell.replace(context);
        Self { cell, previous }
    }
}

impl<T: Copy + 'static> Drop for RestoreOnDrop<'_, T> {
    fn drop(&mut self) {
        self.cell.set(self.previous);
    }
}

pub(crate) fn with_activation_context<R>(context: ActivationContext, f: impl FnOnce() -> R) -> R {
    CURRENT_ACTIVATION.with(|cell| {
        let _restore = RestoreOnDrop::install(cell, context);
        f()
    })
}

/// Logical position of the code running on a thread, used to order deferred
/// commands and messages independently of thread scheduling.
///
/// `key` holds, most significant first, the scope (`0` outside any system,
/// system id + 1 inside one; 17 bits), the index of the query within that
/// scope (23 bits), and a slot (24 bits). Slot `0` is the code between
/// queries; slot `ordinal + 1` is the work block with that global ordinal.
///
/// `sub` refines a position inside a block when the block's closure issues
/// queries itself: the index of the nested query (32 bits) and its own slot
/// (32 bits), with the same meaning as in `key`.
///
/// Positions compare in program order, so sorting items by position orders
/// them by scope, query and data block; items sharing a position keep the
/// program order of the one thread that produced them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct OrderKey {
    key: u64,
    sub: u64,
}

const SLOT_BITS: u32 = 24;
const QUERY_BITS: u32 = 23;
const SLOT_MASK: u64 = (1 << SLOT_BITS) - 1;
const QUERY_MASK: u64 = (1 << QUERY_BITS) - 1;

impl OrderKey {
    #[inline]
    fn new(scope: Scope, query: u64, slot: u64) -> Self {
        Self {
            key: scope.0 << (SLOT_BITS + QUERY_BITS)
                | query.min(QUERY_MASK) << SLOT_BITS
                | slot.min(SLOT_MASK),
            sub: 0,
        }
    }

    /// Position of a system's body before it issues `query`.
    #[inline]
    pub(crate) fn system_body(system_id: crate::engine::types::SystemID, query: u32) -> Self {
        Self::new(Scope::system(system_id), u64::from(query), 0)
    }

    /// The system or other code this position belongs to.
    #[inline]
    pub(crate) fn scope(self) -> Scope {
        Scope(self.key >> (SLOT_BITS + QUERY_BITS))
    }

    /// Whether this position is outside every system and query block.
    #[inline]
    fn is_outside(self) -> bool {
        self.scope() == Scope::OUTSIDE && !self.in_block()
    }

    /// Whether this position is inside a query block.
    #[inline]
    pub(crate) fn in_block(self) -> bool {
        self.key & SLOT_MASK != 0
    }

    /// Whether this position is inside a block of a nested query.
    #[inline]
    pub(crate) fn in_nested_block(self) -> bool {
        self.sub & u64::from(u32::MAX) != 0
    }

    /// Position of block `ordinal` of a query issued here. Inside a block
    /// the query is nested and refines the outer block's position.
    #[inline]
    pub(crate) fn block(self, ordinal: usize) -> Self {
        let slot = ordinal as u64 + 1;
        if self.in_block() {
            Self {
                key: self.key,
                sub: self.sub | slot.min(u64::from(u32::MAX)),
            }
        } else {
            Self {
                key: self.key | slot.min(SLOT_MASK),
                sub: 0,
            }
        }
    }

    /// Position right after a query issued here.
    #[inline]
    pub(crate) fn after_query(self) -> Self {
        if self.in_block() {
            let nested = (self.sub >> 32).saturating_add(1).min(u64::from(u32::MAX));
            Self {
                key: self.key,
                sub: nested << 32,
            }
        } else {
            let query = (self.key >> SLOT_BITS) & QUERY_MASK;
            Self::new(self.scope(), query + 1, 0)
        }
    }
}

/// The code a position belongs to: `0` outside any system, system id + 1
/// inside one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Scope(u64);

impl Scope {
    /// Code outside every system.
    pub(crate) const OUTSIDE: Self = Self(0);

    /// The system `system_id`.
    #[inline]
    pub(crate) fn system(system_id: crate::engine::types::SystemID) -> Self {
        Self(u64::from(system_id) + 1)
    }
}

/// Identity of one run of one system, distinct from every other system
/// run in any world of the process; the default is no system.
///
/// A thread waiting inside one system can execute a task another system
/// spawned. Comparing owners tells whether the thread's position belongs to
/// the system that issued the task, also when several worlds run systems with
/// the same id.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Owner(u64);

/// Consecutive [`Owner`]s.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OwnerRange {
    first: u64,
    len: u64,
}

impl OwnerRange {
    /// Reserves `len` unused owners.
    pub(crate) fn reserve(len: usize) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let len = len as u64;
        Self {
            first: NEXT.fetch_add(len, std::sync::atomic::Ordering::Relaxed),
            len,
        }
    }

    /// The range holding `owner` alone.
    pub(crate) fn single(owner: Owner) -> Self {
        Self {
            first: owner.0,
            len: 1,
        }
    }

    /// The `index`-th owner of the range.
    pub(crate) fn get(self, index: usize) -> Owner {
        debug_assert!((index as u64) < self.len);
        Owner(self.first + index as u64)
    }

    /// Whether the range holds `owner`.
    #[inline]
    pub(crate) fn contains(self, owner: Owner) -> bool {
        owner.0.wrapping_sub(self.first) < self.len
    }
}

/// Identity of one ECS world of the process; the default is no world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorldId(u64);

impl WorldId {
    /// Returns an id that no other world has.
    pub(crate) fn unique() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
}

/// Where a thread is executing: its position, the system run it is in, and the
/// world whose scheduler runs that system.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ThreadPosition {
    pub(crate) key: OrderKey,
    pub(crate) owner: Owner,
    pub(crate) world: WorldId,
}

thread_local! {
    static CURRENT_POSITION: std::cell::Cell<ThreadPosition> =
        const { std::cell::Cell::new(ThreadPosition {
            key: OrderKey { key: 0, sub: 0 },
            owner: Owner(0),
            world: WorldId(0),
        }) };
}

/// Returns the calling thread's [`ThreadPosition`].
#[inline]
pub(crate) fn current_position() -> ThreadPosition {
    CURRENT_POSITION.with(std::cell::Cell::get)
}

/// Returns the calling thread's current [`OrderKey`].
#[inline]
pub(crate) fn current_order_key() -> OrderKey {
    current_position().key
}

/// Moves the calling thread to `key` within its current owner.
#[inline]
pub(crate) fn set_order_key(key: OrderKey) {
    CURRENT_POSITION.with(|cell| {
        cell.set(ThreadPosition { key, ..cell.get() });
    });
}

/// Restarts the position of code running outside every system; called once
/// its staged commands have been collected.
pub(crate) fn reset_outside_position() {
    if current_order_key().is_outside() {
        set_order_key(OrderKey::default());
    }
}

/// Runs `f` with `position` installed as the calling thread's position,
/// restoring the previous one afterwards (also on unwind).
#[inline]
pub(crate) fn with_position<R>(position: ThreadPosition, f: impl FnOnce() -> R) -> R {
    CURRENT_POSITION.with(|cell| {
        let _restore = RestoreOnDrop::install(cell, position);
        f()
    })
}

pub(crate) fn current_run_context() -> RunContext {
    CURRENT_RUN_CONTEXT.with(std::cell::Cell::get)
}

pub(crate) fn with_run_context<R>(context: RunContext, f: impl FnOnce() -> R) -> R {
    CURRENT_RUN_CONTEXT.with(|cell| {
        let _restore = RestoreOnDrop::install(cell, context);
        f()
    })
}

/// Runs `f` as code outside every system: the thread's run context, activation
/// context and position are the defaults while `f` runs, and are restored
/// afterwards (also on unwind).
///
/// A thread that waits inside one world's system can be given a task that
/// drives another world.
#[cfg(feature = "agents")]
pub(crate) fn with_outside_context<R>(f: impl FnOnce() -> R) -> R {
    with_run_context(RunContext::default(), || {
        with_activation_context(ActivationContext::default(), || {
            with_position(ThreadPosition::default(), f)
        })
    })
}

#[cfg(test)]
mod context_tests {
    use super::*;

    /// A panicking system must not leave its context behind on the worker.
    #[test]
    fn unwinding_restores_the_previous_run_context() {
        let outer = RunContext {
            simulation_seed: 7,
            tick: 3,
            system_id: 11,
        };
        with_run_context(outer, || {
            let inner = RunContext {
                simulation_seed: 99,
                tick: 99,
                system_id: 99,
            };
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_run_context(inner, || panic!("system blew up"));
            }));
            assert!(panicked.is_err());
            assert_eq!(current_run_context(), outer);
        });
        assert_eq!(current_run_context(), RunContext::default());
    }

    #[test]
    fn unwinding_restores_the_previous_activation_context() {
        let outer = ActivationContext {
            order: ActivationOrder::ShuffleFull,
            seed: 5,
            tick: 1,
            system_id: 2,
        };
        with_activation_context(outer, || {
            let inner = ActivationContext {
                order: ActivationOrder::ShuffleChunks,
                seed: 42,
                tick: 2,
                system_id: 8,
            };
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_activation_context(inner, || panic!("system blew up"));
            }));
            assert!(panicked.is_err());
            assert_eq!(current_activation_context(), outer);
        });
        assert_eq!(current_activation_context(), ActivationContext::default());
    }
}
