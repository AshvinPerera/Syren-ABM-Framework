//! Non-owning handle granting shared or exclusive access to ECS state.
//!
//! [`ECSReference`] is a lightweight, copyable handle into a live [`ECSManager`].
//! It is the primary interface through which systems read and mutate ECS data.
//! The handle a scheduled system receives also carries that system's context
//! (run context, activation order, declared access), so queries issued from
//! threads the system spawns behave exactly like queries issued from the
//! system body.
//!
//! # Boundary Resource Access
//!
//! [`ECSReference::boundary`] provides typed access to boundary resources
//! registered on the `ECSManager`. The method clones the target resource slot
//! while briefly holding the boundary registry mutex, then drops that mutex
//! before returning a [`crate::BoundaryHandle`]. The handle holds a per-resource read
//! guard, so systems using different boundary resources do not contend on the
//! registry mutex; lifecycle hooks wait for readers of their own resource to
//! drop.
//!
//! # Access modes
//!
//! | Method family             | Phase   | Borrows        | Structural mutation |
//! |---------------------------|---------|----------------|---------------------|
//! | `for_each_*` / `for_each` | Read    | Read + Write   | Forbidden           |
//! | `reduce_*`                | Read    | Read only      | Forbidden           |
//! | `defer`                   | None    | None           | Queued              |
//! | `with_exclusive`          | Write   | Bypassed       | Immediate           |
//! | `boundary`                | None    | None           | None (interior mut) |
//!
//! # Declared access
//!
//! Inside a scheduled system, every query and every
//! [`read_entity_component`](ECSReference::read_entity_component) is checked
//! against the system's declared [`AccessSets`](crate::AccessSets): a write
//! must be declared as a write, a read as a read or a write. An undeclared
//! access returns [`ExecutionError::UndeclaredAccess`] before anything is
//! locked.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use parking_lot::ArcRwLockReadGuard;
use parking_lot::RawRwLock;

use crate::engine::activation::{
    current_activation_context, current_position, current_run_context, set_order_key,
    ActivationOrder, OrderKey, Owner, RunContext, Scope, SystemContext, ThreadPosition, WorldId,
};
use crate::engine::borrow::BorrowGuard;
use crate::engine::boundary::{BoundaryHandleId, BoundaryResource};
use crate::engine::commands::{Command, CommandEvents};
use crate::engine::error::{AccessKind, ECSError, ECSResult, ExecutionError, InternalViolation};
use crate::engine::query::{BuiltQuery, QueryBuilder};
use crate::engine::storage::cast_slice;
use crate::engine::types::{BoundaryID, ChannelID};

#[cfg(feature = "gpu")]
use crate::engine::types::GPUResourceID;
#[cfg(feature = "gpu")]
use crate::gpu::GPUResource;
use crate::{ComponentID, Entity};

use super::command_stage::{CommandKey, StageRun};
use super::data::ECSData;
use super::ecs_manager::{CommandDrainError, ECSManager};
use super::iteration::IterationScope;
use super::query_executor::{BlockRows, QueryContext};
use super::query_param::{EntityQueryParam, QueryParam, Read, Write};

/// A non-owning handle granting access to ECS data.
///
/// `ECSReference` allows systems to read or mutate ECS state while the
/// `ECSManager` remains shared across threads.
#[derive(Copy, Clone)]
pub struct ECSReference<'a> {
    pub(super) manager: &'a ECSManager,
    pub(super) context: Option<&'a SystemContext<'a>>,
}

impl<'a> ECSReference<'a> {
    /// Returns a handle that carries `context` for the queries it issues.
    #[inline]
    pub(crate) fn with_context<'b>(self, context: &'b SystemContext<'b>) -> ECSReference<'b>
    where
        'a: 'b,
    {
        ECSReference {
            manager: self.manager,
            context: Some(context),
        }
    }

    #[inline]
    #[allow(clippy::result_large_err)]
    pub(crate) fn apply_deferred_commands_with_events(
        &self,
    ) -> Result<CommandEvents, CommandDrainError> {
        self.manager.apply_deferred_commands_with_events()
    }

    /// Keeps the events of a drain that no model observed.
    pub(crate) fn keep_undelivered(&self, events: &CommandEvents) {
        self.manager.keep_undelivered(events);
    }

    /// Starts a run of a scheduler stage of `systems` systems.
    pub(crate) fn begin_stage_run(&self, systems: usize) -> Arc<StageRun> {
        self.manager.begin_stage_run(systems)
    }

    /// Ends a stage run whose systems have all returned, discarding the
    /// commands they deferred if `discard` is set.
    pub(crate) fn end_stage_run(&self, run: &Arc<StageRun>, discard: bool) {
        self.manager.end_stage_run(run, discard);
    }

    /// Executes a closure with **exclusive access** to the ECS world.
    ///
    /// Component values that GPU systems wrote are copied back first.
    ///
    /// # Errors
    /// [`ExecutionError::StructuralMutationDuringIteration`] if any query or
    /// read phase is active, including one held by the calling thread; the
    /// call never blocks waiting for readers.
    #[inline]
    pub fn with_exclusive<R>(&self, f: impl FnOnce(&mut ECSData) -> ECSResult<R>) -> ECSResult<R> {
        self.with_exclusive_unsynced(|data| {
            #[cfg(feature = "gpu")]
            data.sync_columns(None)?;
            f(data)
        })
    }

    /// [`with_exclusive`](Self::with_exclusive), leaving on the device what is
    /// newer there.
    #[inline]
    pub(crate) fn with_exclusive_unsynced<R>(
        &self,
        f: impl FnOnce(&mut ECSData) -> ECSResult<R>,
    ) -> ECSResult<R> {
        if self.manager.active_iters.load(Ordering::Acquire) != 0 {
            return Err(ECSError::from(
                ExecutionError::StructuralMutationDuringIteration,
            ));
        }
        let _phase = self.manager.try_phase_write()?;
        // SAFETY: We hold the exclusive phase lock.
        let data = unsafe { self.manager.data_mut_unchecked(&_phase) };
        f(data)
    }

    /// Copies the columns that are newer on the device back: those of
    /// `components`, or all of them.
    #[cfg(feature = "gpu")]
    pub(crate) fn sync_columns(&self, components: Option<&crate::Signature>) -> ECSResult<()> {
        let is_pending = {
            let phase = self.manager.phase_read()?;
            // SAFETY: shared phase lock held.
            unsafe { self.manager.data_ref_unchecked(&phase) }.has_pending_columns()
        };
        if !is_pending {
            return Ok(());
        }
        self.with_exclusive_unsynced(|data| data.sync_columns(components))
    }

    /// Gives up what is newer on the device.
    #[cfg(feature = "gpu")]
    pub(crate) fn discard_pending_columns(&self) {
        // While another thread reads the world, the columns stay on the device;
        // the next drain or run copies them back.
        let _ = self.with_exclusive_unsynced(|data| {
            data.discard_pending_columns();
            Ok(())
        });
    }

    /// Position of the calling code, for ordering what it issues.
    ///
    /// The thread's own position counts only in the system that received
    /// this handle: a task the system spawned can run on a thread that is in
    /// no system or inside another one. Outside query blocks, code comes after
    /// every query the system has issued so far, on whichever thread.
    #[inline]
    fn position(&self) -> ThreadPosition {
        let current = current_position();
        match self.context {
            Some(ctx) if current.owner != ctx.owner() => ctx.body_position(),
            Some(ctx) if !current.key.in_block() => ThreadPosition {
                key: current.key.max(ctx.body_position().key),
                ..current
            },
            _ => current,
        }
    }

    /// Enqueues a structural command for deferred execution at the next
    /// boundary.
    ///
    /// Commands are applied in the order of where they were issued: by
    /// system id, then by query within the system's run, then by the data
    /// block that issued them, and within a block in program order. Later
    /// commands win on conflict. The order does not depend on the thread
    /// count.
    ///
    /// Two kinds of code have no position the data defines, so the relative
    /// order of the commands they defer is unspecified; use
    /// [`defer_keyed`](Self::defer_keyed) there:
    /// - tasks and threads the caller spawns (for example a `par_iter` in a
    ///   system body or a query closure);
    /// - queries one system issues concurrently (for example in both arms of
    ///   a `rayon::join`). Queries issued one after another are ordered.
    ///
    /// A command deferred through the handle a system received always
    /// belongs to that system, whichever thread runs the call.
    #[inline]
    pub fn defer(&self, command: Command) -> ECSResult<()> {
        let position = self.position();
        let key = CommandKey::unkeyed(position.key);
        self.manager.stage_command(position.owner, key, command);
        Ok(())
    }

    /// Enqueues a command with a caller-chosen ordering key.
    ///
    /// The keyed commands of one system are applied after all its unkeyed
    /// ones, in ascending `key` order. The order does not depend on the
    /// query, block or thread that issued them, so distinct keys order
    /// commands from spawned tasks and from concurrent queries identically at
    /// any thread count.
    ///
    /// The system is the one that received this handle. Keyed commands
    /// deferred through a handle that carries no system (such as
    /// [`ECSManager::world_ref`]) belong to the code outside systems and are
    /// applied before every system's commands.
    ///
    /// Commands of one system that share a key are ordered by position as in
    /// [`defer`](Self::defer): in program order when one task or one query
    /// block issued them, by query and block for queries issued one after
    /// another, and in an unspecified order between spawned tasks or
    /// concurrent queries.
    #[inline]
    pub fn defer_keyed(&self, key: u64, command: Command) -> ECSResult<()> {
        let (scope, owner) = match self.context {
            Some(ctx) => (Scope::system(ctx.run.system_id), ctx.owner()),
            None => (Scope::OUTSIDE, Owner::default()),
        };
        let key = CommandKey::keyed(scope, key, self.position().key);
        self.manager.stage_command(owner, key, command);
        Ok(())
    }

    /// Begins construction of a component query against this world's registry.
    #[inline]
    pub fn query(&self) -> ECSResult<QueryBuilder> {
        Ok(QueryBuilder::with_registry(self.manager.registry()))
    }

    /// Returns deterministic context for the running system.
    ///
    /// Code running outside the scheduler receives the zero-valued default.
    #[inline]
    pub fn run_context(&self) -> RunContext {
        match self.context {
            Some(ctx) => ctx.run,
            None => current_run_context(),
        }
    }

    /// Identity of this world.
    pub(crate) fn world_id(&self) -> WorldId {
        self.manager.world
    }

    /// Context of the system that received this handle.
    #[cfg(feature = "environment")]
    pub(crate) fn system_context(&self) -> Option<&'a SystemContext<'a>> {
        self.context
    }

    /// Returns access to the environment attached to this world.
    ///
    /// A [`Model`](crate::model::Model) attaches its environment; a world
    /// without a model attaches one with [`ECSManager::attach_environment`].
    ///
    /// # Errors
    /// [`EnvironmentError::NotAttached`](crate::environment::EnvironmentError::NotAttached)
    /// if the world has no environment.
    #[cfg(feature = "environment")]
    pub fn env(&self) -> ECSResult<crate::environment::EnvView<'a>> {
        match self.manager.environment.get() {
            Some(environment) => Ok(environment.view(*self)),
            None => Err(crate::environment::EnvironmentError::NotAttached.into()),
        }
    }

    /// Returns a typed handle to a registered boundary resource.
    ///
    /// The returned [`crate::BoundaryHandle`] owns a clone of the resource's `Arc`
    /// and a per-resource read guard. The outer registry mutex is dropped
    /// before the handle is returned, so two systems holding handles to
    /// different resources never contend, and two systems holding handles
    /// to the same resource take read locks in parallel.
    ///
    /// Drop the handle as soon as the interaction is complete; lifecycle
    /// hooks at the next boundary stage need to acquire the per-resource
    /// write lock and will block until the last reader releases.
    ///
    /// # Errors
    /// - [`ExecutionError::BoundaryAccessFailed`] with
    ///   `reason = OutOfRange` if `id` exceeds the number of registered
    ///   resources.
    /// - [`ExecutionError::BoundaryAccessFailed`] with
    ///   `reason = TypeMismatch` if the stored resource's concrete type
    ///   does not match `R`.
    /// - [`ExecutionError::LockPoisoned`] if the boundary registry mutex
    ///   is poisoned (another thread panicked while holding it).
    pub fn boundary<R: BoundaryResource + 'static>(
        &self,
        id: BoundaryID,
    ) -> ECSResult<BoundaryHandle<R>> {
        let slot = {
            let guard = self.manager.boundary_resources.lock().map_err(|_| {
                ECSError::from(ExecutionError::LockPoisoned {
                    what: "boundary_resources (ECSReference::boundary)",
                })
            })?;
            if id as usize >= guard.slots.len() {
                return Err(ECSError::from(ExecutionError::BoundaryAccessFailed {
                    reason: crate::engine::error::BoundaryAccessFailure::OutOfRange,
                    id,
                }));
            }
            guard.slots[id as usize].clone()
        };

        // Acquire the per-resource read guard once and resolve the typed
        // pointer here, so `Deref` is a plain pointer read instead of a
        // downcast per call.
        let guard = slot.read_arc();
        let typed = match guard.as_any().downcast_ref::<R>() {
            Some(resource) => TypedResourcePtr(std::ptr::NonNull::from(resource)),
            None => {
                return Err(ECSError::from(ExecutionError::BoundaryAccessFailed {
                    reason: crate::engine::error::BoundaryAccessFailure::TypeMismatch,
                    id,
                }));
            }
        };

        Ok(BoundaryHandle {
            guard,
            typed,
            _phantom: std::marker::PhantomData,
        })
    }

    /// Returns a typed handle to a boundary resource identified by the typed id
    /// that its registration returned; see [`boundary`](Self::boundary).
    ///
    /// # Errors
    /// See [`boundary`](Self::boundary).
    pub fn boundary_resource<R: BoundaryResource + 'static>(
        &self,
        id: BoundaryHandleId<R>,
    ) -> ECSResult<BoundaryHandle<R>> {
        self.boundary(id.id())
    }

    /// Checks one component access against the running system's declaration.
    pub(super) fn check_component(
        &self,
        component_id: ComponentID,
        kind: AccessKind,
    ) -> ECSResult<()> {
        let Some(ctx) = self.context else {
            return Ok(());
        };
        let Some(declared) = ctx.declared else {
            return Ok(());
        };
        let allowed = declared.write.try_has(component_id)?
            || (kind == AccessKind::Read && declared.read.try_has(component_id)?);
        if allowed {
            Ok(())
        } else {
            Err(ECSError::from(ExecutionError::UndeclaredAccess {
                system_id: ctx.run.system_id,
                component_id,
                kind,
            }))
        }
    }

    /// Checks a query's access against the running system's declaration.
    fn check_access(&self, query: &BuiltQuery) -> ECSResult<()> {
        for &cid in query.write_ids() {
            self.check_component(cid, AccessKind::Write)?;
        }
        for &cid in query.read_ids() {
            self.check_component(cid, AccessKind::Read)?;
        }
        Ok(())
    }

    /// Runs one query: access check, iteration scope, phase, borrows, plan,
    /// then `body` over the plan. After the query the calling thread's order
    /// key moves past it, so later commands sort after the query's.
    ///
    /// `shuffled` applies the system's activation order; reductions always
    /// visit storage order. A query issued inside a block of another query is
    /// nested: its commands and messages are ordered inside that block.
    fn run_query<R>(
        &self,
        query: &BuiltQuery,
        with_entities: bool,
        shuffled: bool,
        body: impl FnOnce(&super::query_executor::Plan<'_>) -> ECSResult<R>,
    ) -> ECSResult<R> {
        self.check_access(query)?;
        let issued_at = self.position();
        let mut activation = match self.context {
            Some(c) => c.activation,
            None => current_activation_context(),
        };
        if !shuffled {
            activation.order = ActivationOrder::Sequential;
        }
        let position = match self.context {
            // Queries of a system take the next index of the system's run,
            // also on threads the system spawned.
            Some(c) if !issued_at.key.in_block() => ThreadPosition {
                key: OrderKey::system_body(c.run.system_id, c.next_query()),
                ..issued_at
            },
            _ => issued_at,
        };
        let ctx = QueryContext {
            activation,
            position,
            world: self.manager as *const ECSManager as usize,
        };
        // The iteration counter is raised before the phase lock is taken, so
        // a structural mutation can never start between the two.
        let _iter_scope = IterationScope::new(&self.manager.active_iters);
        let _phase = self.manager.phase_read()?;
        let _borrows = BorrowGuard::new(&self.manager.borrows, query.read_ids(), query.write_ids())
            .map_err(ECSError::from)?;
        // SAFETY: shared phase lock held; iteration scope active.
        let data = unsafe { self.manager.data_ref_unchecked(&_phase) };
        let plan = data.plan_query(query, ctx, with_entities)?;
        let result = body(&plan);
        // Later code of the issuing task comes after the query. A thread that
        // is inside other code and only executes the task keeps its position.
        let on_own_thread = current_position().owner == issued_at.owner;
        if on_own_thread && !issued_at.key.in_nested_block() {
            set_order_key(position.key.after_query());
        }
        result
    }

    /// Generic parallel chunk-oriented ECS query.
    ///
    /// `f` receives byte slices of the read and write columns, in
    /// declaration order, for one run of rows. Runs never overlap, so
    /// parallel invocations never alias. Under
    /// [`ActivationOrder::ShuffleFull`](crate::ActivationOrder::ShuffleFull)
    /// each invocation covers one row.
    ///
    /// # Safety
    ///
    /// The caller must ensure `query`'s read and write component order matches
    /// the raw byte-slice contract expected by `f`.
    pub unsafe fn for_each_abstraction(
        &self,
        query: BuiltQuery,
        f: impl Fn(&[&[u8]], &mut [&mut [u8]]) + Send + Sync,
    ) -> ECSResult<()> {
        self.run_query(&query, false, true, |plan| {
            plan.drive(|_, rows| {
                rows.for_each_row(|_, r, w| {
                    f(r, w);
                    Ok(())
                })
            })
        })
    }

    /// Parallel chunk iteration whose closure may return an error.
    ///
    /// On failure the error of the lowest failing block (in the plan's
    /// data-defined order) is returned, so the reported error does not depend
    /// on the thread count. Other blocks may already have been processed and
    /// keep their writes.
    ///
    /// # Safety
    ///
    /// The caller must ensure `query`'s read and write component order matches
    /// the raw byte-slice contract expected by `f`.
    pub unsafe fn for_each_abstraction_fallible(
        &self,
        query: BuiltQuery,
        f: impl Fn(&[&[u8]], &mut [&mut [u8]]) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()> {
        self.run_query(&query, false, true, |plan| {
            plan.drive(|_, rows| rows.for_each_row(|_, r, w| f(r, w)))
        })
    }

    /// Entity-aware parallel chunk iteration.
    ///
    /// Same contract as [`Self::for_each_abstraction`], but the closure also
    /// receives the row-aligned entity slice, borrowed from the archetype.
    ///
    /// # Safety
    ///
    /// The caller must ensure `query`'s read and write component order matches
    /// the raw byte-slice contract expected by `f`.
    pub unsafe fn for_each_entity_abstraction(
        &self,
        query: BuiltQuery,
        f: impl Fn(&[Entity], &[&[u8]], &mut [&mut [u8]]) + Send + Sync,
    ) -> ECSResult<()> {
        self.run_query(&query, true, true, |plan| {
            plan.drive(|_, rows| {
                rows.for_each_row(|e, r, w| {
                    f(e, r, w);
                    Ok(())
                })
            })
        })
    }

    /// Entity-aware parallel chunk iteration whose closure may return an error.
    ///
    /// Error semantics as [`Self::for_each_abstraction_fallible`].
    ///
    /// # Safety
    ///
    /// The caller must ensure `query`'s read and write component order matches
    /// the raw byte-slice contract expected by `f`.
    pub unsafe fn for_each_entity_abstraction_fallible(
        &self,
        query: BuiltQuery,
        f: impl Fn(&[Entity], &[&[u8]], &mut [&mut [u8]]) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()> {
        self.run_query(&query, true, true, |plan| {
            plan.drive(|_, rows| rows.for_each_row(|e, r, w| f(e, r, w)))
        })
    }

    /// Generic parallel read-only reduction over ECS data.
    ///
    /// Rows are folded in fixed-size blocks that depend only on the data;
    /// each block starts from `init()` and the block partials are combined
    /// in block order. The result is therefore bit-identical at any thread
    /// count (see the reproducibility guarantees).
    ///
    /// # Safety
    ///
    /// The caller must ensure `query`'s read component order matches the raw
    /// byte-slice contract expected by `fold_chunk`.
    pub unsafe fn reduce_abstraction<R>(
        &self,
        query: BuiltQuery,
        init: impl Fn() -> R + Send + Sync,
        fold_chunk: impl Fn(&mut R, &[&[u8]], usize) + Send + Sync,
        combine: impl Fn(&mut R, R) + Send + Sync,
    ) -> ECSResult<R>
    where
        R: Send + 'static,
    {
        if !query.write_ids().is_empty() {
            return Err(InternalViolation::ReduceWritesNotAllowed.into());
        }
        self.run_query(&query, false, false, |plan| {
            Ok(plan.reduce(init, fold_chunk, combine))
        })
    }

    /// Registers a world-owned GPU resource.
    #[cfg(feature = "gpu")]
    pub fn register_gpu_resource<R: GPUResource + 'static>(
        &self,
        r: R,
    ) -> ECSResult<GPUResourceID> {
        self.with_exclusive(|data| data.register_gpu_resource(r))
    }
}

// Generic tuple for_each
impl ECSReference<'_> {
    /// Generic tuple-based parallel iteration. `P` is `Read<T>`/`Write<T>` or
    /// a tuple thereof (up to nine columns).
    ///
    /// The closure receives [`QueryParam::Item`] per row and is statically
    /// dispatched - the compiler inlines it into the per-row loop. Because
    /// the closure type is inferred, name only `P` and let `_` stand for the
    /// closure:
    ///
    /// ```text
    /// world.for_each::<(Read<Productivity>, Write<Wealth>), _>(query, |(p, w)| {
    ///     w.value += p.rate;
    /// })?;
    /// ```
    pub fn for_each<P, F>(&self, query: BuiltQuery, f: F) -> ECSResult<()>
    where
        P: QueryParam,
        F: for<'i> Fn(P::Item<'i>) + Send + Sync,
    {
        P::validate(&query)?;
        self.run_query(&query, false, true, |plan| {
            plan.drive(|_, rows| {
                // SAFETY: the typed query was validated against its stored
                // TypeIds, and the plan validated those against the columns.
                unsafe {
                    match rows {
                        BlockRows::Contiguous { reads, writes, .. } => {
                            P::for_each_chunk(reads, writes, &f)
                        }
                        BlockRows::Permuted {
                            rows,
                            reads,
                            writes,
                            read_sizes,
                            write_sizes,
                            ..
                        } => P::for_each_indexed(rows, reads, writes, read_sizes, write_sizes, &f),
                    }
                }
                Ok(())
            })
        })
    }

    /// Generic tuple-based parallel iteration whose closure may fail.
    ///
    /// Error semantics as [`Self::for_each_abstraction_fallible`].
    pub fn for_each_fallible<P, F>(&self, query: BuiltQuery, f: F) -> ECSResult<()>
    where
        P: QueryParam,
        F: for<'i> Fn(P::Item<'i>) -> ECSResult<()> + Send + Sync,
    {
        P::validate(&query)?;
        self.run_query(&query, false, true, |plan| {
            plan.drive(|_, rows| match rows {
                // SAFETY: as in `for_each`.
                BlockRows::Contiguous { reads, writes, .. } => unsafe {
                    P::for_each_chunk_fallible(reads, writes, &f)
                },
                permuted => permuted.for_each_row(|_, r, w| {
                    // SAFETY: as in `for_each`; one-row slices.
                    unsafe { P::for_each_chunk_fallible(r, w, &f) }
                }),
            })
        })
    }

    /// Generic tuple-based parallel iteration that also passes the owning
    /// [`Entity`] for each component row.
    pub fn for_each_entity<P, F>(&self, query: BuiltQuery, f: F) -> ECSResult<()>
    where
        P: EntityQueryParam,
        F: for<'i> Fn(P::EntityItem<'i>) + Send + Sync,
    {
        P::validate(&query)?;
        self.run_query(&query, true, true, |plan| {
            plan.drive(|_, rows| {
                rows.for_each_row(|e, r, w| {
                    // SAFETY: as in `for_each`; `e` is row-aligned.
                    unsafe { P::for_each_entity_chunk(e, r, w, &f) };
                    Ok(())
                })
            })
        })
    }

    /// Generic tuple-based entity-aware iteration whose closure may fail.
    pub fn for_each_entity_fallible<P, F>(&self, query: BuiltQuery, f: F) -> ECSResult<()>
    where
        P: EntityQueryParam,
        F: for<'i> Fn(P::EntityItem<'i>) -> ECSResult<()> + Send + Sync,
    {
        P::validate(&query)?;
        self.run_query(&query, true, true, |plan| {
            plan.drive(|_, rows| {
                rows.for_each_row(|e, r, w| {
                    // SAFETY: as in `for_each`; `e` is row-aligned.
                    unsafe { P::for_each_entity_chunk_fallible(e, r, w, &f) }
                })
            })
        })
    }
}

// Typed reductions
impl ECSReference<'_> {
    /// Typed parallel reduction over one read component.
    ///
    /// Bit-identical at any thread count; see
    /// [`reduce_abstraction`](Self::reduce_abstraction).
    pub fn reduce_read<A, R>(
        &self,
        query: BuiltQuery,
        init: impl Fn() -> R + Send + Sync,
        fold: impl Fn(&mut R, &A) + Send + Sync,
        combine: impl Fn(&mut R, R) + Send + Sync,
    ) -> ECSResult<R>
    where
        A: 'static + Send + Sync,
        R: Send + 'static,
    {
        if query.reads().len() != 1 || !query.writes().is_empty() {
            return Err(InternalViolation::QueryShapeMismatch {
                method: "reduce_read",
                expected_reads: 1,
                expected_writes: 0,
            }
            .into());
        }
        query.validate_read_type::<A>(0, "reduce_read")?;
        // SAFETY: the read type was validated above.
        unsafe {
            self.reduce_abstraction(
                query,
                init,
                move |acc, cols, _| {
                    for v in cast_slice::<A>(cols[0].as_ptr(), cols[0].len()) {
                        fold(acc, v);
                    }
                },
                combine,
            )
        }
    }

    /// Typed parallel reduction over two read components.
    pub fn reduce_read2<A, B, R>(
        &self,
        query: BuiltQuery,
        init: impl Fn() -> R + Send + Sync,
        fold: impl Fn(&mut R, &A, &B) + Send + Sync,
        combine: impl Fn(&mut R, R) + Send + Sync,
    ) -> ECSResult<R>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
        R: Send + 'static,
    {
        if query.reads().len() != 2 || !query.writes().is_empty() {
            return Err(InternalViolation::QueryShapeMismatch {
                method: "reduce_read2",
                expected_reads: 2,
                expected_writes: 0,
            }
            .into());
        }
        query.validate_read_type::<A>(0, "reduce_read2")?;
        query.validate_read_type::<B>(1, "reduce_read2")?;
        // SAFETY: both read types were validated above.
        unsafe {
            self.reduce_abstraction(
                query,
                init,
                move |acc, cols, _| {
                    let a = cast_slice::<A>(cols[0].as_ptr(), cols[0].len());
                    let b = cast_slice::<B>(cols[1].as_ptr(), cols[1].len());
                    for (a, b) in a.iter().zip(b) {
                        fold(acc, a, b);
                    }
                },
                combine,
            )
        }
    }
}

// Named rNwM helpers: thin forms of `for_each` / `for_each_entity`.
impl ECSReference<'_> {
    /// Single read.
    pub fn for_each_r1<A>(&self, query: BuiltQuery, f: impl Fn(&A) + Send + Sync) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each::<(Read<A>,), _>(query, move |(a,)| f(a))
    }

    /// Single read with owning entity.
    pub fn for_each_entity_r1<A>(
        &self,
        query: BuiltQuery,
        f: impl Fn(Entity, &A) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each_entity::<(Read<A>,), _>(query, move |(e, a)| f(e, a))
    }

    /// Single write.
    pub fn for_each_w1<A>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&mut A) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each::<(Write<A>,), _>(query, move |(a,)| f(a))
    }

    /// Single write with owning entity.
    pub fn for_each_entity_w1<A>(
        &self,
        query: BuiltQuery,
        f: impl Fn(Entity, &mut A) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each_entity::<(Write<A>,), _>(query, move |(e, a)| f(e, a))
    }

    /// Two reads.
    pub fn for_each_r2<A, B>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &B) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
    {
        self.for_each::<(Read<A>, Read<B>), _>(query, move |(a, b)| f(a, b))
    }

    /// Three reads.
    pub fn for_each_r3<A, B, C>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &B, &C) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
        C: 'static + Send + Sync,
    {
        self.for_each::<(Read<A>, Read<B>, Read<C>), _>(query, move |(a, b, c)| f(a, b, c))
    }

    /// One read, one write.
    pub fn for_each_r1w1<A, B>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &mut B) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
    {
        self.for_each::<(Read<A>, Write<B>), _>(query, move |(a, b)| f(a, b))
    }

    /// One read, one write, with owning entity.
    pub fn for_each_entity_r1w1<A, B>(
        &self,
        query: BuiltQuery,
        f: impl Fn(Entity, &A, &mut B) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
    {
        self.for_each_entity::<(Read<A>, Write<B>), _>(query, move |(e, a, b)| f(e, a, b))
    }

    /// Two reads, one write.
    pub fn for_each_r2w1<A, B, C>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &B, &mut C) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
        C: 'static + Send + Sync,
    {
        self.for_each::<(Read<A>, Read<B>, Write<C>), _>(query, move |(a, b, c)| f(a, b, c))
    }

    /// Two reads, two writes.
    pub fn for_each_r2w2<A, B, C, D>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &B, &mut C, &mut D) + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
        C: 'static + Send + Sync,
        D: 'static + Send + Sync,
    {
        self.for_each::<(Read<A>, Read<B>, Write<C>, Write<D>), _>(query, move |(a, b, c, d)| {
            f(a, b, c, d)
        })
    }
}

// Named rNwM helpers whose closures return ECSResult.
impl ECSReference<'_> {
    /// Single read, fallible closure.
    pub fn for_each_r1_fallible<A>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each_fallible::<(Read<A>,), _>(query, move |(a,)| f(a))
    }

    /// Single read with owning entity and fallible closure.
    pub fn for_each_entity_r1_fallible<A>(
        &self,
        query: BuiltQuery,
        f: impl Fn(Entity, &A) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each_entity_fallible::<(Read<A>,), _>(query, move |(e, a)| f(e, a))
    }

    /// Single write, fallible closure.
    pub fn for_each_w1_fallible<A>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&mut A) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each_fallible::<(Write<A>,), _>(query, move |(a,)| f(a))
    }

    /// Single write with owning entity and fallible closure.
    pub fn for_each_entity_w1_fallible<A>(
        &self,
        query: BuiltQuery,
        f: impl Fn(Entity, &mut A) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
    {
        self.for_each_entity_fallible::<(Write<A>,), _>(query, move |(e, a)| f(e, a))
    }

    /// Two reads, fallible closure.
    pub fn for_each_r2_fallible<A, B>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &B) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
    {
        self.for_each_fallible::<(Read<A>, Read<B>), _>(query, move |(a, b)| f(a, b))
    }

    /// One read, one write, fallible closure.
    pub fn for_each_r1w1_fallible<A, B>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &mut B) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
    {
        self.for_each_fallible::<(Read<A>, Write<B>), _>(query, move |(a, b)| f(a, b))
    }

    /// One read, one write, with owning entity and fallible closure.
    pub fn for_each_entity_r1w1_fallible<A, B>(
        &self,
        query: BuiltQuery,
        f: impl Fn(Entity, &A, &mut B) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
    {
        self.for_each_entity_fallible::<(Read<A>, Write<B>), _>(query, move |(e, a, b)| f(e, a, b))
    }

    /// Two reads, one write, fallible closure.
    pub fn for_each_r2w1_fallible<A, B, C>(
        &self,
        query: BuiltQuery,
        f: impl Fn(&A, &B, &mut C) -> ECSResult<()> + Send + Sync,
    ) -> ECSResult<()>
    where
        A: 'static + Send + Sync,
        B: 'static + Send + Sync,
        C: 'static + Send + Sync,
    {
        self.for_each_fallible::<(Read<A>, Read<B>, Write<C>), _>(query, move |(a, b, c)| {
            f(a, b, c)
        })
    }

    /// Random-access single-entity component read.
    ///
    /// # Errors
    /// - [`ExecutionError::UndeclaredAccess`] if the running system did not
    ///   declare `component_id`.
    /// - [`ExecutionError::QueryTypeMismatch`] if `T` is not the column's type.
    /// - [`ExecutionError::BorrowConflict`] if the column is being written.
    /// - [`SpawnError::StaleEntity`](crate::SpawnError::StaleEntity) for a
    ///   dead entity.
    pub fn read_entity_component<T: 'static + Clone>(
        &self,
        entity: Entity,
        component_id: ComponentID,
    ) -> ECSResult<T> {
        self.check_component(component_id, AccessKind::Read)?;
        let _phase = self.manager.phase_read()?;
        // SAFETY: shared phase lock held.
        let data = unsafe { self.manager.data_ref_unchecked(&_phase) };
        data.read_component::<T>(entity, component_id)
    }

    /// Finalises boundary channels with scheduler-derived backend profiles.
    #[inline]
    pub(crate) fn finalise_boundaries_with_profiles(
        &self,
        channels: &[ChannelID],
        profiles: &[crate::engine::boundary::BoundaryChannelProfile],
    ) -> ECSResult<()> {
        self.manager
            .finalise_boundaries_with_profiles(channels, profiles)
    }
}

/// Shared-reference-like pointer to the resource behind a boundary guard.
///
/// Semantically this is a `&R` whose lifetime is enforced by the guard field
/// that always accompanies it, so its thread-safety impls mirror `&R`
/// (`Send`/`Sync` iff `R: Sync`). The struct's overall auto-traits therefore
/// remain exactly those of the guard, as before the pointer was cached.
struct TypedResourcePtr<R>(std::ptr::NonNull<R>);

// SAFETY: `TypedResourcePtr` is only ever dereferenced immutably, like `&R`,
// and `&R: Send + Sync` requires exactly `R: Sync`.
unsafe impl<R: Sync> Send for TypedResourcePtr<R> {}
// SAFETY: as above - shared access only exposes `&R`.
unsafe impl<R: Sync> Sync for TypedResourcePtr<R> {}

/// Short-lived typed reference to a boundary resource.
///
/// Acquired via [`ECSReference::boundary`]. Owns a per-resource read guard
/// (no other reader is blocked, write locks block until all handles are
/// dropped) and dereferences to `R`. Drop promptly.
pub struct BoundaryHandle<R: BoundaryResource + 'static> {
    /// Held for its RAII effect: keeps the per-resource read lock (and the
    /// resource behind `typed`) alive until the handle drops.
    #[allow(dead_code)]
    guard: ArcRwLockReadGuard<RawRwLock, dyn BoundaryResource>,
    /// Typed view of the resource behind `guard`, resolved once at
    /// construction so `Deref` avoids a downcast per call.
    typed: TypedResourcePtr<R>,
    _phantom: std::marker::PhantomData<R>,
}

impl<R: BoundaryResource + 'static> std::ops::Deref for BoundaryHandle<R> {
    type Target = R;

    fn deref(&self) -> &R {
        // SAFETY: `typed` was resolved from the resource behind `guard` at
        // construction. The Arc'd read guard keeps the resource alive at a
        // stable address and excludes writers for the handle's lifetime.
        unsafe { self.typed.0.as_ref() }
    }
}
