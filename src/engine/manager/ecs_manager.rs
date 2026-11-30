//! Thread-safe entry point to the ECS world.
//!
//! This module provides [`ECSManager`], the central owner of all ECS state,
//! and the lifecycle methods used by `Model::tick` and the scheduler.
//!
//! # Architecture
//!
//! ```text
//!                        +-------------------------+
//!                        |      ECSManager         |
//!                        |                         |
//!                        |  UnsafeCell<ECSData>    |  <- owns all ECS state
//!                        |  RwLock<()> phase       |  <- read/write phase gate
//!                        |  BorrowTracker          |  <- per-component borrows
//!                        |  AtomicUsize iters      |  <- active iteration count
//!                        |  WorkerSlots<Commands>  |  <- per-thread command staging
//!                        |  Mutex<BoundaryRegistry>|  <- tick-lifecycle hooks
//!                        |                         |    (per-resource locks)
//!                        +---------+---------------+
//!                                  | .world_ref()
//!                                  v
//!                        +-------------------------+
//!                        |      ECSReference       |  <- shared, lightweight handle
//!                        +-------------------------+
//! ```
//!
//! # Boundary Resources
//!
//! Messaging, environment, and other extension modules register objects
//! that implement [`BoundaryResource`] before the simulation starts. Each
//! registration returns a stable [`BoundaryID`]; the resource is wrapped in
//! an [`Arc<RwLock<dyn BoundaryResource>>`] so consumers can hold a typed
//! handle that does not block other resources' access. The manager calls
//! lifecycle hooks on each resource at the appropriate points:
//!
//! - [`begin_tick`](ECSManager::begin_tick) - before any stage.
//! - [`finalise_boundaries`](ECSManager::finalise_boundaries) - at each
//!   scheduler boundary stage, after `apply_deferred_commands`. Routed only
//!   to resources that own at least one of the channels in the boundary's
//!   `finalised_channels` set.
//! - [`end_tick`](ECSManager::end_tick) - after the final stage.
//!
//! Systems access individual resources via `ECSReference::boundary::<R>(id)`.
//!
//! # Concurrency Model
//!
//! Each registered resource has its own [`parking_lot::RwLock`]. The outer
//! [`Mutex`] over the resource vector is taken only at registration time.
//! From a running system, [`ECSReference::boundary`] clones the resource's
//! `Arc` and acquires the per-resource read lock; two systems in the same
//! stage that touch *different* resources never contend, and two systems
//! that touch the *same* resource take read locks in parallel. Lifecycle
//! hooks acquire the per-resource write lock; phase discipline prevents
//! these from racing with system access.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use parking_lot::RwLock as ResourceLock;
use smallvec::SmallVec;

use super::command_stage::{CommandKey, CommandStage, StageRun};
use super::data::ECSData;
use super::ecs_reference::ECSReference;
use super::phase::{PhaseRead, PhaseWrite};
use crate::engine::activation::{reset_outside_position, Owner, WorldId};
use crate::engine::borrow::BorrowTracker;
use crate::engine::boundary::{BoundaryChannelProfile, BoundaryContext, BoundaryResource};
use crate::engine::commands::{Command, CommandEvents};
use crate::engine::component::ComponentRegistry;
use crate::engine::error::{ECSError, ECSResult, ExecutionError};
use crate::engine::scheduler::Scheduler;
use crate::engine::types::{BoundaryID, ChannelID};
use crate::engine::worker_stage::WorkerSlots;

/// Per-resource lock used to serialise lifecycle writes against system
/// reads while keeping inter-resource access independent.
pub(super) type BoundarySlot = Arc<ResourceLock<dyn BoundaryResource>>;

/// Internal owner of all registered boundary resources, plus the
/// `ChannelID -> BoundaryID` index used to route `finalise` calls.
pub(super) struct BoundaryRegistry {
    pub(super) slots: Vec<BoundarySlot>,
    pub(super) channel_owner: HashMap<ChannelID, BoundaryID>,
}

/// Error from a deferred-command drain after earlier commands may have
/// committed and produced lifecycle events.
pub(crate) struct CommandDrainError {
    pub(crate) error: ECSError,
    pub(crate) events: CommandEvents,
}

impl BoundaryRegistry {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            channel_owner: HashMap::new(),
        }
    }

    /// Resources that own at least one of `channels`, in registration order.
    fn owners(&self, channels: &[ChannelID]) -> SmallVec<[BoundarySlot; 4]> {
        let mut ids: SmallVec<[BoundaryID; 8]> = channels
            .iter()
            .filter_map(|channel| self.channel_owner.get(channel).copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids.iter()
            .map(|&id| Arc::clone(&self.slots[id as usize]))
            .collect()
    }
}

/// Thread-safe entry point to the ECS world.
///
/// ## Role
/// `ECSManager` owns the entire ECS state and provides controlled access
/// through lightweight references (`ECSReference`). It is designed to be
/// shared across threads while enforcing safety via interior mutability.
///
/// ## Concurrency
/// * `ECSManager` is `Sync`
/// * All mutation occurs through `UnsafeCell<ECSData>`
/// * Users must respect API-level exclusivity guarantees
///
/// ## Safety invariant
/// `data_mut_unchecked` requires a `&PhaseWrite<'_>` token, ensuring at
/// compile time that the caller holds the exclusive phase lock before
/// obtaining a mutable reference to `ECSData`.
///
/// `data_ref_unchecked` requires a `&PhaseRead<'_>` token,
/// ensuring the caller holds the shared phase lock before obtaining a
/// shared reference to `ECSData`.
pub struct ECSManager {
    pub(super) inner: UnsafeCell<ECSData>,
    pub(super) phase: RwLock<()>,
    pub(super) borrows: BorrowTracker,
    pub(super) active_iters: AtomicUsize,
    /// Per-thread command staging; see [`ECSReference::defer`].
    pub(super) deferred: WorkerSlots<CommandStage>,
    /// Commands issued outside query blocks.
    shared: Mutex<CommandStage>,
    /// Stage runs in progress.
    stage_runs: Mutex<Vec<Arc<StageRun>>>,
    /// Commands left unapplied by a failed drain; applied first next time.
    pub(super) pending: Mutex<Vec<Command>>,

    /// Direct handle to the instance-owned component registry.
    ///
    /// Hoisted out of [`ECSData`] so that callers which only need to clone
    /// the `Arc` (e.g., building a [`QueryBuilder`](crate::engine::query::QueryBuilder))
    /// can do so without reaching through `UnsafeCell<ECSData>` - avoiding
    /// the data race that would occur if another thread were concurrently
    /// inside [`ECSManager::data_mut_unchecked`].
    ///
    /// The underlying `Arc<RwLock<ComponentRegistry>>` is `Sync`, so
    /// cloning it requires no additional synchronisation. The stored
    /// handle is kept in lockstep with `inner.registry()` by construction
    /// and never reassigned.
    pub(super) registry: Arc<RwLock<ComponentRegistry>>,

    /// Extension-owned boundary resources (message buffers, env boundary,
    /// future per-tick accumulators, ...).
    ///
    /// The outer mutex protects only the slot vector itself - pushed at
    /// registration time. Individual resources are wrapped in their own
    /// [`parking_lot::RwLock`] inside an `Arc`, so handles obtained via
    /// [`ECSReference::boundary`](super::ecs_reference::ECSReference::boundary)
    /// hold a per-resource read guard rather than blocking the whole
    /// registry.
    pub(super) boundary_resources: Mutex<BoundaryRegistry>,

    /// Events of drains that the owning model did not observe; initialised
    /// if a model owns the manager.
    undelivered: std::sync::OnceLock<Mutex<Vec<CommandEvents>>>,

    /// Identity of this world.
    pub(super) world: WorldId,
    /// Environment returned by [`ECSReference::env`].
    #[cfg(feature = "environment")]
    pub(super) environment: std::sync::OnceLock<Arc<crate::environment::Environment>>,
}

// SAFETY: `ECSManager` is `Sync` because:
// 1. The `phase` RwLock serializes read vs. write phases.
// 2. `active_iters` prevents structural mutation during iteration.
// 3. `borrows` (BorrowTracker) enforces per-component read/write rules.
// 4. `data_mut_unchecked` requires a `PhaseWrite` token.
// 5. `data_ref_unchecked` requires a `PhaseRead` token.
// 6. `boundary_resources` outer mutex serialises registration; each slot is
//    a separately-locked `Arc<RwLock<dyn BoundaryResource>>`.
// 7. `registry` is `Arc<RwLock<ComponentRegistry>>` - the `Arc` is `Sync`
//    and the `RwLock` serialises its own contents; the field is never
//    reassigned after construction.
unsafe impl Sync for ECSManager {}

impl ECSManager {
    /// Creates a new ECS manager with the given raw `ECSData`.
    pub fn new(data: ECSData) -> Self {
        // Clone the registry Arc out of `data` before moving `data` into
        // the UnsafeCell, so the top-level `registry` field mirrors the
        // one inside `ECSData` without subsequent unsafe access.
        let registry = data.registry().clone();
        Self {
            inner: UnsafeCell::new(data),
            phase: RwLock::new(()),
            borrows: BorrowTracker::new(),
            active_iters: AtomicUsize::new(0),
            deferred: WorkerSlots::new(),
            shared: Mutex::new(CommandStage::default()),
            stage_runs: Mutex::new(Vec::new()),
            pending: Mutex::new(Vec::new()),
            registry,
            boundary_resources: Mutex::new(BoundaryRegistry::new()),
            undelivered: std::sync::OnceLock::new(),
            world: WorldId::unique(),
            #[cfg(feature = "environment")]
            environment: std::sync::OnceLock::new(),
        }
    }

    /// Creates a new ECS manager from an entity shard configuration, using a
    /// provided component registry.
    ///
    /// Prefer this constructor when multiple ECS worlds coexist in the same
    /// process. Each world receives its own registry, avoiding contention on
    /// the global registry and enabling independent component namespaces.
    pub fn with_registry(
        shards: crate::engine::entity::EntityShards,
        registry: Arc<RwLock<ComponentRegistry>>,
    ) -> Self {
        Self::new(ECSData::new(shards, registry))
    }

    /// Returns a clone of the instance-owned component registry.
    ///
    /// Provides access to the registry so that callers such as
    /// [`ECSReference::query`] can build queries that resolve component IDs
    /// through the correct instance registry. Reads the top-level
    /// `registry` field directly - no unsafe, no phase lock required.
    #[inline]
    pub(super) fn registry(&self) -> Arc<RwLock<ComponentRegistry>> {
        self.registry.clone()
    }

    /// Returns a lightweight reference handle to the ECS world.
    ///
    /// The returned handle does not transfer ownership and relies on the
    /// caller to respect API-level exclusivity guarantees.
    #[inline]
    pub fn world_ref(&self) -> ECSReference<'_> {
        ECSReference {
            manager: self,
            context: None,
        }
    }

    /// Makes `environment` the environment of this world, which systems access
    /// through [`ECSReference::env`].
    ///
    /// # Errors
    /// [`EnvironmentError::AlreadyAttached`](crate::environment::EnvironmentError::AlreadyAttached)
    /// if this world has another environment or the environment belongs to
    /// another world.
    #[cfg(feature = "environment")]
    pub fn attach_environment(
        &self,
        environment: Arc<crate::environment::Environment>,
    ) -> ECSResult<()> {
        let current = self.environment.get_or_init(|| Arc::clone(&environment));
        if !Arc::ptr_eq(current, &environment) {
            return Err(crate::environment::EnvironmentError::AlreadyAttached.into());
        }
        Ok(environment.attach_to(self.world)?)
    }

    /// Runs the given scheduler for one full tick.
    ///
    /// Tick order:
    ///
    /// 1. `begin_tick` on every registered boundary resource (no systems
    ///    running).
    /// 2. Scheduler executes all stages; boundary stages internally
    ///    invoke GPU sync (if enabled), `apply_deferred_commands`, and
    ///    `finalise_boundaries`.
    /// 3. A final `apply_deferred_commands` drains any commands produced
    ///    in the last stage.
    /// 4. `end_tick` on every registered boundary resource.
    ///
    /// If any step fails, the error is returned immediately and subsequent
    /// steps are skipped. `end_tick` is **not** run when an earlier step
    /// fails - boundary resources should tolerate observing `begin_tick`
    /// without a matching `end_tick` during error recovery.
    pub fn run(&self, scheduler: &mut Scheduler) -> ECSResult<()> {
        self.begin_tick()?;

        let world = self.world_ref();
        scheduler.run(world)?;
        let _spawned = self.apply_deferred_commands()?;

        self.end_tick()?;
        Ok(())
    }

    /// Applies all queued deferred commands under the exclusive phase lock.
    ///
    /// This is a synchronisation point where structural changes requested
    /// during parallel or shared access phases are applied. Commands left
    /// over from a failed drain come first, then new commands in the order
    /// documented on [`ECSReference::defer`].
    ///
    /// # Errors
    /// [`ExecutionError::StructuralMutationDuringIteration`] if any query or
    /// read phase is active; the call never blocks waiting for readers.
    ///
    /// On the manager of a model (`Model::ecs`), the events are also kept for
    /// the model, which registers the agents and calls their hooks at its next
    /// drain. Use `Model::apply_deferred_commands` to have that done at once.
    pub fn apply_deferred_commands(&self) -> ECSResult<CommandEvents> {
        match self.apply_deferred_commands_with_events() {
            Ok(events) => {
                self.keep_undelivered(&events);
                Ok(events)
            }
            Err(failure) => {
                self.keep_undelivered(&failure.events);
                Err(failure.error)
            }
        }
    }

    /// Keeps the events of a drain that no model observed, if a model owns
    /// this manager.
    pub(crate) fn keep_undelivered(&self, events: &CommandEvents) {
        if let Some(undelivered) = self.undelivered.get() {
            if !events.is_empty() {
                undelivered
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(events.clone());
            }
        }
    }

    /// Makes the manager keep the events of drains its model does not observe.
    #[cfg(feature = "model")]
    pub(crate) fn collect_undelivered_events(&self) {
        self.undelivered.get_or_init(Mutex::default);
    }

    /// Takes the events kept by [`keep_undelivered`](Self::keep_undelivered).
    #[cfg(feature = "model")]
    pub(crate) fn take_undelivered_events(&self) -> Vec<CommandEvents> {
        self.undelivered
            .get()
            .map(|undelivered| {
                std::mem::take(&mut *undelivered.lock().unwrap_or_else(|p| p.into_inner()))
            })
            .unwrap_or_default()
    }

    /// Applies `command` at once, without draining the queued commands. A
    /// command that fails is not queued.
    #[cfg(feature = "model")]
    #[allow(clippy::result_large_err)]
    pub(crate) fn apply_now(&self, command: Command) -> Result<CommandEvents, CommandDrainError> {
        let failed = |error| CommandDrainError {
            error,
            events: CommandEvents::default(),
        };
        if self.active_iters.load(Ordering::Acquire) != 0 {
            return Err(failed(
                ExecutionError::StructuralMutationDuringIteration.into(),
            ));
        }
        let phase = self.try_phase_write().map_err(failed)?;
        // SAFETY: We hold the exclusive phase lock (`phase`).
        let data = unsafe { self.data_mut_unchecked(&phase) };
        data.apply_deferred_commands_partial(vec![command])
            .map_err(|failure| CommandDrainError {
                error: failure.error,
                events: failure.events,
            })
    }

    // CommandDrainError intentionally carries committed lifecycle events so
    // model code can flush hooks before surfacing the original drain failure.
    #[allow(clippy::result_large_err)]
    pub(crate) fn apply_deferred_commands_with_events(
        &self,
    ) -> Result<CommandEvents, CommandDrainError> {
        let _span = crate::span!("ECS::apply_deferred_commands");
        if self.active_iters.load(Ordering::Acquire) != 0 {
            return Err(CommandDrainError {
                error: ECSError::from(ExecutionError::StructuralMutationDuringIteration),
                events: CommandEvents::default(),
            });
        }

        // Declared before the phase guard, so dropped after it is released:
        // payloads may run arbitrary drop glue.
        let mut discarded = Vec::new();
        let _phase = self.try_phase_write().map_err(|error| CommandDrainError {
            error,
            events: CommandEvents::default(),
        })?;

        let commands = self.take_staged_commands(&mut discarded);

        // SAFETY: We hold the exclusive phase lock (`_phase`).
        let data = unsafe { self.data_mut_unchecked(&_phase) };
        match data.apply_deferred_commands_partial(commands) {
            Ok(events) => Ok(events),
            Err(failure) => {
                let super::data::CommandDrainFailure {
                    error,
                    mut unapplied,
                    events,
                } = failure;

                if !unapplied.is_empty() {
                    let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
                    unapplied.append(&mut pending);
                    *pending = unapplied;
                }

                Err(CommandDrainError { error, events })
            }
        }
    }

    /// Stages `command`, issued by `owner`, on the calling thread under `key`.
    #[inline]
    pub(super) fn stage_command(&self, owner: Owner, key: CommandKey, command: Command) {
        let stage_run_of = |owner| self.stage_run_of(owner);
        // Inside a query block the thread is already in the read phase, so
        // its own slot is safe to use without locking. Elsewhere the command
        // goes to the locked stage: entering the read phase here could make a
        // concurrent drain fail, or wait for a thread that waits for this one.
        let discarded = match PhaseRead::nested(self as *const Self as usize) {
            // SAFETY: a drain needs this world's exclusive phase, which is
            // excluded by the read phase this thread is in; the push does not
            // re-enter the slot table.
            Some(_phase) => self
                .deferred
                .with_local(|stage| stage.push(owner, key, command, stage_run_of)),
            None => self.shared.lock().unwrap_or_else(|p| p.into_inner()).push(
                owner,
                key,
                command,
                stage_run_of,
            ),
        };
        // Payloads may run arbitrary drop glue, including another `defer`, so
        // they are dropped once the stage is no longer borrowed.
        drop(discarded);
    }

    /// The stage run in progress that `owner` is part of.
    #[cold]
    fn stage_run_of(&self, owner: Owner) -> Option<Arc<StageRun>> {
        let stage_runs = self.stage_runs.lock().unwrap_or_else(|p| p.into_inner());
        stage_runs.iter().find(|run| run.contains(owner)).cloned()
    }

    /// Starts a run of a stage of `systems` systems.
    pub(super) fn begin_stage_run(&self, systems: usize) -> Arc<StageRun> {
        let run = Arc::new(StageRun::new(systems));
        self.stage_runs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Arc::clone(&run));
        run
    }

    /// Ends `run`, whose systems have all returned. If `discard` is set, the
    /// commands they deferred are discarded; everything else stays queued.
    pub(super) fn end_stage_run(&self, run: &Arc<StageRun>, discard: bool) {
        self.stage_runs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|other| !Arc::ptr_eq(other, run));
        if !discard {
            return;
        }
        run.discard();
        // Dropped after every lock and slot borrow is gone: payloads may run
        // arbitrary drop glue.
        let mut discarded = Vec::new();
        // While another thread reads the world, each slot keeps its discarded
        // commands until its thread or the next drain removes them.
        if let Ok(_phase) = self.try_phase_write() {
            for stage in self.deferred.all_ptrs() {
                // SAFETY: exclusive phase held; see `take_staged_commands`.
                discarded.push(unsafe { (*stage).take_discarded() });
            }
        }
        {
            let mut shared = self.shared.lock().unwrap_or_else(|p| p.into_inner());
            discarded.push(shared.take_discarded());
        }
        drop(discarded);
    }

    /// Collects every staged command in apply order: leftovers from a failed
    /// drain, then staged runs sorted by [`CommandKey`]. Discarded commands
    /// go to `discarded` instead.
    ///
    /// The caller must hold the exclusive phase.
    fn take_staged_commands(&self, discarded: &mut Vec<Command>) -> Vec<Command> {
        let mut out = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|p| p.into_inner()));
        let mut shared =
            std::mem::take(&mut *self.shared.lock().unwrap_or_else(|p| p.into_inner()));
        // SAFETY: the caller holds the exclusive phase; every push into a slot
        // happens inside the read phase, so no slot is being written.
        let stages: Vec<&mut CommandStage> = self
            .deferred
            .all_ptrs()
            .map(|p| unsafe { &mut *p })
            .chain(std::iter::once(&mut shared))
            .filter_map(|stage| {
                discarded.append(&mut stage.take_discarded());
                (!stage.is_empty()).then_some(stage)
            })
            .collect();
        let mut segments: Vec<(CommandKey, usize, Range<usize>)> = Vec::new();
        for (s, stage) in stages.iter().enumerate() {
            segments.extend(stage.keyed_ranges().map(|(key, range)| (key, s, range)));
        }
        segments.sort_by_key(|&(key, _, _)| key);
        let mut taken: Vec<Vec<Option<Command>>> = stages
            .into_iter()
            .map(|stage| stage.drain().map(Some).collect())
            .collect();
        out.reserve(segments.iter().map(|(_, _, range)| range.len()).sum());
        for (_, s, range) in segments {
            out.extend(taken[s][range].iter_mut().filter_map(Option::take));
        }
        reset_outside_position();
        out
    }

    // -------------------------------------------------------------------------
    // Boundary resource registry
    // -------------------------------------------------------------------------

    /// Registers a boundary resource and returns its stable [`BoundaryID`].
    ///
    /// Must be called before the simulation starts (typically from
    /// `ModelBuilder::build`). The returned ID is stored by the caller and
    /// passed to `ECSReference::boundary::<R>(id)` at system runtime.
    ///
    /// The resource's [`channels`](BoundaryResource::channels) declaration
    /// is read once and indexed for routing. Each channel ID may be owned by
    /// at most one resource across the whole registry.
    ///
    /// # Errors
    ///
    /// Returns
    /// [`ExecutionError::DuplicateChannelRegistration`](crate::engine::error::ExecutionError::DuplicateChannelRegistration)
    /// if any channel claimed by the resource is already owned by an
    /// earlier-registered resource.
    pub fn register_boundary<R: BoundaryResource + 'static>(&self, r: R) -> ECSResult<BoundaryID> {
        let mut guard = self.boundary_resources.lock().map_err(|_| {
            ECSError::from(ExecutionError::LockPoisoned {
                what: "boundary_resources (register)",
            })
        })?;

        for &cid in r.channels() {
            if let Some(&existing) = guard.channel_owner.get(&cid) {
                return Err(ECSError::from(
                    ExecutionError::DuplicateChannelRegistration {
                        channel_id: cid,
                        existing_boundary: existing,
                    },
                ));
            }
        }

        let id = guard.slots.len() as BoundaryID;
        for &cid in r.channels() {
            guard.channel_owner.insert(cid, id);
        }
        let slot: BoundarySlot = Arc::new(ResourceLock::new(r));
        guard.slots.push(slot);
        Ok(id)
    }

    /// Called by `Model::tick` before running any stage.
    ///
    /// Iterates all registered boundary resources and calls their
    /// [`begin_tick`](BoundaryResource::begin_tick) method in registration
    /// order. Each resource is locked for write individually so concurrent
    /// access via [`ECSReference::boundary`](super::ecs_reference::ECSReference::boundary)
    /// to other resources is unaffected (callers must not invoke this from
    /// inside a parallel stage; phase discipline guarantees no system holds
    /// any handle when the manager calls into a lifecycle method).
    pub fn begin_tick(&self) -> ECSResult<()> {
        let _span = crate::span!("ECS::begin_tick");
        let slots = self.snapshot_slots("boundary_resources (begin_tick)")?;
        self.with_boundary_context(&[], |ctx| {
            for slot in &slots {
                slot.write().begin_tick(ctx)?;
            }
            Ok(())
        })
    }

    /// Called by `Model::tick` after the last stage and final
    /// `apply_deferred_commands`.
    pub fn end_tick(&self) -> ECSResult<()> {
        let _span = crate::span!("ECS::end_tick");
        let slots = self.snapshot_slots("boundary_resources (end_tick)")?;
        self.with_boundary_context(&[], |ctx| {
            for slot in &slots {
                slot.write().end_tick(ctx)?;
            }
            Ok(())
        })
    }

    /// Called by the scheduler at each boundary stage, after
    /// GPU sync and `apply_deferred_commands`.
    ///
    /// Routes the call to each resource that owns at least one of
    /// `channels`. A resource that owns no listed channel is skipped.
    /// Finalises boundary channels with scheduler-derived backend profiles.
    pub(crate) fn finalise_boundaries_with_profiles(
        &self,
        channels: &[ChannelID],
        profiles: &[BoundaryChannelProfile],
    ) -> ECSResult<()> {
        if channels.is_empty() {
            return Ok(());
        }
        let _span = crate::span!("Boundary::finalise", channels = channels.len());

        let targets = self
            .boundary_resources
            .lock()
            .map_err(|_| {
                ECSError::from(ExecutionError::LockPoisoned {
                    what: "boundary_resources (finalise)",
                })
            })?
            .owners(channels);

        self.with_boundary_context(profiles, |ctx| {
            for slot in &targets {
                slot.write().finalise(ctx, channels)?;
            }
            Ok(())
        })
    }

    /// Internal helper: clones the slot vector under the registration mutex,
    /// dropping the mutex immediately so per-resource locks can be acquired
    /// without contention.
    fn snapshot_slots(&self, what: &'static str) -> ECSResult<Vec<BoundarySlot>> {
        let guard = self
            .boundary_resources
            .lock()
            .map_err(|_| ECSError::from(ExecutionError::LockPoisoned { what }))?;
        Ok(guard.slots.clone())
    }

    /// Calls `f` with the [`BoundaryContext`] passed to lifecycle hooks.
    ///
    /// On builds with the `gpu` feature the context exposes the world's GPU
    /// resource registry while the phase-write lock is held. Without `gpu`, it
    /// is empty.
    #[cfg(feature = "gpu")]
    fn with_boundary_context<R>(
        &self,
        profiles: &[BoundaryChannelProfile],
        f: impl FnOnce(&mut BoundaryContext<'_>) -> ECSResult<R>,
    ) -> ECSResult<R> {
        if self.active_iters.load(Ordering::Acquire) != 0 {
            return Err(ECSError::from(
                ExecutionError::StructuralMutationDuringIteration,
            ));
        }
        let phase = self.try_phase_write()?;
        // SAFETY: We hold the exclusive phase lock.
        let data = unsafe { self.data_mut_unchecked(&phase) };
        let parts = data.boundary_parts();
        let mut ctx = BoundaryContext::with_gpu_resources_and_profiles(
            parts.0,
            #[cfg(feature = "messaging_gpu")]
            parts.1,
            profiles,
        );
        f(&mut ctx)
    }

    /// Calls `f` with an empty [`BoundaryContext`] for non-GPU builds.
    #[cfg(not(feature = "gpu"))]
    fn with_boundary_context<R>(
        &self,
        profiles: &[BoundaryChannelProfile],
        f: impl FnOnce(&mut BoundaryContext<'_>) -> ECSResult<R>,
    ) -> ECSResult<R> {
        let mut ctx = BoundaryContext::with_profiles(profiles);
        f(&mut ctx)
    }

    // -------------------------------------------------------------------------
    // Phase lock helpers
    // -------------------------------------------------------------------------

    /// Enters the read phase, re-entrantly for a thread that already holds
    /// it.
    #[inline]
    pub(crate) fn phase_read(&self) -> ECSResult<PhaseRead<'_>> {
        let world = self as *const Self as usize;
        if let Some(nested) = PhaseRead::nested(world) {
            return Ok(nested);
        }
        let g = self.phase.read().map_err(|_| {
            ECSError::from(ExecutionError::LockPoisoned {
                what: "ECS phase (read)",
            })
        })?;
        Ok(PhaseRead::outer(g, world))
    }

    /// Enters the exclusive phase without waiting.
    ///
    /// # Errors
    /// [`ExecutionError::StructuralMutationDuringIteration`] if the read
    /// phase is held anywhere, including by the calling thread.
    #[inline]
    pub(crate) fn try_phase_write(&self) -> ECSResult<PhaseWrite<'_>> {
        match self.phase.try_write() {
            Ok(g) => Ok(PhaseWrite::new(g)),
            Err(std::sync::TryLockError::WouldBlock) => Err(ECSError::from(
                ExecutionError::StructuralMutationDuringIteration,
            )),
            Err(std::sync::TryLockError::Poisoned(_)) => {
                Err(ECSError::from(ExecutionError::LockPoisoned {
                    what: "ECS phase (write)",
                }))
            }
        }
    }

    /// Returns a shared reference to the inner `ECSData`.
    ///
    /// # Safety
    ///
    /// The caller must hold the shared phase lock. This is enforced at
    /// compile time by requiring a `&PhaseRead<'_>` token; the returned
    /// reference borrows that token, so it cannot outlive the guard.
    #[inline]
    pub(super) unsafe fn data_ref_unchecked<'a>(
        &'a self,
        _phase: &'a PhaseRead<'_>,
    ) -> &'a ECSData {
        unsafe { &*self.inner.get() }
    }

    /// Returns a mutable reference to the inner `ECSData`.
    ///
    /// # Safety
    ///
    /// The caller must hold the exclusive phase lock. This is enforced at
    /// compile time by requiring a `&PhaseWrite<'_>` token; the returned
    /// reference borrows that token, so it cannot outlive the guard.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn data_mut_unchecked<'a>(
        &'a self,
        _phase: &'a PhaseWrite<'_>,
    ) -> &'a mut ECSData {
        unsafe { &mut *self.inner.get() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::commands::Command;
    use crate::engine::component::{Bundle, ComponentRegistry};
    use crate::engine::entity::EntityShards;
    use crate::engine::error::{ECSError, ExecutionError, InvalidAccessReason, RegistryError};
    use crate::engine::reduce::Count;
    use crate::engine::types::{ComponentID, COMPONENT_CAP};
    use crate::AgentTemplateId;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, RwLock};

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Marker(u32);

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Extra(u32);

    fn test_manager() -> (ECSManager, ComponentID, ComponentID) {
        let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
        let (marker_id, extra_id) = {
            let mut registry = registry.write().unwrap();
            let marker_id = registry.register::<Marker>().unwrap();
            let extra_id = registry.register::<Extra>().unwrap();
            registry.freeze();
            (marker_id, extra_id)
        };
        (
            ECSManager::with_registry(EntityShards::new(1).unwrap(), registry),
            marker_id,
            extra_id,
        )
    }

    fn marker_bundle(marker_id: ComponentID, value: u32) -> Bundle {
        let mut bundle = Bundle::new();
        bundle.insert(marker_id, Marker(value));
        bundle
    }

    fn spawn_marker(
        ecs: &ECSManager,
        marker_id: ComponentID,
        value: u32,
    ) -> crate::engine::entity::Entity {
        let world = ecs.world_ref();
        world
            .defer(Command::Spawn {
                bundle: marker_bundle(marker_id, value),
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        events.spawned[0].entity
    }

    fn count_markers(ecs: &ECSManager) -> usize {
        let world = ecs.world_ref();
        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let count = AtomicUsize::new(0);
        world
            .for_each_r1(query, |_: &Marker| {
                count.fetch_add(1, Ordering::Relaxed);
            })
            .unwrap();
        count.load(Ordering::Relaxed)
    }

    #[test]
    fn typed_query_helpers_reject_mismatched_read_types_before_iteration() {
        let (ecs, _marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();
        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();

        let err = world.for_each_r1::<Extra>(query, |_extra| {}).unwrap_err();

        assert!(matches!(
            err,
            ECSError::Execute(ExecutionError::QueryTypeMismatch(ref e))
                if e.method == "for_each<(Read,)>"
                    && e.access == crate::engine::error::AccessKind::Read
                    && e.index == 0
        ));
    }

    #[test]
    fn typed_query_helpers_reject_mismatched_write_types_before_iteration() {
        let (ecs, _marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();
        let query = world
            .query()
            .unwrap()
            .write::<Marker>()
            .unwrap()
            .build()
            .unwrap();

        let err = world.for_each_w1::<Extra>(query, |_extra| {}).unwrap_err();

        assert!(matches!(
            err,
            ECSError::Execute(ExecutionError::QueryTypeMismatch(ref e))
                if e.method == "for_each<(Write,)>"
                    && e.access == crate::engine::error::AccessKind::Write
                    && e.index == 0
        ));
    }

    #[test]
    fn typed_reductions_reject_mismatched_read_types_before_iteration() {
        let (ecs, _marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();
        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();

        let err = world
            .reduce_read::<Extra, Count>(
                query,
                Count::default,
                |acc, _extra| acc.0 += 1,
                |acc, rhs| acc.0 += rhs.0,
            )
            .unwrap_err();

        assert!(matches!(
            err,
            ECSError::Execute(ExecutionError::QueryTypeMismatch(ref e))
                if e.method == "reduce_read"
                    && e.access == crate::engine::error::AccessKind::Read
                    && e.index == 0
        ));
    }

    #[test]
    fn query_builder_rejects_read_without_overlap() {
        let (ecs, _marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();

        let err = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .without::<Marker>()
            .unwrap()
            .build()
            .unwrap_err();

        assert!(matches!(
            err,
            ECSError::Execute(ExecutionError::InvalidQueryAccess {
                reason: InvalidAccessReason::ReadAndWithout,
                ..
            })
        ));
    }

    #[test]
    fn instance_registry_rejects_zero_sized_components() {
        let mut registry = ComponentRegistry::new();
        let err = registry.register::<()>().unwrap_err();
        assert!(matches!(err, RegistryError::ZeroSizedComponent { .. }));
    }

    #[test]
    fn invalid_component_commands_return_errors_without_panicking() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 1);
        let invalid = COMPONENT_CAP as ComponentID;
        let world = ecs.world_ref();

        world
            .defer(Command::Add {
                entity,
                component_id: invalid,
                value: Box::new(Extra(1)),
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Registry(RegistryError::InvalidComponentId { .. }))
        ));

        world
            .defer(Command::Remove {
                entity,
                component_id: invalid,
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Registry(RegistryError::InvalidComponentId { .. }))
        ));

        world
            .defer(Command::Set {
                entity,
                component_id: invalid,
                value: Box::new(Marker(2)),
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Registry(RegistryError::InvalidComponentId { .. }))
        ));
    }

    #[test]
    fn failed_deferred_drain_preserves_unattempted_tail_before_new_commands() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let base = spawn_marker(&ecs, marker_id, 0);
        let invalid = COMPONENT_CAP as ComponentID;
        let world = ecs.world_ref();

        world
            .defer(Command::SpawnTagged {
                bundle: marker_bundle(marker_id, 1),
                template_id: AgentTemplateId(1),
            })
            .unwrap();
        world
            .defer(Command::Set {
                entity: base,
                component_id: invalid,
                value: Box::new(Marker(99)),
            })
            .unwrap();
        world
            .defer(Command::SpawnTagged {
                bundle: marker_bundle(marker_id, 2),
                template_id: AgentTemplateId(2),
            })
            .unwrap();

        assert!(ecs.apply_deferred_commands().is_err());
        assert_eq!(count_markers(&ecs), 2);

        world
            .defer(Command::SpawnTagged {
                bundle: marker_bundle(marker_id, 3),
                template_id: AgentTemplateId(3),
            })
            .unwrap();

        let events = ecs.apply_deferred_commands().unwrap();
        let templates: Vec<_> = events.spawned.iter().map(|e| e.template_id).collect();
        assert_eq!(
            templates,
            [Some(AgentTemplateId(2)), Some(AgentTemplateId(3))]
        );
        assert_eq!(count_markers(&ecs), 4);
    }

    #[test]
    fn sub_chunk_ranges_visit_each_row_exactly_once() {
        // 20_000 rows span two chunks; on any multi-core machine the work
        // planner splits them into sub-chunk row ranges, so this guards the
        // exactly-once property of range-disjoint parallel iteration.
        let (ecs, marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();
        let n = 20_000u32;

        for i in 0..n {
            world
                .defer(Command::Spawn {
                    bundle: marker_bundle(marker_id, i),
                })
                .unwrap();
        }
        ecs.apply_deferred_commands().unwrap();

        let write_query = world
            .query()
            .unwrap()
            .write::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        for _ in 0..3 {
            world
                .for_each_w1(write_query.clone(), |marker: &mut Marker| {
                    marker.0 += 1_000_000;
                })
                .unwrap();
        }

        let read_query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let count = AtomicUsize::new(0);
        let overwritten = std::sync::atomic::AtomicU64::new(0);
        world
            .for_each_r1(read_query, |marker: &Marker| {
                count.fetch_add(1, Ordering::Relaxed);
                // Every row must have received exactly three increments.
                if marker.0 < 3_000_000 || marker.0 >= 3_000_000 + n {
                    overwritten.fetch_add(1, Ordering::Relaxed);
                }
            })
            .unwrap();

        assert_eq!(count.load(Ordering::Relaxed), n as usize);
        assert_eq!(
            overwritten.load(Ordering::Relaxed),
            0,
            "some rows were visited more or fewer than three times"
        );
    }

    #[test]
    fn entity_slices_stay_row_aligned_under_range_splitting() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();
        let n = 20_000u32;

        for i in 0..n {
            world
                .defer(Command::Spawn {
                    bundle: marker_bundle(marker_id, i),
                })
                .unwrap();
        }
        let events = ecs.apply_deferred_commands().unwrap();

        // Ground truth: entity -> the marker value it was spawned with.
        let expected: std::collections::HashMap<crate::engine::entity::Entity, u32> = events
            .spawned
            .iter()
            .enumerate()
            .map(|(i, event)| (event.entity, i as u32))
            .collect();
        assert_eq!(expected.len(), n as usize);

        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let observed: std::sync::Mutex<Vec<(crate::engine::entity::Entity, u32)>> =
            std::sync::Mutex::new(Vec::with_capacity(n as usize));
        world
            .for_each_entity_r1(query, |entity, marker: &Marker| {
                observed.lock().unwrap().push((entity, marker.0));
            })
            .unwrap();

        let observed = observed.into_inner().unwrap();
        assert_eq!(observed.len(), n as usize);
        for (entity, value) in observed {
            assert_eq!(
                expected.get(&entity),
                Some(&value),
                "entity slice and component rows disagree under range splitting"
            );
        }
    }

    #[test]
    fn failed_deferred_drain_returns_spawn_and_despawn_events_from_committed_prefix() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let base = spawn_marker(&ecs, marker_id, 0);
        let invalid = COMPONENT_CAP as ComponentID;
        let world = ecs.world_ref();

        world
            .defer(Command::SpawnTagged {
                bundle: marker_bundle(marker_id, 1),
                template_id: AgentTemplateId(4),
            })
            .unwrap();
        world.defer(Command::Despawn { entity: base }).unwrap();
        world
            .defer(Command::Set {
                entity: base,
                component_id: invalid,
                value: Box::new(Marker(99)),
            })
            .unwrap();

        let failure = match ecs.apply_deferred_commands_with_events() {
            Ok(_) => panic!("expected deferred command failure"),
            Err(failure) => failure,
        };

        assert_eq!(
            failure.events.spawned[0].template_id,
            Some(AgentTemplateId(4))
        );
        assert_eq!(failure.events.despawned[0].entity, base);
        assert_eq!(count_markers(&ecs), 1);
    }
}
