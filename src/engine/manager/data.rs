//! Core ECS storage and orchestration layer.
//!
//! This module defines [`ECSData`], the central data structure of the ECS runtime.
//! It owns all archetypes and their component storage, manages entity placement and
//! migration, and drives both structural mutations and parallel query execution.
//!
//! # Architecture
//!
//! The ECS follows an **archetype-based** storage model: entities are grouped into
//! [`Archetype`]s according to their exact component signature. Each archetype stores
//! its components in contiguous, chunk-aligned columns, enabling cache-friendly
//! parallel iteration.
//!
//! # Responsibilities
//!
//! - **Archetype management** - archetypes are created lazily and looked up by
//!   component signature via `signature_map`. Each archetype is created with an
//!   explicit `&ComponentRegistry` rather than calling global registry functions,
//!   which enables multi-world support.
//! - **Entity placement** - entity locations `(archetype, chunk, row)` are tracked
//!   through [`EntityShards`] and kept consistent with archetype storage.
//! - **Structural mutations** - adding or removing a component migrates the entity's
//!   row to a new archetype whose signature reflects the change.
//! - **Deferred commands** - [`ECSData::apply_deferred_commands`] flushes a batch of
//!   [`Command`]s (spawn, despawn, add, remove) as a single synchronisation point.
//! - **Parallel iteration** - [`ECSData::for_each_abstraction_unchecked`] and
//!   [`ECSData::reduce_abstraction_unchecked`] execute chunk-oriented queries across
//!   matching archetypes using Rayon, with per-column RwLock guards enforcing
//!   read/write separation. Column locks are acquired in ascending [`ComponentID`]
//!   order to prevent deadlocks consistent with the lock-ordering contract documented
//!   in `archetype/mod.rs`.
//!
//! # GPU support (`feature = "gpu"`)
//!
//! When the `gpu` feature is enabled, `ECSData` additionally maintains:
//! - A [`DirtyChunks`] tracker that records which component chunks were written
//!   during a query, enabling selective CPU->GPU uploads.
//! - A [`GPUResourceRegistry`] for world-owned GPU buffers and bind-group resources.
//!
//! # Safety contract
//!
//! The unchecked iteration methods expose raw byte slices to user callbacks.
//! Callers must guarantee:
//! - No structural mutations occur during iteration.
//! - Component borrow rules (read/write exclusivity) are enforced at the call site.
//! - Callbacks do not allow references to escape the closure.

use std::any::TypeId;

use std::sync::{Arc, RwLock};

use crate::engine::archetype::Archetype;
use crate::engine::commands::{
    Command, CommandEvents, DespawnEvent, SpawnBatch, SpawnEvent, TemplateLifecycleBatch,
};
use crate::engine::component::{ComponentRegistry, Signature};
use crate::engine::entity::{Entity, EntityLocation, EntityShards};
use crate::engine::error::{
    AccessKind, AttributeError, ECSError, ECSResult, ExecutionError, InternalViolation, MoveError,
    RegistryError, SpawnError, StaleEntityError,
};
use crate::engine::query::BuiltQuery;
use crate::engine::types::{
    AgentTemplateId, ArchetypeID, ChunkID, ComponentID, RowID, ShardID, CHUNK_CAP, SIGNATURE_SIZE,
};

#[cfg(feature = "gpu")]
use crate::engine::dirty::DirtyChunks;

#[cfg(feature = "gpu")]
use crate::engine::types::GPUResourceID;

#[cfg(feature = "gpu")]
use crate::gpu::{GPUResource, GPUResourceRegistry, GpuWorldState};

use crate::engine::types::{WordMap, WordSet};

/// Cached archetype-graph edge: `(component, added?, destination)`.
type Edge = (ComponentID, bool, ArchetypeID);

/// Core ECS storage and orchestration structure.
pub struct ECSData {
    archetypes: Vec<Archetype>,
    signature_map: WordMap<[u64; SIGNATURE_SIZE], ArchetypeID>,
    /// Per-archetype cache of "add or remove one component" destinations.
    edges: Vec<smallvec::SmallVec<[Edge; 4]>>,
    archetype_generation: u64,
    query_match_cache: RwLock<WordMap<QueryMatchKey, QueryMatchEntry>>,
    shards: EntityShards,
    next_spawn_shard: ShardID,
    registry: Arc<RwLock<ComponentRegistry>>,
    /// When set, commands on dead entities fail instead of being counted.
    strict_commands: bool,

    #[cfg(feature = "gpu")]
    gpu_dirty_chunks: DirtyChunks,

    #[cfg(feature = "gpu")]
    gpu_resources: GPUResourceRegistry,

    #[cfg(feature = "gpu")]
    gpu_world_state: GpuWorldState,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct QueryMatchKey {
    read: [u64; SIGNATURE_SIZE],
    write: [u64; SIGNATURE_SIZE],
    without: [u64; SIGNATURE_SIZE],
}

impl QueryMatchKey {
    fn from_signature(signature: &crate::engine::query::QuerySignature) -> Self {
        Self {
            read: signature.read.components,
            write: signature.write.components,
            without: signature.without.components,
        }
    }
}

#[derive(Clone, Debug)]
struct QueryMatchEntry {
    generation: u64,
    /// Shared so cache hits hand out a refcount bump instead of cloning a
    /// `Vec` on every query execution.
    archetype_ids: Arc<[ArchetypeID]>,
}

/// Outcome of [`ECSData::coalesce`].
enum Coalesced {
    /// A run was applied; carries the touched archetypes.
    Applied(ECSResult<Vec<ArchetypeID>>),
    /// The command is to be applied on its own.
    Single(Command),
}

/// What a component removal did to its entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RemoveOutcome {
    /// The component was removed and the entity moved archetype.
    Removed,
    /// The entity did not carry the component.
    NoOp,
    /// The component was the entity's last, so the entity was despawned.
    Despawned,
}

/// Result of a deferred command drain that stopped before applying the whole batch.
pub(crate) struct CommandDrainFailure {
    /// Error returned by the failed command.
    pub(crate) error: ECSError,
    /// Commands that were never attempted and must remain queued.
    pub(crate) unapplied: Vec<Command>,
    /// Lifecycle events produced by commands that completed before the failure.
    pub(crate) events: CommandEvents,
}

impl ECSData {
    /// Creates a new `ECSData` instance with the specified number of entity shards
    /// and component registry.
    ///
    /// # Arguments
    /// * `shards` - Configuration for entity sharding (number of shards)
    /// * `registry` - Shared component registry for type resolution
    pub fn new(shards: EntityShards, registry: Arc<RwLock<ComponentRegistry>>) -> Self {
        Self {
            archetypes: Vec::new(),
            signature_map: WordMap::default(),
            edges: Vec::new(),
            archetype_generation: 0,
            query_match_cache: RwLock::new(WordMap::default()),
            shards,
            next_spawn_shard: 0,
            registry,
            strict_commands: false,

            #[cfg(feature = "gpu")]
            gpu_dirty_chunks: DirtyChunks::new(),

            #[cfg(feature = "gpu")]
            gpu_resources: GPUResourceRegistry::new(),

            #[cfg(feature = "gpu")]
            gpu_world_state: GpuWorldState::new(),
        }
    }

    /// Makes commands on dead entities fail with `StaleEntity` instead of
    /// being counted no-ops (`false` by default). Useful while debugging a
    /// model whose agents should never be targeted after death.
    pub fn set_strict_commands(&mut self, strict: bool) {
        self.strict_commands = strict;
    }

    /// Handles a command whose entity is dead: an error in strict mode, a
    /// counted no-op otherwise.
    fn stale_command(&self, counter: &mut usize) -> ECSResult<()> {
        if self.strict_commands {
            return Err(SpawnError::StaleEntity(StaleEntityError).into());
        }
        *counter += 1;
        Ok(())
    }

    fn require_component(&self, component_id: ComponentID) -> ECSResult<()> {
        let registry = self
            .registry
            .read()
            .map_err(|_| ECSError::from(RegistryError::PoisonedLock))?;
        registry.require_component_id(component_id)?;
        Ok(())
    }

    /// Returns a reference to the component registry.
    ///
    /// The registry is shared via `Arc<RwLock<ComponentRegistry>>`, allowing
    /// concurrent reads and exclusive writes for registration of new components.
    #[inline]
    pub fn registry(&self) -> &Arc<RwLock<ComponentRegistry>> {
        &self.registry
    }

    #[inline]
    fn pick_spawn_shard(&mut self) -> ShardID {
        let shard = self.next_spawn_shard;
        self.next_spawn_shard = (self.next_spawn_shard + 1) % (self.shards.shard_count() as u16);
        shard
    }

    #[cfg(feature = "gpu")]
    #[inline]
    /// Returns a reference to the dirty chunks tracker.
    ///
    /// The dirty chunks tracker records which component chunks were modified
    /// during query execution, enabling selective CPU->GPU uploads. This is
    /// used by the GPU synchronisation layer to minimise data transfer
    /// between host and device.
    pub fn gpu_dirty_chunks(&self) -> &DirtyChunks {
        &self.gpu_dirty_chunks
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn gpu_world_state(&self) -> &GpuWorldState {
        &self.gpu_world_state
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn gpu_world_state_mut(&mut self) -> &mut GpuWorldState {
        &mut self.gpu_world_state
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn gpu_execution_parts(
        &mut self,
    ) -> (
        &[Archetype],
        &DirtyChunks,
        &mut GpuWorldState,
        &GPUResourceRegistry,
    ) {
        (
            &self.archetypes,
            &self.gpu_dirty_chunks,
            &mut self.gpu_world_state,
            &self.gpu_resources,
        )
    }

    #[cfg(feature = "gpu")]
    #[inline]
    pub(crate) fn gpu_download_parts(&mut self) -> (&mut [Archetype], &mut GpuWorldState) {
        (&mut self.archetypes, &mut self.gpu_world_state)
    }

    fn get_or_create_archetype(&mut self, signature: &Signature) -> ECSResult<ArchetypeID> {
        let key = signature.components;
        if let Some(&id) = self.signature_map.get(&key) {
            return Ok(id);
        }

        let id = ArchetypeID::try_from(self.archetypes.len()).map_err(|_| {
            ECSError::from(SpawnError::ArchetypeCapacityExceeded {
                capacity: ArchetypeID::MAX as usize + 1,
            })
        })?;

        let registry = self
            .registry
            .read()
            .map_err(|_| ECSError::from(RegistryError::PoisonedLock))?;
        let arch = Archetype::new(id, *signature, &registry)?;
        drop(registry);
        self.archetypes.push(arch);
        self.edges.push(smallvec::SmallVec::new());
        self.signature_map.insert(key, id);
        self.invalidate_query_match_cache();

        Ok(id)
    }

    /// Returns the archetype reached from `source` by adding (`add`) or
    /// removing one component, creating it on first use and caching the
    /// edge.
    fn destination_for(
        &mut self,
        source: ArchetypeID,
        component_id: ComponentID,
        add: bool,
    ) -> ECSResult<ArchetypeID> {
        if let Some(&(_, _, destination)) = self.edges[source as usize]
            .iter()
            .find(|&&(cid, a, _)| cid == component_id && a == add)
        {
            return Ok(destination);
        }
        let mut signature = *self.archetypes[source as usize].signature();
        if add {
            signature.try_set(component_id)?;
        } else {
            signature.try_clear(component_id)?;
        }
        let destination = self.get_or_create_archetype(&signature)?;
        self.edges[source as usize].push((component_id, add, destination));
        Ok(destination)
    }

    fn invalidate_query_match_cache(&mut self) {
        self.archetype_generation = self.archetype_generation.wrapping_add(1);
        if let Ok(cache) = self.query_match_cache.get_mut() {
            cache.clear();
        }
    }

    fn matching_archetype_ids(
        &self,
        query: &crate::engine::query::QuerySignature,
    ) -> Result<Arc<[ArchetypeID]>, ExecutionError> {
        let key = QueryMatchKey::from_signature(query);
        let generation = self.archetype_generation;

        {
            let cache =
                self.query_match_cache
                    .read()
                    .map_err(|_| ExecutionError::LockPoisoned {
                        what: "query match cache",
                    })?;
            if let Some(entry) = cache.get(&key) {
                if entry.generation == generation {
                    return Ok(Arc::clone(&entry.archetype_ids));
                }
            }
        }

        let mut archetype_ids = Vec::new();
        for archetype in &self.archetypes {
            if query.requires_all(archetype.signature()) {
                archetype_ids.push(archetype.archetype_id());
            }
        }
        let archetype_ids: Arc<[ArchetypeID]> = archetype_ids.into();

        let mut cache =
            self.query_match_cache
                .write()
                .map_err(|_| ExecutionError::LockPoisoned {
                    what: "query match cache",
                })?;
        cache.insert(
            key,
            QueryMatchEntry {
                generation,
                archetype_ids: Arc::clone(&archetype_ids),
            },
        );
        Ok(archetype_ids)
    }

    #[inline]
    fn get_archetype_pair_mut(
        archetypes: &mut [Archetype],
        a: ArchetypeID,
        b: ArchetypeID,
    ) -> ECSResult<(&mut Archetype, &mut Archetype)> {
        if a == b {
            return Err(InternalViolation::ArchetypePairSameId.into());
        }

        let (low, high) = if a < b { (a, b) } else { (b, a) };
        let (head, tail) = archetypes.split_at_mut(high as usize);

        let left = &mut head[low as usize];
        let right = &mut tail[0];

        Ok(if a < b { (left, right) } else { (right, left) })
    }

    /// Adds a component to an existing entity.
    ///
    /// If the component type already exists on the entity, this operation will fail.
    /// The entity is moved to a new archetype that includes the added component.
    ///
    /// # Arguments
    /// * `entity` - The target entity
    /// * `added_component_id` - The `ComponentID` of the component to add
    /// * `added_value` - The boxed initial value for the component
    ///
    /// # Errors
    /// Returns an error if:
    /// * The entity is stale (already despawned)
    /// * The component already exists on the entity
    /// * The registry lock is poisoned
    /// * Archetype creation or component storage allocation fails
    pub fn add_component(
        &mut self,
        entity: Entity,
        added_component_id: ComponentID,
        added_value: Box<dyn std::any::Any>,
    ) -> ECSResult<()> {
        {
            let registry = self
                .registry
                .read()
                .map_err(|_| ECSError::from(RegistryError::PoisonedLock))?;
            registry.require_component_id(added_component_id)?;
        }

        let Some(location) = self.shards.get_location(entity)? else {
            return Err(SpawnError::StaleEntity(StaleEntityError).into());
        };
        let source_id = location.archetype;

        if self.archetypes[source_id as usize]
            .signature()
            .try_has(added_component_id)?
        {
            return Err(MoveError::ComponentAlreadyPresent {
                component_id: added_component_id,
            }
            .into());
        }

        let destination_id = self.destination_for(source_id, added_component_id, true)?;
        let shards = &self.shards;
        let (source, destination) =
            Self::get_archetype_pair_mut(&mut self.archetypes, source_id, destination_id)?;

        source.move_row_to_archetype(
            destination,
            shards,
            entity,
            (location.chunk, location.row),
            vec![(added_component_id, added_value)],
        )?;

        Ok(())
    }

    /// Removes a component from an existing entity.
    ///
    /// The entity is moved to a new archetype that excludes the removed component.
    /// If the entity has no components remaining after removal, it is despawned.
    ///
    /// # Arguments
    /// * `entity` - The target entity
    /// * `removed_component_id` - The `ComponentID` of the component to remove
    ///
    /// # Returns
    /// Returns `Ok(())` if:
    /// * The component was successfully removed
    /// * The entity didn't have the component (no-op)
    /// * The entity was despawned due to having no components left
    ///
    /// # Errors
    /// Returns an error if:
    /// * The entity is stale (already despawned)
    /// * The registry lock is poisoned
    /// * Archetype creation or entity movement fails
    pub fn remove_component(
        &mut self,
        entity: Entity,
        removed_component_id: ComponentID,
    ) -> ECSResult<()> {
        self.remove_component_outcome(entity, removed_component_id)
            .map(|_| ())
    }

    /// [`remove_component`](Self::remove_component), reporting what happened.
    pub(crate) fn remove_component_outcome(
        &mut self,
        entity: Entity,
        removed_component_id: ComponentID,
    ) -> ECSResult<RemoveOutcome> {
        {
            let registry = self
                .registry
                .read()
                .map_err(|_| ECSError::from(RegistryError::PoisonedLock))?;
            registry.require_component_id(removed_component_id)?;
        }

        let Some(location) = self.shards.get_location(entity)? else {
            return Err(SpawnError::StaleEntity(StaleEntityError).into());
        };
        let source_id = location.archetype;

        if !self.archetypes[source_id as usize]
            .signature()
            .try_has(removed_component_id)?
        {
            return Ok(RemoveOutcome::NoOp);
        }

        let mut new_signature = *self.archetypes[source_id as usize].signature();
        new_signature.try_clear(removed_component_id)?;

        if new_signature.components.iter().all(|&bits| bits == 0) {
            self.archetypes[source_id as usize].despawn_on(&self.shards, entity)?;
            return Ok(RemoveOutcome::Despawned);
        }

        let destination_id = self.destination_for(source_id, removed_component_id, false)?;
        let shards = &self.shards;
        let (source_arch, dest_arch) =
            Self::get_archetype_pair_mut(&mut self.archetypes, source_id, destination_id)?;

        source_arch.move_row_to_archetype(
            dest_arch,
            shards,
            entity,
            (location.chunk, location.row),
            Vec::new(),
        )?;

        Ok(RemoveOutcome::Removed)
    }

    /// Writes a new component value directly into the entity's current archetype
    /// row, **without** any archetype transition.
    ///
    /// The old value stored at the target slot is dropped correctly using the
    /// stored component's real drop glue, so this path is sound for any
    /// registered component type regardless of whether it implements `Copy`.
    ///
    /// ## Errors
    ///
    /// - [`ExecutionError::MissingComponent`] - the entity's archetype does not
    ///   contain `component_id`.
    /// - [`ExecutionError::InternalExecutionError`] - the dynamic `TypeId` of
    ///   `value` does not match the column's registered element type, or the
    ///   entity's row is out of range.
    /// - [`SpawnError::StaleEntity`] - the entity no longer exists.
    /// - [`ExecutionError::LockPoisoned`] - the component column lock is poisoned.
    ///
    /// ## Safety / exclusivity
    ///
    /// Must only be called while holding the exclusive phase lock
    /// (`PhaseWrite`), which is the invariant of `apply_deferred_commands`.
    pub(crate) fn apply_set_command(
        &mut self,
        entity: Entity,
        component_id: ComponentID,
        value: Box<dyn std::any::Any + Send>,
    ) -> ECSResult<()> {
        {
            let registry = self
                .registry
                .read()
                .map_err(|_| ECSError::from(RegistryError::PoisonedLock))?;
            registry.require_component_id(component_id)?;
        }

        // 1. Resolve entity location.
        let location = self
            .shards
            .get_location(entity)?
            .ok_or(ECSError::from(SpawnError::StaleEntity(StaleEntityError)))?;

        // 2. Verify archetype contains the component.
        let archetype = self
            .archetypes
            .get(location.archetype as usize)
            .ok_or(ECSError::from(ExecutionError::InternalExecutionError))?;

        if !archetype.has(component_id) {
            return Err(ECSError::from(ExecutionError::MissingComponent {
                component_id,
            }));
        }

        // 3. Acquire an exclusive write lock on the column.
        let col_lock = archetype
            .component_locked(component_id)
            .ok_or(ECSError::from(ExecutionError::MissingComponent {
                component_id,
            }))?;

        let mut col_guard = col_lock.write().map_err(|_| {
            ECSError::from(ExecutionError::LockPoisoned {
                what: "component column (set)",
            })
        })?;

        // 4. Delegate the actual replace to the storage layer, which:
        //    - type-checks the incoming value against the column,
        //    - drops the old value in place using its real drop glue,
        //    - consumes the incoming box cleanly (no leak, no double-free).
        //
        // `Box<dyn Any + Send>` coerces freely to `Box<dyn Any>`; the `Send`
        // bound is not needed at the apply site because we hold the exclusive
        // phase lock.
        let value: Box<dyn std::any::Any> = value;
        match col_guard.replace_slot_dyn(location.chunk, location.row, value) {
            Ok(()) => Ok(()),
            Err(AttributeError::TypeMismatch(_)) => {
                Err(ECSError::from(ExecutionError::InternalExecutionError))
            }
            Err(AttributeError::Position(_)) => {
                Err(ECSError::from(ExecutionError::InternalExecutionError))
            }
            Err(other) => Err(ECSError::from(other)),
        }
    }

    /// Applies all queued deferred commands.
    /// `Spawn`, `Despawn`, `Add`, and `Remove` variants.
    pub fn apply_deferred_commands(&mut self, commands: Vec<Command>) -> ECSResult<CommandEvents> {
        self.apply_deferred_commands_partial(commands)
            .map_err(|failure| failure.error)
    }

    /// Applies deferred commands until completion or the first error.
    ///
    /// On error, commands that were never attempted are returned so the manager
    /// can preserve their relative order in the deferred queue.
    #[allow(clippy::result_large_err)]
    pub(crate) fn apply_deferred_commands_partial(
        &mut self,
        commands: Vec<Command>,
    ) -> Result<CommandEvents, CommandDrainFailure> {
        let mut events = CommandEvents::default();
        #[cfg(feature = "gpu")]
        let mut touched: std::collections::BTreeSet<ArchetypeID> =
            std::collections::BTreeSet::new();
        let mut iter = commands.into_iter().peekable();

        while let Some(command) = iter.next() {
            let command = match self.coalesce(command, &mut iter, &mut events) {
                Coalesced::Applied(result) => {
                    #[cfg(feature = "gpu")]
                    if let Ok(ids) = &result {
                        touched.extend(ids.iter().copied());
                    }
                    if let Err(error) = result {
                        #[cfg(feature = "gpu")]
                        self.notify_touched_archetypes(&touched);
                        return Err(CommandDrainFailure {
                            error,
                            unapplied: iter.collect(),
                            events,
                        });
                    }
                    continue;
                }
                Coalesced::Single(command) => command,
            };
            let result = match command {
                Command::Spawn { bundle } => {
                    let signature = bundle.signature();
                    let archetype_id = match self.get_or_create_archetype(&signature) {
                        Ok(id) => id,
                        Err(error) => {
                            #[cfg(feature = "gpu")]
                            self.notify_touched_archetypes(&touched);
                            return Err(CommandDrainFailure {
                                error,
                                unapplied: iter.collect(),
                                events,
                            });
                        }
                    };
                    #[cfg(feature = "gpu")]
                    touched.insert(archetype_id);
                    let shard_id = self.pick_spawn_shard();
                    let archetype = &mut self.archetypes[archetype_id as usize];
                    archetype
                        .spawn_on(&self.shards, shard_id, bundle)
                        .map(|entity| {
                            events.spawned.push(SpawnEvent::untagged(entity));
                        })
                }

                Command::SpawnTagged { bundle, tag } => {
                    let signature = bundle.signature();
                    let archetype_id = match self.get_or_create_archetype(&signature) {
                        Ok(id) => id,
                        Err(error) => {
                            #[cfg(feature = "gpu")]
                            self.notify_touched_archetypes(&touched);
                            return Err(CommandDrainFailure {
                                error,
                                unapplied: iter.collect(),
                                events,
                            });
                        }
                    };
                    #[cfg(feature = "gpu")]
                    touched.insert(archetype_id);
                    let shard_id = self.pick_spawn_shard();
                    let archetype = &mut self.archetypes[archetype_id as usize];
                    archetype
                        .spawn_on(&self.shards, shard_id, bundle)
                        .map(|entity| {
                            events.spawned.push(SpawnEvent::tagged(entity, tag));
                        })
                }

                Command::SpawnBatchTagged { batch, template_id } => {
                    match self.apply_spawn_batch(batch, template_id, &mut events) {
                        Ok(_archetype_id) => {
                            #[cfg(feature = "gpu")]
                            touched.insert(_archetype_id);
                            Ok(())
                        }
                        Err(error) => Err(error),
                    }
                }

                Command::Despawn { entity } => {
                    #[cfg(feature = "gpu")]
                    self.touch_entity_archetype(entity, &mut touched);
                    self.apply_despawn(entity, None, &mut events)
                }

                Command::DespawnTagged { entity, tag } => {
                    #[cfg(feature = "gpu")]
                    self.touch_entity_archetype(entity, &mut touched);
                    self.apply_despawn(entity, Some(tag), &mut events)
                }

                Command::DespawnBatchTagged {
                    entities,
                    template_id,
                } => match self.apply_despawn_batch(entities, template_id, &mut events) {
                    Ok(_archetype_ids) => {
                        #[cfg(feature = "gpu")]
                        touched.extend(_archetype_ids);
                        Ok(())
                    }
                    Err(error) => Err(error),
                },

                Command::Add {
                    entity,
                    component_id,
                    value,
                } => {
                    #[cfg(feature = "gpu")]
                    self.touch_entity_archetype(entity, &mut touched);
                    let result = match self.require_component(component_id) {
                        Err(error) => Err(error),
                        Ok(()) if !self.shards.is_alive(entity).unwrap_or(false) => {
                            let mut adds = events.stale.adds;
                            let result = self.stale_command(&mut adds);
                            events.stale.adds = adds;
                            result
                        }
                        Ok(()) => self.add_component(entity, component_id, value),
                    };
                    #[cfg(feature = "gpu")]
                    if result.is_ok() {
                        self.touch_entity_archetype(entity, &mut touched);
                    }
                    result
                }

                Command::Remove {
                    entity,
                    component_id,
                } => {
                    #[cfg(feature = "gpu")]
                    self.touch_entity_archetype(entity, &mut touched);
                    let result = match self.require_component(component_id) {
                        Err(error) => Err(error),
                        Ok(()) if !self.shards.is_alive(entity).unwrap_or(false) => {
                            let mut removes = events.stale.removes;
                            let result = self.stale_command(&mut removes);
                            events.stale.removes = removes;
                            result
                        }
                        Ok(()) => {
                            self.remove_component_outcome(entity, component_id)
                                .map(|outcome| {
                                    if outcome == RemoveOutcome::Despawned {
                                        events.despawned.push(DespawnEvent::untagged(entity));
                                    }
                                })
                        }
                    };
                    #[cfg(feature = "gpu")]
                    if result.is_ok() {
                        self.touch_entity_archetype(entity, &mut touched);
                    }
                    result
                }

                Command::AddComponentBatch {
                    entities,
                    component_id,
                    values,
                    len,
                } => match self.apply_add_component_batch(entities, component_id, values, len) {
                    Ok(_touched) => {
                        #[cfg(feature = "gpu")]
                        touched.extend(_touched);
                        Ok(())
                    }
                    Err(error) => Err(error),
                },

                Command::RemoveComponentBatch {
                    entities,
                    component_id,
                } => match self.apply_remove_component_batch(entities, component_id, &mut events) {
                    Ok(_touched) => {
                        #[cfg(feature = "gpu")]
                        touched.extend(_touched);
                        Ok(())
                    }
                    Err(error) => Err(error),
                },

                Command::Set {
                    entity,
                    component_id,
                    value,
                } => {
                    #[cfg(feature = "gpu")]
                    self.touch_entity_archetype(entity, &mut touched);
                    match self.require_component(component_id) {
                        Err(error) => Err(error),
                        Ok(()) if !self.shards.is_alive(entity).unwrap_or(false) => {
                            let mut sets = events.stale.sets;
                            let result = self.stale_command(&mut sets);
                            events.stale.sets = sets;
                            result
                        }
                        Ok(()) => self.apply_set_command(entity, component_id, value),
                    }
                }
            };

            if let Err(error) = result {
                #[cfg(feature = "gpu")]
                self.notify_touched_archetypes(&touched);
                return Err(CommandDrainFailure {
                    error,
                    unapplied: iter.collect(),
                    events,
                });
            }
        }

        #[cfg(feature = "gpu")]
        self.notify_touched_archetypes(&touched);

        Ok(events)
    }

    /// Tries to apply `first` together with the commands that follow it as
    /// one batch.
    ///
    /// A run is a maximal sequence of `Add` (or `Remove`) commands for one
    /// component on distinct live entities of one archetype, or of `Spawn` /
    /// `SpawnTagged` commands with one signature, each of which would succeed
    /// on its own. Applying the run as a batch gives exactly the world, the
    /// entity ids and the events of applying it command by command, at a
    /// fraction of the cost. Anything else is returned unchanged.
    fn coalesce(
        &mut self,
        first: Command,
        rest: &mut std::iter::Peekable<std::vec::IntoIter<Command>>,
        events: &mut CommandEvents,
    ) -> Coalesced {
        match first {
            Command::Add {
                entity,
                component_id,
                value,
            } => {
                let Some(location) = self.add_target(entity, component_id, value.as_ref()) else {
                    return Coalesced::Single(Command::Add {
                        entity,
                        component_id,
                        value,
                    });
                };
                let source = location.archetype;
                let mut targets = vec![(entity, location.chunk, location.row)];
                let mut values: Vec<Box<dyn std::any::Any + Send>> = vec![value];
                let mut seen: WordSet<Entity> = WordSet::default();
                seen.insert(entity);
                let expected_type = self.registry.read().ok().and_then(|r| {
                    r.description_by_component_id(component_id)
                        .map(|d| d.type_id)
                });
                while let Some(Command::Add {
                    entity: next,
                    component_id: next_id,
                    value: next_value,
                }) = rest.peek()
                {
                    if *next_id != component_id
                        || seen.contains(next)
                        || Some(next_value.as_ref().type_id()) != expected_type
                    {
                        break;
                    }
                    let Some(at) = self
                        .move_source(*next, component_id, true)
                        .filter(|l| l.archetype == source)
                    else {
                        break;
                    };
                    let Some(Command::Add { entity, value, .. }) = rest.next() else {
                        unreachable!("peeked an Add");
                    };
                    seen.insert(entity);
                    targets.push((entity, at.chunk, at.row));
                    values.push(value);
                }
                if targets.len() == 1 {
                    return Coalesced::Single(Command::Add {
                        entity,
                        component_id,
                        value: values.pop().expect("one value"),
                    });
                }
                Coalesced::Applied(self.apply_move_run(
                    source,
                    component_id,
                    true,
                    &targets,
                    vec![crate::engine::archetype::AddedValues::Boxed {
                        component_id,
                        values: values
                            .into_iter()
                            .map(|v| v as Box<dyn std::any::Any>)
                            .collect(),
                    }],
                ))
            }
            Command::Remove {
                entity,
                component_id,
            } => {
                let Some(location) = self.move_source(entity, component_id, false) else {
                    return Coalesced::Single(Command::Remove {
                        entity,
                        component_id,
                    });
                };
                let source = location.archetype;
                let mut targets = vec![(entity, location.chunk, location.row)];
                let mut seen: WordSet<Entity> = WordSet::default();
                seen.insert(entity);
                while let Some(Command::Remove {
                    entity: next,
                    component_id: next_id,
                }) = rest.peek()
                {
                    if *next_id != component_id || seen.contains(next) {
                        break;
                    }
                    let Some(at) = self
                        .move_source(*next, component_id, false)
                        .filter(|l| l.archetype == source)
                    else {
                        break;
                    };
                    let next = *next;
                    rest.next();
                    seen.insert(next);
                    targets.push((next, at.chunk, at.row));
                }
                if targets.len() == 1 {
                    return Coalesced::Single(Command::Remove {
                        entity,
                        component_id,
                    });
                }
                Coalesced::Applied(self.apply_move_run(
                    source,
                    component_id,
                    false,
                    &targets,
                    Vec::new(),
                ))
            }
            Command::Spawn { bundle } => self.coalesce_spawns(bundle, None, rest, events),
            Command::SpawnTagged { bundle, tag } => {
                self.coalesce_spawns(bundle, Some(tag), rest, events)
            }
            other => Coalesced::Single(other),
        }
    }

    /// Source archetype of an `Add` that would succeed on its own.
    fn add_target(
        &self,
        entity: Entity,
        component_id: ComponentID,
        value: &dyn std::any::Any,
    ) -> Option<EntityLocation> {
        let registry = self.registry.read().ok()?;
        let desc = registry.description_by_component_id(component_id)?;
        if desc.type_id != value.type_id() {
            return None;
        }
        drop(registry);
        self.move_source(entity, component_id, true)
    }

    /// Source archetype of an `Add` (`add`) or `Remove` of `component_id`
    /// that would move, not fail or despawn, the live `entity`.
    fn move_source(
        &self,
        entity: Entity,
        component_id: ComponentID,
        add: bool,
    ) -> Option<EntityLocation> {
        let location = self.shards.get_location(entity).ok()??;
        let signature = self.archetypes[location.archetype as usize].signature();
        let has = signature.try_has(component_id).ok()?;
        if add {
            return (!has).then_some(location);
        }
        if !has {
            return None;
        }
        let mut remaining = *signature;
        remaining.try_clear(component_id).ok()?;
        (!remaining.components.iter().all(|&bits| bits == 0)).then_some(location)
    }

    /// Moves a coalesced run of entities from `source` across one edge.
    fn apply_move_run(
        &mut self,
        source: ArchetypeID,
        component_id: ComponentID,
        add: bool,
        targets: &[(Entity, ChunkID, RowID)],
        added: Vec<crate::engine::archetype::AddedValues>,
    ) -> ECSResult<Vec<ArchetypeID>> {
        let destination_id = self.destination_for(source, component_id, add)?;
        let shards = &self.shards;
        let (from, to) =
            Self::get_archetype_pair_mut(&mut self.archetypes, source, destination_id)?;
        from.migrate_rows_batch(to, shards, targets, added)?;
        Ok(vec![source, destination_id])
    }

    /// Coalesces a run of spawns that share `first`'s signature.
    fn coalesce_spawns(
        &mut self,
        first: crate::engine::component::Bundle,
        first_tag: Option<String>,
        rest: &mut std::iter::Peekable<std::vec::IntoIter<Command>>,
        events: &mut CommandEvents,
    ) -> Coalesced {
        let signature = first.signature();
        let spawnable = |data: &Self, bundle: &crate::engine::component::Bundle| -> bool {
            if bundle.signature() != signature || signature.components.iter().all(|&w| w == 0) {
                return false;
            }
            let Ok(registry) = data.registry.read() else {
                return false;
            };
            signature.iterate_over_components().all(|cid| {
                registry
                    .description_by_component_id(cid)
                    .is_some_and(|desc| bundle.value_type(cid) == Some(desc.type_id))
            })
        };
        let next_is_run = |data: &Self, command: Option<&Command>| match command {
            Some(Command::Spawn { bundle }) | Some(Command::SpawnTagged { bundle, .. }) => {
                spawnable(data, bundle)
            }
            _ => false,
        };
        if !spawnable(self, &first) || !next_is_run(self, rest.peek()) {
            return Coalesced::Single(match first_tag {
                Some(tag) => Command::SpawnTagged { bundle: first, tag },
                None => Command::Spawn { bundle: first },
            });
        }
        let mut bundles = vec![first];
        let mut tags = vec![first_tag];
        while next_is_run(self, rest.peek()) {
            match rest.next() {
                Some(Command::Spawn { bundle }) => {
                    bundles.push(bundle);
                    tags.push(None);
                }
                Some(Command::SpawnTagged { bundle, tag }) => {
                    bundles.push(bundle);
                    tags.push(Some(tag));
                }
                _ => unreachable!("peeked a spawn"),
            }
        }
        let result = (|| {
            let archetype_id = self.get_or_create_archetype(&signature)?;
            let shard_ids: Vec<ShardID> = (0..bundles.len())
                .map(|_| self.pick_spawn_shard())
                .collect();
            let entities = self.archetypes[archetype_id as usize].spawn_bundles(
                &self.shards,
                &shard_ids,
                bundles,
            )?;
            events.spawned.reserve(entities.len());
            for (entity, tag) in entities.into_iter().zip(tags) {
                events.spawned.push(match tag {
                    Some(tag) => SpawnEvent::tagged(entity, tag),
                    None => SpawnEvent::untagged(entity),
                });
            }
            Ok(vec![archetype_id])
        })();
        Coalesced::Applied(result)
    }

    /// Applies one `Despawn` / `DespawnTagged`; a dead entity is a counted
    /// no-op.
    fn apply_despawn(
        &mut self,
        entity: Entity,
        tag: Option<String>,
        events: &mut CommandEvents,
    ) -> ECSResult<()> {
        let Some(location) = self.shards.get_location(entity)? else {
            let mut despawns = events.stale.despawns;
            let result = self.stale_command(&mut despawns);
            events.stale.despawns = despawns;
            return result;
        };
        self.archetypes[location.archetype as usize].despawn_on(&self.shards, entity)?;
        events.despawned.push(match tag {
            Some(tag) => DespawnEvent::tagged(entity, tag),
            None => DespawnEvent::untagged(entity),
        });
        Ok(())
    }

    /// Applies one columnar spawn batch: bulk column appends, bulk entity
    /// allocation, and a single metadata commit. Returns the archetype the
    /// batch spawned into.
    ///
    /// ## Failure semantics
    /// The batch is atomic: on any error, appended column data is truncated
    /// back to the pre-batch length and any allocated entity handles are
    /// despawned, leaving the world as if the command had never run.
    fn apply_spawn_batch(
        &mut self,
        batch: SpawnBatch,
        template_id: AgentTemplateId,
        events: &mut CommandEvents,
    ) -> ECSResult<ArchetypeID> {
        let count = batch.count;
        let archetype_id = self.get_or_create_archetype(&batch.signature)?;

        if count == 0 {
            events.spawned_batches.push(TemplateLifecycleBatch {
                template_id,
                entities: Vec::new(),
            });
            return Ok(archetype_id);
        }

        let start = self.archetypes[archetype_id as usize].length()?;
        self.archetypes[archetype_id as usize].reserve_additional_rows(count)?;

        let column_ids: Vec<ComponentID> = batch
            .columns
            .iter()
            .map(|column| column.component_id)
            .collect();
        self.archetypes[archetype_id as usize].append_batch_columns(start, count, batch.columns)?;

        // Every location below is addressable: `append_batch_columns`
        // validated `start + count - 1` against ChunkID/RowID limits.
        let entities = match self.shards.spawn_batch(count, |k| {
            let index = start + k;
            EntityLocation {
                archetype: archetype_id,
                chunk: (index / CHUNK_CAP) as ChunkID,
                row: (index % CHUNK_CAP) as RowID,
            }
        }) {
            Ok(entities) => entities,
            Err(error) => {
                self.archetypes[archetype_id as usize].truncate_columns_to(&column_ids, start);
                return Err(error.into());
            }
        };

        if let Err(error) =
            self.archetypes[archetype_id as usize].commit_batch_rows(start, &entities)
        {
            self.archetypes[archetype_id as usize].truncate_columns_to(&column_ids, start);
            for entity in entities {
                let _ = self.shards.despawn(entity);
            }
            return Err(error);
        }

        events.spawned.reserve(entities.len());
        for &entity in &entities {
            events
                .spawned
                .push(SpawnEvent::template_tagged(entity, template_id));
        }
        events.spawned_batches.push(TemplateLifecycleBatch {
            template_id,
            entities,
        });
        Ok(archetype_id)
    }

    /// Applies one batched despawn. Returns the archetypes it touched.
    ///
    /// Dead entities, including repeats of an entity earlier in the batch,
    /// are counted no-ops (an error in strict mode); the live ones are
    /// despawned together, locking each column once per archetype.
    fn apply_despawn_batch(
        &mut self,
        entities: Vec<Entity>,
        template_id: AgentTemplateId,
        events: &mut CommandEvents,
    ) -> ECSResult<Vec<ArchetypeID>> {
        let mut by_archetype: std::collections::BTreeMap<
            ArchetypeID,
            Vec<(Entity, ChunkID, RowID)>,
        > = std::collections::BTreeMap::new();
        let mut live: Vec<Entity> = Vec::with_capacity(entities.len());
        let mut seen: std::collections::HashSet<Entity> =
            std::collections::HashSet::with_capacity(entities.len());
        let mut stale = 0usize;
        for &entity in &entities {
            match self.shards.get_location(entity)? {
                Some(location) if seen.insert(entity) => {
                    by_archetype.entry(location.archetype).or_default().push((
                        entity,
                        location.chunk,
                        location.row,
                    ));
                    live.push(entity);
                }
                _ => self.stale_command(&mut stale)?,
            }
        }
        events.stale.despawns += stale;

        let archetype_ids: Vec<ArchetypeID> = by_archetype.keys().copied().collect();
        for (archetype_id, mut targets) in by_archetype {
            // Descending linear index: each swap-remove's moved row (the
            // current last) can never itself be a pending target, so the
            // locations resolved above stay valid throughout the batch.
            targets.sort_by_key(|&(_, chunk, row)| {
                std::cmp::Reverse(chunk as usize * CHUNK_CAP + row as usize)
            });
            self.archetypes[archetype_id as usize].despawn_rows_batch(&self.shards, &targets)?;
        }

        events.despawned.reserve(live.len());
        for &entity in &live {
            events
                .despawned
                .push(DespawnEvent::template_tagged(entity, template_id));
        }
        events.despawned_batches.push(TemplateLifecycleBatch {
            template_id,
            entities: live,
        });
        Ok(archetype_ids)
    }

    /// Applies one columnar add-component batch. Returns the touched
    /// archetypes (source, destination) for GPU dirty tracking.
    ///
    /// ## Failure semantics
    /// Fully atomic: stale/duplicate handles, archetype mismatches,
    /// already-present components, and length mismatches are all rejected in
    /// preflight; storage failures roll back via the copy-then-commit
    /// transaction in [`Archetype::migrate_rows_batch`].
    fn apply_add_component_batch(
        &mut self,
        entities: Vec<Entity>,
        component_id: ComponentID,
        values: Box<dyn std::any::Any + Send>,
        len: usize,
    ) -> ECSResult<Vec<ArchetypeID>> {
        {
            let registry = self
                .registry
                .read()
                .map_err(|_| ECSError::from(RegistryError::PoisonedLock))?;
            registry.require_component_id(component_id)?;
        }
        if len != entities.len() {
            return Err(SpawnError::BatchColumnMismatch {
                component_id,
                expected: entities.len(),
                actual: len,
            }
            .into());
        }
        if entities.is_empty() {
            return Ok(Vec::new());
        }

        // Preflight: one shared source archetype, all live, none already
        // carrying the component.
        let mut resolved: Vec<(usize, Entity, EntityLocation)> = Vec::with_capacity(entities.len());
        let mut source_id: Option<ArchetypeID> = None;
        for (input_index, &entity) in entities.iter().enumerate() {
            let Some(location) = self.shards.get_location(entity)? else {
                return Err(SpawnError::StaleEntity(StaleEntityError).into());
            };
            match source_id {
                None => source_id = Some(location.archetype),
                Some(expected) if expected != location.archetype => {
                    return Err(MoveError::BatchSpansArchetypes {
                        expected,
                        got: location.archetype,
                    }
                    .into());
                }
                Some(_) => {}
            }
            resolved.push((input_index, entity, location));
        }
        let source_id = source_id.expect("non-empty batch has a source archetype");

        if self.archetypes[source_id as usize]
            .signature()
            .try_has(component_id)?
        {
            return Err(MoveError::ComponentAlreadyPresent { component_id }.into());
        }

        let destination_id = self.destination_for(source_id, component_id, true)?;

        // Descending linear row order; duplicates become adjacent equals.
        resolved.sort_by_key(|&(_, _, location)| {
            std::cmp::Reverse(location.chunk as usize * CHUNK_CAP + location.row as usize)
        });
        for pair in resolved.windows(2) {
            if (pair[0].2.chunk, pair[0].2.row) == (pair[1].2.chunk, pair[1].2.row) {
                return Err(SpawnError::StaleEntity(StaleEntityError).into());
            }
        }
        let order: Vec<usize> = resolved
            .iter()
            .map(|&(input_index, _, _)| input_index)
            .collect();
        let targets: Vec<(Entity, ChunkID, RowID)> = resolved
            .iter()
            .map(|&(_, entity, location)| (entity, location.chunk, location.row))
            .collect();

        let shards = &self.shards;
        let (source, destination) =
            Self::get_archetype_pair_mut(&mut self.archetypes, source_id, destination_id)?;
        source.migrate_rows_batch(
            destination,
            shards,
            &targets,
            vec![crate::engine::archetype::AddedValues::Column {
                component_id,
                values,
                order,
            }],
        )?;

        Ok(vec![source_id, destination_id])
    }

    /// Applies one columnar remove-component batch. Returns the touched
    /// archetypes.
    ///
    /// Entities may span archetypes; those without the component are
    /// skipped, and those left with no component are despawned with a
    /// [`DespawnEvent`]. Every group is validated, and every destination
    /// archetype created, before any entity moves, so a failure leaves the
    /// world unchanged.
    fn apply_remove_component_batch(
        &mut self,
        entities: Vec<Entity>,
        component_id: ComponentID,
        events: &mut CommandEvents,
    ) -> ECSResult<Vec<ArchetypeID>> {
        self.require_component(component_id)?;
        if entities.is_empty() {
            return Ok(Vec::new());
        }

        // ------------------------------------------------ preflight
        let mut by_archetype: std::collections::BTreeMap<
            ArchetypeID,
            Vec<(Entity, ChunkID, RowID)>,
        > = std::collections::BTreeMap::new();
        for &entity in &entities {
            let Some(location) = self.shards.get_location(entity)? else {
                return Err(SpawnError::StaleEntity(StaleEntityError).into());
            };
            if !self.archetypes[location.archetype as usize]
                .signature()
                .try_has(component_id)?
            {
                continue;
            }
            by_archetype.entry(location.archetype).or_default().push((
                entity,
                location.chunk,
                location.row,
            ));
        }

        // (source, destination or `None` to despawn, targets)
        let mut groups: Vec<(
            ArchetypeID,
            Option<ArchetypeID>,
            Vec<(Entity, ChunkID, RowID)>,
        )> = Vec::with_capacity(by_archetype.len());
        for (source_id, mut targets) in by_archetype {
            targets.sort_by_key(|&(_, chunk, row)| {
                std::cmp::Reverse(chunk as usize * CHUNK_CAP + row as usize)
            });
            if targets
                .windows(2)
                .any(|pair| (pair[0].1, pair[0].2) == (pair[1].1, pair[1].2))
            {
                return Err(SpawnError::StaleEntity(StaleEntityError).into());
            }
            let mut new_signature = *self.archetypes[source_id as usize].signature();
            new_signature.try_clear(component_id)?;
            let destination = if new_signature.components.iter().all(|&bits| bits == 0) {
                None
            } else {
                Some(self.destination_for(source_id, component_id, false)?)
            };
            groups.push((source_id, destination, targets));
        }

        // ------------------------------------------------ apply
        let mut touched: Vec<ArchetypeID> = Vec::new();
        for (source_id, destination, targets) in groups {
            touched.push(source_id);
            match destination {
                None => {
                    self.archetypes[source_id as usize]
                        .despawn_rows_batch(&self.shards, &targets)?;
                    for &(entity, _, _) in &targets {
                        events.despawned.push(DespawnEvent::untagged(entity));
                    }
                }
                Some(destination_id) => {
                    let shards = &self.shards;
                    let (source, destination) = Self::get_archetype_pair_mut(
                        &mut self.archetypes,
                        source_id,
                        destination_id,
                    )?;
                    source.migrate_rows_batch(destination, shards, &targets, Vec::new())?;
                    touched.push(destination_id);
                }
            }
        }
        Ok(touched)
    }

    /// Records the archetype currently holding `entity` in the GPU dirty set.
    #[cfg(feature = "gpu")]
    fn touch_entity_archetype(
        &self,
        entity: Entity,
        touched: &mut std::collections::BTreeSet<ArchetypeID>,
    ) {
        if let Ok(Some(location)) = self.shards.get_location(entity) {
            touched.insert(location.archetype);
        }
    }

    /// Marks every chunk of each touched archetype dirty for GPU re-upload.
    ///
    /// Replaces the previous blanket invalidation of *all* archetypes after
    /// any structural change: only archetypes a command actually touched are
    /// re-uploaded at the next GPU sync.
    #[cfg(feature = "gpu")]
    fn notify_touched_archetypes(&self, touched: &std::collections::BTreeSet<ArchetypeID>) {
        for &archetype_id in touched {
            self.gpu_dirty_chunks.notify_archetype_changed(archetype_id);
        }
    }

    /// Reads a component value from a specific entity, cloning it.
    ///
    /// This method provides random-access read of a single entity's component.
    /// For bulk operations, prefer using queries with `for_each` or `reduce`.
    ///
    /// # Type Parameters
    /// * `T` - The expected component type. Must match the type registered for
    ///   `component_id`.
    ///
    /// # Arguments
    /// * `entity` - The target entity
    /// * `component_id` - The `ComponentID` of the component to read
    ///
    /// # Returns
    /// Returns a cloned copy of the component value.
    ///
    /// # Errors
    /// Returns an error if:
    /// * The entity is stale (already despawned)
    /// * The archetype or component column is missing
    /// * The component type `T` doesn't match the actual stored type
    /// * The component is currently borrowed for writing
    /// * The column lock is poisoned
    pub fn read_component<T: 'static + Clone>(
        &self,
        entity: Entity,
        component_id: ComponentID,
    ) -> ECSResult<T> {
        let loc = self
            .shards
            .get_location(entity)?
            .ok_or(ECSError::from(SpawnError::StaleEntity(StaleEntityError)))?;

        let arch = self
            .archetypes
            .get(loc.archetype as usize)
            .ok_or(ECSError::from(ExecutionError::InternalExecutionError))?;

        let col_lock = arch.component_locked(component_id).ok_or(ECSError::from(
            ExecutionError::MissingComponent { component_id },
        ))?;

        let col = col_lock
            .try_read()
            .ok_or(ECSError::from(ExecutionError::BorrowConflict {
                component_id,
                held: AccessKind::Write,
                requested: AccessKind::Read,
            }))?;

        if col.element_type_id() != TypeId::of::<T>() {
            return Err(ECSError::from(ExecutionError::from(
                crate::engine::error::QueryTypeMismatchError {
                    method: "read_component",
                    access: AccessKind::Read,
                    index: 0,
                    component_id,
                    expected: col.element_type_name(),
                    actual: std::any::type_name::<T>(),
                },
            )));
        }

        let chunk_len = arch.chunk_valid_length(loc.chunk as usize)?;
        let (ptr, bytes) = col
            .chunk_bytes(loc.chunk, chunk_len)
            .ok_or(ECSError::from(ExecutionError::InternalExecutionError))?;

        // SAFETY: the column stores `T` (checked above) and `bytes` covers
        // its initialised rows of this chunk; the read lock is held.
        let slice: &[T] = unsafe { crate::engine::storage::cast_slice::<T>(ptr, bytes) };

        slice
            .get(loc.row as usize)
            .cloned()
            .ok_or(ECSError::from(ExecutionError::RowOutOfRange {
                chunk: loc.chunk,
                row: loc.row,
            }))
    }

    /// Locks and plans `query` for execution.
    ///
    /// `with_entities` also lends every matched chunk's entity positions.
    /// Write queries mark the chunks they visit dirty for GPU upload.
    pub(crate) fn plan_query(
        &self,
        query: &BuiltQuery,
        ctx: super::query_executor::QueryContext,
        with_entities: bool,
    ) -> Result<super::query_executor::Plan<'_>, ExecutionError> {
        let matches = self.matching_archetype_ids(query.signature())?;
        super::query_executor::plan(
            &self.archetypes,
            &matches,
            query,
            ctx,
            with_entities,
            #[cfg(feature = "gpu")]
            (!query.write_ids().is_empty()).then_some(&self.gpu_dirty_chunks),
        )
    }

    #[cfg(feature = "gpu")]
    /// Registers a GPU resource with the ECS world.
    ///
    /// GPU resources are world-owned buffers, textures, or bind groups that
    /// persist across frames. Once registered, the resource is managed by the
    /// ECS and can be accessed from GPU systems.
    ///
    /// # Type Parameters
    /// * `R` - The GPU resource type, which must implement [`GPUResource`].
    ///
    /// # Arguments
    /// * `r` - The resource instance to register.
    ///
    /// # Returns
    /// A [`GPUResourceID`] that can be used to reference this resource in
    /// GPU systems and queries.
    ///
    /// # Example
    /// ```text
    /// let buffer = world.create_buffer(&device, &descriptor);
    /// let resource_id = ecs_data.register_gpu_resource(buffer);
    /// ```
    pub fn register_gpu_resource<R: GPUResource + 'static>(
        &mut self,
        r: R,
    ) -> ECSResult<GPUResourceID> {
        self.gpu_resources.register(r)
    }

    #[cfg(feature = "gpu")]
    #[inline]
    /// Returns an immutable reference to the GPU resource registry.
    ///
    /// The registry holds all world-owned GPU resources (buffers, textures,
    /// bind groups) and provides lookup by [`GPUResourceID`]. This is used
    /// by GPU systems to access resources during execution.
    pub fn gpu_resources(&self) -> &GPUResourceRegistry {
        &self.gpu_resources
    }

    #[cfg(feature = "gpu")]
    #[inline]
    /// Returns a mutable reference to the GPU resource registry.
    ///
    /// Allows adding, removing, or modifying GPU resources owned by the world.
    /// Used during resource creation, clean-up, or when updating resource contents.
    ///
    /// # Safety
    /// Callers must ensure that no GPU systems are currently executing when
    /// mutating the registry, as this may invalidate active resource bindings.
    pub fn gpu_resources_mut(&mut self) -> &mut GPUResourceRegistry {
        &mut self.gpu_resources
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::component::Bundle;
    use crate::engine::entity::EntityShards;
    use std::sync::{Arc, RwLock};

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Marker(u32);

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Extra(u32);

    fn test_manager() -> (crate::engine::manager::ECSManager, ComponentID, ComponentID) {
        let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
        let (marker_id, extra_id) = {
            let mut registry = registry.write().unwrap();
            let marker_id = registry.register::<Marker>().unwrap();
            let extra_id = registry.register::<Extra>().unwrap();
            registry.freeze();
            (marker_id, extra_id)
        };
        (
            crate::engine::manager::ECSManager::with_registry(
                EntityShards::new(1).unwrap(),
                registry,
            ),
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
        ecs: &crate::engine::manager::ECSManager,
        marker_id: ComponentID,
        value: u32,
    ) -> Entity {
        let world = ecs.world_ref();
        world
            .defer(Command::Spawn {
                bundle: marker_bundle(marker_id, value),
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap().spawned[0].entity
    }

    fn assert_all_columns_empty(data: &ECSData) {
        for archetype in &data.archetypes {
            assert_eq!(archetype.length().unwrap(), 0);
            for (_, len) in archetype.component_lengths_for_test() {
                assert_eq!(len, 0);
            }
        }
    }

    fn marker_signature(marker_id: ComponentID) -> Signature {
        let mut signature = Signature::default();
        signature.set(marker_id);
        signature
    }

    #[test]
    fn spawn_batch_column_length_mismatch_rolls_back_cleanly() {
        use crate::engine::commands::{BatchColumn, SpawnBatch};
        let (ecs, marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();

        // Declared len disagrees with the batch count.
        world
            .defer(Command::SpawnBatchTagged {
                batch: SpawnBatch {
                    count: 4,
                    signature: marker_signature(marker_id),
                    columns: vec![BatchColumn {
                        component_id: marker_id,
                        values: Box::new(vec![Marker(1), Marker(2), Marker(3)]),
                        len: 3,
                    }],
                },
                template_id: crate::AgentTemplateId(7),
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Spawn(
                crate::engine::error::SpawnError::BatchColumnMismatch { .. }
            ))
        ));

        // Declared len matches the count but the payload is short: the append
        // itself must detect the shortfall and truncate back.
        world
            .defer(Command::SpawnBatchTagged {
                batch: SpawnBatch {
                    count: 4,
                    signature: marker_signature(marker_id),
                    columns: vec![BatchColumn {
                        component_id: marker_id,
                        values: Box::new(vec![Marker(1), Marker(2)]),
                        len: 4,
                    }],
                },
                template_id: crate::AgentTemplateId(7),
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        world
            .with_exclusive(|data| {
                assert_all_columns_empty(data);
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn spawn_batch_rows_are_visible_and_row_aligned() {
        use crate::engine::commands::{BatchColumn, SpawnBatch};
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let n = 40_000u32; // spans three chunks

        let mut signature = Signature::default();
        signature.set(marker_id);
        signature.set(extra_id);
        let markers: Vec<Marker> = (0..n).map(Marker).collect();
        let extras: Vec<Extra> = (0..n).map(|i| Extra(i * 2)).collect();
        world
            .defer(Command::SpawnBatchTagged {
                batch: SpawnBatch {
                    count: n as usize,
                    signature,
                    columns: vec![
                        BatchColumn {
                            component_id: marker_id,
                            values: Box::new(markers),
                            len: n as usize,
                        },
                        BatchColumn {
                            component_id: extra_id,
                            values: Box::new(extras),
                            len: n as usize,
                        },
                    ],
                },
                template_id: crate::AgentTemplateId(1),
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.spawned.len(), n as usize);
        assert_eq!(events.spawned_batches[0].entities.len(), n as usize);

        // Row alignment: both columns of every row agree, and all rows exist.
        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .read::<Extra>()
            .unwrap()
            .build()
            .unwrap();
        let count = std::sync::atomic::AtomicUsize::new(0);
        let misaligned = std::sync::atomic::AtomicUsize::new(0);
        world
            .for_each_r2(query, |marker: &Marker, extra: &Extra| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if extra.0 != marker.0 * 2 {
                    misaligned.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .unwrap();
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), n as usize);
        assert_eq!(misaligned.load(std::sync::atomic::Ordering::Relaxed), 0);

        // Entity handles resolve to the values they were spawned with.
        for (k, &entity) in events.spawned_batches[0]
            .entities
            .iter()
            .enumerate()
            .step_by(7919)
        {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k);
        }
    }

    #[test]
    fn despawn_batch_removes_interleaved_targets_atomically() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();

        let mut entities = Vec::new();
        for i in 0..100 {
            entities.push(spawn_marker(&ecs, marker_id, i));
        }

        // Every third entity, unordered rows interleaved with survivors.
        let targets: Vec<_> = entities.iter().copied().step_by(3).collect();
        let survivors: Vec<(crate::engine::entity::Entity, u32)> = entities
            .iter()
            .copied()
            .enumerate()
            .filter(|(i, _)| i % 3 != 0)
            .map(|(i, e)| (e, i as u32))
            .collect();

        world
            .defer(Command::DespawnBatchTagged {
                entities: targets.clone(),
                template_id: crate::AgentTemplateId(2),
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.despawned.len(), targets.len());
        assert_eq!(events.despawned_batches[0].entities, targets);

        // Survivors keep their values through the swap-remove churn.
        for &(entity, expected) in &survivors {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0, expected);
        }
        assert_eq!(count_markers_in(&ecs), survivors.len());

        // A repeated handle despawns once; the repeat and an already-dead
        // handle are counted as stale.
        let dup_target = survivors[0].0;
        world
            .defer(Command::DespawnBatchTagged {
                entities: vec![dup_target, dup_target, targets[0]],
                template_id: crate::AgentTemplateId(2),
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.stale.despawns, 2);
        assert_eq!(events.despawned_batches[0].entities, vec![dup_target]);
        assert_eq!(count_markers_in(&ecs), survivors.len() - 1);
    }

    fn count_markers_in(ecs: &crate::engine::manager::ECSManager) -> usize {
        let world = ecs.world_ref();
        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let count = std::sync::atomic::AtomicUsize::new(0);
        world
            .for_each_r1(query, |_: &Marker| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            })
            .unwrap();
        count.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn add_component_batch_maps_values_to_entities() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let n = 10_000u32;

        let mut entities = Vec::with_capacity(n as usize);
        for i in 0..n {
            entities.push(spawn_marker(&ecs, marker_id, i));
        }

        // Values in input order; processing order is per-archetype descending,
        // so this exercises the permutation path end to end.
        let values: Vec<Extra> = (0..n).map(|i| Extra(i * 3)).collect();
        world
            .defer(Command::AddComponentBatch {
                entities: entities.clone(),
                component_id: extra_id,
                values: Box::new(values),
                len: n as usize,
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap();

        for (k, &entity) in entities.iter().enumerate().step_by(997) {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            let extra: Extra = world.read_entity_component(entity, extra_id).unwrap();
            assert_eq!(marker.0 as usize, k, "shared column must follow its entity");
            assert_eq!(extra.0 as usize, k * 3, "added column must map input order");
        }

        world
            .with_exclusive(|data| {
                let location = data.shards.get_location(entities[0])?.unwrap();
                assert_eq!(
                    data.archetypes[location.archetype as usize]
                        .length()
                        .unwrap(),
                    n as usize
                );
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn add_component_batch_preflight_rejections() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let a = spawn_marker(&ecs, marker_id, 1);
        let b = spawn_marker(&ecs, marker_id, 2);

        // Duplicate handle.
        world
            .defer(Command::AddComponentBatch {
                entities: vec![a, a],
                component_id: extra_id,
                values: Box::new(vec![Extra(1), Extra(2)]),
                len: 2,
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        // Length mismatch.
        world
            .defer(Command::AddComponentBatch {
                entities: vec![a, b],
                component_id: extra_id,
                values: Box::new(vec![Extra(1)]),
                len: 1,
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Spawn(
                crate::engine::error::SpawnError::BatchColumnMismatch { .. }
            ))
        ));

        // Cross-archetype batch: give `b` the Extra component first.
        world
            .defer(Command::Add {
                entity: b,
                component_id: extra_id,
                value: Box::new(Extra(9)),
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap();
        world
            .defer(Command::AddComponentBatch {
                entities: vec![a, b],
                component_id: extra_id,
                values: Box::new(vec![Extra(1), Extra(2)]),
                len: 2,
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Move(MoveError::BatchSpansArchetypes { .. }))
        ));

        // Already-present component (single archetype).
        world
            .defer(Command::AddComponentBatch {
                entities: vec![b],
                component_id: extra_id,
                values: Box::new(vec![Extra(1)]),
                len: 1,
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Move(MoveError::ComponentAlreadyPresent { .. }))
        ));

        // Untouched survivor.
        let marker: Marker = world.read_entity_component(a, marker_id).unwrap();
        assert_eq!(marker.0, 1);
    }

    #[test]
    fn add_component_batch_type_mismatch_is_a_no_op() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let mut entities = Vec::new();
        for i in 0..100 {
            entities.push(spawn_marker(&ecs, marker_id, i));
        }

        // Wrong payload type: Vec<Marker> where Vec<Extra> is required.
        world
            .defer(Command::AddComponentBatch {
                entities: entities.clone(),
                component_id: extra_id,
                values: Box::new((0..100u32).map(Marker).collect::<Vec<_>>()),
                len: 100,
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        // World unchanged: values intact, no Extra column rows anywhere.
        for (k, &entity) in entities.iter().enumerate() {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k);
            assert!(world
                .read_entity_component::<Extra>(entity, extra_id)
                .is_err());
        }
        assert_eq!(count_markers_in(&ecs), 100);
    }

    #[test]
    fn remove_component_batch_migrates_and_skips_non_carriers() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();

        // 60 carriers (Marker + Extra), 40 plain markers.
        let mut carriers = Vec::new();
        for i in 0..60u32 {
            let entity = spawn_marker(&ecs, marker_id, i);
            world
                .defer(Command::Add {
                    entity,
                    component_id: extra_id,
                    value: Box::new(Extra(i + 1000)),
                })
                .unwrap();
            carriers.push(entity);
        }
        ecs.apply_deferred_commands().unwrap();
        let mut plain = Vec::new();
        for i in 60..100u32 {
            plain.push(spawn_marker(&ecs, marker_id, i));
        }

        // Remove Extra from everyone; non-carriers are skipped (no-op parity).
        let mut all = carriers.clone();
        all.extend_from_slice(&plain);
        world
            .defer(Command::RemoveComponentBatch {
                entities: all,
                component_id: extra_id,
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap();

        for (k, &entity) in carriers.iter().enumerate() {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k, "shared column must survive removal");
            assert!(world
                .read_entity_component::<Extra>(entity, extra_id)
                .is_err());
        }
        for (k, &entity) in plain.iter().enumerate() {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k + 60);
        }
        assert_eq!(count_markers_in(&ecs), 100);

        // Removing the last component despawns the entity with an event.
        world
            .defer(Command::RemoveComponentBatch {
                entities: vec![plain[0]],
                component_id: marker_id,
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.despawned.len(), 1);
        assert_eq!(events.despawned[0].entity, plain[0]);
        assert_eq!(count_markers_in(&ecs), 99);
    }

    #[test]
    fn wrong_type_spawn_rolls_back_all_written_columns() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let mut bundle = Bundle::new();
        bundle.insert(marker_id, Marker(1));
        bundle.insert(extra_id, Marker(2));

        world.defer(Command::Spawn { bundle }).unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        world
            .with_exclusive(|data| {
                assert_all_columns_empty(data);
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn failed_add_component_leaves_source_destination_and_location_unchanged() {
        let (ecs, marker_id, extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 7);
        let world = ecs.world_ref();

        let before = world
            .with_exclusive(|data| {
                let loc = data.shards.get_location(entity)?.unwrap();
                let source_len = data.archetypes[loc.archetype as usize].length()?;
                let marker_len = data.archetypes[loc.archetype as usize]
                    .component_locked(marker_id)
                    .unwrap()
                    .read()
                    .unwrap()
                    .length();
                Ok((loc, source_len, marker_len))
            })
            .unwrap();

        world
            .defer(Command::Add {
                entity,
                component_id: extra_id,
                value: Box::new(Marker(99)),
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        world
            .with_exclusive(|data| {
                let loc = data.shards.get_location(entity)?.unwrap();
                assert_eq!(loc.archetype, before.0.archetype);
                assert_eq!(loc.chunk, before.0.chunk);
                assert_eq!(loc.row, before.0.row);
                assert_eq!(
                    data.archetypes[loc.archetype as usize].length().unwrap(),
                    before.1
                );
                assert_eq!(
                    data.archetypes[loc.archetype as usize]
                        .component_locked(marker_id)
                        .unwrap()
                        .read()
                        .unwrap()
                        .length(),
                    before.2
                );
                for archetype in &data.archetypes {
                    if archetype.archetype_id() != loc.archetype {
                        assert_eq!(archetype.length().unwrap(), 0);
                        for (_, len) in archetype.component_lengths_for_test() {
                            assert_eq!(len, 0);
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn duplicate_add_component_returns_error_without_migration() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 7);
        let world = ecs.world_ref();

        world
            .defer(Command::Add {
                entity,
                component_id: marker_id,
                value: Box::new(Marker(8)),
            })
            .unwrap();

        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Move(MoveError::ComponentAlreadyPresent { .. }))
        ));
    }

    #[test]
    fn disjoint_archetype_move_replaces_source_only_with_destination_only_components() {
        let (ecs, marker_id, extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 7);
        let world = ecs.world_ref();

        let (source_id, destination_id) = world
            .with_exclusive(|data| {
                let location = data.shards.get_location(entity)?.unwrap();
                let source_id = location.archetype;

                let mut destination_signature = Signature::default();
                destination_signature.set(extra_id);
                let destination_id = data.get_or_create_archetype(&destination_signature)?;

                let shards = &data.shards;
                let (source, destination) = ECSData::get_archetype_pair_mut(
                    &mut data.archetypes,
                    source_id,
                    destination_id,
                )?;

                source.move_row_to_archetype(
                    destination,
                    shards,
                    entity,
                    (location.chunk, location.row),
                    vec![(extra_id, Box::new(Extra(9)) as Box<dyn std::any::Any>)],
                )?;

                Ok((source_id, destination_id))
            })
            .unwrap();

        world
            .with_exclusive(|data| {
                let location = data.shards.get_location(entity)?.unwrap();
                assert_eq!(location.archetype, destination_id);
                assert_eq!(data.archetypes[source_id as usize].length().unwrap(), 0);
                assert_eq!(
                    data.archetypes[source_id as usize]
                        .component_locked(marker_id)
                        .unwrap()
                        .read()
                        .unwrap()
                        .length(),
                    0
                );
                assert_eq!(
                    data.archetypes[destination_id as usize].length().unwrap(),
                    1
                );
                assert_eq!(
                    data.archetypes[destination_id as usize]
                        .component_locked(extra_id)
                        .unwrap()
                        .read()
                        .unwrap()
                        .length(),
                    1
                );
                Ok(())
            })
            .unwrap();
    }

    #[cfg(feature = "gpu")]
    fn clear_dirty_for_entity(
        data: &mut ECSData,
        entity: Entity,
        component_id: ComponentID,
    ) -> (ArchetypeID, usize) {
        let loc = data.shards.get_location(entity).unwrap().unwrap();
        let chunk_count = data.archetypes[loc.archetype as usize]
            .chunk_count()
            .unwrap();
        let _ = data
            .gpu_dirty_chunks
            .take_dirty_chunks(loc.archetype, component_id, chunk_count);
        (loc.archetype, chunk_count)
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn cpu_write_query_marks_gpu_dirty_chunks() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 1);
        let world = ecs.world_ref();
        let (archetype_id, chunk_count) = world
            .with_exclusive(|data| Ok(clear_dirty_for_entity(data, entity, marker_id)))
            .unwrap();

        let query = world
            .query()
            .unwrap()
            .write::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        world
            .for_each_w1(query, |marker: &mut Marker| marker.0 += 1)
            .unwrap();

        world
            .with_exclusive(|data| {
                let dirty =
                    data.gpu_dirty_chunks
                        .take_dirty_chunks(archetype_id, marker_id, chunk_count);
                assert_eq!(dirty, vec![0]);
                Ok(())
            })
            .unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn cpu_read_query_does_not_mark_gpu_dirty_chunks() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 1);
        let world = ecs.world_ref();
        let (archetype_id, chunk_count) = world
            .with_exclusive(|data| Ok(clear_dirty_for_entity(data, entity, marker_id)))
            .unwrap();

        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        world.for_each_r1(query, |_marker: &Marker| {}).unwrap();

        world
            .with_exclusive(|data| {
                let dirty =
                    data.gpu_dirty_chunks
                        .take_dirty_chunks(archetype_id, marker_id, chunk_count);
                assert!(dirty.is_empty());
                Ok(())
            })
            .unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn fallible_cpu_write_query_marks_gpu_dirty_before_error() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 1);
        let world = ecs.world_ref();
        let (archetype_id, chunk_count) = world
            .with_exclusive(|data| Ok(clear_dirty_for_entity(data, entity, marker_id)))
            .unwrap();

        let query = world
            .query()
            .unwrap()
            .write::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let result = world.for_each_w1_fallible(query, |marker: &mut Marker| {
            marker.0 += 1;
            Err(ECSError::from(ExecutionError::InternalExecutionError))
        });
        assert!(result.is_err());

        world
            .with_exclusive(|data| {
                let dirty =
                    data.gpu_dirty_chunks
                        .take_dirty_chunks(archetype_id, marker_id, chunk_count);
                assert_eq!(dirty, vec![0]);
                Ok(())
            })
            .unwrap();
    }
}

#[cfg(test)]
mod archetype_capacity_tests {
    use super::*;
    use crate::engine::entity::EntityShards;

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Tag<const N: usize>(u8);

    macro_rules! register_tags {
        ($registry:expr, $($n:literal)*) => {
            vec![$($registry.register::<Tag<$n>>().unwrap()),*]
        };
    }

    #[test]
    fn the_archetype_after_the_last_id_is_rejected() {
        let mut registry = ComponentRegistry::new();
        let ids: Vec<ComponentID> = register_tags!(registry,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);
        registry.freeze();
        let mut data = ECSData::new(
            EntityShards::new(1).unwrap(),
            Arc::new(RwLock::new(registry)),
        );
        let capacity = ArchetypeID::MAX as usize + 1;
        let mut made = 0usize;
        let mut signatures = (0..64).flat_map(|a| {
            ((a + 1)..64).flat_map(move |b| {
                ((b + 1)..64).flat_map(move |c| ((c + 1)..64).map(move |d| [a, b, c, d]))
            })
        });
        for combo in signatures.by_ref().take(capacity) {
            let mut signature = Signature::default();
            for i in combo {
                signature.set(ids[i]);
            }
            data.get_or_create_archetype(&signature).unwrap();
            made += 1;
        }
        let mut signature = Signature::default();
        for i in signatures.next().unwrap() {
            signature.set(ids[i]);
        }
        let err = data.get_or_create_archetype(&signature).unwrap_err();
        assert!(matches!(
            err,
            ECSError::Spawn(SpawnError::ArchetypeCapacityExceeded { .. })
        ));
        assert_eq!(made, capacity);
        // Existing archetypes keep their own signatures.
        let first = *data.archetypes[0].signature();
        assert_eq!(data.get_or_create_archetype(&first).unwrap(), 0);
    }
}
