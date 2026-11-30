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
//! - **Structural mutations** (`structural`) - adding or removing a component
//!   migrates the entity's row to the archetype of the new signature; the
//!   destination of each add/remove edge is cached per archetype.
//! - **Deferred commands** (`commands`) - [`ECSData::apply_deferred_commands`]
//!   applies a batch of [`Command`]s as a single synchronisation point,
//!   coalescing runs of like commands into batch operations.
//! - **Query planning** - `plan_query` locks and plans a query over its matching
//!   archetypes for the executor (see `query_executor`). Column locks are taken
//!   in ascending `(ArchetypeID, ComponentID)` order, consistent with the
//!   lock-ordering contract documented in `archetype/mod.rs`.
//!
//! # GPU support (`feature = "gpu"`)
//!
//! When the `gpu` feature is enabled, `ECSData` additionally maintains:
//! - The columns that are on the device, with a record of the chunks the CPU
//!   changed since they were uploaded (`device`).
//! - A [`GPUResourceRegistry`] for world-owned GPU buffers and bind-group resources.
//!
//! # Safety contract
//!
//! Planned queries hand raw column pointers to the executor. Callers
//! (`ECSReference`) guarantee that no structural mutation runs while a plan is
//! alive (the read phase is held) and that component borrows are tracked.

use std::ops::Range;
use std::sync::{Arc, RwLock};

use crate::engine::archetype::{AddedValues, Archetype};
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
use crate::engine::storage::{Attribute, TypeErasedAttribute};
use crate::engine::types::{
    ArchetypeID, ChunkID, ComponentID, RowID, ShardID, CHUNK_CAP, SIGNATURE_SIZE,
};

#[cfg(feature = "gpu")]
use crate::engine::dirty::DirtyChunks;

#[cfg(feature = "gpu")]
use crate::engine::types::GPUResourceID;

#[cfg(feature = "gpu")]
use crate::gpu::{GPUResource, GPUResourceRegistry, GpuWorldState};

use crate::engine::types::WordMap;

use super::component_reader::ComponentReader;

mod commands;
#[cfg(feature = "gpu")]
mod device;
mod structural;

#[cfg(feature = "gpu")]
pub(crate) use device::DeviceParts;

/// Cached archetype-graph edge: `(component, added?, destination)`.
type Edge = (ComponentID, bool, ArchetypeID);

/// The column as one of values of type `T`.
fn typed_column<T: 'static>(
    column: &dyn TypeErasedAttribute,
    component_id: ComponentID,
) -> ECSResult<&Attribute<T>> {
    column.as_any().downcast_ref().ok_or_else(|| {
        ECSError::from(ExecutionError::from(
            crate::engine::error::QueryTypeMismatchError {
                method: "component read",
                access: AccessKind::Read,
                index: 0,
                component_id,
                expected: column.element_type_name(),
                actual: std::any::type_name::<T>(),
            },
        ))
    })
}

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
    /// Expected population of each agent template, by template id; `0` once
    /// storage has been reserved.
    expected_rows: Vec<usize>,

    #[cfg(feature = "gpu")]
    dirty: DirtyChunks,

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
    /// A run was applied.
    Applied(ECSResult<()>),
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
            expected_rows: Vec::new(),

            #[cfg(feature = "gpu")]
            dirty: DirtyChunks::default(),

            #[cfg(feature = "gpu")]
            gpu_resources: GPUResourceRegistry::new(),

            #[cfg(feature = "gpu")]
            gpu_world_state: GpuWorldState::new(),
        }
    }

    /// Sets the number of rows to reserve when the first agent of each
    /// template is spawned, indexed by template id.
    #[cfg(feature = "model")]
    pub(crate) fn set_expected_rows(&mut self, expected_rows: Vec<usize>) {
        self.expected_rows = expected_rows;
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

    /// Notes that `rows` of an archetype are about to change.
    #[inline]
    fn mark_rows(&self, archetype: ArchetypeID, rows: Range<usize>) {
        #[cfg(feature = "gpu")]
        self.dirty.mark_archetype_rows(archetype, rows);
        #[cfg(not(feature = "gpu"))]
        let _ = (archetype, rows);
    }

    /// Notes that `count` rows are about to be added to an archetype, and
    /// returns the first of them.
    fn mark_new_rows(&self, archetype: ArchetypeID, count: usize) -> ECSResult<usize> {
        let start = self.archetypes[archetype as usize].length()?;
        self.mark_rows(archetype, start..start + count);
        Ok(start)
    }

    /// Notes that rows of an archetype are about to be removed. The rows that
    /// take their places are noted with them.
    fn mark_removed_rows(
        &self,
        archetype: ArchetypeID,
        rows: impl IntoIterator<Item = (ChunkID, RowID)>,
    ) {
        for (chunk, row) in rows {
            let row = chunk as usize * CHUNK_CAP + row as usize;
            self.mark_rows(archetype, row..row + 1);
        }
    }

    /// Moves rows from one archetype to another.
    fn migrate_rows(
        &mut self,
        source: ArchetypeID,
        destination: ArchetypeID,
        targets: &[(Entity, ChunkID, RowID)],
        added: Vec<AddedValues>,
    ) -> ECSResult<()> {
        self.mark_removed_rows(source, targets.iter().map(|&(_, chunk, row)| (chunk, row)));
        self.mark_new_rows(destination, targets.len())?;
        let shards = &mut self.shards;
        let (from, to) = Self::get_archetype_pair_mut(&mut self.archetypes, source, destination)?;
        from.migrate_rows_batch(to, shards, targets, added)
    }

    /// Despawns the entities in rows of one archetype, given by descending row.
    fn despawn_rows(
        &mut self,
        archetype: ArchetypeID,
        targets: &[(Entity, ChunkID, RowID)],
    ) -> ECSResult<()> {
        self.mark_removed_rows(
            archetype,
            targets.iter().map(|&(_, chunk, row)| (chunk, row)),
        );
        self.archetypes[archetype as usize].despawn_rows_batch(&mut self.shards, targets)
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
            .get_location(entity)
            .ok_or(ECSError::from(SpawnError::StaleEntity(StaleEntityError)))?;

        #[cfg(feature = "gpu")]
        self.check_synced(&[loc.archetype], component_id)?;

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

        typed_column::<T>(&**col, component_id)?
            .get(loc.chunk, loc.row)
            .cloned()
            .ok_or(ECSError::from(ExecutionError::RowOutOfRange {
                chunk: loc.chunk,
                row: loc.row,
            }))
    }

    /// Calls `f` with a reader of a component. The component's columns are locked
    /// meanwhile.
    pub(super) fn with_component_reader<T: 'static, R>(
        &self,
        component_id: ComponentID,
        f: impl FnOnce(&ComponentReader<'_, T>) -> ECSResult<R>,
    ) -> ECSResult<R> {
        let mut guards = Vec::with_capacity(self.archetypes.len());
        for archetype in &self.archetypes {
            let column = archetype.component_locked(component_id);
            #[cfg(feature = "gpu")]
            if column.is_some() {
                self.check_synced(&[archetype.archetype_id()], component_id)?;
            }
            guards.push(match column {
                Some(column) => Some(column.read().map_err(|_| {
                    ECSError::from(ExecutionError::LockPoisoned {
                        what: "component column (read)",
                    })
                })?),
                None => None,
            });
        }
        let columns = guards
            .iter()
            .map(|guard| match guard {
                Some(column) => typed_column(&***column, component_id).map(Some),
                None => Ok(None),
            })
            .collect::<ECSResult<Vec<_>>>()?;
        let reader = ComponentReader::new(&self.shards, columns.into_iter());
        f(&reader)
    }

    /// Locks and plans `query` for execution.
    ///
    /// `with_entities` also lends every matched chunk's entity positions.
    /// The columns that the query writes are uploaded to the GPU again.
    pub(crate) fn plan_query(
        &self,
        query: &BuiltQuery,
        ctx: super::query_executor::QueryContext,
        with_entities: bool,
    ) -> Result<super::query_executor::Plan<'_>, ExecutionError> {
        let matches = self.matching_archetype_ids(query.signature())?;
        #[cfg(feature = "gpu")]
        for &(component_id, _) in query.access_order() {
            self.check_synced(&matches, component_id)?;
        }
        super::query_executor::plan(
            &self.archetypes,
            &matches,
            query,
            ctx,
            with_entities,
            #[cfg(feature = "gpu")]
            &self.dirty,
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
mod tests;
