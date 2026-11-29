//! # Commands
//!
//! This module defines deferred commands used to mutate the ECS world.
//!
//! ## Purpose
//! Commands provide an explicit, ordered representation of structural world
//! mutations such as entity creation, destruction, and component addition,
//! removal, or in-place overwrite.
//!
//! Rather than mutating archetypes directly during system execution, systems
//! emit `Command` values that are applied later at a synchronisation point.
//! This enables safe parallel system execution and deterministic world updates.
//!
//! ## Design
//! - Commands are plain data describing *what* change should occur, not *how*.
//! - Execution is handled by a centralised command processor.
//! - Commands may cause archetype transitions, including component row moves.
//!
//! ## Order
//! Commands are applied in the order of where they were deferred (see
//! [`ECSReference::defer`](crate::ECSReference::defer)): by system id, then by
//! query within the system's run, then by the data block that deferred them,
//! and within a block in program order. Later commands win on conflict.
//!
//! ## Dead entities
//! A per-entity command (`Despawn`, `Add`, `Remove`, `Set`) whose entity is
//! already dead is a no-op, counted in [`CommandEvents::stale`]; so are dead
//! entities in `DespawnBatch`, `AddComponentBatch` and `RemoveComponentBatch`. Component identifiers and
//! values must be valid and registered.
//!
//! ## Safety
//! Command execution may involve structural changes such as archetype moves
//! and swap-removes. Correctness depends on commands being applied atomically
//! and outside active system borrows.

use std::any::Any;

use crate::engine::component::Bundle;
use crate::engine::component::Signature;
use crate::engine::entity::Entity;
use crate::engine::types::{AgentTemplateId, ComponentID};

/// One component column in a dynamically-typed spawn batch.
///
/// The column is carried as a **single** type-erased `Vec<T>` (one heap
/// allocation per column) rather than one box per value; the storage layer
/// downcasts it once and bulk-copies chunk-sized runs.
pub struct BatchColumn {
    /// Component identifier for this column.
    pub component_id: ComponentID,
    /// The whole column: a `Box<dyn Any + Send>` containing a `Vec<T>` whose
    /// `T` matches the registered storage type for `component_id`.
    pub values: Box<dyn Any + Send>,
    /// Element count recorded at construction, used for validation without
    /// downcasting.
    pub len: usize,
}

/// Dynamically-typed batch payload for spawning many entities with one signature.
pub struct SpawnBatch {
    /// Number of entities to spawn.
    pub count: usize,
    /// Component signature shared by all spawned entities.
    pub signature: Signature,
    /// Component columns. Each column must contain `count` values.
    pub columns: Vec<BatchColumn>,
}

/// Entity created by a deferred spawn command other than a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnEvent {
    /// Newly-created entity.
    pub entity: Entity,
    /// Agent template the entity was spawned from, if any.
    pub template_id: Option<AgentTemplateId>,
}

/// Entity removed by a deferred command other than a batch despawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DespawnEvent {
    /// Removed entity.
    pub entity: Entity,
}

/// Entities created by one batch spawn command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateLifecycleBatch {
    /// Agent template the entities were spawned from.
    pub template_id: AgentTemplateId,
    /// The new entities.
    pub entities: Vec<Entity>,
}

/// Commands of one drain that targeted an entity that was already dead.
///
/// Such commands are no-ops: agent-based models routinely kill an agent
/// twice in one tick, or update an agent that died earlier in the same
/// drain. Enable [`ECSData::set_strict_commands`](crate::advanced::ECSData::set_strict_commands)
/// to turn them into errors instead.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaleCommands {
    /// `Despawn`, and dead entities in `DespawnBatch`.
    pub despawns: usize,
    /// `Add` commands, and dead entities in `AddComponentBatch`.
    pub adds: usize,
    /// `Remove` commands, and dead entities in `RemoveComponentBatch`.
    pub removes: usize,
    /// `Set` commands.
    pub sets: usize,
}

/// Lifecycle events produced by one deferred command drain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommandEvents {
    /// Entities created by commands other than batch spawns, in command order.
    pub spawned: Vec<SpawnEvent>,
    /// Entities removed by commands other than batch despawns, in command
    /// order.
    pub despawned: Vec<DespawnEvent>,
    /// Entities created by each batch spawn.
    pub spawned_batches: Vec<TemplateLifecycleBatch>,
    /// Entities removed by each batch despawn.
    pub despawned_batches: Vec<Vec<Entity>>,
    /// Commands that were no-ops because their entity was already dead.
    pub stale: StaleCommands,
}

impl CommandEvents {
    /// Returns true if no lifecycle events were produced.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spawned.is_empty()
            && self.despawned.is_empty()
            && self.spawned_batches.is_empty()
            && self.despawned_batches.is_empty()
    }
}

/// Represents a deferred ecs mutation command.
///
/// ## Purpose
/// `Command` values describe structural changes to the ECS that are
/// recorded and executed at a later synchronisation point.
///
/// This decouples system execution from direct ecs mutation, allowing
/// safe parallelism and deterministic ordering of entity and component changes.
///
/// ## Design
/// Commands are typically produced by systems and consumed by a command
/// processor that applies them to archetypes and entity storage.
///
/// ## Semantics
/// See the module documentation for apply order and dead-entity handling.
/// Component values must match the registered component type.
pub enum Command {
    /// Spawns a new entity into a specific archetype.
    Spawn {
        /// Data bundle for the new entity.
        bundle: Bundle,
    },

    /// Spawns a new entity from an agent template.
    ///
    /// The template id is returned in the `SpawnEvent`; a model registers the
    /// entity as an agent of that template.
    SpawnTagged {
        /// Data bundle for the new entity.
        bundle: Bundle,
        /// Agent template of the new entity.
        template_id: AgentTemplateId,
    },

    /// Spawns many entities with one shared signature and records a template ID.
    SpawnBatchTagged {
        /// Batch payload for the new entities.
        batch: SpawnBatch,
        /// Agent template associated with this batch.
        template_id: AgentTemplateId,
    },

    /// Despawns an existing entity.
    ///
    /// ## Behaviour
    /// - Removes the entity from its archetype.
    /// - Releases the entity handle.
    /// - Performs swap-remove on component storage as needed
    Despawn {
        /// Entity to be removed from the world.
        entity: Entity,
    },

    /// Despawns many entities.
    DespawnBatch {
        /// Entities to remove from the world.
        entities: Vec<Entity>,
    },

    /// Adds a component to an existing entity.
    ///
    /// ## Behaviour
    /// - Moves the entity to a new archetype that includes the added component.
    /// - The provided value is inserted into the destination archetype.    
    Add {
        /// Target entity receiving the component.        
        entity: Entity,
        /// Identifier of the component type to add.
        component_id: ComponentID,
        /// Component value to insert.
        ///
        /// Must match the registered component type for `component_id`.
        value: Box<dyn Any + Send>,
    },

    /// Removes a component from an existing entity.
    ///
    /// ## Behaviour
    /// - Moves the entity to a new archetype that excludes the component.
    /// - The removed component value is dropped.
    /// - Removing the entity's last component despawns it and reports a
    ///   [`DespawnEvent`].
    /// - An entity without the component is left unchanged.
    Remove {
        /// Target entity losing the component.
        entity: Entity,
        /// Identifier of the component type to remove.
        component_id: ComponentID,
    },

    /// Adds one component to many entities in a single columnar migration.
    ///
    /// The values travel as **one** type-erased `Vec<T>` (no per-value
    /// boxing) and shared component data moves between archetypes in bitwise
    /// row copies under one lock acquisition per column. All live target
    /// entities must currently share one archetype (issue one batch per agent
    /// template). Dead entities are skipped together with their values and
    /// counted in [`CommandEvents::stale`]; in strict mode they fail the
    /// command. For the live entities the batch is atomic - any failure,
    /// including a repeated entity, leaves the world unchanged.
    AddComponentBatch {
        /// Target entities. The live ones are distinct, all in the same
        /// archetype, and none already carries the component.
        entities: Vec<Entity>,
        /// Identifier of the component type to add.
        component_id: ComponentID,
        /// A `Box<dyn Any + Send>` containing a `Vec<T>` with one value per
        /// entity, in `entities` order.
        values: Box<dyn Any + Send>,
        /// Element count recorded at construction for validation.
        len: usize,
    },

    /// Removes one component from many entities in columnar migrations.
    ///
    /// Entities may span archetypes. Entities that do not carry the component
    /// are skipped, and entities left with no component are despawned with a
    /// [`DespawnEvent`], both as for the per-entity [`Remove`](Command::Remove).
    /// Dead entities are skipped and counted in [`CommandEvents::stale`]; in
    /// strict mode they fail the command. The batch is atomic: a dead entity
    /// in strict mode, or a repeated live entity that carries the component,
    /// fails the whole command before anything is changed.
    RemoveComponentBatch {
        /// Target entities.
        entities: Vec<Entity>,
        /// Identifier of the component type to remove.
        component_id: ComponentID,
    },

    /// Overwrites a component value on a specific entity **in place**.
    ///
    /// Unlike [`Add`](Command::Add), `Set` does **not** perform an archetype
    /// transition. The entity's archetype must already contain `component_id`;
    /// if it does not, the command is rejected with an error at apply time.
    ///
    /// ## Behaviour
    /// - No archetype transition. Fails if the entity's current archetype does
    ///   not contain the component.
    /// - The concrete type of `value` is checked against the component registry
    ///   at apply time; a mismatch returns an error.
    /// - Applied during `apply_deferred_commands` while the world is held exclusively.
    ///
    /// ## Visibility
    /// A `Set` emitted in stage N is only visible to systems in stage N+1 or
    /// later - identical to the visibility rules for `Add` / `Remove`. There
    /// is no mid-stage visibility.
    ///
    /// ## Use case
    /// Rare, low-frequency targeted writes (bankruptcy declarations,
    /// administrative fiat, one-off resets) where emitting a message would be
    /// overkill. **Not** a substitute for messaging in hot paths - the boxing
    /// cost dominates above a few thousand calls per tick.
    Set {
        /// Target entity whose component value is being overwritten.
        entity: Entity,
        /// Identifier of the component type to overwrite.
        component_id: ComponentID,
        /// New component value.
        ///
        /// The dynamic type must exactly match the registered storage type for
        /// `component_id`. A mismatch is detected at apply time and returns
        /// `ExecutionError::InternalExecutionError`.
        value: Box<dyn Any + Send>,
    },
}
