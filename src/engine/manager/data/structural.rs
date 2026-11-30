//! Single-entity structural changes: adding, removing and overwriting one
//! component of one entity.

use super::*;

impl ECSData {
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

        let Some(location) = self.shards.get_location(entity) else {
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
        self.migrate_rows(
            source_id,
            destination_id,
            &[(entity, location.chunk, location.row)],
            vec![AddedValues::Boxed {
                component_id: added_component_id,
                values: vec![added_value],
            }],
        )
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

        let Some(location) = self.shards.get_location(entity) else {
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
            self.mark_removed_rows(source_id, [(location.chunk, location.row)]);
            self.archetypes[source_id as usize].despawn_on(&mut self.shards, entity)?;
            return Ok(RemoveOutcome::Despawned);
        }

        let destination_id = self.destination_for(source_id, removed_component_id, false)?;
        self.migrate_rows(
            source_id,
            destination_id,
            &[(entity, location.chunk, location.row)],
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
            .get_location(entity)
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

        #[cfg(feature = "gpu")]
        {
            let row = location.chunk as usize * CHUNK_CAP + location.row as usize;
            self.dirty
                .mark_rows(location.archetype, component_id, row..row + 1);
        }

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
}
