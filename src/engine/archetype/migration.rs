//! Entity migration between archetypes.
//!
//! When an entity's component set changes its row moves to the archetype of
//! the new signature. Single-entity moves ([`Archetype::move_row_to_archetype`])
//! and batched moves share one transactional primitive,
//! `Archetype::migrate_rows_batch`:
//!
//! 1. **Locks.** Every source and destination column is write-locked first,
//!    in ascending component order.
//! 2. **Copy phase (fallible).** Shared columns are gather-copied onto the
//!    destination tail bitwise (ownership stays with the source), then the
//!    values of destination-only components are appended. On any failure the
//!    destination is truncated back and nothing else has changed.
//! 3. **Commit phase.** Source rows are swap-removed without running drop
//!    glue, in target order, tracking where back-filled targets move, so the
//!    resulting layout is exactly that of moving the targets one at a time.
//!    Values of source-only components move into scratch columns.
//! 4. **Metadata.** Source and destination metadata and entity locations are
//!    published; only then are the scratch columns, and supplied values no
//!    target uses, dropped, so a panicking `Drop` cannot leave any value owned
//!    twice.
//!
//! No value is boxed except the destination-only values a caller supplies
//! per entity.
//!
//! # Invariants
//!
//! - All component columns remain row-aligned throughout and after a
//!   migration, and both archetypes stay densely packed.
//! - [`EntityShards`] locations agree with storage after a successful move.
//! - A failure before the commit phase leaves both archetypes unchanged. A
//!   failure during the commit phase (an internal invariant violation) may
//!   leak values but never drops one twice.

use std::any::{Any, TypeId};

use smallvec::SmallVec;

use crate::engine::entity::{Entity, EntityLocation, EntityShards};
use crate::engine::error::{AttributeError, ECSError, ECSResult, InternalViolation, MoveError};
use crate::engine::storage::TypeErasedAttribute;
use crate::engine::types::{ChunkID, ComponentID, RowID, WordMap, WordSet, CHUNK_CAP};

use super::core::Archetype;

type ColumnWriteGuard<'a> = parking_lot::RwLockWriteGuard<'a, Box<dyn TypeErasedAttribute>>;

/// Values of one destination-only component of a migration.
pub(crate) enum AddedValues {
    /// A type-erased `Vec<T>` of `supplied` values, and `order[k]`, the index
    /// in that vector of the value for target `k`. Values no target uses are
    /// dropped.
    Column {
        /// Component the values belong to.
        component_id: ComponentID,
        /// The type-erased `Vec<T>`.
        values: Box<dyn Any + Send>,
        /// Number of values in `values`.
        supplied: usize,
        /// Target order into `values`.
        order: Vec<usize>,
    },
    /// One boxed value per target, in target order.
    Boxed {
        /// Component the values belong to.
        component_id: ComponentID,
        /// The boxed values.
        values: Vec<Box<dyn Any>>,
    },
}

impl AddedValues {
    pub(crate) fn component_id(&self) -> ComponentID {
        match self {
            AddedValues::Column { component_id, .. } | AddedValues::Boxed { component_id, .. } => {
                *component_id
            }
        }
    }

    /// Type of the first boxed value that `column` cannot store, found
    /// without consuming any value.
    fn mismatching_type(&self, column: &dyn TypeErasedAttribute) -> Option<TypeId> {
        match self {
            AddedValues::Column { .. } => None,
            AddedValues::Boxed { values, .. } => values
                .iter()
                .map(|value| value.as_ref().type_id())
                .find(|&type_id| type_id != column.element_type_id()),
        }
    }

    /// Moves the targets' values to the end of `column` and returns `(start,
    /// count)`. Values no target uses stay behind.
    fn append_to(
        &mut self,
        column: &mut dyn TypeErasedAttribute,
    ) -> Result<(usize, usize), AttributeError> {
        match self {
            AddedValues::Column {
                values,
                supplied,
                order,
                ..
            } => column.extend_permuted_from_vec_any(values.as_mut(), *supplied, order),
            AddedValues::Boxed { values, .. } => {
                let start = column.length();
                let count = values.len();
                for value in values.drain(..) {
                    column.push_dyn(value)?;
                }
                Ok((start, count))
            }
        }
    }
}

impl Archetype {
    /// Moves one entity's row from this archetype to `destination`.
    ///
    /// `added_components` must supply exactly one value for every component
    /// the destination has and this archetype lacks. Components this
    /// archetype has and the destination lacks are dropped.
    ///
    /// Returns the entity's `(chunk, row)` in the destination.
    ///
    /// ## Errors
    /// - [`MoveError::InconsistentStorage`] if a destination-only component
    ///   has no value.
    /// - [`MoveError::UnexpectedAddedComponent`] if a value is supplied for a
    ///   component that is not destination-only, or twice.
    /// - [`MoveError::PushFailed`] if a value has the wrong type.
    ///
    /// On error both archetypes are unchanged.
    pub fn move_row_to_archetype(
        &mut self,
        destination: &mut Archetype,
        shards: &mut EntityShards,
        entity: Entity,
        source_position: (ChunkID, RowID),
        added_components: Vec<(ComponentID, Box<dyn Any>)>,
    ) -> ECSResult<(ChunkID, RowID)> {
        let mut added: Vec<AddedValues> = Vec::with_capacity(added_components.len());
        for (component_id, value) in added_components {
            if added.iter().any(|a| a.component_id() == component_id) {
                return Err(MoveError::UnexpectedAddedComponent { component_id }.into());
            }
            added.push(AddedValues::Boxed {
                component_id,
                values: vec![value],
            });
        }
        let start = destination.length()?;
        self.migrate_rows_batch(
            destination,
            shards,
            &[(entity, source_position.0, source_position.1)],
            added,
        )?;
        Ok(((start / CHUNK_CAP) as ChunkID, (start % CHUNK_CAP) as RowID))
    }

    /// Migrates `targets` from this archetype into `destination` (see the
    /// module documentation for the transaction).
    ///
    /// `targets` must be unique and carry each entity's current position;
    /// they are moved in the order given. `added` supplies the values of
    /// every destination-only component; every source-only component is
    /// dropped.
    pub(crate) fn migrate_rows_batch(
        &mut self,
        destination: &mut Archetype,
        shards: &mut EntityShards,
        targets: &[(Entity, ChunkID, RowID)],
        mut added: Vec<AddedValues>,
    ) -> ECSResult<()> {
        let count = targets.len();
        if count == 0 {
            return Ok(());
        }

        for a in &added {
            let id = a.component_id();
            if !destination.signature.has(id) || self.signature.has(id) {
                return Err(MoveError::UnexpectedAddedComponent { component_id: id }.into());
            }
        }
        for component_id in destination.signature.iterate_over_components() {
            if !self.signature.has(component_id)
                && !added.iter().any(|a| a.component_id() == component_id)
            {
                return Err(MoveError::InconsistentStorage.into());
            }
        }

        let destination_start = destination.length()?;
        destination.reserve_additional_rows(count)?;
        let rows: SmallVec<[(ChunkID, RowID); 8]> = targets
            .iter()
            .map(|&(_, chunk, row)| (chunk, row))
            .collect();

        let mut source_guards = SmallVec::<[(ComponentID, ColumnWriteGuard<'_>); 8]>::new();
        for (component_id, attr) in self.components.iter() {
            source_guards.push((*component_id, Self::lock_write_move(attr, *component_id)?));
        }
        let mut destination_guards = SmallVec::<[(ComponentID, ColumnWriteGuard<'_>); 8]>::new();
        for (component_id, attr) in destination.components.iter() {
            destination_guards.push((*component_id, Self::lock_write_move(attr, *component_id)?));
        }

        // Added values are type-checked before anything is copied.
        for a in &added {
            let Some((_, guard)) = destination_guards
                .iter()
                .find(|(cid, _)| *cid == a.component_id())
            else {
                return Err(MoveError::InconsistentStorage.into());
            };
            if let Some(actual) = a.mismatching_type(guard.as_ref()) {
                return Err(MoveError::PushFailed {
                    component_id: a.component_id(),
                    source_error: Box::new(AttributeError::from(
                        crate::engine::error::TypeMismatchError {
                            expected: guard.element_type_id(),
                            actual,
                            expected_name: guard.element_type_name(),
                            actual_name: "",
                        },
                    )),
                }
                .into());
            }
        }

        // ------------------------------------------------ copy phase
        let mut copied: SmallVec<[usize; 8]> = SmallVec::new();
        let mut appended: SmallVec<[usize; 8]> = SmallVec::new();
        let mut failure: Option<ECSError> = None;
        for (d, (component_id, destination_guard)) in destination_guards.iter_mut().enumerate() {
            let Some((_, source_guard)) = source_guards.iter().find(|(cid, _)| cid == component_id)
            else {
                continue;
            };
            // SAFETY: `rows` is unique (contract above); the copies are
            // either committed or discarded below.
            let result =
                unsafe { destination_guard.extend_from_rows_dyn(source_guard.as_ref(), &rows) };
            match result {
                Ok((start, n)) if start == destination_start && n == count => copied.push(d),
                Ok(_) => {
                    copied.push(d);
                    failure = Some(MoveError::InconsistentStorage.into());
                    break;
                }
                Err(source_error) => {
                    failure = Some(
                        MoveError::PushFromFailed {
                            component_id: *component_id,
                            source_error: Box::new(source_error),
                        }
                        .into(),
                    );
                    break;
                }
            }
        }
        if failure.is_none() {
            for values in &mut added {
                let component_id = values.component_id();
                let Some(d) = destination_guards
                    .iter()
                    .position(|(cid, _)| *cid == component_id)
                else {
                    failure = Some(MoveError::InconsistentStorage.into());
                    break;
                };
                appended.push(d);
                match values.append_to(destination_guards[d].1.as_mut()) {
                    Ok((start, n)) if start == destination_start && n == count => {}
                    Ok(_) => {
                        failure = Some(MoveError::InconsistentStorage.into());
                        break;
                    }
                    Err(source_error) => {
                        failure = Some(
                            MoveError::PushFailed {
                                component_id,
                                source_error: Box::new(source_error),
                            }
                            .into(),
                        );
                        break;
                    }
                }
            }
        }
        if let Some(error) = failure {
            for &d in &copied {
                let _ = destination_guards[d]
                    .1
                    .truncate_forgotten(destination_start);
            }
            for &d in &appended {
                let _ = destination_guards[d].1.truncate_to(destination_start);
            }
            return Err(error);
        }

        // ------------------------------------------------ commit phase
        // Discards the destination copies (without dropping them) if the
        // commit does not complete.
        struct DiscardCopies<'g, 'a> {
            guards: &'g mut SmallVec<[(ComponentID, ColumnWriteGuard<'a>); 8]>,
            copied: &'g [usize],
            start: usize,
            armed: bool,
        }
        impl Drop for DiscardCopies<'_, '_> {
            fn drop(&mut self) {
                if self.armed {
                    for &d in self.copied {
                        let _ = self.guards[d].1.truncate_forgotten(self.start);
                    }
                }
            }
        }
        let mut discard = DiscardCopies {
            guards: &mut destination_guards,
            copied: &copied,
            start: destination_start,
            armed: true,
        };

        let mut removed_values: SmallVec<[Box<dyn TypeErasedAttribute>; 2]> = SmallVec::new();
        let mut pending_moves: Vec<(Entity, EntityLocation)> = Vec::new();
        // Current positions of targets that a back-fill has moved. Targets in
        // strictly descending order are never back-filled (the back-fill
        // always comes from the current last row), so they need no tracking.
        let mut moved_targets: WordMap<Entity, (ChunkID, RowID)> = WordMap::default();
        let descending = rows.windows(2).all(|w| w[0] > w[1]);
        let target_set: Option<WordSet<Entity>> =
            (count > 1 && !descending).then(|| targets.iter().map(|&(e, _, _)| e).collect());
        {
            let mut meta = self
                .meta
                .write()
                .map_err(|_| ECSError::from(InternalViolation::ArchetypeMetaLockPoisoned))?;
            for &(entity, chunk0, row0) in targets {
                let (chunk, row) = moved_targets.remove(&entity).unwrap_or((chunk0, row0));
                let mut moved_from: Option<(ChunkID, RowID)> = None;
                let mut sink = 0usize;
                for (k, (component_id, guard)) in source_guards.iter_mut().enumerate() {
                    let position = if destination.signature.has(*component_id) {
                        // SAFETY: the copy phase moved this row's bytes into
                        // the destination column, which now owns them.
                        unsafe { guard.as_mut().swap_remove_forgotten_dyn(chunk, row) }
                    } else {
                        if removed_values.len() == sink {
                            removed_values.push(guard.empty_like());
                        }
                        let moved = removed_values[sink]
                            .push_from_dyn(guard.as_mut(), chunk, row)
                            .map(|(_, moved)| moved);
                        sink += 1;
                        moved
                    }
                    .map_err(|source_error| MoveError::SwapRemoveError {
                        component_id: *component_id,
                        source_error: Box::new(source_error),
                    })?;
                    if k == 0 {
                        moved_from = position;
                    } else if position != moved_from {
                        return Err(MoveError::InconsistentSwapInfo.into());
                    }
                }

                Self::ensure_row(&mut meta, chunk as usize, row as usize);
                if let Some((moved_chunk, moved_row)) = moved_from {
                    let moved_entity =
                        meta.entity_positions[moved_chunk as usize][moved_row as usize];
                    if moved_entity == Entity::PLACEHOLDER {
                        return Err(InternalViolation::DespawnMovedSlotMissingEntity.into());
                    }
                    meta.entity_positions[chunk as usize][row as usize] = moved_entity;
                    meta.entity_positions[moved_chunk as usize][moved_row as usize] =
                        Entity::PLACEHOLDER;
                    if target_set
                        .as_ref()
                        .is_some_and(|t| t.contains(&moved_entity))
                    {
                        moved_targets.insert(moved_entity, (chunk, row));
                    }
                    pending_moves.push((
                        moved_entity,
                        EntityLocation {
                            archetype: self.archetype_id,
                            chunk,
                            row,
                        },
                    ));
                } else {
                    meta.entity_positions[chunk as usize][row as usize] = Entity::PLACEHOLDER;
                }
                meta.length -= 1;
            }
            if meta.length == 0 {
                meta.entity_positions.clear();
            }
        }
        discard.armed = false;
        drop(discard);
        drop(destination_guards);
        drop(source_guards);

        let migrated: SmallVec<[Entity; 8]> =
            targets.iter().map(|&(entity, _, _)| entity).collect();
        destination.commit_batch_rows(destination_start, &migrated)?;

        // Back-filled source entities first (order-preserving for chained
        // moves), then the migrated entities' destination rows.
        for (offset, &entity) in migrated.iter().enumerate() {
            let index = destination_start + offset;
            pending_moves.push((
                entity,
                EntityLocation {
                    archetype: destination.archetype_id,
                    chunk: (index / CHUNK_CAP) as ChunkID,
                    row: (index % CHUNK_CAP) as RowID,
                },
            ));
        }
        shards
            .set_locations(&pending_moves)
            .map_err(ECSError::from)?;

        // Removed and unused values are dropped last, once the world is
        // consistent.
        drop(removed_values);
        drop(added);
        Ok(())
    }
}
