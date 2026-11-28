//! Entity migration between archetypes.
//!
//! This module implements [`Archetype::move_row_to_archetype`], the single
//! production migration surface used when an entity's signature changes - i.e.
//! when components are added to or removed from a live entity.
//!
//! # Overview
//!
//! Archetypes store component data in dense, column-oriented storage. When an
//! entity's component set changes, its data cannot remain in the same archetype;
//! it must be relocated to the archetype whose signature matches the new set.
//! This module orchestrates that relocation through one transactional path:
//!
//! 1. **Signature analysis** - bit-level intersection of source and destination
//!    signatures to classify each component as shared, source-only, or
//!    destination-only.
//! 2. **Preflight** - validate source metadata, destination append position,
//!    expected swap-remove position, and all required component columns before
//!    any storage is mutated.
//! 3. **Storage movement** - move shared values, append destination-only
//!    values, and remove source-only values while recording enough undo data
//!    to roll back any storage-phase failure.
//! 4. **Metadata commit** - after all column locks are dropped, publish the new
//!    entity locations and update archetype lengths.
//!
//! Entity metadata and global location tracking ([`EntityShards`]) are reconciled
//! after all component data has moved, including any entity displaced by a
//! swap-remove.
//!
//! # Invariants
//!
//! - All component columns remain row-aligned throughout and after a migration.
//! - Both source and destination archetypes remain densely packed at all times.
//! - [`EntityShards`] location data is consistent with component storage after
//!   a successful migration.
//! - Storage-phase errors are rolled back before returning. Metadata commit
//!   errors can only occur after storage has moved; preflight validates the
//!   metadata shape up front to make that path an internal failure case rather
//!   than a recoverable migration branch.
//!
//! # Locking
//!
//! Each phase acquires per-column write locks as needed and releases them before
//! the next phase begins, respecting the global ascending [`ComponentID`] lock
//! ordering contract and avoiding deadlock. Archetype metadata locks are taken
//! only after all column locks have been dropped.

use std::any::Any;

use crate::engine::types::{ChunkID, ComponentID, RowID, CHUNK_CAP, SIGNATURE_SIZE};

use crate::engine::entity::{Entity, EntityLocation, EntityShards};

use crate::engine::component::iter_bits_from_words;

use crate::engine::error::{ECSError, ECSResult, InternalViolation, MoveError};
use crate::engine::storage::{MovedStoragePosition, StoragePosition, TypeErasedAttribute};

use smallvec::SmallVec;

type ColumnWriteGuard<'a> = parking_lot::RwLockWriteGuard<'a, Box<dyn TypeErasedAttribute>>;

/// Values of the one destination-only component of a migration.
pub(crate) enum AddedValues {
    /// A type-erased `Vec<T>` with one value per target, and `order[k]`, the
    /// index in that vector of the value for the `k`-th processed target.
    Column {
        /// Component the values belong to.
        component_id: ComponentID,
        /// The type-erased `Vec<T>`.
        values: Box<dyn Any + Send>,
        /// Processed-target order into `values`.
        order: Vec<usize>,
    },
    /// One boxed value for a single-target migration.
    Single {
        /// Component the value belongs to.
        component_id: ComponentID,
        /// The boxed value.
        value: Box<dyn Any>,
    },
}

impl AddedValues {
    fn component_id(&self) -> ComponentID {
        match self {
            AddedValues::Column { component_id, .. } | AddedValues::Single { component_id, .. } => {
                *component_id
            }
        }
    }

    /// Appends the values to `column` and returns `(start, count)`.
    fn append_to(
        self,
        column: &mut dyn TypeErasedAttribute,
    ) -> Result<(usize, usize), crate::engine::error::AttributeError> {
        match self {
            AddedValues::Column { values, order, .. } => {
                column.extend_permuted_from_vec_any(values, &order)
            }
            AddedValues::Single { value, .. } => {
                let start = column.length();
                column.push_dyn(value)?;
                Ok((start, 1))
            }
        }
    }
}

use super::core::Archetype;

#[cfg(test)]
type MoveRowOutcome = (StoragePosition, MovedStoragePosition);

struct SharedMoveRecord {
    component_id: ComponentID,
    destination_position: StoragePosition,
    source_moved_from: MovedStoragePosition,
}

struct DestinationPushRecord {
    component_id: ComponentID,
    destination_position: StoragePosition,
}

struct SourceRemovalRecord {
    component_id: ComponentID,
    value: Option<Box<dyn Any>>,
    source_moved_from: MovedStoragePosition,
}

impl Archetype {
    /// Moves component data shared between source and destination archetypes.
    ///
    /// ## Purpose
    /// Transfers component rows that exist in both archetypes during an entity
    /// migration, preserving dense storage and row alignment.
    ///
    /// ## Behaviour
    /// - Shared components are moved using `push_from_dyn`.
    /// - The first successful move determines the destination `(chunk, row)`.
    /// - All subsequent moves must resolve to the same location.
    /// - Swap-remove behaviour is tracked to update entity metadata correctly.
    ///
    /// ## Errors
    /// - `InconsistentStorage` if component columns are missing.
    /// - `PushFromFailed` if backend storage transfer fails.
    /// - `RowMisalignment` if components disagree on row placement.
    /// - `InconsistentSwapInfo` if swap metadata differs between columns.
    /// - `NoComponentsMoved` if no shared components exist.
    ///
    /// # Safety
    ///
    /// This function acquires two column write locks per shared component
    /// (one on the source archetype, one on the destination).  Deadlock is
    /// impossible because:
    ///
    /// (a) The caller provides `&mut self` (source) and `&mut destination`,
    ///     which are guaranteed to be distinct by `get_archetype_pair_mut`.
    ///     Therefore, the two `LockedAttribute` references always point to
    ///     different `RwLock` instances - there is no self-deadlock risk.
    ///
    /// (b) Structural mutations are serialized by phase discipline: this
    ///     function is only reachable during the exclusive write phase.
    ///     No concurrent iteration or migration can be acquiring locks on
    ///     these same archetypes in the opposite direction.
    ///
    /// (c) Within each archetype the sorted `components` vec naturally
    ///     ensures ascending `ComponentID` order when iterated, matching
    ///     the global lock-ordering contract.
    #[cfg(test)]
    pub fn move_row_across_shared_components(
        &mut self,
        destination: &mut Archetype,
        source_position: (ChunkID, RowID),
        shared_components: Vec<ComponentID>,
    ) -> Result<MoveRowOutcome, MoveError> {
        let (source_chunk, source_row) = source_position;
        let mut destination_position: Option<StoragePosition> = None;
        let mut swap_information: MovedStoragePosition = None;

        for component_id in shared_components {
            if !self.signature.has(component_id) || !destination.signature.has(component_id) {
                continue;
            }

            let src_attr = self
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;
            let dst_attr = destination
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;

            let mut src_guard = Self::lock_write_move(src_attr, component_id)?;
            let mut dst_guard = Self::lock_write_move(dst_attr, component_id)?;

            let ((dst_chunk, dst_row), moved_from) = dst_guard
                .as_mut()
                .push_from_dyn(src_guard.as_mut(), source_chunk, source_row)
                .map_err(|e| MoveError::PushFromFailed {
                    component_id,
                    source_error: e,
                })?;

            match destination_position {
                Some(pos) if pos != (dst_chunk, dst_row) => {
                    return Err(MoveError::RowMisalignment {
                        expected: pos,
                        got: (dst_chunk, dst_row),
                        component_id,
                    });
                }
                None => destination_position = Some((dst_chunk, dst_row)),
                _ => {}
            }

            if let Some(moved_from_info) = moved_from {
                match swap_information {
                    Some(existing) if existing != moved_from_info => {
                        return Err(MoveError::InconsistentSwapInfo);
                    }
                    None => swap_information = Some(moved_from_info),
                    _ => {}
                }
            }
        }

        let destination_position = destination_position.ok_or(MoveError::NoComponentsMoved)?;
        Ok((destination_position, swap_information))
    }

    /// Inserts newly added component values into the destination archetype at a fixed row.
    ///
    /// ## Purpose
    /// Completes entity migration by inserting component values that exist only
    /// in the destination archetype.
    ///
    /// ## Behaviour
    /// - Each component value is inserted using `push_dyn`.
    /// - All inserts must resolve to the exact same `(chunk, row)` location.
    ///
    /// ## Errors
    /// - `InconsistentStorage` if a required component column is missing.
    /// - `PushFailed` if backend storage insertion fails.
    /// - `RowMisalignment` if component columns disagree on row placement.
    #[cfg(test)]
    pub fn add_row_in_components_at_destination(
        &mut self,
        destination: &mut Archetype,
        destination_position: (ChunkID, RowID),
        added_components: Vec<(ComponentID, Box<dyn Any>)>,
    ) -> Result<(), MoveError> {
        let (dst_chunk, dst_row) = destination_position;

        for (component_id, value) in added_components {
            if !destination.signature.has(component_id) {
                continue;
            }

            let dst_attr = destination
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;

            let mut dst_guard = Self::lock_write_move(dst_attr, component_id)?;

            let (chunk, row) =
                dst_guard
                    .as_mut()
                    .push_dyn(value)
                    .map_err(|e| MoveError::PushFailed {
                        component_id,
                        source_error: e,
                    })?;

            if (chunk, row) != (dst_chunk, dst_row) {
                return Err(MoveError::RowMisalignment {
                    expected: (dst_chunk, dst_row),
                    got: (chunk, row),
                    component_id,
                });
            }
        }

        Ok(())
    }

    /// Removes source-only component values from the archetype during entity migration.
    ///
    /// ## Purpose
    /// Deletes component data that does not exist in the destination archetype
    /// while keeping component columns densely packed.
    ///
    /// ## Behaviour
    /// - Uses `swap_remove` for compact storage.
    /// - All components must report identical swap positions.
    ///
    /// ## Errors
    /// - `InconsistentStorage` if a component column is missing.
    /// - `SwapRemoveError` if storage removal fails.
    /// - `InconsistentSwapInfo` if component columns disagree on swap behavior.
    #[cfg(test)]
    pub fn remove_row_in_components_at_source(
        &mut self,
        source_position: (ChunkID, RowID),
        removed_components: &[ComponentID],
        source_swap_position: Option<(ChunkID, RowID)>,
    ) -> Result<(), MoveError> {
        let (src_chunk, src_row) = source_position;

        for &component_id in removed_components {
            if !self.signature.has(component_id) {
                continue;
            }

            let src_attr = self
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;

            let mut src_guard = Self::lock_write_move(src_attr, component_id)?;

            let moved_from = src_guard
                .as_mut()
                .swap_remove_dyn(src_chunk, src_row)
                .map_err(|e| MoveError::SwapRemoveError {
                    component_id,
                    source_error: e,
                })?;

            if let Some(moved_from) = moved_from {
                if let Some(expected) = source_swap_position {
                    if expected != moved_from {
                        return Err(MoveError::InconsistentSwapInfo);
                    }
                }
            }
        }

        Ok(())
    }

    /// Updates entity metadata after a row is moved between archetypes.
    ///
    /// ## Purpose
    /// Synchronizes `entity_positions` and global entity location tracking
    /// after component data has been relocated.
    ///
    /// ## Behaviour
    /// - Writes the entity ID into the destination archetype metadata.
    /// - Updates the entity's global location in `EntityShards`.
    /// - Fixes metadata for any entity relocated via swap-remove.
    ///
    /// ## Errors
    /// - `MetadataFailure` if internal entity tracking is inconsistent.
    pub fn update_entity_on_row_move(
        &mut self,
        destination: &mut Archetype,
        source_position: (ChunkID, RowID),
        destination_position: (ChunkID, RowID),
        source_swap_position: Option<(ChunkID, RowID)>,
        shards: &EntityShards,
        entity: Entity,
    ) -> Result<(), MoveError> {
        let (destination_chunk, destination_row) = destination_position;
        let (source_chunk, source_row) = source_position;

        {
            let mut dest_meta =
                destination
                    .meta
                    .write()
                    .map_err(|_| MoveError::MetadataFailure {
                        entity: None,
                        source_archetype: None,
                        destination_archetype: None,
                    })?;
            Self::ensure_capacity(&mut dest_meta, destination_chunk as usize + 1);
            dest_meta.entity_positions[destination_chunk as usize][destination_row as usize] =
                entity;
        }

        shards
            .set_location(
                entity,
                EntityLocation {
                    archetype: destination.archetype_id,
                    chunk: destination_chunk,
                    row: destination_row,
                },
            )
            .map_err(|_| MoveError::MetadataFailure {
                entity: None,
                source_archetype: None,
                destination_archetype: None,
            })?;

        let mut src_meta = self.meta.write().map_err(|_| MoveError::MetadataFailure {
            entity: None,
            source_archetype: None,
            destination_archetype: None,
        })?;

        match source_swap_position {
            Some((last_chunk, last_row)) => {
                Self::ensure_capacity(&mut src_meta, last_chunk as usize + 1);

                let swapped_entity =
                    src_meta.entity_positions[last_chunk as usize][last_row as usize];
                if swapped_entity == Entity::PLACEHOLDER {
                    return Err(MoveError::MetadataFailure {
                        entity: None,
                        source_archetype: None,
                        destination_archetype: None,
                    });
                }

                src_meta.entity_positions[source_chunk as usize][source_row as usize] =
                    swapped_entity;

                shards
                    .set_location(
                        swapped_entity,
                        EntityLocation {
                            archetype: self.archetype_id,
                            chunk: source_chunk,
                            row: source_row,
                        },
                    )
                    .map_err(|_| MoveError::MetadataFailure {
                        entity: None,
                        source_archetype: None,
                        destination_archetype: None,
                    })?;

                src_meta.entity_positions[last_chunk as usize][last_row as usize] =
                    Entity::PLACEHOLDER;
            }
            None => {
                src_meta.entity_positions[source_chunk as usize][source_row as usize] =
                    Entity::PLACEHOLDER;
            }
        }

        Ok(())
    }

    /// Moves an entity's component row from this archetype to another.
    ///
    /// ## Purpose
    /// Transfers an entity between archetypes when its component signature changes,
    /// constructing a new row in the destination archetype that exactly matches
    /// the destination signature.
    ///
    /// This is the core operation used when components are added to or removed
    /// from an entity.
    ///
    /// ## Behaviour
    ///
    /// The move is performed in four ordered phases:
    ///
    /// 1. **Signature Analysis**
    ///    - Computes the set of components shared between source and destination.
    ///    - Computes components present only in the source (to be removed).
    ///    - Computes components present only in the destination (to be added).
    ///
    /// 2. **Shared Component Transfer**
    ///    - For each shared component, the value at `source_position` is moved
    ///      into the destination archetype using `push_from_dyn`.
    ///    - The first successful transfer determines the destination `(chunk, row)`.
    ///    - All subsequent transfers must resolve to the same location.
    ///    - Any swap-remove performed during transfer is recorded.
    ///
    /// 3. **Destination-Only Component Insertion**
    ///    - Components that exist only in the destination archetype are inserted
    ///      using values supplied in `added_components`.
    ///    - All insertions must target the previously established destination row.
    ///
    /// 4. **Source-Only Component Removal**
    ///    - Components that exist only in the source archetype are removed using
    ///      `swap_remove`, preserving dense storage.
    ///    - All removals must agree on swap behaviour.
    ///
    /// After component data movement:
    /// - Entity metadata is updated in both archetypes.
    /// - Any entity relocated via swap-remove has its location corrected.
    /// - Archetype entity counts are updated.
    ///
    /// ## Parameters
    /// - `destination`: Target archetype whose signature the entity will match.
    /// - `shards`: Global entity registry used to update entity locations.
    /// - `entity`: The entity being moved.
    /// - `source_position`: The `(chunk, row)` of the entity in the source archetype.
    /// - `added_components`: Component values required by the destination archetype
    ///   but not present in the source.
    ///
    /// ## Returns
    /// Returns the `(chunk, row)` of the entity in the destination archetype.
    ///
    /// ## Errors
    /// - `InconsistentStorage` if required component columns are missing or
    ///   `added_components` does not supply all required destination-only values.
    /// - `PushFromFailed` if transferring shared component data fails.
    /// - `PushFailed` if inserting destination-only components fails.
    /// - `SwapRemoveError` if removing source-only components fails.
    /// - `RowMisalignment` if component columns disagree on row placement.
    /// - `InconsistentSwapInfo` if swap-remove metadata differs between components.
    /// - `MetadataFailure` if entity location tracking becomes inconsistent.
    ///
    /// ## Invariants
    /// - All component columns remain row-aligned.
    /// - Source and destination archetypes remain densely packed.
    /// - Entity location metadata is always consistent with component storage.
    ///
    /// ## Failure semantics
    ///
    /// Component moves are transactional at the storage level. If any storage
    /// phase fails before metadata commit, every moved or appended value is
    /// rolled back before the error is returned.
    pub fn move_row_to_archetype(
        &mut self,
        destination: &mut Archetype,
        shards: &EntityShards,
        entity: Entity,
        source_position: (ChunkID, RowID),
        mut added_components: Vec<(ComponentID, Box<dyn Any>)>,
    ) -> ECSResult<(ChunkID, RowID)> {
        let mut shared_words = [0u64; SIGNATURE_SIZE];
        let mut source_only_words = [0u64; SIGNATURE_SIZE];
        let mut destination_only_words = [0u64; SIGNATURE_SIZE];

        for i in 0..SIGNATURE_SIZE {
            let a = self.signature.components[i];
            let b = destination.signature.components[i];

            shared_words[i] = a & b;
            source_only_words[i] = a & !b;
            destination_only_words[i] = b & !a;
        }

        let shared_components: Vec<ComponentID> = iter_bits_from_words(&shared_words).collect();

        let source_only_components: Vec<ComponentID> =
            iter_bits_from_words(&source_only_words).collect();

        let destination_only_components: Vec<ComponentID> =
            iter_bits_from_words(&destination_only_words).collect();

        let mut destination_only_values: Vec<(ComponentID, Box<dyn Any>)> =
            Vec::with_capacity(destination_only_components.len());

        for &need_id in &destination_only_components {
            if let Some(pos) = added_components.iter().position(|(id, _)| *id == need_id) {
                let (_id, val) = added_components.swap_remove(pos);
                destination_only_values.push((need_id, val));
            } else {
                return Err(MoveError::InconsistentStorage.into());
            }
        }

        self.preflight_migration(
            destination,
            entity,
            source_position,
            &shared_components,
            &source_only_components,
            &destination_only_values,
        )?;

        let destination_position = Self::append_position_for_len(destination.length()?)?;
        let expected_source_swap =
            Self::swap_position_for_removal(self.length()?, source_position)?;

        let mut shared_records = Vec::new();
        let mut added_records = Vec::new();
        let mut removed_records = Vec::new();

        for &component_id in &shared_components {
            let src_attr = self
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;
            let dst_attr = destination
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;

            let mut src_guard = Self::lock_write_move(src_attr, component_id)?;
            let (value, source_moved_from) = src_guard
                .take_swap_remove_dyn(source_position.0, source_position.1)
                .map_err(|e| MoveError::SwapRemoveError {
                    component_id,
                    source_error: e,
                })?;

            if source_moved_from != expected_source_swap {
                let _ = src_guard.restore_swap_removed_dyn(
                    source_position.0,
                    source_position.1,
                    value,
                    source_moved_from,
                );
                drop(src_guard);
                Self::rollback_migration(
                    self,
                    destination,
                    source_position,
                    &mut shared_records,
                    &mut added_records,
                    &mut removed_records,
                );
                return Err(MoveError::InconsistentSwapInfo.into());
            }
            drop(src_guard);

            let mut dst_guard = Self::lock_write_move(dst_attr, component_id)?;
            let pushed = dst_guard
                .push_dyn(value)
                .map_err(|e| MoveError::PushFailed {
                    component_id,
                    source_error: e,
                });

            match pushed {
                Ok(pos) if pos == destination_position => {
                    shared_records.push(SharedMoveRecord {
                        component_id,
                        destination_position: pos,
                        source_moved_from,
                    });
                }
                Ok(pos) => {
                    let value = dst_guard.pop_last_dyn(pos).ok();
                    drop(dst_guard);
                    if let Some(value) = value {
                        if let Some(src_attr) = self.find_component(component_id) {
                            if let Ok(mut src_guard) = Self::lock_write_move(src_attr, component_id)
                            {
                                let _ = src_guard.restore_swap_removed_dyn(
                                    source_position.0,
                                    source_position.1,
                                    value,
                                    source_moved_from,
                                );
                            }
                        }
                    }
                    Self::rollback_migration(
                        self,
                        destination,
                        source_position,
                        &mut shared_records,
                        &mut added_records,
                        &mut removed_records,
                    );
                    return Err(MoveError::RowMisalignment {
                        expected: destination_position,
                        got: pos,
                        component_id,
                    }
                    .into());
                }
                Err(error) => {
                    drop(dst_guard);
                    Self::rollback_migration(
                        self,
                        destination,
                        source_position,
                        &mut shared_records,
                        &mut added_records,
                        &mut removed_records,
                    );
                    return Err(error.into());
                }
            }
        }

        for (component_id, value) in destination_only_values {
            let dst_attr = destination
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;
            let mut dst_guard = Self::lock_write_move(dst_attr, component_id)?;
            let pushed = dst_guard
                .push_dyn(value)
                .map_err(|e| MoveError::PushFailed {
                    component_id,
                    source_error: e,
                });

            match pushed {
                Ok(pos) if pos == destination_position => {
                    added_records.push(DestinationPushRecord {
                        component_id,
                        destination_position: pos,
                    });
                }
                Ok(pos) => {
                    let _ = dst_guard.pop_last_dyn(pos);
                    drop(dst_guard);
                    Self::rollback_migration(
                        self,
                        destination,
                        source_position,
                        &mut shared_records,
                        &mut added_records,
                        &mut removed_records,
                    );
                    return Err(MoveError::RowMisalignment {
                        expected: destination_position,
                        got: pos,
                        component_id,
                    }
                    .into());
                }
                Err(error) => {
                    drop(dst_guard);
                    Self::rollback_migration(
                        self,
                        destination,
                        source_position,
                        &mut shared_records,
                        &mut added_records,
                        &mut removed_records,
                    );
                    return Err(error.into());
                }
            }
        }

        for &component_id in &source_only_components {
            let src_attr = self
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;
            let mut src_guard = Self::lock_write_move(src_attr, component_id)?;
            let (value, source_moved_from) = src_guard
                .take_swap_remove_dyn(source_position.0, source_position.1)
                .map_err(|e| MoveError::SwapRemoveError {
                    component_id,
                    source_error: e,
                })?;

            if source_moved_from != expected_source_swap {
                let _ = src_guard.restore_swap_removed_dyn(
                    source_position.0,
                    source_position.1,
                    value,
                    source_moved_from,
                );
                drop(src_guard);
                Self::rollback_migration(
                    self,
                    destination,
                    source_position,
                    &mut shared_records,
                    &mut added_records,
                    &mut removed_records,
                );
                return Err(MoveError::InconsistentSwapInfo.into());
            }

            removed_records.push(SourceRemovalRecord {
                component_id,
                value: Some(value),
                source_moved_from,
            });
        }

        self.update_entity_on_row_move(
            destination,
            source_position,
            destination_position,
            expected_source_swap,
            shards,
            entity,
        )?;

        // NOTE: Metadata lock is acquired only after all column locks (from the
        // phases above) have been dropped, respecting the lock ordering contract.
        {
            let mut dmeta = destination
                .meta
                .write()
                .map_err(|_| ECSError::from(InternalViolation::ArchetypeMetaLockPoisoned))?;
            dmeta.length += 1;
        }

        {
            let mut smeta = self
                .meta
                .write()
                .map_err(|_| ECSError::from(InternalViolation::ArchetypeMetaLockPoisoned))?;
            smeta.length = smeta.length.saturating_sub(1);
            if smeta.length == 0 {
                smeta.entity_positions.clear();
            }
        }

        Ok(destination_position)
    }

    /// Migrates a batch of rows from this archetype into `destination` in a
    /// copy-then-commit transaction, without per-value boxing.
    ///
    /// ## Contract (enforced by the caller, `ECSData`)
    /// - `targets` is sorted **descending** by linear row index and free of
    ///   duplicates, so each commit-phase swap-remove's back-fill row (always
    ///   the current last row) is never itself a pending target and the
    ///   preflighted positions stay valid throughout.
    /// - `added` carries the values of the one destination-only component, if
    ///   any; `removed` names the one source-only component, if any. Every
    ///   other column is shared.
    ///
    /// ## Transaction
    /// Every source and destination column lock is taken first, in ascending
    /// component order.
    ///
    /// **Copy phase (fallible):** each shared column is gather-copied onto the
    /// destination tail (ownership stays with the source), then the added
    /// values are appended (ownership moves). On failure the destination is
    /// truncated back and the source is untouched: the batch is a no-op.
    ///
    /// **Commit phase:** source rows are swap-removed without running drop
    /// glue - shared values are now owned by the destination, and removed
    /// values move into a scratch column. Only after source metadata,
    /// destination metadata and entity locations are committed is the scratch
    /// column dropped, so a panicking `Drop` cannot leave any value owned
    /// twice. If the commit fails part-way, the destination copies are
    /// discarded without dropping them: values may leak, but none is dropped
    /// twice.
    pub(crate) fn migrate_rows_batch(
        &mut self,
        destination: &mut Archetype,
        shards: &EntityShards,
        targets: &[(Entity, ChunkID, RowID)],
        added: Option<AddedValues>,
        removed: Option<ComponentID>,
    ) -> ECSResult<()> {
        let count = targets.len();
        if count == 0 {
            return Ok(());
        }
        debug_assert!(
            targets
                .windows(2)
                .all(|w| (w[0].1, w[0].2) > (w[1].1, w[1].2)),
            "targets must be unique and sorted descending"
        );

        let destination_start = destination.length()?;
        destination.reserve_additional_rows(count)?;
        let rows: SmallVec<[(ChunkID, RowID); 8]> = targets
            .iter()
            .map(|&(_, chunk, row)| (chunk, row))
            .collect();
        let added_id = added.as_ref().map(AddedValues::component_id);

        let mut source_guards = SmallVec::<[_; 8]>::new();
        for (component_id, attr) in self.components.iter() {
            source_guards.push((*component_id, Self::lock_write_move(attr, *component_id)?));
        }
        let mut destination_guards = SmallVec::<[_; 8]>::new();
        for (component_id, attr) in destination.components.iter() {
            destination_guards.push((*component_id, Self::lock_write_move(attr, *component_id)?));
        }

        // ------------------------------------------------ copy phase
        let mut copied: SmallVec<[usize; 8]> = SmallVec::new();
        let mut failure: Option<ECSError> = None;
        for (d, (component_id, destination_guard)) in destination_guards.iter_mut().enumerate() {
            if Some(*component_id) == added_id {
                continue;
            }
            let Some((_, source_guard)) = source_guards.iter().find(|(cid, _)| cid == component_id)
            else {
                failure = Some(MoveError::InconsistentStorage.into());
                break;
            };
            // SAFETY: `rows` is unique and sorted descending (contract above).
            let result =
                unsafe { destination_guard.extend_from_rows_dyn(source_guard.as_ref(), &rows) };
            match result {
                Ok((start, appended)) if start == destination_start && appended == count => {
                    copied.push(d);
                }
                Ok(_) => {
                    copied.push(d);
                    failure = Some(MoveError::InconsistentStorage.into());
                    break;
                }
                Err(source_error) => {
                    failure = Some(
                        MoveError::PushFromFailed {
                            component_id: *component_id,
                            source_error,
                        }
                        .into(),
                    );
                    break;
                }
            }
        }
        let mut added_index: Option<usize> = None;
        if failure.is_none() {
            if let Some(values) = added {
                let component_id = values.component_id();
                match destination_guards
                    .iter_mut()
                    .position(|(cid, _)| *cid == component_id)
                {
                    None => failure = Some(MoveError::InconsistentStorage.into()),
                    Some(d) => {
                        added_index = Some(d);
                        let guard = &mut destination_guards[d].1;
                        let result = values.append_to(guard.as_mut());
                        match result {
                            Ok((start, appended))
                                if start == destination_start && appended == count => {}
                            Ok(_) => failure = Some(MoveError::InconsistentStorage.into()),
                            Err(source_error) => {
                                failure = Some(
                                    MoveError::PushFailed {
                                        component_id,
                                        source_error,
                                    }
                                    .into(),
                                )
                            }
                        }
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
            if let Some(d) = added_index {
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

        let mut removed_values: Option<Box<dyn TypeErasedAttribute>> = None;
        let mut pending_moves: Vec<(Entity, EntityLocation)> = Vec::new();
        {
            let mut meta = self
                .meta
                .write()
                .map_err(|_| ECSError::from(InternalViolation::ArchetypeMetaLockPoisoned))?;
            for &(_entity, chunk, row) in targets {
                let mut moved_from: Option<(ChunkID, RowID)> = None;
                for (k, (component_id, guard)) in source_guards.iter_mut().enumerate() {
                    let position = if Some(*component_id) == removed {
                        let sink = removed_values.get_or_insert_with(|| guard.empty_like());
                        sink.push_from_dyn(guard.as_mut(), chunk, row)
                            .map(|(_, moved)| moved)
                    } else {
                        // SAFETY: the copy phase moved this row's bytes into
                        // the destination column, which now owns them.
                        unsafe { guard.as_mut().swap_remove_forgotten_dyn(chunk, row) }
                    }
                    .map_err(|source_error| MoveError::SwapRemoveError {
                        component_id: *component_id,
                        source_error,
                    })?;
                    if k == 0 {
                        moved_from = position;
                    } else if position != moved_from {
                        return Err(MoveError::InconsistentSwapInfo.into());
                    }
                }

                Self::ensure_capacity(&mut meta, chunk as usize + 1);
                if let Some((moved_chunk, moved_row)) = moved_from {
                    let moved_entity =
                        meta.entity_positions[moved_chunk as usize][moved_row as usize];
                    if moved_entity == Entity::PLACEHOLDER {
                        return Err(InternalViolation::DespawnMovedSlotMissingEntity.into());
                    }
                    meta.entity_positions[chunk as usize][row as usize] = moved_entity;
                    pending_moves.push((
                        moved_entity,
                        EntityLocation {
                            archetype: self.archetype_id,
                            chunk,
                            row,
                        },
                    ));
                    meta.entity_positions[moved_chunk as usize][moved_row as usize] =
                        Entity::PLACEHOLDER;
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
            .set_locations_grouped(&pending_moves)
            .map_err(ECSError::from)?;

        // Removed values are dropped last, once the world is consistent.
        drop(removed_values);
        Ok(())
    }

    fn preflight_migration(
        &self,
        destination: &Archetype,
        entity: Entity,
        source_position: (ChunkID, RowID),
        shared_components: &[ComponentID],
        source_only_components: &[ComponentID],
        destination_only_values: &[(ComponentID, Box<dyn Any>)],
    ) -> Result<(), MoveError> {
        let source_len = self.length().map_err(|_| MoveError::InconsistentStorage)?;
        let destination_position =
            Self::append_position_for_len(destination.length().map_err(|_| {
                MoveError::MetadataFailure {
                    entity: Some(entity.to_raw()),
                    source_archetype: Some(self.archetype_id),
                    destination_archetype: Some(destination.archetype_id),
                }
            })?)?;

        let source_index = source_position.0 as usize * CHUNK_CAP + source_position.1 as usize;
        if source_index >= source_len {
            return Err(MoveError::InconsistentStorage);
        }

        let source_swap = Self::swap_position_for_removal(source_len, source_position)?;

        {
            let src_meta = self.meta.read().map_err(|_| MoveError::MetadataFailure {
                entity: Some(entity.to_raw()),
                source_archetype: Some(self.archetype_id),
                destination_archetype: Some(destination.archetype_id),
            })?;
            let source_slot = src_meta
                .entity_positions
                .get(source_position.0 as usize)
                .and_then(|chunk| chunk.get(source_position.1 as usize))
                .copied()
                .filter(|entity| *entity != Entity::PLACEHOLDER);
            if source_slot != Some(entity) {
                return Err(MoveError::MetadataFailure {
                    entity: Some(entity.to_raw()),
                    source_archetype: Some(self.archetype_id),
                    destination_archetype: Some(destination.archetype_id),
                });
            }
            if let Some((chunk, row)) = source_swap {
                let swapped_slot = src_meta
                    .entity_positions
                    .get(chunk as usize)
                    .and_then(|chunk_meta| chunk_meta.get(row as usize))
                    .copied()
                    .filter(|entity| *entity != Entity::PLACEHOLDER);
                if swapped_slot.is_none() {
                    return Err(MoveError::MetadataFailure {
                        entity: Some(entity.to_raw()),
                        source_archetype: Some(self.archetype_id),
                        destination_archetype: Some(destination.archetype_id),
                    });
                }
            }
        }

        {
            let dest_meta = destination
                .meta
                .read()
                .map_err(|_| MoveError::MetadataFailure {
                    entity: Some(entity.to_raw()),
                    source_archetype: Some(self.archetype_id),
                    destination_archetype: Some(destination.archetype_id),
                })?;
            let occupied = dest_meta
                .entity_positions
                .get(destination_position.0 as usize)
                .and_then(|chunk| chunk.get(destination_position.1 as usize))
                .copied()
                .filter(|entity| *entity != Entity::PLACEHOLDER)
                .is_some();
            if occupied {
                return Err(MoveError::MetadataFailure {
                    entity: Some(entity.to_raw()),
                    source_archetype: Some(self.archetype_id),
                    destination_archetype: Some(destination.archetype_id),
                });
            }
        }

        for &component_id in shared_components {
            let src_attr = self
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;
            let dst_attr = destination
                .find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;
            let src_guard = src_attr
                .read()
                .map_err(|_| MoveError::InconsistentStorage)?;
            let dst_guard = dst_attr
                .read()
                .map_err(|_| MoveError::InconsistentStorage)?;
            if src_guard.element_type_id() != dst_guard.element_type_id() {
                return Err(MoveError::InconsistentStorage);
            }
        }

        for &component_id in source_only_components {
            self.find_component(component_id)
                .ok_or(MoveError::InconsistentStorage)?;
        }

        for (component_id, value) in destination_only_values {
            let dst_attr = destination
                .find_component(*component_id)
                .ok_or(MoveError::InconsistentStorage)?;
            let dst_guard = dst_attr
                .read()
                .map_err(|_| MoveError::InconsistentStorage)?;
            if value.as_ref().type_id() != dst_guard.element_type_id() {
                return Err(MoveError::PushFailed {
                    component_id: *component_id,
                    source_error: crate::engine::error::AttributeError::TypeMismatch(
                        crate::engine::error::TypeMismatchError {
                            expected: dst_guard.element_type_id(),
                            actual: value.as_ref().type_id(),
                            expected_name: dst_guard.element_type_name(),
                            actual_name: "",
                        },
                    ),
                });
            }
        }

        Ok(())
    }

    fn append_position_for_len(len: usize) -> Result<(ChunkID, RowID), MoveError> {
        let chunk = (len / CHUNK_CAP)
            .try_into()
            .map_err(|_| MoveError::InconsistentStorage)?;
        let row = (len % CHUNK_CAP)
            .try_into()
            .map_err(|_| MoveError::InconsistentStorage)?;
        Ok((chunk, row))
    }

    fn swap_position_for_removal(
        len: usize,
        source_position: (ChunkID, RowID),
    ) -> Result<Option<(ChunkID, RowID)>, MoveError> {
        if len == 0 {
            return Err(MoveError::InconsistentStorage);
        }
        let source_index = source_position.0 as usize * CHUNK_CAP + source_position.1 as usize;
        if source_index >= len {
            return Err(MoveError::InconsistentStorage);
        }
        let last_index = len - 1;
        if source_index == last_index {
            return Ok(None);
        }
        let chunk = (last_index / CHUNK_CAP)
            .try_into()
            .map_err(|_| MoveError::InconsistentStorage)?;
        let row = (last_index % CHUNK_CAP)
            .try_into()
            .map_err(|_| MoveError::InconsistentStorage)?;
        Ok(Some((chunk, row)))
    }

    fn rollback_migration(
        source: &mut Archetype,
        destination: &mut Archetype,
        source_position: (ChunkID, RowID),
        shared_records: &mut Vec<SharedMoveRecord>,
        added_records: &mut Vec<DestinationPushRecord>,
        removed_records: &mut Vec<SourceRemovalRecord>,
    ) {
        for record in removed_records.drain(..).rev() {
            if let Some(value) = record.value {
                if let Some(src_attr) = source.find_component(record.component_id) {
                    if let Ok(mut guard) = Self::lock_write_move(src_attr, record.component_id) {
                        let _ = guard.restore_swap_removed_dyn(
                            source_position.0,
                            source_position.1,
                            value,
                            record.source_moved_from,
                        );
                    }
                }
            }
        }

        for record in added_records.drain(..).rev() {
            if let Some(dst_attr) = destination.find_component(record.component_id) {
                if let Ok(mut guard) = Self::lock_write_move(dst_attr, record.component_id) {
                    let _ = guard.pop_last_dyn(record.destination_position);
                }
            }
        }

        for record in shared_records.drain(..).rev() {
            let value = destination
                .find_component(record.component_id)
                .and_then(|dst_attr| {
                    Self::lock_write_move(dst_attr, record.component_id)
                        .ok()
                        .and_then(|mut guard| guard.pop_last_dyn(record.destination_position).ok())
                });

            if let Some(value) = value {
                if let Some(src_attr) = source.find_component(record.component_id) {
                    if let Ok(mut guard) = Self::lock_write_move(src_attr, record.component_id) {
                        let _ = guard.restore_swap_removed_dyn(
                            source_position.0,
                            source_position.1,
                            value,
                            record.source_moved_from,
                        );
                    }
                }
            }
        }
    }
}
