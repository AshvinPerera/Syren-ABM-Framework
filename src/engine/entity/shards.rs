//! Sharded entity manager: allocation, destruction, and lookup.
//!
//! # Overview
//!
//! This module implements [`EntityShards`], the entity allocator of one world.
//! Entity storage is partitioned into independent [`Shard`]s, each with its
//! own index space of `2^INDEX_BITS` slots, so the shard count sets the
//! world's entity capacity. Structural changes are applied by one thread at a
//! time; sharding does not add parallelism.
//!
//! # Determinism
//!
//! Spawns are striped across shards deterministically (round-robin for single
//! spawns, contiguous runs for batches), so the raw bits of every [`Entity`]
//! depend only on the shard count and the command order. The shard count is
//! part of a run's provenance: two runs reproduce each other's entity ids only
//! with the same count. [`DEFAULT_SHARDS`] is a fixed constant, independent of
//! the thread pool.
//!
//! # Entity Identity
//!
//! Every [`Entity`] handle encodes its shard index directly in its bits, so
//! routing any operation to the correct shard requires no additional lookup.
//! The number of addressable shards is bounded by [`SHARD_BITS`].
//!
//! # Concurrency
//!
//! Entities change only through `&mut EntityShards`, and lookups take
//! `&EntityShards` and no lock: the world's exclusive phase is what separates
//! them.
//!
//! # Errors
//!
//! - [`SpawnError::ShardBounds`] - a shard index encoded in an [`Entity`] or
//!   passed directly exceeds the shard count.
//! - [`SpawnError::Capacity`] - no shard has room.

use std::fmt;

use crate::engine::error::{CapacityError, ShardBoundsError, SpawnError, StaleEntityError};
use crate::engine::types::{ShardID, SHARD_BITS};

use super::entities::Entities;
use super::entity::Entity;
use super::location::EntityLocation;

/// Number of shards used when a model does not configure its own.
///
/// A fixed constant, so entity ids never depend on the thread count. With
/// `INDEX_BITS = 22` it allows about 268 million live entities.
pub const DEFAULT_SHARDS: usize = 64;

/// Bounds on the parts of the entities of a world.
#[cfg(feature = "messaging_gpu")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct KeyBounds {
    /// Indices are below this.
    pub(crate) index_count: u32,
    /// Shards are below this.
    pub(crate) shard_count: u32,
    /// Versions are at most this.
    pub(crate) max_version: u32,
}

/// Global sharded entity manager.
///
/// ## Purpose
/// Allocates, destroys and locates entities, partitioning the index space
/// across a fixed number of shards (see the module documentation).
///
/// ## Design
/// - The caller chooses the shard of each spawn; the world stripes spawns
///   deterministically.
/// - Entity handles encode shard identity directly.
///
/// ## Invariants
/// - The shard encoded in an entity must exist.
/// - Entity location metadata must remain consistent with archetype storage.
pub struct EntityShards {
    shards: Vec<Entities>,
}

impl fmt::Debug for EntityShards {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EntityShards")
            .field("shard_count", &self.shard_count())
            .finish()
    }
}

impl EntityShards {
    /// Returns the total number of entity shards.
    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Bounds on the parts of the entities that exist or have existed.
    #[cfg(feature = "messaging_gpu")]
    pub(crate) fn key_bounds(&self) -> KeyBounds {
        let mut bounds = KeyBounds {
            shard_count: self.shards.len() as u32,
            ..KeyBounds::default()
        };
        for shard in &self.shards {
            let (slots, version) = shard.key_bounds();
            bounds.index_count = bounds.index_count.max(slots);
            bounds.max_version = bounds.max_version.max(version);
        }
        bounds
    }

    /// The shard of an entity.
    #[inline]
    fn shard(&self, entity: Entity) -> Option<&Entities> {
        self.shards.get(entity.shard() as usize)
    }

    /// The shard with the given id.
    fn shard_mut(&mut self, shard: ShardID) -> Result<&mut Entities, SpawnError> {
        let max_index = self.shards.len().saturating_sub(1) as u32;
        self.shards.get_mut(shard as usize).ok_or({
            SpawnError::ShardBounds(ShardBoundsError {
                index: shard,
                max_index,
            })
        })
    }

    /// Creates a new sharded entity manager.
    ///
    /// ## Behaviour
    /// - Allocates `n_shards` independent `Shard` instances, each with its own
    ///   index space.
    /// - The shard count is part of a run's provenance: entity ids are
    ///   reproducible only for the same count.
    ///
    /// ## Errors
    /// Returns `SpawnError::InvalidShardCount` if:
    /// - `n_shards` is zero.
    /// - `n_shards` exceeds the maximum representable shard count given
    ///   the configured `SHARD_BITS`.
    ///
    /// ## Invariants
    /// - Shard identifiers encoded in `Entity` values are always in
    ///   `0..n_shards`.
    /// - All shards are fully initialized and independent.
    ///
    /// ## Notes
    /// The shard count is fixed for the lifetime of the ECS world and
    /// cannot be changed after initialization.
    pub fn new(n_shards: usize) -> Result<Self, SpawnError> {
        let max_shards = 1usize << SHARD_BITS;
        if n_shards == 0 || n_shards > max_shards {
            return Err(SpawnError::InvalidShardCount {
                requested: n_shards,
                max: max_shards as u16,
            });
        }
        let shards = (0..n_shards).map(|_| Entities::default()).collect();
        Ok(Self { shards })
    }

    /// Spawns a new entity in the specified shard.
    ///
    /// ## Behaviour
    /// - Validates shard bounds.
    /// - Allocates a new entity slot in the shard.
    ///
    /// ## Errors
    /// - `ShardBounds` if the shard ID is invalid.
    /// - `CapacityError` if entity capacity is exceeded.
    ///
    /// ## Invariants
    /// The returned entity is alive and has a valid location.
    pub fn spawn_on(
        &mut self,
        shard_id: ShardID,
        location: EntityLocation,
    ) -> Result<Entity, SpawnError> {
        Ok(self.shard_mut(shard_id)?.spawn(shard_id, location)?)
    }

    /// Returns `true` if the entity is alive.
    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.shard(entity)
            .is_some_and(|shard| shard.is_alive(entity))
    }

    /// Returns the location of an entity, if alive.
    #[inline]
    pub fn get_location(&self, entity: Entity) -> Option<EntityLocation> {
        self.shard(entity)?.get_location(entity)
    }

    /// Updates the location of a live entity after its row was moved.
    ///
    /// # Errors
    /// [`SpawnError::ShardBounds`] if the shard ID is out of bounds.
    pub(crate) fn set_location(
        &mut self,
        entity: Entity,
        location: EntityLocation,
    ) -> Result<(), SpawnError> {
        self.shard_mut(entity.shard())?
            .set_location(entity, location);
        Ok(())
    }

    /// Allocates `count` entities in bulk, striping contiguous runs across
    /// shards in ascending shard order. What a shard has no room for goes to the
    /// next shard that has.
    ///
    /// `location_for(k)` supplies the location of the `k`-th entity of the
    /// batch; the returned vector's `k`-th element is that entity's handle,
    /// so batch row order and handle order correspond exactly.
    ///
    /// # Errors
    /// [`SpawnError::Capacity`] if the shards together have no room; nothing is
    /// allocated then.
    pub(crate) fn spawn_batch(
        &mut self,
        count: usize,
        mut location_for: impl FnMut(usize) -> EntityLocation,
    ) -> Result<Vec<Entity>, SpawnError> {
        let per_shard = count.div_ceil(self.shards.len());
        let room: usize = self.shards.iter().map(Entities::room).sum();
        if room < count {
            let capacity = self.shards.len() as u64 * Entities::CAPACITY as u64;
            return Err(SpawnError::Capacity(CapacityError {
                entities_needed: capacity - room as u64 + count as u64,
                capacity,
            }));
        }
        let mut out = Vec::with_capacity(count);
        // Each shard takes its run and what the shards before it had no room for;
        // a second round gives the rest to those that can take more than a run.
        let mut planned = 0;
        for shard_id in (0..self.shards.len()).cycle() {
            if out.len() == count {
                break;
            }
            planned = (planned + per_shard).min(count);
            let shard = &mut self.shards[shard_id];
            let run = (planned - out.len()).min(shard.room());
            let base = out.len();
            shard.spawn_many(
                shard_id as ShardID,
                run,
                |k| location_for(base + k),
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Despawns a batch of entities.
    ///
    /// Returns an error if any entity was stale; earlier entities in the
    /// batch may already have been despawned in that case (callers preflight
    /// liveness, so a stale handle here indicates an internal inconsistency).
    pub(crate) fn despawn_all(&mut self, entities: &[Entity]) -> Result<(), SpawnError> {
        for &entity in entities {
            if !self.despawn(entity) {
                return Err(SpawnError::StaleEntity(StaleEntityError));
            }
        }
        Ok(())
    }

    /// Applies location updates in order.
    pub(crate) fn set_locations(
        &mut self,
        moves: &[(Entity, EntityLocation)],
    ) -> Result<(), SpawnError> {
        for &(entity, location) in moves {
            self.set_location(entity, location)?;
        }
        Ok(())
    }

    /// Despawns an entity. Returns `false` if it was stale, invalid, or already
    /// dead.
    pub fn despawn(&mut self, entity: Entity) -> bool {
        self.shard_mut(entity.shard())
            .is_ok_and(|shard| shard.despawn(entity))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn location(k: usize) -> EntityLocation {
        EntityLocation {
            archetype: 0,
            chunk: 0,
            row: k as u32,
        }
    }

    /// Fills a shard so that it has room for `room` more entities.
    fn fill(shards: &mut EntityShards, shard: usize, room: usize) {
        let pool = &mut shards.shards[shard];
        let count = pool.room() - room;
        pool.spawn_many(shard as ShardID, count, location, &mut Vec::new())
            .unwrap();
    }

    fn assert_batch(shards: &mut EntityShards, expected_shards: &[ShardID]) {
        let batch = shards.spawn_batch(expected_shards.len(), location).unwrap();
        let actual: Vec<ShardID> = batch.iter().map(|entity| entity.shard()).collect();
        assert_eq!(actual, expected_shards);
        // Entities and rows correspond.
        let rows = batch.iter().map(|&e| shards.get_location(e).unwrap().row);
        assert!(rows.eq(0..expected_shards.len() as u32));
    }

    #[test]
    #[cfg_attr(miri, ignore = "fills shards of four million entities")]
    fn a_batch_continues_in_shards_that_have_room() {
        let mut shards = EntityShards::new(2).unwrap();
        fill(&mut shards, 0, 2);
        for expected in [0, 0, 1] {
            assert_batch(&mut shards, &[expected]);
        }
        fill(&mut shards, 1, 2);
        assert!(matches!(
            shards.spawn_batch(3, location),
            Err(SpawnError::Capacity(_))
        ));
        // The failed batch allocated nothing.
        assert_batch(&mut shards, &[1, 1]);

        // An earlier shard takes what a later one has no room for.
        let mut shards = EntityShards::new(2).unwrap();
        fill(&mut shards, 1, 1);
        assert_batch(&mut shards, &[0, 0, 0, 1, 0, 0]);
    }

    #[test]
    fn fresh_slots_are_allocated_in_ascending_index_order() {
        let mut shards = EntityShards::new(1).unwrap();
        let indices: Vec<u32> = (0..10)
            .map(|k| shards.spawn_on(0, location(k)).unwrap().index())
            .collect();
        assert_eq!(indices, (0..10).collect::<Vec<_>>());
        let batch = shards.spawn_batch(5, location).unwrap();
        assert_eq!(
            batch.iter().map(|e| e.index()).collect::<Vec<_>>(),
            (10..15).collect::<Vec<_>>()
        );
    }
}
