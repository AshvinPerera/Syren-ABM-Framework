//! Sharded entity manager: thread-safe allocation, destruction, and lookup.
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
//! # Architecture
//!
//! Each [`Shard`] owns a [`Mutex`]-protected [`Entities`] pool.
//!
//! # Entity Identity
//!
//! Every [`Entity`] handle encodes its shard index directly in its bits, so
//! routing any operation to the correct shard requires no additional lookup.
//! The number of addressable shards is bounded by [`SHARD_BITS`].
//!
//! # Thread Safety
//!
//! All public methods on [`EntityShards`] are thread-safe; each shard is
//! synchronised by its own mutex.
//!
//! # Errors
//!
//! Operations propagate [`SpawnError`] on failure. The two most common failure
//! modes are:
//!
//! - [`SpawnError::ShardBounds`] - a shard index encoded in an [`Entity`] or
//!   passed directly exceeds the initialized shard count.
//! - [`SpawnError::ShardLockPoisoned`] - a shard mutex was poisoned by a
//!   panicking thread.

use std::fmt;
use std::sync::{Mutex, MutexGuard};

use crate::engine::error::{ShardBoundsError, SpawnError};
use crate::engine::types::{ShardID, SHARD_BITS};

use super::entities::Entities;
use super::entity::Entity;
use super::location::EntityLocation;

/// Number of shards used when a model does not configure its own.
///
/// A fixed constant, so entity ids never depend on the thread count. With
/// `INDEX_BITS = 22` it allows about 268 million live entities.
pub const DEFAULT_SHARDS: usize = 64;

/// One partition of the entity index space.
///
/// ## Invariants
/// - All entities stored in this shard have matching shard IDs.
pub struct Shard {
    /// Entity pool protected by a mutex.
    pub(crate) entities: Mutex<Entities>,
}

impl Shard {
    fn new() -> Self {
        Self {
            entities: Mutex::new(Entities::default()),
        }
    }
}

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
///
/// ## Concurrency
/// - Shards operate independently and synchronize internally.
/// - Public methods are thread-safe.
pub struct EntityShards {
    shards: Vec<Shard>,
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
    pub(crate) fn key_bounds(&self) -> Result<KeyBounds, SpawnError> {
        let mut bounds = KeyBounds {
            shard_count: self.shards.len() as u32,
            ..KeyBounds::default()
        };
        for shard in 0..self.shards.len() {
            let (slots, version) = self.lock_entities(shard as ShardID)?.key_bounds();
            bounds.index_count = bounds.index_count.max(slots);
            bounds.max_version = bounds.max_version.max(version);
        }
        Ok(bounds)
    }

    /// Lock a shard's entity pool.
    #[inline]
    fn lock_entities(&self, shard_id: ShardID) -> Result<MutexGuard<'_, Entities>, SpawnError> {
        self.shards[shard_id as usize]
            .entities
            .lock()
            .map_err(|_| SpawnError::ShardLockPoisoned)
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
        let mut shards = Vec::with_capacity(n_shards);
        for _ in 0..n_shards {
            shards.push(Shard::new());
        }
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
        &self,
        shard_id: ShardID,
        location: EntityLocation,
    ) -> Result<Entity, SpawnError> {
        let shard_count = self.shard_count();
        if (shard_id as usize) >= shard_count {
            return Err(SpawnError::ShardBounds(ShardBoundsError {
                index: shard_id,
                max_index: shard_count.saturating_sub(1) as u32,
            }));
        }

        let mut entities = self.lock_entities(shard_id)?;
        Ok(entities.spawn(shard_id, location)?)
    }

    /// Returns `true` if the entity is alive.
    ///
    /// ## Errors
    /// - `SpawnError::ShardLockPoisoned` if the shard mutex is poisoned.
    pub fn is_alive(&self, entity: Entity) -> Result<bool, SpawnError> {
        let shard_id = entity.shard() as usize;
        if shard_id >= self.shard_count() {
            return Ok(false);
        }

        let entities = self.shards[shard_id]
            .entities
            .lock()
            .map_err(|_| SpawnError::ShardLockPoisoned)?;

        Ok(entities.is_alive(entity))
    }

    /// Returns the location of an entity, if alive.
    ///
    /// ## Errors
    /// - `SpawnError::ShardLockPoisoned` if the shard mutex is poisoned.
    pub fn get_location(&self, entity: Entity) -> Result<Option<EntityLocation>, SpawnError> {
        let shard_id = entity.shard() as usize;
        if shard_id >= self.shard_count() {
            return Ok(None);
        }

        let entities = self.shards[shard_id]
            .entities
            .lock()
            .map_err(|_| SpawnError::ShardLockPoisoned)?;

        Ok(entities.get_location(entity))
    }

    /// Updates the archetype location metadata for an entity.
    ///
    /// ## Purpose
    /// Used during archetype row moves to keep entity metadata consistent
    /// with component storage.
    ///
    /// ## Errors
    /// Returns `SpawnError::ShardBounds` if the shard ID is out of bounds.
    /// Returns `SpawnError::ShardLockPoisoned` if the shard mutex is poisoned.
    ///
    /// ## Safety
    /// Caller must ensure:
    /// - The entity is alive.
    /// - The provided location matches actual component storage.
    pub(crate) fn set_location(
        &self,
        entity: Entity,
        location: EntityLocation,
    ) -> Result<(), SpawnError> {
        let shard_id = entity.shard() as usize;
        if shard_id >= self.shard_count() {
            return Err(SpawnError::ShardBounds(ShardBoundsError {
                index: entity.shard(),
                max_index: self.shard_count().saturating_sub(1) as u32,
            }));
        }

        let mut entities = self.shards[shard_id]
            .entities
            .lock()
            .map_err(|_| SpawnError::ShardLockPoisoned)?;

        entities.set_location(entity, location);
        Ok(())
    }

    /// Allocates `count` entities in bulk, striping contiguous runs across
    /// shards in ascending shard order.
    ///
    /// `location_for(k)` supplies the location of the `k`-th entity of the
    /// batch; the returned vector's `k`-th element is that entity's handle,
    /// so batch row order and handle order correspond exactly. Each shard's
    /// mutex is taken once per run instead of once per entity.
    ///
    /// ## Failure semantics
    /// If a shard cannot hold its run, every entity already allocated by the
    /// batch is despawned before the error is returned, so a failed batch
    /// allocates nothing.
    pub(crate) fn spawn_batch(
        &self,
        count: usize,
        mut location_for: impl FnMut(usize) -> EntityLocation,
    ) -> Result<Vec<Entity>, SpawnError> {
        let mut out = Vec::with_capacity(count);
        if count == 0 {
            return Ok(out);
        }

        let shard_count = self.shard_count();
        let per_shard = count.div_ceil(shard_count);

        let mut offset = 0usize;
        let mut shard_id: ShardID = 0;
        while offset < count {
            let run = per_shard.min(count - offset);
            let base = offset;
            let result = self.lock_entities(shard_id).and_then(|mut entities| {
                entities
                    .spawn_many(shard_id, run, |k| location_for(base + k), &mut out)
                    .map_err(SpawnError::Capacity)
            });
            if let Err(error) = result {
                // Roll back everything the batch allocated so far, including
                // when a shard lock could not be taken.
                for entity in out.drain(..) {
                    let _ = self.despawn(entity);
                }
                return Err(error);
            }
            offset += run;
            shard_id += 1;
        }

        Ok(out)
    }

    /// Despawns a batch of entities, locking each shard once.
    ///
    /// Returns an error if any entity was stale; earlier entities in the
    /// batch may already have been despawned in that case (callers preflight
    /// liveness, so a stale handle here indicates an internal inconsistency).
    pub(crate) fn despawn_grouped(&self, entities: &[Entity]) -> Result<(), SpawnError> {
        let shard_count = self.shard_count();
        let mut buckets: Vec<Vec<Entity>> = vec![Vec::new(); shard_count];
        for &entity in entities {
            let shard_id = entity.shard() as usize;
            if shard_id >= shard_count {
                return Err(SpawnError::StaleEntity(
                    crate::engine::error::StaleEntityError,
                ));
            }
            buckets[shard_id].push(entity);
        }

        for (shard_id, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let shard = &self.shards[shard_id];
            let mut pool = shard
                .entities
                .lock()
                .map_err(|_| SpawnError::ShardLockPoisoned)?;
            for entity in bucket {
                if !pool.despawn(entity) {
                    return Err(SpawnError::StaleEntity(
                        crate::engine::error::StaleEntityError,
                    ));
                }
            }
        }
        Ok(())
    }

    /// Applies location updates in order, locking each shard once.
    ///
    /// Entries for one entity may appear multiple times; per-shard order is
    /// preserved, so the last write wins - matching the semantics of calling
    /// [`set_location`](Self::set_location) sequentially.
    pub(crate) fn set_locations_grouped(
        &self,
        moves: &[(Entity, EntityLocation)],
    ) -> Result<(), SpawnError> {
        let shard_count = self.shard_count();
        let mut buckets: Vec<Vec<(Entity, EntityLocation)>> = vec![Vec::new(); shard_count];
        for &(entity, location) in moves {
            let shard_id = entity.shard() as usize;
            if shard_id >= shard_count {
                return Err(SpawnError::ShardBounds(ShardBoundsError {
                    index: entity.shard(),
                    max_index: shard_count.saturating_sub(1) as u32,
                }));
            }
            buckets[shard_id].push((entity, location));
        }

        for (shard_id, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let mut pool = self.shards[shard_id]
                .entities
                .lock()
                .map_err(|_| SpawnError::ShardLockPoisoned)?;
            for (entity, location) in bucket {
                pool.set_location(entity, location);
            }
        }
        Ok(())
    }

    /// Despawns an entity.
    ///
    /// ## Returns
    /// - `Ok(true)` if the entity was alive and successfully despawned.
    /// - `Ok(false)` if the entity was stale, invalid, or already dead.
    ///
    /// ## Errors
    /// - `SpawnError::ShardLockPoisoned` if the shard mutex is poisoned.
    pub fn despawn(&self, entity: Entity) -> Result<bool, SpawnError> {
        let shard_id = entity.shard() as usize;
        if shard_id >= self.shard_count() {
            return Ok(false);
        }

        let shard = &self.shards[shard_id];

        let mut entities = shard
            .entities
            .lock()
            .map_err(|_| SpawnError::ShardLockPoisoned)?;

        Ok(entities.despawn(entity))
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

    #[test]
    fn a_batch_that_hits_a_poisoned_shard_allocates_nothing() {
        let shards = EntityShards::new(3).unwrap();
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = shards.shards[2].entities.lock().unwrap();
            panic!("poison shard 2");
        }));
        assert!(poisoned.is_err());
        assert!(matches!(
            shards.spawn_batch(9, location),
            Err(SpawnError::ShardLockPoisoned)
        ));
        for shard in &shards.shards[..2] {
            let pool = shard.entities.lock().unwrap();
            assert!(!(0..3).any(|i| pool.is_alive(super::super::entity::make_entity(0, i, 0))));
        }
        assert!(shards.spawn_batch(2, location).is_ok());
    }

    #[test]
    fn fresh_slots_are_allocated_in_ascending_index_order() {
        let shards = EntityShards::new(1).unwrap();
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
