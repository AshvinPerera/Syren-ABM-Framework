//! Core ECS Types, Identifiers, and Bit-Level Layouts
//!
//! This module defines the **fundamental types, identifiers, and bit layouts
//! used throughout the ECS engine. These definitions form the
//! *semantic backbone* of the system and are shared across all subsystems,
//! including entity management, archetypes, queries, scheduling, and systems.
//!
//! ## Design Philosophy
//!
//! The ECS is designed around **Dense storage**
//!
//! To support this goal efficiently, this module:
//!
//! - Encodes entities into a single 64-bit value,
//! - Represents component sets as fixed-size bit arrays,
//! - Uses small, copyable numeric IDs for all ECS concepts.
//!
//! ## Entity Representation
//!
//! Entities are encoded as a packed 64-bit integer with the following layout:
//!
//! ```text
//! | version | shard | index |
//! ```
//!
//! - **Index** identifies the slot within a shard.
//! - **Shard** allows scalable partitioning for allocation and concurrency.
//! - **Version** enables stale-entity detection after despawning.
//!
//! The exact bit widths are controlled by compile-time constants and validated
//! using static assertions.
//!
//! ## Archetypes and Components
//!
//! Components are identified by compact [`ComponentID`] values. Archetypes are
//! described by [`Signature`] bitsets indicating which components they contain.
//!
//! Component signatures:
//!
//! - are fixed-size arrays of `u64`,
//! - support fast bitwise comparison,
//! - allow efficient iteration over set bits,
//! - are used for both archetype identity and query matching.
//!
//! ## Safety and Performance
//!
//! This module contains **no unsafe code**, but many of its types are used at
//! unsafe boundaries elsewhere in the engine.
//!
//! All constants, bit widths, and capacities are chosen to:
//!
//! - fit within cache-friendly data structures,
//! - allow fast bitwise operations,
//! - minimise memory overhead,
//! - support large-scale simulations.

/// Bit-width type used for compile-time layout calculations.
pub type Bits = u8;

/// Globally unique entity identifier encoded as a packed 64-bit value.
pub type EntityID = u64;
/// Identifier for an entity allocation shard.
pub type ShardID = u16;
/// Index within a shard.
pub type IndexID = u32;
/// Generation counter used to detect stale entities.
pub type VersionID = u32;
/// Count of live entities.
pub type EntityCount = u32;

/// Unique identifier for a system.
pub type SystemID = u16;

/// Smallest system id that systems may not use.
pub const FIRST_RESERVED_SYSTEM_ID: SystemID = SystemID::MAX - 1;

/// System id of the run context in which despawn hooks of agents run.
pub const DESPAWN_HOOK_SYSTEM_ID: SystemID = SystemID::MAX - 1;

/// System id of the run context in which spawn hooks of agents run.
pub const SPAWN_HOOK_SYSTEM_ID: SystemID = SystemID::MAX;

/// Total number of bits in an [`EntityID`].
pub const ENTITY_BITS: Bits = 64;
/// Number of bits reserved for shard identification.
pub const SHARD_BITS: Bits = 10;
/// Number of bits reserved for entity versioning.
pub const VERSION_BITS: Bits = 32;
/// Number of bits reserved for entity index within a shard.
pub const INDEX_BITS: Bits = ENTITY_BITS - SHARD_BITS - VERSION_BITS;

const _: [(); 1] = [(); (VERSION_BITS + SHARD_BITS < ENTITY_BITS) as usize];
const _: [(); 1] = [(); (INDEX_BITS > 0) as usize];
const _: [(); 1] = [(); (INDEX_BITS < ENTITY_BITS) as usize];
const _: [(); 1] = [(); (SHARD_BITS < ENTITY_BITS) as usize];

const fn mask(bits: Bits) -> EntityID {
    if bits == 0 {
        0
    } else {
        ((1 as EntityID) << bits) - 1
    }
}

/// Mask selecting the index portion of an [`EntityID`].
pub const INDEX_MASK: EntityID = mask(INDEX_BITS);
/// Mask selecting the shard portion of an [`EntityID`].
pub const SHARD_MASK: EntityID = mask(SHARD_BITS);
/// Maximum number of indices per shard.
pub const INDEX_CAP: IndexID = INDEX_MASK as IndexID;

/// Unique identifier for an archetype.
pub type ArchetypeID = u16;
/// Row index within a chunk.
pub type RowID = u32;
/// Chunk index within an archetype.
pub type ChunkID = u16;

/// Maximum number of rows per chunk.
///
/// Chunks are sized in **rows, not bytes**: a chunk of a 4-byte component
/// occupies 64 KiB while a chunk of a 64-byte component occupies 1 MiB. This
/// keeps every column of an archetype row-aligned at the same `(chunk, row)`
/// coordinates, at the cost of per-chunk memory footprint scaling with
/// component size. Byte-targeted chunk sizing was considered and rejected:
/// row-splitting during parallel iteration already decouples task granularity
/// from chunk size, which was the main argument for byte-sized chunks.
pub const CHUNK_CAP: usize = 16_384;

/// Unique identifier for a component type.
pub type ComponentID = u16;

/// Compact identifier for an agent template registered in an agent registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AgentTemplateId(pub u32);

/// Maximum number of registered component types.
///
/// This value controls the size of [`Signature`] bitsets: each 256-component
/// capacity requires 4 `u64` words (32 bytes) per signature. If a simulation
/// requires more than 256 distinct component types, this constant can be
/// increased in multiples of 64. Each additional 64 components adds one `u64`
/// word (8 bytes) to every signature, so increases should be made deliberately.
pub const COMPONENT_CAP: usize = 256;
/// Number of `u64` words required to represent a full component signature.
pub const SIGNATURE_SIZE: usize = COMPONENT_CAP.div_ceil(64);

/// Opaque identifier for a non-component scheduling channel.
///
/// Channels are allocated by extension modules (messaging, environment) and
/// recorded in `AccessSets::produces` / `AccessSets::consumes`. The engine
/// treats them as opaque bitset indices; it does not interpret their meaning.
///
/// Assigned by [`ChannelAllocator`](crate::engine::channel_allocator::ChannelAllocator).
/// One allocator exists per `Model`, shared by messaging and environment so
/// both live in the same `u32` ID space and the scheduler can reason about
/// them uniformly.
pub type ChannelID = u32;

/// Opaque identifier for a boundary resource registered on
/// [`ECSManager`](crate::engine::manager::ECSManager).
///
/// Returned by `ECSManager::register_boundary` and used by systems to retrieve
/// a typed reference to the resource via `ECSReference::boundary::<R>(id)`.
pub type BoundaryID = u32;

/// Unique identifier for a GPU resource.
#[cfg(feature = "gpu")]
pub type GPUResourceID = u16;

/// Declares how a component buffer is accessed during GPU execution.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GPUAccessMode {
    /// Read-only access to a component buffer.
    Read,
    /// Read-write (mutable) access to a component buffer.
    Write,
}

/// A small multiplicative hasher for internal keys built from integers
/// (signatures, entity ids).
///
/// The keys are never attacker-controlled, so collision resistance is not
/// needed and SipHash's cost is not paid.
///
/// A multiplication only carries a key's bits upwards, while a hash table
/// takes its bucket from the low bits. `finish` therefore rotates the
/// well-mixed high bits down, so keys that differ only in high bits (entities
/// of different shards) do not share buckets.
#[derive(Default, Clone, Copy)]
pub(crate) struct WordHasher(u64);

impl std::hash::Hasher for WordHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u64(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

/// `HashMap` keyed through [`WordHasher`].
pub(crate) type WordMap<K, V> =
    std::collections::HashMap<K, V, std::hash::BuildHasherDefault<WordHasher>>;
/// `HashSet` keyed through [`WordHasher`].
pub(crate) type WordSet<K> =
    std::collections::HashSet<K, std::hash::BuildHasherDefault<WordHasher>>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, BuildHasherDefault, Hash};

    /// Checks that `keys` use most of the buckets of a half-full table, and
    /// that no bucket holds many of them.
    fn assert_spread<K: Hash>(what: &str, keys: &[K]) {
        let buckets = (keys.len() * 2).next_power_of_two();
        let mut load = vec![0usize; buckets];
        for key in keys {
            let hash = BuildHasherDefault::<WordHasher>::default().hash_one(key);
            load[hash as usize & (buckets - 1)] += 1;
        }
        let used = load.iter().filter(|&&n| n > 0).count();
        let fullest = load.iter().max().copied().unwrap_or(0);
        assert!(
            used * 2 >= keys.len() && fullest <= 16,
            "{what}: {} keys in {used} buckets, at most {fullest} per bucket",
            keys.len()
        );
    }

    #[test]
    fn entities_striped_over_shards_spread_over_buckets() {
        for shards in [1u64, 8, 64, 256, 1024] {
            for version in [0u64, 1, 1000] {
                let keys: Vec<crate::Entity> = (0..16_384u64)
                    .map(|i| {
                        let shard = (i % shards) << INDEX_BITS;
                        let version = version << (SHARD_BITS + INDEX_BITS);
                        crate::Entity::from_raw(version | shard | (i / shards))
                    })
                    .collect();
                assert_spread(&format!("{shards} shards, version {version}"), &keys);
            }
        }
    }

    #[test]
    fn signatures_spread_over_buckets() {
        for word in 0..SIGNATURE_SIZE {
            let pairs: Vec<[u64; SIGNATURE_SIZE]> = (0..48u32)
                .flat_map(|a| (a + 1..48).map(move |b| (a, b)))
                .map(|(a, b)| {
                    let mut words = [0; SIGNATURE_SIZE];
                    words[word] = 1 << a | 1 << b;
                    words
                })
                .collect();
            assert_spread(&format!("component pairs in word {word}"), &pairs);
        }
        let mixed: Vec<[u64; SIGNATURE_SIZE]> = (0..64u32)
            .flat_map(|a| (0..64u32).map(move |b| [0x3ff | 1 << a, 1 << b, 0, 1 << (a ^ b)]))
            .collect();
        assert_spread("components across words", &mixed);
    }
}
