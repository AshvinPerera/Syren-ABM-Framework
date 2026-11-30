//! Builder that fixes the keys of an environment.

use std::sync::Arc;

use crate::engine::channel_allocator::ChannelAllocator;
use crate::engine::error::ECSResult;
#[cfg(feature = "model")]
use crate::engine::types::ChannelID;

use super::error::{EnvironmentError, EnvironmentResult};
#[cfg(feature = "model")]
use super::handle::EnvKey;
use super::store::{EntrySlot, EnvValue, Environment, EnvironmentId};

/// One registered key and the channel assigned to it so far.
struct SchemaEntry {
    slot: EntrySlot,
    assigned: bool,
}

/// Fluent builder for [`Environment`].
///
/// Call [`register`](Self::register) for each key, then
/// [`build`](Self::build) or
/// [`build_with_allocator`](Self::build_with_allocator).
pub struct EnvironmentBuilder {
    id: EnvironmentId,
    /// In declaration order.
    schema: Vec<SchemaEntry>,
}

impl EnvironmentBuilder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self {
            id: EnvironmentId::unique(),
            schema: Vec::new(),
        }
    }

    /// Registers a key with a default value.
    ///
    /// Registering a key again with the same type replaces its default value.
    ///
    /// # Errors
    /// - [`EnvironmentError::TypeMismatch`] if the key is registered with a
    ///   different type.
    /// - [`EnvironmentError::EmptyKey`] if `key` is empty.
    pub fn register<T: EnvValue>(
        mut self,
        key: impl Into<String>,
        default: T,
    ) -> EnvironmentResult<Self> {
        self.insert(key.into(), default)?;
        Ok(self)
    }

    /// Adds or replaces a key and returns its slot. Changes nothing on error.
    fn insert<T: EnvValue>(&mut self, key: String, default: T) -> EnvironmentResult<usize> {
        let found = self.find::<T>(&key)?;
        let slot = EntrySlot::new(key, default);
        Ok(match found {
            Some(index) => {
                self.schema[index].slot.replace_default(slot);
                index
            }
            None => {
                self.schema.push(SchemaEntry {
                    slot,
                    assigned: false,
                });
                self.schema.len() - 1
            }
        })
    }

    /// Slot of `key`, if it is registered with type `T`.
    fn find<T: EnvValue>(&self, key: &str) -> EnvironmentResult<Option<usize>> {
        if key.is_empty() {
            return Err(EnvironmentError::EmptyKey);
        }
        let found = self.schema.iter().position(|e| e.slot.name == key);
        if let Some(index) = found {
            self.schema[index].slot.check_type::<T>()?;
        }
        Ok(found)
    }

    /// Identity of the environment to build.
    #[cfg(all(feature = "gpu", feature = "model"))]
    pub(crate) fn id(&self) -> EnvironmentId {
        self.id
    }

    /// Adds or replaces a key and returns its handle. A new key receives a
    /// channel from `allocator`; a registered one keeps its channel. Changes
    /// nothing on error.
    #[cfg(feature = "model")]
    pub(crate) fn register_key<T: EnvValue>(
        &mut self,
        key: &'static str,
        default: T,
        allocator: &mut ChannelAllocator,
    ) -> ECSResult<EnvKey<T>> {
        let assigned: Option<ChannelID> = self
            .find::<T>(key)?
            .map(|index| &self.schema[index])
            .filter(|entry| entry.assigned)
            .map(|entry| entry.slot.channel);
        let channel = match assigned {
            Some(channel) => channel,
            None => allocator.alloc()?,
        };
        let index = self.insert(key.to_owned(), default)?;
        let entry = &mut self.schema[index];
        entry.slot.channel = channel;
        entry.assigned = true;
        Ok(EnvKey::new(self.id, index as u32, channel, key))
    }

    /// Adds the keys of `other`, whose defaults replace those of keys that are
    /// registered here. Changes nothing on error.
    ///
    /// # Errors
    /// [`EnvironmentError::TypeMismatch`] if a key has different types.
    #[cfg(feature = "model")]
    pub(crate) fn merge(&mut self, other: Self) -> EnvironmentResult<()> {
        let position = |schema: &[SchemaEntry], name: &str| {
            schema.iter().position(|entry| entry.slot.name == name)
        };
        for entry in &other.schema {
            if let Some(index) = position(&self.schema, &entry.slot.name) {
                self.schema[index].slot.check_same_type(&entry.slot)?;
            }
        }
        for entry in other.schema {
            match position(&self.schema, &entry.slot.name) {
                Some(index) => self.schema[index].slot.replace_default(entry.slot),
                None => self.schema.push(entry),
            }
        }
        Ok(())
    }

    /// Fixes the keys and returns the environment, with channels numbered from
    /// `0`.
    ///
    /// When the environment shares a world with other resources that own
    /// channels, use [`build_with_allocator`](Self::build_with_allocator).
    pub fn build(self) -> ECSResult<Arc<Environment>> {
        self.build_with_allocator(&mut ChannelAllocator::new())
    }

    /// Fixes the keys and returns the environment. Each key receives one
    /// channel from `allocator`, in declaration order.
    pub fn build_with_allocator(
        self,
        allocator: &mut ChannelAllocator,
    ) -> ECSResult<Arc<Environment>> {
        let slots = self
            .schema
            .into_iter()
            .map(|mut entry| {
                if !entry.assigned {
                    entry.slot.channel = allocator.alloc()?;
                }
                Ok(entry.slot)
            })
            .collect::<ECSResult<Vec<_>>>()?;
        Ok(Arc::new(Environment::new(self.id, slots)))
    }
}

impl Default for EnvironmentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::error::EnvironmentError;

    #[test]
    fn register_and_build() {
        let env = EnvironmentBuilder::new()
            .register::<f32>("rate", 0.1)
            .unwrap()
            .register::<u32>("size", 50)
            .unwrap()
            .build()
            .unwrap();

        assert_eq!(env.len(), 2);
        assert!((env.get::<f32>("rate").unwrap() - 0.1).abs() < f32::EPSILON);
        assert_eq!(env.get::<u32>("size").unwrap(), 50u32);
    }

    #[test]
    fn same_type_re_register_updates_value() {
        let env = EnvironmentBuilder::new()
            .register::<f32>("rate", 0.1)
            .unwrap()
            .register::<f32>("rate", 0.9)
            .unwrap()
            .build()
            .unwrap();

        // Last registration takes precedence; only one entry.
        assert_eq!(env.len(), 1);
        assert!((env.get::<f32>("rate").unwrap() - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn type_change_returns_structured_error() {
        let err = match EnvironmentBuilder::new()
            .register::<f32>("rate", 0.05)
            .unwrap()
            .register::<u32>("rate", 5)
        {
            Ok(_) => panic!("expected type mismatch"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            EnvironmentError::TypeMismatch { key, .. } if key == "rate"
        ));
    }

    #[test]
    fn empty_build() {
        let env = EnvironmentBuilder::new().build().unwrap();
        assert!(env.is_empty());
    }

    #[test]
    fn get_unknown_key_after_build() {
        let env = EnvironmentBuilder::new()
            .register::<f32>("rate", 0.1)
            .unwrap()
            .build()
            .unwrap();
        let err = env.get::<f32>("unknown").unwrap_err();
        assert!(matches!(err, EnvironmentError::KeyNotFound(_)));
    }

    #[test]
    fn arc_is_shared_between_clones() {
        let env = EnvironmentBuilder::new()
            .register::<i32>("counter", 0)
            .unwrap()
            .build()
            .unwrap();
        let env2 = Arc::clone(&env);
        env.set::<i32>("counter", 42).unwrap();
        assert_eq!(env2.get::<i32>("counter").unwrap(), 42);
    }

    #[test]
    fn build_assigns_channel_ids_in_order() {
        let env = EnvironmentBuilder::new()
            .register::<f32>("a", 0.0)
            .unwrap()
            .register::<u32>("b", 0)
            .unwrap()
            .register::<bool>("c", false)
            .unwrap()
            .build()
            .unwrap();

        let id_a = env.channel_of("a").unwrap();
        let id_b = env.channel_of("b").unwrap();
        let id_c = env.channel_of("c").unwrap();

        // build() starts from 0; IDs must be sequential.
        assert_eq!(id_a, 0);
        assert_eq!(id_b, 1);
        assert_eq!(id_c, 2);
    }

    #[test]
    fn build_with_allocator_continues_from_offset() {
        let mut alloc = ChannelAllocator::new();
        // Consume the first two IDs for some other subsystem.
        let _ = alloc.alloc().unwrap();
        let _ = alloc.alloc().unwrap();

        let env = EnvironmentBuilder::new()
            .register::<f32>("rate", 0.05)
            .unwrap()
            .register::<u32>("width", 100)
            .unwrap()
            .build_with_allocator(&mut alloc)
            .unwrap();

        // Environment IDs should start at 2.
        assert_eq!(env.channel_of("rate").unwrap(), 2);
        assert_eq!(env.channel_of("width").unwrap(), 3);

        // Allocator should now be past all four IDs.
        assert_eq!(alloc.peek_next(), 4);
    }

    #[test]
    fn build_with_allocator_does_not_overlap_with_subsequent_allocs() {
        let mut alloc = ChannelAllocator::new();
        let env = EnvironmentBuilder::new()
            .register::<f32>("rate", 0.05)
            .unwrap()
            .build_with_allocator(&mut alloc)
            .unwrap();

        let env_id = env.channel_of("rate").unwrap();
        let other_id = alloc.alloc().unwrap();

        assert_ne!(env_id, other_id);
    }
}
