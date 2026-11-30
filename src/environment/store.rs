//! Storage of environment values.
//!
//! Every value has a *slot*, whose index an [`EnvKey`] carries. Values of
//! primitive types (`bool`, the integers up to 64 bits, `f32`, `f64`) live in
//! one atomic word; other values are `Arc` snapshots that a write replaces.
//! User code (`Clone` and `Drop` of a value) never runs while a lock is held.
//!
//! Each slot counts its writes. A consumer that keeps a copy of a value, such
//! as a GPU uniform, compares the count with the one it last saw.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::RwLock;

use crate::engine::activation::{current_position, Scope, WorldId};
use crate::engine::manager::ECSReference;
use crate::engine::types::ChannelID;

use super::error::{EnvironmentError, EnvironmentResult};
use super::handle::EnvKey;
use super::view::EnvView;

/// Types an environment can hold.
pub trait EnvValue: Any + Clone + Send + Sync {}

impl<T: Any + Clone + Send + Sync> EnvValue for T {}

/// Identity of one environment; keys carry it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EnvironmentId(u64);

impl EnvironmentId {
    pub(super) fn unique() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Conversion of the primitive types to and from one word.
macro_rules! scalars {
    ($($scalar:ty: $to:expr, $from:expr;)*) => {
        /// The bits of `value` if `T` is a primitive type.
        #[inline]
        fn scalar_to_bits<T: Any>(value: &T) -> Option<u64> {
            let value: &dyn Any = value;
            $(if let Some(value) = value.downcast_ref::<$scalar>() {
                let convert: fn($scalar) -> u64 = $to;
                return Some(convert(*value));
            })*
            None
        }

        /// The value of primitive type `T` with the given bits.
        #[inline]
        fn scalar_from_bits<T: Any + Clone>(bits: u64) -> Option<T> {
            $(if TypeId::of::<T>() == TypeId::of::<$scalar>() {
                let convert: fn(u64) -> $scalar = $from;
                return (&convert(bits) as &dyn Any).downcast_ref::<T>().cloned();
            })*
            None
        }
    };
}

scalars! {
    f32: |v| u64::from(v.to_bits()), |b| f32::from_bits(b as u32);
    f64: f64::to_bits, f64::from_bits;
    u8: u64::from, |b| b as u8;
    u16: u64::from, |b| b as u16;
    u32: u64::from, |b| b as u32;
    u64: |v| v, |b| b;
    usize: |v| v as u64, |b| b as usize;
    i8: |v| v as u64, |b| b as i8;
    i16: |v| v as u64, |b| b as i16;
    i32: |v| v as u64, |b| b as i32;
    i64: |v| v as u64, |b| b as i64;
    bool: u64::from, |b| b != 0;
}

/// Current value of a slot.
enum SlotValue {
    /// A primitive value.
    Scalar(AtomicU64),
    /// Any other value.
    Shared(RwLock<Arc<dyn Any + Send + Sync>>),
}

impl SlotValue {
    fn new<T: EnvValue>(value: T) -> Self {
        match scalar_to_bits(&value) {
            Some(bits) => Self::Scalar(AtomicU64::new(bits)),
            None => Self::Shared(RwLock::new(Arc::new(value))),
        }
    }
}

/// One registered key with its value.
pub(super) struct EntrySlot {
    pub(super) name: String,
    pub(super) channel: ChannelID,
    type_id: TypeId,
    type_name: &'static str,
    value: SlotValue,
    /// Number of writes.
    version: AtomicU64,
}

impl EntrySlot {
    /// Slot without a channel; the builder assigns one.
    pub(super) fn new<T: EnvValue>(name: String, default: T) -> Self {
        Self {
            name,
            channel: ChannelID::MAX,
            type_id: TypeId::of::<T>(),
            type_name: std::any::type_name::<T>(),
            value: SlotValue::new(default),
            version: AtomicU64::new(0),
        }
    }

    pub(super) fn check_type<T: EnvValue>(&self) -> EnvironmentResult<()> {
        if self.type_id == TypeId::of::<T>() {
            Ok(())
        } else {
            Err(self.type_mismatch(std::any::type_name::<T>()))
        }
    }

    /// Checks that `other` holds a value of the same type.
    #[cfg(feature = "model")]
    pub(super) fn check_same_type(&self, other: &Self) -> EnvironmentResult<()> {
        if self.type_id == other.type_id {
            Ok(())
        } else {
            Err(self.type_mismatch(other.type_name))
        }
    }

    #[cold]
    fn type_mismatch(&self, actual: &'static str) -> EnvironmentError {
        EnvironmentError::TypeMismatch {
            key: self.name.clone(),
            expected: self.type_name,
            actual,
        }
    }

    /// Takes over the value of `other`, which has the same type.
    pub(super) fn replace_default(&mut self, other: Self) {
        self.value = other.value;
    }

    /// `T` must be the type of the slot.
    #[inline]
    fn get<T: EnvValue>(&self) -> EnvironmentResult<T> {
        self.read().map(EnvRef::into_value)
    }

    /// `T` must be the type of the slot.
    #[inline]
    fn read<T: EnvValue>(&self) -> EnvironmentResult<EnvRef<T>> {
        let snapshot = match &self.value {
            SlotValue::Scalar(bits) => {
                scalar_from_bits(bits.load(Ordering::Acquire)).map(EnvRef::Value)
            }
            SlotValue::Shared(value) => {
                let value = Arc::clone(&value.read());
                value.downcast::<T>().ok().map(EnvRef::Shared)
            }
        };
        snapshot.ok_or_else(|| self.type_mismatch(std::any::type_name::<T>()))
    }

    /// `T` must be the type of the slot.
    fn set<T: EnvValue>(&self, value: T) {
        match &self.value {
            SlotValue::Scalar(bits) => {
                if let Some(new) = scalar_to_bits(&value) {
                    bits.store(new, Ordering::Release);
                }
            }
            SlotValue::Shared(current) => {
                let mut value: Arc<dyn Any + Send + Sync> = Arc::new(value);
                // The old value is dropped after the lock is released.
                std::mem::swap(&mut *current.write(), &mut value);
            }
        }
        self.version.fetch_add(1, Ordering::Release);
    }
}

/// A value read from the environment.
///
/// It is the value at the time of the read: later writes do not change it, and
/// holding it blocks no writer.
pub enum EnvRef<T> {
    /// A copy of a primitive value.
    Value(T),
    /// A shared snapshot.
    Shared(Arc<T>),
}

impl<T: Clone> EnvRef<T> {
    /// The value itself, cloned if it is shared.
    #[inline]
    pub fn into_value(self) -> T {
        match self {
            Self::Value(value) => value,
            Self::Shared(value) => Arc::unwrap_or_clone(value),
        }
    }
}

impl<T> Deref for EnvRef<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        match self {
            Self::Value(value) => value,
            Self::Shared(value) => value,
        }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for EnvRef<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

/// The central simulation-wide parameter store.
///
/// The set of keys and their types is fixed when the environment is built;
/// values can change at any time. Writes take effect immediately.
///
/// Systems read and write values through an [`EnvView`], which checks the
/// access they declared; see [`ECSReference::env`]. The methods of this type
/// that take the name of a key are for code outside systems: they return
/// [`EnvironmentError::UseEnvView`] inside a system of the world the
/// environment is attached to.
pub struct Environment {
    id: EnvironmentId,
    slots: Vec<EntrySlot>,
    index: HashMap<String, u32>,
    /// The world the environment is attached to.
    world: OnceLock<WorldId>,
}

impl Environment {
    /// Called by the builder; the names of `slots` are distinct.
    pub(super) fn new(id: EnvironmentId, slots: Vec<EntrySlot>) -> Self {
        let index = slots
            .iter()
            .enumerate()
            .map(|(i, slot)| (slot.name.clone(), i as u32))
            .collect();
        Self {
            id,
            slots,
            index,
            world: OnceLock::new(),
        }
    }

    /// Records that systems of `world` use this environment.
    pub(crate) fn attach_to(&self, world: WorldId) -> EnvironmentResult<()> {
        if *self.world.get_or_init(|| world) == world {
            Ok(())
        } else {
            Err(EnvironmentError::AlreadyAttached)
        }
    }

    #[cfg(feature = "gpu")]
    pub(super) fn id(&self) -> EnvironmentId {
        self.id
    }

    /// Number of writes of a slot of this environment.
    #[cfg(feature = "gpu")]
    pub(super) fn version_at(&self, slot: u32) -> u64 {
        self.slots[slot as usize].version.load(Ordering::Acquire)
    }

    /// Value of a slot of this environment.
    #[cfg(feature = "gpu")]
    pub(super) fn value_at<T: EnvValue>(&self, slot: u32) -> EnvironmentResult<T> {
        self.slots[slot as usize].get()
    }

    /// Returns the number of registered keys.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if no keys are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Returns `true` if a key with the given name exists.
    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Returns the scheduler channel of `key`, or `None` if the key is not
    /// registered.
    #[inline]
    pub fn channel_of(&self, key: &str) -> Option<ChannelID> {
        self.slot_by_name(key).ok().map(|slot| slot.channel)
    }

    /// Returns the channels of all keys, in ascending order.
    pub fn all_channel_ids(&self) -> Vec<ChannelID> {
        let mut ids: Vec<ChannelID> = self.slots.iter().map(|slot| slot.channel).collect();
        ids.sort_unstable();
        ids
    }

    /// Returns a typed handle of `key`.
    ///
    /// # Errors
    /// - [`EnvironmentError::KeyNotFound`] if no such key is registered.
    /// - [`EnvironmentError::TypeMismatch`] if the key has another type.
    pub fn env_key<T: EnvValue>(&self, key: &'static str) -> EnvironmentResult<EnvKey<T>> {
        let slot = *self
            .index
            .get(key)
            .ok_or_else(|| EnvironmentError::KeyNotFound(key.to_owned()))?;
        let entry = &self.slots[slot as usize];
        entry.check_type::<T>()?;
        Ok(EnvKey::new(self.id, slot, entry.channel, key))
    }

    /// Returns the view through which a system that received `ecs` accesses
    /// this environment.
    ///
    /// Use [`ECSReference::env`] for the environment attached to the world.
    pub fn view<'a>(&'a self, ecs: ECSReference<'a>) -> EnvView<'a> {
        EnvView::new(self, ecs.system_context())
    }

    /// Reads the value of `key` in code outside systems.
    ///
    /// # Errors
    /// - [`EnvironmentError::KeyNotFound`] if no such key is registered.
    /// - [`EnvironmentError::TypeMismatch`] if the key has another type.
    /// - [`EnvironmentError::UseEnvView`] inside a system of the world this
    ///   environment is attached to.
    ///
    /// A call from a task or thread that such a system started itself is not
    /// detected.
    pub fn get<T: EnvValue>(&self, key: &str) -> EnvironmentResult<T> {
        let slot = self.slot_for_host::<T>(key)?;
        slot.get()
    }

    /// Writes the value of `key` in code outside systems.
    ///
    /// # Errors
    /// See [`get`](Self::get).
    pub fn set<T: EnvValue>(&self, key: &str, value: T) -> EnvironmentResult<()> {
        self.slot_for_host::<T>(key)?.set(value);
        Ok(())
    }

    fn slot_by_name(&self, key: &str) -> EnvironmentResult<&EntrySlot> {
        match self.index.get(key) {
            Some(&slot) => Ok(&self.slots[slot as usize]),
            None => Err(EnvironmentError::KeyNotFound(key.to_owned())),
        }
    }

    fn slot_for_host<T: EnvValue>(&self, key: &str) -> EnvironmentResult<&EntrySlot> {
        let slot = self.slot_by_name(key)?;
        slot.check_type::<T>()?;
        let position = current_position();
        if position.key.scope() != Scope::OUTSIDE && self.world.get() == Some(&position.world) {
            return Err(EnvironmentError::UseEnvView {
                key: key.to_owned(),
            });
        }
        Ok(slot)
    }

    /// The slot of `key`, which must belong to this environment.
    #[inline]
    fn slot<T>(&self, key: EnvKey<T>) -> EnvironmentResult<&EntrySlot> {
        match self.slots.get(key.slot as usize) {
            Some(slot) if key.env == self.id => Ok(slot),
            _ => Err(EnvironmentError::ForeignKey { key: key.name }),
        }
    }

    #[inline]
    pub(super) fn get_key<T: EnvValue>(&self, key: EnvKey<T>) -> EnvironmentResult<T> {
        self.slot(key)?.get()
    }

    #[inline]
    pub(super) fn read_key<T: EnvValue>(&self, key: EnvKey<T>) -> EnvironmentResult<EnvRef<T>> {
        self.slot(key)?.read()
    }

    #[inline]
    pub(super) fn set_key<T: EnvValue>(&self, key: EnvKey<T>, value: T) -> EnvironmentResult<()> {
        self.slot(key)?.set(value);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::EnvironmentBuilder;

    fn build_env() -> Arc<Environment> {
        EnvironmentBuilder::new()
            .register::<f32>("interest_rate", 0.05)
            .unwrap()
            .register::<u32>("world_width", 100)
            .unwrap()
            .register::<bool>("verbose", false)
            .unwrap()
            .register::<Vec<u32>>("table", vec![1, 2, 3])
            .unwrap()
            .build()
            .unwrap()
    }

    #[test]
    fn access_with_another_type_is_rejected() {
        let env = build_env();
        let error = env.set::<f64>("interest_rate", 1.0).unwrap_err();
        assert!(matches!(error, EnvironmentError::TypeMismatch { .. }));
        let error = env.get::<Vec<u64>>("table").unwrap_err();
        assert!(matches!(error, EnvironmentError::TypeMismatch { .. }));
        let error = env.env_key::<f64>("interest_rate").unwrap_err();
        assert!(matches!(error, EnvironmentError::TypeMismatch { .. }));
    }

    #[test]
    fn unknown_keys_are_rejected() {
        let env = build_env();
        let expected = EnvironmentError::KeyNotFound("missing".into());
        assert_eq!(env.set::<f32>("missing", 1.0).unwrap_err(), expected);
        assert_eq!(env.get::<f32>("missing").unwrap_err(), expected);
        assert_eq!(env.env_key::<f32>("missing").unwrap_err(), expected);
        assert_eq!(env.channel_of("missing"), None);
        assert!(!env.contains_key("missing"));
    }

    #[test]
    fn keys_of_another_environment_are_rejected() {
        let key = build_env().env_key::<f32>("interest_rate").unwrap();
        assert_eq!(
            build_env().get_key(key).unwrap_err(),
            EnvironmentError::ForeignKey {
                key: "interest_rate"
            }
        );
    }

    #[test]
    fn keys_have_distinct_channels() {
        let env = build_env();
        assert_eq!(env.len(), 4);
        let ids = env.all_channel_ids();
        assert_eq!(ids, [0, 1, 2, 3]);
        assert_eq!(env.channel_of("world_width"), Some(1));
        let key = env.env_key::<u32>("world_width").unwrap();
        assert_eq!((key.name(), key.channel_id()), ("world_width", 1));
    }

    /// Every primitive type keeps its exact value, including the sign of
    /// integers and the bits of NaN.
    #[test]
    fn primitive_values_round_trip() {
        fn check<T: EnvValue + std::fmt::Debug>(values: &[T], same: fn(&T, &T) -> bool) {
            let env = EnvironmentBuilder::new()
                .register("value", values[0].clone())
                .unwrap()
                .build()
                .unwrap();
            let key = env.env_key::<T>("value").unwrap();
            assert!(matches!(env.slots[0].value, SlotValue::Scalar(_)));
            for value in values {
                env.set("value", value.clone()).unwrap();
                let read = env.get_key(key).unwrap();
                assert!(same(&read, value), "{read:?} {value:?}");
            }
        }
        check(&[0.0f32, -0.0, f32::NAN, f32::MIN_POSITIVE], |a, b| {
            a.to_bits() == b.to_bits()
        });
        check(&[0.0f64, -0.0, f64::NAN, f64::MAX], |a, b| {
            a.to_bits() == b.to_bits()
        });
        check(&[0u8, u8::MAX], u8::eq);
        check(&[0u16, u16::MAX], u16::eq);
        check(&[0u32, u32::MAX], u32::eq);
        check(&[0u64, u64::MAX], u64::eq);
        check(&[0usize, usize::MAX], usize::eq);
        check(&[0i8, i8::MIN, -1], i8::eq);
        check(&[0i16, i16::MIN, -1], i16::eq);
        check(&[0i32, i32::MIN, -1], i32::eq);
        check(&[0i64, i64::MIN, -1], i64::eq);
        check(&[true, false], bool::eq);
    }

    #[test]
    fn snapshots_do_not_change() {
        let env = build_env();
        let key = env.env_key::<Vec<u32>>("table").unwrap();
        let before = env.read_key(key).unwrap();
        env.set("table", vec![9u32]).unwrap();
        assert_eq!(*before, [1, 2, 3]);
        assert_eq!(env.get_key(key).unwrap(), [9]);
    }

    #[test]
    fn an_environment_belongs_to_one_world() {
        let env = build_env();
        let (a, b) = (WorldId::unique(), WorldId::unique());
        env.attach_to(a).unwrap();
        env.attach_to(a).unwrap();
        assert_eq!(
            env.attach_to(b).unwrap_err(),
            EnvironmentError::AlreadyAttached
        );
    }
}
