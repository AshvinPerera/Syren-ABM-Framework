//! Typed handle of an environment key.

use std::fmt;
use std::marker::PhantomData;

use crate::engine::types::ChannelID;

use super::store::EnvironmentId;

/// A typed, copyable handle of one environment key.
///
/// Returned by `ModelBuilder::register_environment` and
/// [`Environment::env_key`](super::Environment::env_key), both of which check
/// the type. A system declares its access with the key's channel and accesses
/// the value through an [`EnvView`](super::EnvView):
///
/// ```
/// use syren::environment::EnvironmentBuilder;
/// use syren::{AccessSets, FnSystem};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let env = EnvironmentBuilder::new().register("rate", 0.05_f64)?.build()?;
/// let rate = env.env_key::<f64>("rate")?;
/// let system = FnSystem::new(1, "compound", AccessSets::default(), move |ecs| {
///     let env = ecs.env()?;
///     env.set(rate, env.get(rate)? * 1.01)?;
///     Ok(())
/// })
/// .writes_env(rate.channel_id());
/// # let _ = system;
/// # Ok(())
/// # }
/// ```
pub struct EnvKey<T> {
    pub(super) env: EnvironmentId,
    pub(super) slot: u32,
    channel_id: ChannelID,
    pub(super) name: &'static str,
    // `fn() -> T`: the handle stores no `T`, so it is `Send` and `Sync` for
    // every `T`.
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for EnvKey<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for EnvKey<T> {}

impl<T> fmt::Debug for EnvKey<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnvKey")
            .field("name", &self.name)
            .field("channel_id", &self.channel_id)
            .finish_non_exhaustive()
    }
}

impl<T> EnvKey<T> {
    pub(super) fn new(
        env: EnvironmentId,
        slot: u32,
        channel_id: ChannelID,
        name: &'static str,
    ) -> Self {
        Self {
            env,
            slot,
            channel_id,
            name,
            _marker: PhantomData,
        }
    }

    /// Returns the scheduler channel of the key.
    ///
    /// Insert it into [`AccessSets::env_read`](crate::AccessSets::env_read) or
    /// [`AccessSets::env_write`](crate::AccessSets::env_write) of the systems
    /// that access the value. In `produces` and `consumes` it orders systems
    /// (with a boundary in between) without granting access.
    #[inline]
    pub fn channel_id(self) -> ChannelID {
        self.channel_id
    }

    /// Returns the name of the key.
    #[inline]
    pub fn name(self) -> &'static str {
        self.name
    }
}
