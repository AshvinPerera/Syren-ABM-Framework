//! A [`System`] that receives the view of an environment.

use std::sync::Arc;

use crate::engine::error::ECSResult;
use crate::engine::manager::ECSReference;
use crate::engine::systems::{AccessSets, System, SystemBackend};
use crate::engine::types::SystemID;

use super::handle::EnvKey;
use super::store::Environment;
use super::view::EnvView;

type EnvironmentSystemFn = dyn Fn(EnvView<'_>, ECSReference<'_>) -> ECSResult<()> + Send + Sync;

/// A [`System`] backed by a closure that receives an [`EnvView`] of one
/// environment.
///
/// The environment need not be the one attached to the world; a system of a
/// world without an attached environment uses it this way.
///
/// ```
/// use std::sync::Arc;
/// use syren::environment::{EnvironmentBuilder, EnvironmentSystem};
/// use syren::AccessSets;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let env = EnvironmentBuilder::new().register("tax_rate", 0.2_f64)?.build()?;
/// let rate = env.env_key::<f64>("tax_rate")?;
/// let system = EnvironmentSystem::new(
///     1,
///     "raise tax rate",
///     AccessSets::default(),
///     Arc::clone(&env),
///     move |env, _ecs| Ok(env.update(rate, |rate| *rate *= 1.01)?),
/// )
/// .writes(rate);
/// # let _ = system;
/// # Ok(())
/// # }
/// ```
pub struct EnvironmentSystem {
    id: SystemID,
    name: String,
    access: AccessSets,
    env: Arc<Environment>,
    func: Box<EnvironmentSystemFn>,
}

impl EnvironmentSystem {
    /// Creates a system that runs `func` with a view of `env`.
    ///
    /// `access` declares the components and channels the system uses; add the
    /// environment keys with [`reads`](Self::reads) and
    /// [`writes`](Self::writes).
    pub fn new<F>(
        id: SystemID,
        name: impl Into<String>,
        access: AccessSets,
        env: Arc<Environment>,
        func: F,
    ) -> Self
    where
        F: Fn(EnvView<'_>, ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static,
    {
        Self {
            id,
            name: name.into(),
            access,
            env,
            func: Box::new(func),
        }
    }

    /// Declares that the system reads `key`.
    #[must_use]
    pub fn reads<T>(mut self, key: EnvKey<T>) -> Self {
        self.access.env_read.insert(key.channel_id());
        self
    }

    /// Declares that the system writes `key`. Writing includes reading.
    #[must_use]
    pub fn writes<T>(mut self, key: EnvKey<T>) -> Self {
        self.access.env_write.insert(key.channel_id());
        self
    }
}

impl System for EnvironmentSystem {
    fn id(&self) -> SystemID {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn access(&self) -> &AccessSets {
        &self.access
    }

    fn backend(&self) -> SystemBackend {
        SystemBackend::CPU
    }

    fn run(&self, ecs: ECSReference<'_>) -> ECSResult<()> {
        (self.func)(self.env.view(ecs), ecs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::EnvironmentBuilder;

    #[test]
    fn the_declared_keys_are_part_of_the_access_sets() {
        let env = EnvironmentBuilder::new()
            .register("a", 0u32)
            .unwrap()
            .register("b", 0u32)
            .unwrap()
            .build()
            .unwrap();
        let a = env.env_key::<u32>("a").unwrap();
        let b = env.env_key::<u32>("b").unwrap();
        let name = String::from("system");
        let system = EnvironmentSystem::new(7, name, AccessSets::default(), env, |_, _| Ok(()))
            .reads(a)
            .writes(b);
        assert_eq!((system.id(), system.name()), (7, "system"));
        assert!(system.access().env_read.contains(a.channel_id()));
        assert!(system.access().env_write.contains(b.channel_id()));
        assert!(!system.access().env_write.contains(a.channel_id()));
    }
}
