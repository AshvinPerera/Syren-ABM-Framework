//! Access to an environment from a running system.

use crate::engine::activation::{current_position, SystemContext};
use crate::engine::error::AccessKind;
use crate::engine::types::ChannelID;

use super::error::{EnvironmentError, EnvironmentResult};
use super::handle::EnvKey;
use super::store::{EnvRef, EnvValue, Environment};

/// Reads and writes environment values on behalf of a system.
///
/// Obtained from [`ECSReference::env`](crate::ECSReference::env) or
/// [`Environment::view`]. In a system, every access must be covered by the
/// system's [`AccessSets`](crate::AccessSets): reads by `env_read` or
/// `env_write`, writes by `env_write`. Outside systems (host code, agent
/// hooks, bridges) nothing is checked.
///
/// A write takes effect immediately and stays if the system or its stage fails
/// later, like a component write. The scheduler runs systems that write a key
/// and systems that read or write the same key in the order of their ids.
#[derive(Clone, Copy)]
pub struct EnvView<'a> {
    env: &'a Environment,
    system: Option<&'a SystemContext<'a>>,
}

impl<'a> EnvView<'a> {
    pub(super) fn new(env: &'a Environment, system: Option<&'a SystemContext<'a>>) -> Self {
        Self { env, system }
    }

    /// The environment behind this view.
    pub fn environment(&self) -> &'a Environment {
        self.env
    }

    /// Reads a value. May be called in a query closure; for values other than
    /// primitive types, prefer one [`read`](Self::read) before the query.
    ///
    /// # Errors
    /// - [`EnvironmentError::UndeclaredAccess`] if the running system did not
    ///   declare the key.
    /// - [`EnvironmentError::ForeignKey`] for a key of another environment.
    #[inline]
    pub fn get<T: EnvValue>(&self, key: EnvKey<T>) -> EnvironmentResult<T> {
        self.check(key, AccessKind::Read)?;
        self.env.get_key(key)
    }

    /// Reads a value without cloning it. The result is a snapshot: it does not
    /// change when the key is written, and holding it blocks nobody.
    ///
    /// # Errors
    /// See [`get`](Self::get).
    #[inline]
    pub fn read<T: EnvValue>(&self, key: EnvKey<T>) -> EnvironmentResult<EnvRef<T>> {
        self.check(key, AccessKind::Read)?;
        self.env.read_key(key)
    }

    /// Writes a value.
    ///
    /// Call it from the system's own body, not from a query closure or a task
    /// the system spawned: the last of several such writes would depend on
    /// thread timing. A call in a query closure is always rejected. A call in
    /// a `rayon` task is not allowed either, but is not always detected: a
    /// task that runs on the body's own thread passes the check.
    ///
    /// # Errors
    /// - [`EnvironmentError::UndeclaredAccess`] if the running system did not
    ///   declare that it writes the key.
    /// - [`EnvironmentError::WriteOutsideSystemBody`] in a query closure, and
    ///   in a task that runs on another thread.
    /// - [`EnvironmentError::ForeignKey`] for a key of another environment.
    pub fn set<T: EnvValue>(&self, key: EnvKey<T>, value: T) -> EnvironmentResult<()> {
        self.check(key, AccessKind::Write)?;
        self.check_body(key.name())?;
        self.env.set_key(key, value)
    }

    /// Reads a value, changes it with `f`, and writes it.
    ///
    /// # Errors
    /// See [`set`](Self::set).
    pub fn update<T: EnvValue>(
        &self,
        key: EnvKey<T>,
        f: impl FnOnce(&mut T),
    ) -> EnvironmentResult<()> {
        self.check(key, AccessKind::Write)?;
        self.check_body(key.name())?;
        let mut value = self.env.get_key(key)?;
        f(&mut value);
        self.env.set_key(key, value)
    }

    #[inline]
    fn check<T>(&self, key: EnvKey<T>, kind: AccessKind) -> EnvironmentResult<()> {
        match self.system {
            Some(system) if !system.allows_env(key.channel_id(), kind) => {
                Err(undeclared(system, key.name(), key.channel_id(), kind))
            }
            _ => Ok(()),
        }
    }

    fn check_body(&self, key: &'static str) -> EnvironmentResult<()> {
        let Some(system) = self.system else {
            return Ok(());
        };
        let position = current_position();
        if position.owner == system.owner() && !position.key.in_block() {
            Ok(())
        } else {
            Err(EnvironmentError::WriteOutsideSystemBody { key })
        }
    }
}

#[cold]
fn undeclared(
    system: &SystemContext<'_>,
    key: &'static str,
    channel_id: ChannelID,
    kind: AccessKind,
) -> EnvironmentError {
    EnvironmentError::UndeclaredAccess {
        system_id: system.run.system_id,
        key,
        channel_id,
        kind,
    }
}
