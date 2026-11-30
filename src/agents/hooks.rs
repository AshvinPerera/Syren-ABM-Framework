//! Lifecycle hooks for agent spawn and despawn events.
//!
//! ## Design
//!
//! Hooks are Boxed closures stored inside [`crate::agents::AgentTemplate`]. They are
//! **never** called inside `System::run`. Instead, they are invoked by the
//! model orchestration layer (e.g. `Model::tick`) after
//! `apply_deferred_commands` completes and the resolved entity handles are
//! available.
//!
//! Hook invocation is wired through the model-owned
//! [`AgentRegistry`](super::registry::AgentRegistry): the model runs the hooks
//! after each drain of deferred commands.
//!
//! ## Constraints
//!
//! * Hooks **must not** be called while a query iteration is live.
//! * Hooks receive an [`ECSReference`] and an [`Entity`]; they may enqueue
//!   further [`crate::Command`]s via [`ECSReference::defer`] but must not call
//!   [`ECSReference::with_exclusive`].
//! * Both hook types are `Send + Sync` so that [`crate::agents::AgentTemplate`] remains
//!   `Send + Sync`.

use crate::engine::entity::Entity;
use crate::engine::manager::ECSReference;

/// Called for each new agent of a template.
///
/// Hooks run after the drain of deferred commands that spawned the agent, as
/// code outside every system. [`ECSReference::run_context`] holds the model's
/// seed and tick and the id
/// [`SPAWN_HOOK_SYSTEM_ID`](crate::SPAWN_HOOK_SYSTEM_ID), so random numbers
/// drawn with [`DetRng::from_context`](crate::DetRng::from_context) depend on
/// the model's seed. Commands a hook defers are applied by the next drain.
///
/// A panic in a hook propagates; the calls that had not started stay queued and
/// run after the next drain.
pub type SpawnHook = Box<dyn Fn(ECSReference<'_>, Entity) + Send + Sync>;

/// Called once per batch spawn with all its agents; see [`SpawnHook`].
pub type SpawnBatchHook = Box<dyn Fn(ECSReference<'_>, &[Entity]) + Send + Sync>;

/// Called for each agent of a template that was removed, after the drain that
/// removed it, by whatever command; see [`SpawnHook`]. The entity no longer
/// exists. The run context has the id
/// [`DESPAWN_HOOK_SYSTEM_ID`](crate::DESPAWN_HOOK_SYSTEM_ID).
pub type DespawnHook = SpawnHook;

/// Called once per batch despawn command with the agents of the template that
/// it removed; see [`DespawnHook`].
pub type DespawnBatchHook = SpawnBatchHook;
