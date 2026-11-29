//! Errors produced while building a [`Model`](crate::model::Model).

use crate::engine::error::ECSError;
use crate::engine::types::{ChannelID, SystemID};

/// Errors that can occur during model construction.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// ECS-level setup or scheduler validation failed.
    #[error(transparent)]
    Ecs(#[from] ECSError),

    /// Agent template registration failed.
    #[error(transparent)]
    Agent(#[from] crate::agents::AgentError),

    /// Two component columns supplied for one agent template disagreed on how
    /// many agents they describe. Every column of a template must cover the
    /// same entities.
    #[error(
        "agent template `{template}` was given columns of differing lengths: expected {expected}, found {found}"
    )]
    AgentPopulationLengthMismatch {
        /// Name of the agent template whose columns disagreed.
        template: String,
        /// Length established by the first column supplied for the template.
        expected: usize,
        /// Length of the column that disagreed with it.
        found: usize,
    },

    /// Message registration failed.
    #[cfg(feature = "messaging")]
    #[error(transparent)]
    Messaging(#[from] crate::messaging::MessagingError),

    /// Environment registration failed.
    #[error(transparent)]
    Environment(#[from] crate::environment::EnvironmentError),

    /// Default entity shards could not be created.
    #[error(transparent)]
    Spawn(#[from] crate::engine::error::SpawnError),

    /// A transient message channel crosses scheduler boundaries.
    #[error(
        "message channel {channel_id} crosses scheduler boundary from {producer_scope} to {consumer_scope}"
    )]
    CrossSchedulerMessageChannel {
        /// Channel that crossed scopes.
        channel_id: ChannelID,
        /// Scope producing the channel.
        producer_scope: String,
        /// Scope consuming the channel.
        consumer_scope: String,
    },

    /// An environment channel flows backward relative to model tick order.
    #[error(
        "environment channel {channel_id} flows backward from {producer_scope} to {consumer_scope}"
    )]
    BackwardEnvironmentChannel {
        /// Channel with invalid flow.
        channel_id: ChannelID,
        /// Scope producing the channel.
        producer_scope: String,
        /// Scope consuming the channel.
        consumer_scope: String,
    },

    /// Two systems of one model, in different schedulers, have the same id.
    #[error("system id {system_id} is used in scope {first_scope} and in scope {second_scope}")]
    DuplicateSystemId {
        /// The id.
        system_id: SystemID,
        /// Scope of the first system: a sub-scheduler's name or `root`.
        first_scope: String,
        /// Scope of the second system.
        second_scope: String,
    },

    /// A nested model was built without a seed.
    #[error("nested model {name} was built without a seed; use `ModelBuilder::with_seed`")]
    NestedSeedNotSet {
        /// Name of the nested model.
        name: String,
    },

    /// Two sub-schedulers were registered with the same display name.
    #[error("duplicate sub-scheduler name: {name}")]
    DuplicateSubSchedulerName {
        /// Duplicate name.
        name: String,
    },

    /// A lock needed during build was poisoned.
    #[error("model build lock poisoned: {0}")]
    LockPoisoned(&'static str),
}
