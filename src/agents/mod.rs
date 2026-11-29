//! Domain-facing agent API layered over the raw ECS.
//!
//! Enable with `--features agents`.
//!
//! ## What this module provides
//!
//! | Type | Role |
//! |------|------|
//! | [`AgentTemplate`] | Named, typed agent class definition |
//! | [`AgentTemplateBuilder`] | Fluent builder for templates |
//! | [`AgentTemplateHandle`] | Shared handle of a registered template, usable in systems |
//! | [`AgentSpawner`] | Deferred spawn builder with per-field overrides |
//! | [`AgentHandle`] | Single-entity typed component access (CPU lookups only) |
//! | [`AgentRegistry`] | Templates of a model and the agents spawned from them |
//! | [`AgentError`] / [`AgentResult`] | Module error type and result alias |
//!
//! ## Error boundary
//!
//! * Inside this module, all fallible functions return `Result<T, AgentError>`.
//! * At scheduler/manager boundaries, convert with `map_err(ECSError::from)?`.

pub mod batch;
pub mod error;
pub mod handle;
pub mod hooks;
pub mod registry;
pub mod spawner;
pub mod template;

pub use crate::engine::types::AgentTemplateId;
pub use batch::AgentBatch;
pub use error::{AgentError, AgentResult};
pub use handle::{AgentHandle, AgentHandleError};
pub use hooks::{DespawnBatchHook, DespawnHook, SpawnBatchHook, SpawnHook};
pub use registry::{AgentEntities, AgentRegistry};
pub use spawner::AgentSpawner;
pub use template::{
    AgentTemplate, AgentTemplateBuilder, AgentTemplateHandle, ColumnFactory, DefaultFactory,
};
