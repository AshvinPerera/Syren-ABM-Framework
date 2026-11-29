//! Top-level model composition API.

pub mod builder;
pub mod error;
mod lifecycle;
mod model;
pub mod nested;
pub mod sub_scheduler;

pub use builder::ModelBuilder;
pub use error::ModelError;
pub use model::Model;
pub use nested::{NestedBridge, NestedModel};
pub use sub_scheduler::SubScheduler;
