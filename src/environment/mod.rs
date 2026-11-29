//! Simulation-wide typed values.
//!
//! An [`Environment`] holds named, typed values that all systems share, such as
//! interest rates, world dimensions or policy parameters. The keys and their
//! types are fixed when it is built; values change through
//! [`EnvView::set`] in systems and [`Environment::set`] in code outside
//! systems.
//!
//! A system declares the keys it reads and writes
//! ([`AccessSets::env_read`](crate::AccessSets::env_read),
//! [`AccessSets::env_write`](crate::AccessSets::env_write)) and accesses them
//! through [`ECSReference::env`](crate::ECSReference::env):
//!
//! ```
//! # #[cfg(feature = "model")] {
//! use syren::model::ModelBuilder;
//! use syren::{AccessSets, FnSystem};
//!
//! let mut builder = ModelBuilder::new();
//! let rate = builder.register_environment("rate", 0.05_f64)?;
//! let mut model = builder
//!     .with_system(
//!         FnSystem::new(1, "compound", AccessSets::default(), move |ecs| {
//!             Ok(ecs.env()?.update(rate, |rate| *rate *= 2.0)?)
//!         })
//!         .writes_env(rate.channel_id()),
//!     )
//!     .build()?;
//! model.tick()?;
//! assert_eq!(model.environment().get::<f64>("rate")?, 0.1);
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Systems that access the same key run in the order of their ids when at least
//! one of them writes it. Writes take effect immediately and are kept when the
//! system or its stage fails.

pub mod boundary;
pub mod builder;
pub mod error;
pub mod handle;
pub mod store;
pub mod system;
pub mod view;

#[cfg(feature = "gpu")]
pub mod uniform;

pub use boundary::EnvironmentBoundary;
pub use builder::EnvironmentBuilder;
pub use error::{EnvironmentError, EnvironmentResult};
pub use handle::EnvKey;
pub use store::{EnvRef, EnvValue, Environment};
pub use system::EnvironmentSystem;
pub use view::EnvView;

#[cfg(feature = "gpu")]
pub use uniform::{EnvPod, EnvUniformBuffer, EnvUniformLayout};
