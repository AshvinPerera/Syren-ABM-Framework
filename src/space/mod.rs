//! Agent spaces: discrete grids and continuous 2-D space.
//!
//! ABM models ask "who is near me?" over **agents** (the spatial *message* grid
//! answers it over messages). This module provides two boundary resources that
//! hold a per-tick spatial index over agents:
//!
//! - [`ContinuousSpace2D`]: agents at real-valued positions; radius and
//!   k-nearest queries.
//! - [`GridSpace2D`]: agents on discrete cells; occupancy queries, Moore and
//!   von Neumann neighbourhoods, and [`GridClaims`] for deterministic parallel
//!   movement.
//!
//! Both support planes and tori; see [`GridGeometry`].
//!
//! # Data flow
//!
//! A staging system iterates the position component and stages every agent's
//! position, declaring `produces` on the space's channel. The index is built at
//! the next boundary. Systems that query the space declare `consumes` on the
//! channel and therefore observe a complete, unchanging snapshot of the
//! positions as of the staging system.
//!
//! `ModelBuilder::register_continuous_space` and `register_grid_space` register
//! a space and return a handle whose `reindex_system` is such a staging system:
//!
//! ```
//! # #[cfg(feature = "model")] {
//! # use std::sync::{Arc, RwLock};
//! use syren::agents::AgentTemplate;
//! use syren::model::ModelBuilder;
//! use syren::space::{GridGeometry, SpacePosition};
//! use syren::{AccessSets, ComponentRegistry, FnSystem};
//!
//! #[derive(Clone, Copy, Default)]
//! struct Position(f32, f32);
//!
//! impl SpacePosition for Position {
//!     fn xy(&self) -> (f32, f32) {
//!         (self.0, self.1)
//!     }
//! }
//!
//! let mut registry = ComponentRegistry::new();
//! let position = registry.register::<Position>()?;
//! let mut builder =
//!     ModelBuilder::new().with_component_registry(Arc::new(RwLock::new(registry)));
//! let space = builder.register_continuous_space(GridGeometry::new(100.0, 100.0, 5.0, true)?)?;
//!
//! let mut access = AccessSets::default();
//! access.read.set(position);
//! access.consumes.insert(space.channel());
//! let walkers = vec![Position(1.0, 1.0), Position(99.0, 1.0), Position(50.0, 50.0)];
//! let mut model = builder
//!     .with_agent_template(
//!         AgentTemplate::builder("walker").with_component::<Position>(position)?.build(),
//!     )?
//!     .with_agent_population("walker", position, walkers)?
//!     .with_system(space.reindex_system::<Position>(1, position))
//!     .with_system(FnSystem::new(2, "look around", access, move |ecs| {
//!         let index = ecs.boundary_resource(space.boundary())?;
//!         let query = ecs.query()?.read::<Position>()?.build()?;
//!         ecs.for_each_r1::<Position>(query, |position| {
//!             let near = index.neighbors_within(position.0, position.1, 3.0).count();
//!             assert_eq!(near, if position.0 == 50.0 { 1 } else { 2 });
//!         })
//!     }))
//!     .build()?;
//! model.run(2)?;
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Determinism
//!
//! The order within a cell is by entity id, so query results and their order are
//! the same at any thread count.

mod geometry;
mod handle;
mod index;

/// Continuous 2-D space with radius and k-nearest agent queries.
pub mod continuous;
/// Discrete cell grid with occupancy queries and movement claims.
pub mod grid;

pub use continuous::ContinuousSpace2D;
pub use geometry::GridGeometry;
pub use grid::{GridClaims, GridSpace2D};
pub use handle::{ContinuousSpaceHandle, GridSpaceHandle};

/// Read access to an agent's continuous position, implemented by the
/// position component a [`ContinuousSpace2D`] indexes.
pub trait SpacePosition {
    /// World-space coordinates of the agent.
    fn xy(&self) -> (f32, f32);
}

/// Read access to an agent's grid cell, implemented by the position
/// component a [`GridSpace2D`] indexes.
pub trait GridPosition {
    /// `(column, row)` cell of the agent.
    fn cell(&self) -> (u32, u32);
}

/// Errors of space configuration.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SpaceError {
    /// A size was not positive and finite, or the space has no or too many
    /// cells.
    #[error(
        "invalid space geometry: width {width}, height {height}, cell size {cell_size} (sizes must be positive and finite, with at most u32::MAX cells)"
    )]
    InvalidGeometry {
        /// Configured width.
        width: f32,
        /// Configured height.
        height: f32,
        /// Configured cell size.
        cell_size: f32,
    },
}
