//! Handles of spaces registered on a model.

use crate::engine::boundary::{BoundaryHandleId, BoundaryResource};
use crate::engine::component::Signature;
use crate::engine::entity::Entity;
use crate::engine::error::ECSResult;
use crate::engine::manager::ECSReference;
use crate::engine::systems::{AccessSets, FnSystem};
use crate::engine::types::{ChannelID, ComponentID, SystemID};

use super::{ContinuousSpace2D, GridPosition, GridSpace2D, SpacePosition};

/// Identifies a [`ContinuousSpace2D`] registered with
/// `ModelBuilder::register_continuous_space`.
#[derive(Clone, Copy, Debug)]
pub struct ContinuousSpaceHandle {
    boundary: BoundaryHandleId<ContinuousSpace2D>,
    channel: ChannelID,
}

impl ContinuousSpaceHandle {
    #[cfg(feature = "model")]
    pub(crate) fn new(boundary: BoundaryHandleId<ContinuousSpace2D>, channel: ChannelID) -> Self {
        Self { boundary, channel }
    }

    /// Id for [`ECSReference::boundary_resource`].
    #[inline]
    pub fn boundary(&self) -> BoundaryHandleId<ContinuousSpace2D> {
        self.boundary
    }

    /// Channel that systems querying the space consume.
    #[inline]
    pub fn channel(&self) -> ChannelID {
        self.channel
    }

    /// System that stages every agent with component `P`, so that systems that
    /// consume the channel observe the positions of the tick.
    pub fn reindex_system<P>(
        &self,
        id: SystemID,
        position: ComponentID,
    ) -> FnSystem<impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static>
    where
        P: SpacePosition + Send + Sync + 'static,
    {
        stage_system(
            id,
            position,
            self.boundary,
            self.channel,
            |space, entity, p: &P| {
                let (x, y) = p.xy();
                space.stage(entity, x, y);
            },
        )
    }
}

/// Identifies a [`GridSpace2D`] registered with
/// `ModelBuilder::register_grid_space`.
#[derive(Clone, Copy, Debug)]
pub struct GridSpaceHandle {
    boundary: BoundaryHandleId<GridSpace2D>,
    channel: ChannelID,
    claims: ChannelID,
}

impl GridSpaceHandle {
    #[cfg(feature = "model")]
    pub(crate) fn new(
        boundary: BoundaryHandleId<GridSpace2D>,
        channel: ChannelID,
        claims: ChannelID,
    ) -> Self {
        Self {
            boundary,
            channel,
            claims,
        }
    }

    /// Id for [`ECSReference::boundary_resource`].
    #[inline]
    pub fn boundary(&self) -> BoundaryHandleId<GridSpace2D> {
        self.boundary
    }

    /// Channel that systems querying the space consume.
    #[inline]
    pub fn channel(&self) -> ChannelID {
        self.channel
    }

    /// Channel that bidding systems produce and resolving systems consume; see
    /// [`GridClaims`](super::GridClaims).
    #[inline]
    pub fn claims_channel(&self) -> ChannelID {
        self.claims
    }

    /// System that stages every agent with component `P`, so that systems that
    /// consume the channel observe the cells of the tick.
    pub fn reindex_system<P>(
        &self,
        id: SystemID,
        position: ComponentID,
    ) -> FnSystem<impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static>
    where
        P: GridPosition + Send + Sync + 'static,
    {
        stage_system(
            id,
            position,
            self.boundary,
            self.channel,
            |space, entity, p: &P| {
                let (col, row) = p.cell();
                space.stage(entity, col, row);
            },
        )
    }
}

/// System that calls `stage` for every agent with component `P`.
fn stage_system<S, P>(
    id: SystemID,
    position: ComponentID,
    boundary: BoundaryHandleId<S>,
    channel: ChannelID,
    stage: impl Fn(&S, Entity, &P) + Send + Sync + 'static,
) -> FnSystem<impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static>
where
    S: BoundaryResource + 'static,
    P: Send + Sync + 'static,
{
    let mut read = Signature::default();
    read.set(position);
    let access = AccessSets {
        read,
        ..AccessSets::default()
    };
    FnSystem::new(id, "reindex space", access, move |ecs: ECSReference<'_>| {
        let space = ecs.boundary_resource(boundary)?;
        let query = ecs.query()?.read::<P>()?.build()?;
        ecs.for_each_entity_r1::<P>(query, |entity, position| stage(&space, entity, position))
    })
    .produces(channel)
}
