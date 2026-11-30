//! Boundary resource that owns the channels of an environment.

use std::any::Any;
use std::sync::Arc;

use crate::engine::boundary::{BoundaryContext, BoundaryResource};
use crate::engine::error::ECSResult;
use crate::engine::types::ChannelID;

use super::store::Environment;

/// Registers the channels of an [`Environment`] with a world.
///
/// Writes to the environment take effect immediately, so the lifecycle hooks
/// have nothing to do. A model registers one of these for its environment.
pub struct EnvironmentBoundary {
    env: Arc<Environment>,
    channels: Vec<ChannelID>,
}

impl EnvironmentBoundary {
    /// Creates a boundary resource for `env`.
    pub fn new(env: Arc<Environment>) -> Self {
        let channels = env.all_channel_ids();
        Self { env, channels }
    }

    /// Returns the environment.
    pub fn environment(&self) -> &Arc<Environment> {
        &self.env
    }
}

impl BoundaryResource for EnvironmentBoundary {
    fn name(&self) -> &str {
        "EnvironmentBoundary"
    }

    fn channels(&self) -> &[ChannelID] {
        &self.channels
    }

    fn begin_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        Ok(())
    }

    fn end_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        Ok(())
    }

    fn finalise(
        &mut self,
        _ctx: &mut BoundaryContext<'_>,
        _channels: &[ChannelID],
    ) -> ECSResult<()> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::EnvironmentBuilder;

    #[test]
    fn a_boundary_owns_every_channel_of_its_environment() {
        let env = EnvironmentBuilder::new()
            .register::<f32>("rate", 0.05)
            .unwrap()
            .register::<u32>("width", 100)
            .unwrap()
            .build()
            .unwrap();
        let boundary = EnvironmentBoundary::new(Arc::clone(&env));
        assert_eq!(boundary.channels(), env.all_channel_ids());
        assert_eq!(boundary.channels().len(), 2);
    }
}
