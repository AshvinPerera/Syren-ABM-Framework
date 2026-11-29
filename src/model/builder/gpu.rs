//! Registration of GPU resources.

use std::sync::Arc;

use crate::engine::error::AccessKind;
use crate::engine::manager::ECSManager;
use crate::engine::scheduler::Scheduler;
use crate::engine::systems::System;
use crate::engine::types::GPUResourceID;
use crate::environment::{EnvUniformLayout, Environment, EnvironmentError};
use crate::gpu::GPUResourceUse;

use super::super::error::ModelError;
use super::ModelBuilder;

/// A GPU resource that `build` registers.
pub(super) enum PendingGpuResource {
    #[cfg(feature = "messaging_gpu")]
    Messages(Box<crate::messaging::gpu::GpuMessageResource>),
    Uniform(EnvUniformLayout),
}

impl ModelBuilder {
    /// Registers a uniform buffer with values of the model's environment and
    /// returns the use that GPU systems list in
    /// [`GpuSystem::uses_resources`](crate::GpuSystem::uses_resources).
    ///
    /// Before every dispatch of such a system, the values that were written since
    /// the last one are uploaded. The system must declare in
    /// [`AccessSets::env_read`](crate::AccessSets::env_read) that it reads the keys,
    /// which also orders it with the systems that write them.
    ///
    /// # Errors
    /// [`ModelError::Environment`] if the layout has no fields or its keys belong
    /// to another environment.
    pub fn register_env_uniform(
        &mut self,
        layout: EnvUniformLayout,
    ) -> Result<GPUResourceUse, ModelError> {
        layout.check(self.environment_builder.id())?;
        let id = self.gpu_resources.len() as GPUResourceID;
        self.gpu_resources.push(PendingGpuResource::Uniform(layout));
        Ok(GPUResourceUse::read(id))
    }
}

/// Registers the resources; their ids are their positions.
pub(super) fn register_resources(
    ecs: &ECSManager,
    environment: &Arc<Environment>,
    resources: Vec<PendingGpuResource>,
) -> Result<(), ModelError> {
    let world = ecs.world_ref();
    for (position, resource) in resources.into_iter().enumerate() {
        let id = match resource {
            #[cfg(feature = "messaging_gpu")]
            PendingGpuResource::Messages(resource) => world.register_gpu_resource(*resource)?,
            PendingGpuResource::Uniform(layout) => {
                world.register_gpu_resource(layout.build(Arc::clone(environment))?)?
            }
        };
        debug_assert_eq!(id as usize, position);
    }
    Ok(())
}

/// Checks that the systems declare the keys of the uniforms they use.
pub(super) fn validate_uniforms(
    scheduler: &Scheduler,
    resources: &[PendingGpuResource],
) -> Result<(), ModelError> {
    for system in scheduler.systems_iter() {
        let uses = system.gpu().map_or(&[][..], |gpu| gpu.uses_resources());
        for used in uses {
            if let Some(PendingGpuResource::Uniform(layout)) = resources.get(used.id as usize) {
                validate_keys(system, layout)?;
            }
        }
    }
    Ok(())
}

fn validate_keys(system: &dyn System, layout: &EnvUniformLayout) -> Result<(), ModelError> {
    let access = system.access();
    for (channel_id, key) in layout.channels() {
        if !access.env_read.contains(channel_id) && !access.env_write.contains(channel_id) {
            return Err(ModelError::Environment(
                EnvironmentError::UndeclaredAccess {
                    system_id: system.id(),
                    key,
                    channel_id,
                    kind: AccessKind::Read,
                },
            ));
        }
    }
    Ok(())
}
