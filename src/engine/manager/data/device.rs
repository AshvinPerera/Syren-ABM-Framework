//! The part of the world that is on the GPU.

use super::*;

use crate::engine::component::Signature;

/// What the execution of a GPU system works on.
pub(crate) struct DeviceParts<'a> {
    pub(crate) archetypes: &'a [Archetype],
    pub(crate) registry: &'a RwLock<ComponentRegistry>,
    pub(crate) dirty: &'a mut DirtyChunks,
    pub(crate) world: &'a mut GpuWorldState,
    pub(crate) resources: &'a mut GPUResourceRegistry,
}

impl ECSData {
    pub(crate) fn device_parts(&mut self) -> DeviceParts<'_> {
        DeviceParts {
            archetypes: &self.archetypes,
            registry: &self.registry,
            dirty: &mut self.dirty,
            world: &mut self.gpu_world_state,
            resources: &mut self.gpu_resources,
        }
    }

    /// The GPU resources and the entities.
    pub(crate) fn boundary_parts(&mut self) -> (&mut GPUResourceRegistry, &EntityShards) {
        (&mut self.gpu_resources, &self.shards)
    }

    /// Whether some column is newer on the device.
    pub(crate) fn has_pending_columns(&self) -> bool {
        self.gpu_world_state.mirror.is_pending()
    }

    /// Fails if a column of one of `archetypes` is newer on the device.
    pub(super) fn check_synced(
        &self,
        archetypes: &[ArchetypeID],
        component_id: ComponentID,
    ) -> Result<(), ExecutionError> {
        let mirror = &self.gpu_world_state.mirror;
        if mirror.is_pending() {
            let is_pending = |&id: &ArchetypeID| mirror.is_column_pending(id, component_id);
            if archetypes.iter().any(is_pending) {
                return Err(ExecutionError::GpuColumnNotSynced { component_id });
            }
        }
        Ok(())
    }

    /// Copies the columns that are newer on the device back: those of
    /// `components`, or all of them.
    pub(crate) fn sync_columns(&mut self, components: Option<&Signature>) -> ECSResult<()> {
        if !self.has_pending_columns() {
            return Ok(());
        }
        let _span = crate::span!("GPU::sync_columns");
        let runtime = self.gpu_resources.runtime()?;
        self.gpu_world_state
            .mirror
            .sync(&runtime, &self.archetypes, components)
    }

    /// Gives up what is newer on the device.
    pub(crate) fn discard_pending_columns(&mut self) {
        self.gpu_world_state.mirror.discard_pending(&self.dirty);
    }

    /// Downloads those of `resources` that a GPU system wrote.
    pub(crate) fn sync_resources(&mut self, resources: &[GPUResourceID]) -> ECSResult<()> {
        if resources.is_empty() {
            return Ok(());
        }
        let _span = crate::span!("GPU::sync_resources");
        let runtime = self.gpu_resources.runtime()?;
        self.gpu_resources
            .download_pending(&runtime.context, resources)
    }
}
