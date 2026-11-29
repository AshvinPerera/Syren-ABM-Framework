//! Registration of messages.

use crate::engine::types::BoundaryID;
#[cfg(feature = "messaging_gpu")]
use crate::engine::types::GPUResourceID;
#[cfg(feature = "messaging_gpu")]
use crate::messaging::gpu::GpuKeyMetadata;
use crate::messaging::{
    BruteForceMessage, BucketMessage, Capacity, MessageHandle, SpatialConfig, SpatialMessage,
    TargetedMessage,
};
#[cfg(feature = "messaging_gpu")]
use crate::messaging::{
    GpuBucketMessage, GpuMessage, GpuMessageHandle, GpuMessageOptions, GpuMessageResource,
    GpuSpatialMessage, GpuTargetedMessage, Specialisation,
};

use super::super::error::ModelError;
use super::{ModelBoundaryKind, ModelBuilder};

#[cfg(feature = "messaging_gpu")]
pub(super) struct PendingGpuMessageResource {
    pub(super) resource_id: GPUResourceID,
    pub(super) resource: GpuMessageResource,
}

impl ModelBuilder {
    /// Boundary ID that will hold model messages after build.
    pub fn message_boundary_id(&self) -> BoundaryID {
        self.model_boundaries.id_of(ModelBoundaryKind::Messages)
    }

    /// Registers a brute-force message.
    pub fn register_brute_force_message<M: BruteForceMessage>(
        &mut self,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, ModelError> {
        Ok(self
            .message_registry
            .register_brute_force::<M>(&mut self.channel_allocator, capacity)?)
    }

    /// Registers a bucketed message.
    pub fn register_bucket_message<M: BucketMessage>(
        &mut self,
        max_buckets: u32,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, ModelError> {
        Ok(self.message_registry.register_bucket::<M>(
            &mut self.channel_allocator,
            max_buckets,
            capacity,
        )?)
    }

    /// Registers a spatial message.
    pub fn register_spatial_message<M: SpatialMessage>(
        &mut self,
        config: SpatialConfig,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, ModelError> {
        Ok(self.message_registry.register_spatial::<M>(
            &mut self.channel_allocator,
            config,
            capacity,
        )?)
    }

    /// Registers a targeted message.
    pub fn register_targeted_message<M: TargetedMessage>(
        &mut self,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, ModelError> {
        Ok(self
            .message_registry
            .register_targeted::<M>(&mut self.channel_allocator, capacity)?)
    }

    /// Registers a GPU-backed brute-force message.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_brute_force_message<M>(
        &mut self,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + BruteForceMessage,
    {
        let cpu = self.register_brute_force_message::<M>(capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::BruteForce,
            capacity,
            GpuMessageOptions::deterministic(capacity.max.unwrap_or(capacity.initial).max(1)),
            GpuKeyMetadata::None,
        )
    }

    /// Registers a GPU-backed brute-force message with explicit GPU options.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_brute_force_message_with_options<M>(
        &mut self,
        capacity: Capacity,
        options: GpuMessageOptions,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + BruteForceMessage,
    {
        let cpu = self.register_brute_force_message::<M>(capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::BruteForce,
            capacity,
            options,
            GpuKeyMetadata::None,
        )
    }

    /// Registers a GPU-backed bucketed message.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_bucket_message<M>(
        &mut self,
        max_buckets: u32,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + BucketMessage,
    {
        let cpu = self.register_bucket_message::<M>(max_buckets, capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::Bucket { max_buckets },
            capacity,
            GpuMessageOptions::deterministic(capacity.max.unwrap_or(capacity.initial).max(1)),
            GpuKeyMetadata::None,
        )
    }

    /// Registers a GPU-backed bucketed message with explicit GPU options and
    /// GPU key metadata.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_bucket_message_with_options<M>(
        &mut self,
        max_buckets: u32,
        capacity: Capacity,
        options: GpuMessageOptions,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + BucketMessage + GpuBucketMessage,
    {
        let cpu = self.register_bucket_message::<M>(max_buckets, capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::Bucket { max_buckets },
            capacity,
            options,
            GpuKeyMetadata::Bucket {
                key_word_offset: M::BUCKET_KEY_WORD_OFFSET,
            },
        )
    }

    /// Registers a GPU-backed spatial message.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_spatial_message<M>(
        &mut self,
        config: SpatialConfig,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + SpatialMessage,
    {
        let cpu = self.register_spatial_message::<M>(config, capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::Spatial(config),
            capacity,
            GpuMessageOptions::deterministic(capacity.max.unwrap_or(capacity.initial).max(1)),
            GpuKeyMetadata::None,
        )
    }

    /// Registers a GPU-backed spatial message with explicit GPU options and
    /// GPU key metadata.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_spatial_message_with_options<M>(
        &mut self,
        config: SpatialConfig,
        capacity: Capacity,
        options: GpuMessageOptions,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + SpatialMessage + GpuSpatialMessage,
    {
        let cpu = self.register_spatial_message::<M>(config, capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::Spatial(config),
            capacity,
            options,
            GpuKeyMetadata::Spatial {
                x_word_offset: M::X_WORD_OFFSET,
                y_word_offset: M::Y_WORD_OFFSET,
            },
        )
    }

    /// Registers a GPU-backed targeted message.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_targeted_message<M>(
        &mut self,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + TargetedMessage,
    {
        let cpu = self.register_targeted_message::<M>(capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::Targeted,
            capacity,
            GpuMessageOptions::deterministic(capacity.max.unwrap_or(capacity.initial).max(1)),
            GpuKeyMetadata::None,
        )
    }

    /// Registers a GPU-backed targeted message with explicit GPU options and
    /// GPU key metadata.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_targeted_message_with_options<M>(
        &mut self,
        capacity: Capacity,
        options: GpuMessageOptions,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + TargetedMessage + GpuTargetedMessage,
    {
        let cpu = self.register_targeted_message::<M>(capacity)?;
        self.attach_gpu_message::<M>(
            cpu,
            Specialisation::Targeted,
            capacity,
            options,
            GpuKeyMetadata::Targeted {
                layout: M::TARGET_KEY_LAYOUT,
            },
        )
    }

    #[cfg(feature = "messaging_gpu")]
    fn attach_gpu_message<M: GpuMessage>(
        &mut self,
        cpu: MessageHandle<M>,
        specialisation: Specialisation,
        capacity: Capacity,
        options: GpuMessageOptions,
        key_metadata: GpuKeyMetadata,
    ) -> Result<GpuMessageHandle<M>, ModelError> {
        let resource_id = self.gpu_message_resources.len() as GPUResourceID;
        self.message_registry.attach_gpu_resource(cpu, resource_id);
        let resource = GpuMessageResource::new(
            std::any::type_name::<M>(),
            std::mem::size_of::<M>(),
            capacity,
            specialisation,
            options,
            key_metadata,
        )?;
        self.gpu_message_resources.push(PendingGpuMessageResource {
            resource_id,
            resource,
        });
        Ok(GpuMessageHandle::new(cpu, specialisation, resource_id))
    }
}
