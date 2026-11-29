//! Registration of messages.

use crate::engine::types::BoundaryID;
#[cfg(feature = "messaging_gpu")]
use crate::engine::types::GPUResourceID;
#[cfg(feature = "messaging_gpu")]
use crate::messaging::gpu::{GpuKeyMetadata, GpuMessageResource};
#[cfg(feature = "messaging_gpu")]
use crate::messaging::registry::GpuMessageDescriptor;
use crate::messaging::{
    BruteForceMessage, BucketMessage, Capacity, MessageHandle, SpatialConfig, SpatialMessage,
    TargetedMessage,
};
#[cfg(feature = "messaging_gpu")]
use crate::messaging::{
    GpuBucketMessage, GpuMessage, GpuMessageHandle, GpuMessageOptions, GpuSpatialMessage,
    GpuTargetedMessage, Specialisation,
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

    /// Registers a brute-force message that GPU systems can use.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_brute_force_message<M>(
        &mut self,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + BruteForceMessage,
    {
        self.register_gpu_message(
            Specialisation::BruteForce,
            capacity,
            GpuMessageOptions::default(),
            GpuKeyMetadata::None,
            |builder| builder.register_brute_force_message::<M>(capacity),
        )
    }

    /// Registers a brute-force message that GPU systems can use, with options.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_brute_force_message_with_options<M>(
        &mut self,
        capacity: Capacity,
        options: GpuMessageOptions,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + BruteForceMessage,
    {
        self.register_gpu_message(
            Specialisation::BruteForce,
            capacity,
            options,
            GpuKeyMetadata::None,
            |builder| builder.register_brute_force_message::<M>(capacity),
        )
    }

    /// Registers a bucketed message that GPU systems can use, finalised on the
    /// CPU.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_bucket_message<M>(
        &mut self,
        max_buckets: u32,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + BucketMessage,
    {
        self.register_gpu_message(
            Specialisation::Bucket { max_buckets },
            capacity,
            GpuMessageOptions::default(),
            GpuKeyMetadata::None,
            |builder| builder.register_bucket_message::<M>(max_buckets, capacity),
        )
    }

    /// Registers a bucketed message that GPU systems can use, with options and the place of
    /// its key, which finalising on the GPU needs.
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
        self.register_gpu_message(
            Specialisation::Bucket { max_buckets },
            capacity,
            options,
            GpuKeyMetadata::Bucket {
                key_word_offset: M::BUCKET_KEY_WORD_OFFSET,
            },
            |builder| builder.register_bucket_message::<M>(max_buckets, capacity),
        )
    }

    /// Registers a spatial message that GPU systems can use, finalised on the
    /// CPU.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_spatial_message<M>(
        &mut self,
        config: SpatialConfig,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + SpatialMessage,
    {
        self.register_gpu_message(
            Specialisation::Spatial(config),
            capacity,
            GpuMessageOptions::default(),
            GpuKeyMetadata::None,
            |builder| builder.register_spatial_message::<M>(config, capacity),
        )
    }

    /// Registers a spatial message that GPU systems can use, with options and the place of
    /// its key, which finalising on the GPU needs.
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
        self.register_gpu_message(
            Specialisation::Spatial(config),
            capacity,
            options,
            GpuKeyMetadata::Spatial {
                x_word_offset: M::X_WORD_OFFSET,
                y_word_offset: M::Y_WORD_OFFSET,
            },
            |builder| builder.register_spatial_message::<M>(config, capacity),
        )
    }

    /// Registers a targeted message that GPU systems can use, finalised on the
    /// CPU.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_targeted_message<M>(
        &mut self,
        capacity: Capacity,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + TargetedMessage,
    {
        self.register_gpu_message(
            Specialisation::Targeted,
            capacity,
            GpuMessageOptions::default(),
            GpuKeyMetadata::None,
            |builder| builder.register_targeted_message::<M>(capacity),
        )
    }

    /// Registers a targeted message that GPU systems can use, with options and the place of
    /// its key, which finalising on the GPU needs.
    #[cfg(feature = "messaging_gpu")]
    pub fn register_gpu_targeted_message_with_options<M>(
        &mut self,
        capacity: Capacity,
        options: GpuMessageOptions,
    ) -> Result<GpuMessageHandle<M>, ModelError>
    where
        M: GpuMessage + TargetedMessage + GpuTargetedMessage,
    {
        self.register_gpu_message(
            Specialisation::Targeted,
            capacity,
            options,
            GpuKeyMetadata::Targeted {
                layout: M::TARGET_KEY_LAYOUT,
            },
            |builder| builder.register_targeted_message::<M>(capacity),
        )
    }

    /// Registers the device side of a message type, then its CPU side with
    /// `register_cpu`. If either fails, nothing is registered.
    #[cfg(feature = "messaging_gpu")]
    fn register_gpu_message<M: GpuMessage>(
        &mut self,
        specialisation: Specialisation,
        capacity: Capacity,
        options: GpuMessageOptions,
        key: GpuKeyMetadata,
        register_cpu: impl FnOnce(&mut Self) -> Result<MessageHandle<M>, ModelError>,
    ) -> Result<GpuMessageHandle<M>, ModelError> {
        let resource = GpuMessageResource::new(
            std::any::type_name::<M>(),
            std::mem::size_of::<M>(),
            capacity,
            specialisation,
            options,
            key,
        )?;
        let cpu = register_cpu(self)?;
        let resource_id = self.gpu_message_resources.len() as GPUResourceID;
        let gpu = GpuMessageDescriptor {
            resource: resource_id,
            policy: resource.policy(),
        };
        self.message_registry.attach_gpu_resource(cpu, gpu);
        self.gpu_message_resources.push(PendingGpuMessageResource {
            resource_id,
            resource,
        });
        Ok(GpuMessageHandle::new(cpu, specialisation, resource_id))
    }
}
