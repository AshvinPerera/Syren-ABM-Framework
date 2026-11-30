use std::sync::Arc;

use super::*;
use crate::engine::boundary::{BoundaryChannelProfile, BoundaryContext, BoundaryResource};
use crate::engine::channel_allocator::ChannelAllocator;
use crate::engine::entity::EntityShards;
use crate::gpu::runtime::{test_runtime, WAITS};
use crate::gpu::GPUResourceRegistry;
use crate::messaging::registry::{GpuMessageDescriptor, MessageRegistry};
use crate::messaging::{BucketMessage, Capacity, MessageBufferSet};

const BUCKETS: u32 = 3;

/// Bucket and value.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct Item<const TYPE: usize>([u32; 2]);
impl<const TYPE: usize> Message for Item<TYPE> {}
impl<const TYPE: usize> BucketMessage for Item<TYPE> {
    fn bucket_key(&self) -> u32 {
        self.0[0]
    }
}

fn item<const TYPE: usize>(bucket: u32, value: u32) -> Item<TYPE> {
    Item([bucket, value])
}

/// Two message types of a world without systems.
struct World {
    resources: GPUResourceRegistry,
    messages: MessageBufferSet,
    first: MessageHandle<Item<1>>,
    second: MessageHandle<Item<2>>,
}

impl World {
    fn new(policy: GpuFinalisePolicy) -> Self {
        let mut resources = GPUResourceRegistry::new();
        let mut registry = MessageRegistry::new();
        let mut channels = ChannelAllocator::new();
        let first = register::<1>(&mut resources, &mut registry, &mut channels, policy);
        let second = register::<2>(&mut resources, &mut registry, &mut channels, policy);
        registry.freeze();
        Self {
            resources,
            messages: MessageBufferSet::new(Arc::new(registry)).unwrap(),
            first,
            second,
        }
    }

    /// Finalises both channels and returns the number of waits for the device.
    fn finalise(&mut self, cpu_consumer: bool) -> usize {
        let channels = [self.first.channel_id(), self.second.channel_id()];
        let profiles = channels.map(|channel_id| BoundaryChannelProfile {
            channel_id,
            cpu_producer: true,
            gpu_producer: false,
            cpu_consumer,
            gpu_consumer: true,
        });
        let shards = EntityShards::new(1).unwrap();
        let mut context = BoundaryContext::with_gpu_resources_and_profiles(
            &mut self.resources,
            &shards,
            &profiles,
        );
        let before = WAITS.get();
        self.messages.finalise(&mut context, &channels).unwrap();
        WAITS.get() - before
    }
}

fn register<const TYPE: usize>(
    resources: &mut GPUResourceRegistry,
    registry: &mut MessageRegistry,
    channels: &mut ChannelAllocator,
    policy: GpuFinalisePolicy,
) -> MessageHandle<Item<TYPE>> {
    let capacity = Capacity::unbounded(1);
    let options = GpuMessageOptions {
        finalise_policy: policy,
        ..GpuMessageOptions::default()
    };
    let resource = GpuMessageResource::new(
        "Item",
        size_of::<Item<TYPE>>(),
        capacity,
        Specialisation::Bucket {
            max_buckets: BUCKETS,
        },
        options,
        GpuKeyMetadata::Bucket { key_word_offset: 0 },
    );
    let handle = registry
        .register_bucket(channels, BUCKETS, capacity)
        .unwrap();
    let gpu = GpuMessageDescriptor {
        resource: resources.register(resource.unwrap()).unwrap(),
        policy,
    };
    registry.attach_gpu_resource(handle, gpu);
    handle
}

#[test]
fn gpu_bucket_finalise_matches_cpu_index_order() {
    if test_runtime().is_none() {
        return;
    }
    for policy in [GpuFinalisePolicy::AlwaysGpu, GpuFinalisePolicy::AlwaysCpu] {
        let mut world = World::new(policy);
        for (bucket, value) in [(1, 10), (0, 20), (1, 30)] {
            let message = item(bucket, value);
            world.messages.emit(world.first, message).unwrap();
        }
        world.finalise(true);
        let read = |bucket| world.messages.bucket(world.first, bucket).unwrap();
        assert_eq!(read(0).as_slice(), [item(0, 20)]);
        assert_eq!(read(1).as_slice(), [item(1, 10), item(1, 30)]);
        assert_eq!(read(2).as_slice(), []);
    }
}

#[test]
fn a_boundary_waits_once_for_all_channels_or_not_at_all() {
    if test_runtime().is_none() {
        return;
    }
    let waits = |policy, cpu_consumer| {
        let mut world = World::new(policy);
        world.messages.emit(world.first, item(1, 10)).unwrap();
        world.messages.emit(world.second, item(2, 20)).unwrap();
        let waits = world.finalise(cpu_consumer);
        if cpu_consumer {
            let first = world.messages.bucket(world.first, 1).unwrap();
            let second = world.messages.bucket(world.second, 2).unwrap();
            assert_eq!((first.count(), second.count()), (1, 1));
        }
        waits
    };
    assert_eq!(waits(GpuFinalisePolicy::AlwaysGpu, true), 1);
    assert_eq!(waits(GpuFinalisePolicy::AlwaysGpu, false), 1);
    assert_eq!(waits(GpuFinalisePolicy::AlwaysCpu, true), 0);
    assert_eq!(waits(GpuFinalisePolicy::AlwaysCpu, false), 0);
}
