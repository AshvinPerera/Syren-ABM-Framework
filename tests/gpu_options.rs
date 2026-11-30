//! Selection of the GPU adapter. The test changes process-wide state, so it is
//! the only one of its target.

#![cfg(feature = "gpu")]

mod gpu_support;

use gpu_support::{increment, Shader, World};
use syren::gpu::{self, GpuOptions};
use syren::{ECSError, ExecutionError};

#[test]
fn a_failed_selection_is_not_remembered() {
    let missing = GpuOptions {
        adapter_name: Some("no adapter has this name".into()),
        ..GpuOptions::default()
    };
    gpu::configure(missing).unwrap();
    let world = World::new();
    let agents = world.spawn_a([1]);
    let run = || world.run(Shader::new(1, &[], &[world.a], increment(1)));
    for _ in 0..2 {
        assert!(matches!(
            run().unwrap_err(),
            ECSError::Execute(ExecutionError::GpuInitFailed { .. })
        ));
        assert!(gpu::adapter_info().is_err());
    }

    #[cfg(all(feature = "messaging_gpu", feature = "model"))]
    messages_without_gpu_systems_need_no_device();

    gpu::configure(GpuOptions::default()).unwrap();
    let Ok(info) = gpu::adapter_info() else {
        eprintln!("skipping: no adapter");
        return;
    };
    assert!(!info.name.is_empty());
    run().unwrap();
    assert_eq!(world.read_a(&agents), [2]);

    // An existing device cannot be reconfigured. Released, it stays with the
    // worlds that use it, and other worlds receive a new one.
    assert!(gpu::configure(GpuOptions::default()).is_err());
    gpu::release();
    let named = GpuOptions {
        adapter_name: Some(info.name.to_uppercase()),
        ..GpuOptions::default()
    };
    gpu::configure(named).unwrap();
    run().unwrap();
    assert_eq!(world.read_a(&agents), [3]);
    let other = World::new();
    let agents = other.spawn_a([7]);
    other
        .run(Shader::new(1, &[], &[other.a], increment(1)))
        .unwrap();
    assert_eq!(other.read_a(&agents), [8]);
    assert_eq!(gpu::adapter_info().unwrap().name, info.name);
}

/// Whatever the policy, the CPU finalises the messages.
#[cfg(all(feature = "messaging_gpu", feature = "model"))]
fn messages_without_gpu_systems_need_no_device() {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    use syren::messaging::{
        BruteForceMessage, Capacity, GpuFinalisePolicy, GpuMessage, GpuMessageOptions, Message,
        MessageBufferSet,
    };
    use syren::model::ModelBuilder;
    use syren::{AccessSets, FnSystem};

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Number(u32);
    impl Message for Number {}
    impl BruteForceMessage for Number {}
    // SAFETY: one `u32`.
    unsafe impl GpuMessage for Number {}

    for finalise_policy in [
        GpuFinalisePolicy::AlwaysCpu,
        GpuFinalisePolicy::AlwaysGpu,
        GpuFinalisePolicy::default(),
    ] {
        let mut builder = ModelBuilder::new();
        let boundary = builder.message_boundary_id();
        let options = GpuMessageOptions {
            finalise_policy,
            ..GpuMessageOptions::default()
        };
        let handle = builder
            .register_gpu_brute_force_message_with_options::<Number>(
                Capacity::unbounded(1),
                options,
            )
            .unwrap();
        let (mut emits, mut reads) = (AccessSets::default(), AccessSets::default());
        emits.produces.insert(handle.channel_id());
        reads.consumes.insert(handle.channel_id());
        let sum = Arc::new(AtomicU32::new(0));
        let total = Arc::clone(&sum);
        let mut model = builder
            .with_system(FnSystem::new(1, "emit", emits, move |ecs| {
                let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                (0..5_000).try_for_each(|i| messages.emit(handle.cpu(), Number(i)))
            }))
            .with_system(FnSystem::new(2, "read", reads, move |ecs| {
                let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                let read = messages.brute_force(handle.cpu())?.map(|n| n.0).sum();
                total.store(read, Ordering::Relaxed);
                Ok(())
            }))
            .build()
            .unwrap();
        model.tick().unwrap();
        assert_eq!(sum.load(Ordering::Relaxed), (0..5_000).sum());
    }
}
