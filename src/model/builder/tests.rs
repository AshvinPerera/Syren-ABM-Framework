//! Tests of model construction and ticking.

use super::*;
use crate::agents::AgentTemplate;
use crate::engine::component::ComponentRegistry;
use crate::engine::systems::{AccessSets, FnSystem};
use crate::model::ModelError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Sentinel stored before a tick so a capture of `0` is distinguishable
/// from "the system never ran".
const UNSEEN: u64 = u64::MAX;

#[cfg(feature = "messaging")]
use crate::messaging::BruteForceMessage;
#[cfg(feature = "messaging_gpu")]
use crate::messaging::BucketMessage;
#[cfg(feature = "messaging")]
use crate::messaging::{Capacity, Message};

#[cfg(feature = "messaging_gpu")]
use bytemuck::{Pod, Zeroable};

#[test]
fn empty_model_builds_and_ticks() {
    let mut model = ModelBuilder::new().build().unwrap();
    model.tick().unwrap();
    assert_eq!(model.tick_count(), 1);
}

#[test]
fn environment_boundary_id_is_registry_derived_and_matches_model() {
    let builder = ModelBuilder::new();
    let expected = builder.environment_boundary_id();
    let model = builder.build().unwrap();
    assert_eq!(expected, 0);
    assert_eq!(model.environment_boundary_id(), expected);
}

#[cfg(feature = "messaging")]
#[test]
fn message_boundary_id_is_registry_derived_and_matches_model() {
    let builder = ModelBuilder::new();
    let env_id = builder.environment_boundary_id();
    let message_id = builder.message_boundary_id();
    assert_ne!(env_id, message_id);
    let model = builder.build().unwrap();
    assert_eq!(model.environment_boundary_id(), env_id);
    assert_eq!(model.message_boundary_id(), message_id);
}

#[test]
fn sub_scheduler_runs_before_root() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut sub = SubScheduler::new("sub");
    let sub_order = Arc::clone(&order);
    sub.scheduler_mut()
        .add_system(FnSystem::new(0, "sub", AccessSets::default(), move |_| {
            sub_order.lock().unwrap().push(1);
            Ok(())
        }));

    let root_order = Arc::clone(&order);
    let mut model = ModelBuilder::new()
        .with_sub_scheduler(sub)
        .with_system(FnSystem::new(1, "root", AccessSets::default(), move |_| {
            root_order.lock().unwrap().push(2);
            Ok(())
        }))
        .build()
        .unwrap();

    model.tick().unwrap();
    assert_eq!(*order.lock().unwrap(), vec![1, 2]);
}

#[test]
fn with_seed_reaches_root_and_shared_sub_scheduler() {
    let root_seed = Arc::new(AtomicU64::new(UNSEEN));
    let sub_seed = Arc::new(AtomicU64::new(UNSEEN));

    let mut sub = SubScheduler::new("sub");
    let sub_capture = Arc::clone(&sub_seed);
    sub.scheduler_mut()
        .add_system(FnSystem::new(0, "sub", AccessSets::default(), move |ecs| {
            sub_capture.store(ecs.run_context().simulation_seed, Ordering::Relaxed);
            Ok(())
        }));

    let root_capture = Arc::clone(&root_seed);
    let mut model = ModelBuilder::new()
        .with_seed(42)
        .with_sub_scheduler(sub)
        .with_system(FnSystem::new(
            1,
            "root",
            AccessSets::default(),
            move |ecs| {
                root_capture.store(ecs.run_context().simulation_seed, Ordering::Relaxed);
                Ok(())
            },
        ))
        .build()
        .unwrap();

    assert_eq!(model.seed(), 42);
    model.tick().unwrap();
    assert_eq!(root_seed.load(Ordering::Relaxed), 42);
    assert_eq!(sub_seed.load(Ordering::Relaxed), 42);
}

#[test]
fn default_seed_is_zero_in_context_and_accessor() {
    let seen = Arc::new(AtomicU64::new(UNSEEN));
    let capture = Arc::clone(&seen);
    let mut model = ModelBuilder::new()
        .with_system(FnSystem::new(
            0,
            "root",
            AccessSets::default(),
            move |ecs| {
                capture.store(ecs.run_context().simulation_seed, Ordering::Relaxed);
                Ok(())
            },
        ))
        .build()
        .unwrap();

    assert_eq!(model.seed(), 0);
    model.tick().unwrap();
    assert_eq!(seen.load(Ordering::Relaxed), 0);
}

#[test]
fn nested_model_keeps_its_own_seed() {
    let child_seen = Arc::new(AtomicU64::new(UNSEEN));
    let root_seen = Arc::new(AtomicU64::new(UNSEEN));

    let child_capture = Arc::clone(&child_seen);
    let child = ModelBuilder::new()
        .with_seed(99)
        .with_system(FnSystem::new(
            0,
            "child",
            AccessSets::default(),
            move |ecs| {
                child_capture.store(ecs.run_context().simulation_seed, Ordering::Relaxed);
                Ok(())
            },
        ))
        .build()
        .unwrap();
    assert_eq!(child.seed(), 99);

    let nested = NestedModel::new("child", child).with_bridge(|_, _| Ok(()));

    let root_capture = Arc::clone(&root_seen);
    let mut model = ModelBuilder::new()
        .with_seed(42)
        .with_nested_model(nested)
        .with_system(FnSystem::new(
            1,
            "root",
            AccessSets::default(),
            move |ecs| {
                root_capture.store(ecs.run_context().simulation_seed, Ordering::Relaxed);
                Ok(())
            },
        ))
        .build()
        .unwrap();

    assert_eq!(model.seed(), 42);
    model.tick().unwrap();
    // The nested child keeps the seed from its own builder; the parent seed
    // governs only the root scheduler and shared sub-schedulers.
    assert_eq!(child_seen.load(Ordering::Relaxed), 99);
    assert_eq!(root_seen.load(Ordering::Relaxed), 42);
}

#[test]
fn agent_registry_is_sealed_after_build() {
    let model = ModelBuilder::new().build().unwrap();
    assert!(model.agents().is_sealed());
}

#[test]
fn duplicate_sub_scheduler_names_are_rejected() {
    let result = ModelBuilder::new()
        .with_sub_scheduler(SubScheduler::new("dup"))
        .with_sub_scheduler(SubScheduler::new("dup"))
        .build();
    let Err(err) = result else {
        panic!("expected duplicate sub-scheduler name error");
    };
    assert!(matches!(
        err,
        ModelError::DuplicateSubSchedulerName { name } if name == "dup"
    ));
}

#[test]
fn tagged_agent_spawn_hooks_fire_at_scheduler_boundary() {
    #[derive(Default)]
    struct Marker {
        _value: u8,
    }
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let marker_id = registry.write().unwrap().register::<Marker>().unwrap();

    let calls = Arc::new(Mutex::new(0usize));
    let hook_calls = Arc::clone(&calls);
    let registered = AgentTemplate::builder("agent")
        .with_component::<Marker>(marker_id)
        .unwrap()
        .on_spawn(Box::new(move |_, _| {
            *hook_calls.lock().unwrap() += 1;
        }))
        .build();
    let spawn_template = AgentTemplate::builder("agent")
        .with_component::<Marker>(marker_id)
        .unwrap()
        .build();

    let mut model = ModelBuilder::new()
        .with_component_registry(registry)
        .with_agent_template(registered)
        .unwrap()
        .with_system(FnSystem::new(
            0,
            "spawn_agent",
            AccessSets::default(),
            move |ecs| spawn_template.spawner().spawn(ecs),
        ))
        .build()
        .unwrap();

    model.tick().unwrap();
    assert_eq!(*calls.lock().unwrap(), 1);
}

#[test]
fn tagged_agent_despawn_hooks_fire_at_scheduler_boundary() {
    #[derive(Default)]
    struct Marker {
        _value: u8,
    }
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let marker_id = registry.write().unwrap().register::<Marker>().unwrap();

    let spawned_entity = Arc::new(Mutex::new(None));
    let spawned_for_hook = Arc::clone(&spawned_entity);
    let despawn_calls = Arc::new(Mutex::new(0usize));
    let despawn_calls_for_hook = Arc::clone(&despawn_calls);

    let registered = AgentTemplate::builder("agent")
        .with_component::<Marker>(marker_id)
        .unwrap()
        .on_spawn(Box::new(move |_, entity| {
            *spawned_for_hook.lock().unwrap() = Some(entity);
        }))
        .on_despawn(Box::new(move |_, _| {
            *despawn_calls_for_hook.lock().unwrap() += 1;
        }))
        .build();
    let spawn_template = AgentTemplate::builder("agent")
        .with_component::<Marker>(marker_id)
        .unwrap()
        .build();
    let despawn_template = AgentTemplate::builder("agent")
        .with_component::<Marker>(marker_id)
        .unwrap()
        .build();

    let spawned_once = Arc::new(Mutex::new(false));
    let spawned_once_for_system = Arc::clone(&spawned_once);
    let entity_for_system = Arc::clone(&spawned_entity);

    let mut model = ModelBuilder::new()
        .with_component_registry(registry)
        .with_agent_template(registered)
        .unwrap()
        .with_system(FnSystem::new(
            0,
            "spawn_or_despawn_agent",
            AccessSets::default(),
            move |ecs| {
                let mut spawned = spawned_once_for_system.lock().unwrap();
                if !*spawned {
                    *spawned = true;
                    spawn_template.spawner().spawn(ecs)?;
                } else if let Some(entity) = *entity_for_system.lock().unwrap() {
                    despawn_template.despawn(ecs, entity)?;
                }
                Ok(())
            },
        ))
        .build()
        .unwrap();

    model.tick().unwrap();
    assert_eq!(*despawn_calls.lock().unwrap(), 0);
    model.tick().unwrap();
    assert_eq!(*despawn_calls.lock().unwrap(), 1);
}

#[test]
fn builder_agent_population_materialises_and_indexes_entities() {
    #[derive(Clone, Copy, Default, Debug, PartialEq)]
    struct Household {
        cash: u32,
    }

    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let household_id = registry.write().unwrap().register::<Household>().unwrap();
    let template = AgentTemplate::builder("household")
        .with_component::<Household>(household_id)
        .unwrap()
        .with_capacity(3)
        .build();

    let model = ModelBuilder::new()
        .with_component_registry(registry)
        .with_agent_template(template)
        .unwrap()
        .with_agent_population(
            "household",
            household_id,
            vec![
                Household { cash: 10 },
                Household { cash: 20 },
                Household { cash: 30 },
            ],
        )
        .unwrap()
        .build()
        .unwrap();

    let template_id = model.agents().id("household").unwrap();
    let entities = model.agents().entities(template_id);
    assert_eq!(entities.len(), 3);
    assert_eq!(
        model.agents().entity_template(entities[0]),
        Some(template_id)
    );
    assert_eq!(
        model
            .ecs()
            .world_ref()
            .read_entity_component::<Household>(entities[1], household_id)
            .unwrap(),
        Household { cash: 20 }
    );
}

#[test]
fn runtime_agent_batch_spawn_and_despawn_update_indexes_and_hooks() {
    #[derive(Clone, Copy, Default)]
    struct Firm {
        _inventory: u32,
    }

    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let firm_id = registry.write().unwrap().register::<Firm>().unwrap();
    let spawn_batches = Arc::new(Mutex::new(0usize));
    let despawn_batches = Arc::new(Mutex::new(0usize));
    let spawn_batches_hook = Arc::clone(&spawn_batches);
    let despawn_batches_hook = Arc::clone(&despawn_batches);

    let template = AgentTemplate::builder("firm")
        .with_component::<Firm>(firm_id)
        .unwrap()
        .on_spawn_batch(Box::new(move |_, entities| {
            *spawn_batches_hook.lock().unwrap() += entities.len();
        }))
        .on_despawn_batch(Box::new(move |_, entities| {
            *despawn_batches_hook.lock().unwrap() += entities.len();
        }))
        .build();

    let mut model = ModelBuilder::new()
        .with_component_registry(registry)
        .with_agent_template(template)
        .unwrap()
        .build()
        .unwrap();

    let entities = model
        .spawn_agent_batch(
            "firm",
            firm_id,
            vec![Firm { _inventory: 1 }, Firm { _inventory: 2 }],
        )
        .unwrap();
    let template_id = model.agents().id("firm").unwrap();
    assert_eq!(entities.len(), 2);
    assert_eq!(model.agents().entities(template_id).len(), 2);
    assert_eq!(*spawn_batches.lock().unwrap(), 2);

    model.despawn_agent_batch("firm", entities).unwrap();
    assert!(model.agents().entities(template_id).is_empty());
    assert_eq!(*despawn_batches.lock().unwrap(), 2);
}

#[test]
fn nested_model_bridge_runs_before_root_scheduler() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let child_order = Arc::clone(&order);
    let child = ModelBuilder::new()
        .with_seed(1)
        .with_system(FnSystem::new(
            0,
            "child",
            AccessSets::default(),
            move |_| {
                child_order.lock().unwrap().push(1);
                Ok(())
            },
        ))
        .build()
        .unwrap();

    let bridge_order = Arc::clone(&order);
    let nested = NestedModel::new("child", child).with_bridge(move |_, _| {
        bridge_order.lock().unwrap().push(2);
        Ok(())
    });

    let root_order = Arc::clone(&order);
    let mut model = ModelBuilder::new()
        .with_nested_model(nested)
        .with_system(FnSystem::new(1, "root", AccessSets::default(), move |_| {
            root_order.lock().unwrap().push(3);
            Ok(())
        }))
        .build()
        .unwrap();

    model.tick().unwrap();
    assert_eq!(*order.lock().unwrap(), vec![1, 2, 3]);
}

#[test]
fn sub_env_writer_is_visible_to_root_reader() {
    let mut builder = ModelBuilder::new();
    let key = builder
        .register_environment::<u32>("counter", 0u32)
        .unwrap();

    let mut write_access = AccessSets::default();
    write_access.produces.insert(key.channel_id());
    write_access.env_write.insert(key.channel_id());
    let mut sub = SubScheduler::new("sub");
    sub.scheduler_mut()
        .add_system(FnSystem::new(0, "write_env", write_access, move |ecs| {
            Ok(ecs.env()?.set(key, 7)?)
        }));

    let seen = Arc::new(Mutex::new(0u32));
    let seen_root = Arc::clone(&seen);
    let mut read_access = AccessSets::default();
    read_access.consumes.insert(key.channel_id());
    read_access.env_read.insert(key.channel_id());
    let mut model = builder
        .with_sub_scheduler(sub)
        .with_system(FnSystem::new(1, "read_env", read_access, move |ecs| {
            *seen_root.lock().unwrap() = ecs.env()?.get(key)?;
            Ok(())
        }))
        .build()
        .unwrap();

    model.tick().unwrap();
    assert_eq!(*seen.lock().unwrap(), 7);
}

#[test]
fn root_env_writer_to_sub_reader_is_rejected() {
    let mut builder = ModelBuilder::new();
    let key = builder
        .register_environment::<u32>("counter", 0u32)
        .unwrap();

    let mut root_access = AccessSets::default();
    root_access.produces.insert(key.channel_id());
    let mut sub_access = AccessSets::default();
    sub_access.consumes.insert(key.channel_id());

    let mut sub = SubScheduler::new("sub");
    sub.scheduler_mut()
        .add_system(FnSystem::new(0, "read", sub_access, |_| Ok(())));

    let result = builder
        .with_sub_scheduler(sub)
        .with_system(FnSystem::new(1, "write", root_access, |_| Ok(())))
        .build();
    let Err(err) = result else {
        panic!("expected backward environment channel error");
    };
    assert!(matches!(err, ModelError::BackwardEnvironmentChannel { .. }));
}

#[cfg(feature = "messaging")]
#[derive(Clone, Copy)]
struct TestMsg(#[allow(dead_code)] u8);
#[cfg(feature = "messaging")]
impl Message for TestMsg {}
#[cfg(feature = "messaging")]
impl BruteForceMessage for TestMsg {}

#[cfg(feature = "messaging")]
#[test]
fn message_channels_do_not_overlap_environment_channels() {
    let mut builder = ModelBuilder::new();
    let env_key = builder
        .register_environment::<u32>("counter", 0u32)
        .unwrap();
    let msg = builder
        .register_brute_force_message::<TestMsg>(Capacity::unbounded(4))
        .unwrap();
    assert_ne!(env_key.channel_id(), msg.channel_id());
}

#[cfg(feature = "messaging")]
#[test]
fn cross_scheduler_message_channel_is_rejected() {
    let mut builder = ModelBuilder::new();
    let handle = builder
        .register_brute_force_message::<TestMsg>(Capacity::unbounded(4))
        .unwrap();

    let mut produce = AccessSets::default();
    produce.produces.insert(handle.channel_id());
    let mut consume = AccessSets::default();
    consume.consumes.insert(handle.channel_id());

    let mut sub = SubScheduler::new("sub");
    sub.scheduler_mut()
        .add_system(FnSystem::new(0, "produce", produce, |_| Ok(())));

    let result = builder
        .with_sub_scheduler(sub)
        .with_system(FnSystem::new(1, "consume", consume, |_| Ok(())))
        .build();
    let Err(err) = result else {
        panic!("expected cross scheduler message channel error");
    };

    assert!(matches!(
        err,
        ModelError::CrossSchedulerMessageChannel { .. }
    ));
}

#[cfg(feature = "messaging_gpu")]
#[repr(C)]
#[derive(Clone, Copy, Zeroable, Pod)]
struct GpuMsgA {
    value: u32,
}

#[cfg(feature = "messaging_gpu")]
impl Message for GpuMsgA {}
#[cfg(feature = "messaging_gpu")]
impl BruteForceMessage for GpuMsgA {}
#[cfg(feature = "messaging_gpu")]
unsafe impl crate::messaging::GpuMessage for GpuMsgA {}

#[cfg(feature = "messaging_gpu")]
#[repr(C)]
#[derive(Clone, Copy, Zeroable, Pod)]
struct GpuMsgB {
    value: u32,
}

#[cfg(feature = "messaging_gpu")]
impl Message for GpuMsgB {}
#[cfg(feature = "messaging_gpu")]
impl BruteForceMessage for GpuMsgB {}
#[cfg(feature = "messaging_gpu")]
unsafe impl crate::messaging::GpuMessage for GpuMsgB {}

#[cfg(feature = "messaging_gpu")]
#[repr(C)]
#[derive(Clone, Copy, Zeroable, Pod)]
struct GpuBucketMsg {
    bucket: u32,
    value: u32,
}

#[cfg(feature = "messaging_gpu")]
impl Message for GpuBucketMsg {}
#[cfg(feature = "messaging_gpu")]
impl BucketMessage for GpuBucketMsg {
    fn bucket_key(&self) -> u32 {
        self.bucket
    }
}
#[cfg(feature = "messaging_gpu")]
unsafe impl crate::messaging::GpuMessage for GpuBucketMsg {}
#[cfg(feature = "messaging_gpu")]
unsafe impl crate::messaging::GpuBucketMessage for GpuBucketMsg {
    const BUCKET_KEY_WORD_OFFSET: u32 = 0;
}

#[cfg(feature = "messaging_gpu")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Zeroable, Pod)]
struct BadGpuBucketMsg {
    bucket: u32,
}

#[cfg(feature = "messaging_gpu")]
impl Message for BadGpuBucketMsg {}
#[cfg(feature = "messaging_gpu")]
impl BucketMessage for BadGpuBucketMsg {
    fn bucket_key(&self) -> u32 {
        self.bucket
    }
}
#[cfg(feature = "messaging_gpu")]
unsafe impl crate::messaging::GpuMessage for BadGpuBucketMsg {}
#[cfg(feature = "messaging_gpu")]
unsafe impl crate::messaging::GpuBucketMessage for BadGpuBucketMsg {
    const BUCKET_KEY_WORD_OFFSET: u32 = 4;
}

#[cfg(feature = "messaging_gpu")]
#[test]
fn gpu_message_handles_expose_stable_resource_bindings() {
    let mut builder = ModelBuilder::new();
    let a = builder
        .register_gpu_brute_force_message::<GpuMsgA>(Capacity::bounded(4, 8))
        .unwrap();
    let b = builder
        .register_gpu_brute_force_message::<GpuMsgB>(Capacity::bounded(4, 8))
        .unwrap();

    assert_eq!(a.resource_ids().resource, 0);
    assert_eq!(b.resource_ids().resource, 1);
    assert_eq!(a.bindings().raw_cpu_stream, 0);
    assert_eq!(a.bindings().raw_gpu_stream, 1);
    assert_eq!(a.bindings().fixed_valid_flags, 2);
    assert_eq!(a.bindings().final_messages, 3);
    assert_eq!(a.bindings().index_metadata, 4);
    assert_eq!(a.bindings().control, 5);
    assert_eq!(a.bindings().params, 5);
    assert_eq!(a.bindings().append_counter, 5);
    assert_eq!(a.bindings().overflow_status, 5);

    let model = builder.build().unwrap();
    model
        .ecs()
        .world_ref()
        .with_exclusive(|data| {
            let ids = [b.resource_ids().resource, a.resource_ids().resource];
            let layout = data.gpu_resources().flattened_binding_descs(&ids);
            assert_eq!(layout.len(), 12);
            assert!(!layout[1].read_only);
            assert!(layout[6].read_only);
            assert!(!layout[11].read_only);
            Ok(())
        })
        .unwrap();
}

#[cfg(feature = "messaging_gpu")]
#[test]
fn gpu_message_with_options_validates_key_metadata() {
    let mut builder = ModelBuilder::new();
    let handle = builder
        .register_gpu_bucket_message_with_options::<GpuBucketMsg>(
            4,
            Capacity::bounded(4, 8),
            crate::messaging::GpuMessageOptions::deterministic(8),
        )
        .unwrap();

    assert_eq!(handle.resource_ids().resource, 0);

    let mut bad = ModelBuilder::new();
    let err = bad
        .register_gpu_bucket_message_with_options::<BadGpuBucketMsg>(
            4,
            Capacity::bounded(4, 8),
            crate::messaging::GpuMessageOptions::deterministic(8),
        )
        .unwrap_err();
    assert!(matches!(err, ModelError::Messaging(_)));
}
