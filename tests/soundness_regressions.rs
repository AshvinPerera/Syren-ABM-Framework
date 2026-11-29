//! Storage, migration, and messaging invariants under misuse and panics.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use syren::{
    advanced::{Archetype, Attribute, EntityShards},
    Bundle, Command, ComponentID, ComponentRegistry, ECSManager, Entity, Signature,
};

/// Counts its own drops and panics on the first drop when asked to.
struct Tracked {
    id: usize,
    counts: Arc<Vec<AtomicU32>>,
    panic_on_drop: bool,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        let previous = self.counts[self.id].fetch_add(1, Ordering::SeqCst);
        if self.panic_on_drop && previous == 0 {
            panic!("drop of value {} panics", self.id);
        }
    }
}

fn counters(n: usize) -> Arc<Vec<AtomicU32>> {
    Arc::new((0..n).map(|_| AtomicU32::new(0)).collect())
}

fn tracked(id: usize, counts: &Arc<Vec<AtomicU32>>, panic_on_drop: bool) -> Tracked {
    Tracked {
        id,
        counts: Arc::clone(counts),
        panic_on_drop,
    }
}

fn drop_counts(counts: &Arc<Vec<AtomicU32>>) -> Vec<u32> {
    counts.iter().map(|c| c.load(Ordering::SeqCst)).collect()
}

fn quietly<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
}

#[test]
fn swap_remove_drops_each_value_at_most_once_when_drop_panics() {
    let counts = counters(2);
    let mut attribute = Attribute::<Tracked>::default();
    attribute.push(tracked(0, &counts, true)).unwrap();
    attribute.push(tracked(1, &counts, false)).unwrap();
    assert!(quietly(|| attribute.swap_remove(0, 0)).is_err());
    drop(attribute);
    assert_eq!(drop_counts(&counts), vec![1, 1]);
}

#[test]
fn clear_drops_each_value_at_most_once_when_drop_panics() {
    let counts = counters(3);
    let mut attribute = Attribute::<Tracked>::default();
    attribute.push(tracked(0, &counts, false)).unwrap();
    attribute.push(tracked(1, &counts, true)).unwrap();
    attribute.push(tracked(2, &counts, false)).unwrap();
    assert!(quietly(|| attribute.clear()).is_err());
    drop(attribute);
    let counts = drop_counts(&counts);
    assert!(counts.iter().all(|&c| c <= 1), "{counts:?}");
}

struct TrackedWorld {
    ecs: ECSManager,
    tracked_id: ComponentID,
    marker_id: ComponentID,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Marker(u32);

fn tracked_world() -> TrackedWorld {
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let tracked_id = registry.write().unwrap().register::<Tracked>().unwrap();
    let marker_id = registry.write().unwrap().register::<Marker>().unwrap();
    registry.write().unwrap().freeze();
    TrackedWorld {
        ecs: ECSManager::with_registry(EntityShards::new(1).unwrap(), registry),
        tracked_id,
        marker_id,
    }
}

fn spawn_tracked(w: &TrackedWorld, values: Vec<Tracked>) -> Vec<Entity> {
    let world = w.ecs.world_ref();
    for (i, value) in values.into_iter().enumerate() {
        let mut bundle = Bundle::new();
        bundle.insert(w.tracked_id, value);
        bundle.insert(w.marker_id, Marker(i as u32));
        world.defer(Command::Spawn { bundle }).unwrap();
    }
    w.ecs
        .apply_deferred_commands()
        .unwrap()
        .spawned
        .iter()
        .map(|event| event.entity)
        .collect()
}

#[test]
fn despawn_with_a_panicking_drop_never_double_drops() {
    let counts = counters(3);
    let w = tracked_world();
    let entities = spawn_tracked(
        &w,
        vec![
            tracked(0, &counts, true),
            tracked(1, &counts, false),
            tracked(2, &counts, false),
        ],
    );
    w.ecs
        .world_ref()
        .defer(Command::Despawn {
            entity: entities[0],
        })
        .unwrap();
    let _ = quietly(|| w.ecs.apply_deferred_commands());
    drop(w);
    let counts = drop_counts(&counts);
    assert!(counts.iter().all(|&c| c <= 1), "{counts:?}");
}

#[test]
fn set_with_a_panicking_old_value_never_double_drops() {
    let counts = counters(2);
    let w = tracked_world();
    let entities = spawn_tracked(&w, vec![tracked(0, &counts, true)]);
    w.ecs
        .world_ref()
        .defer(Command::Set {
            entity: entities[0],
            component_id: w.tracked_id,
            value: Box::new(tracked(1, &counts, false)),
        })
        .unwrap();
    let _ = quietly(|| w.ecs.apply_deferred_commands());
    drop(w);
    assert_eq!(drop_counts(&counts), vec![1, 1]);
}

#[test]
fn batch_component_removal_with_a_panicking_drop_never_double_drops() {
    let counts = counters(4);
    let w = tracked_world();
    let entities = spawn_tracked(&w, (0..4).map(|i| tracked(i, &counts, i == 1)).collect());
    w.ecs
        .world_ref()
        .defer(Command::RemoveComponentBatch {
            entities,
            component_id: w.tracked_id,
        })
        .unwrap();
    let _ = quietly(|| w.ecs.apply_deferred_commands());
    drop(w);
    let counts = drop_counts(&counts);
    assert!(counts.iter().all(|&c| c <= 1), "{counts:?}");
}

#[test]
fn values_of_dead_entities_in_an_add_batch_are_dropped_exactly_once() {
    let counts = counters(5);
    let w = tracked_world();
    let mut entities = Vec::new();
    for i in 0..5 {
        let mut bundle = Bundle::new();
        bundle.insert(w.marker_id, Marker(i));
        w.ecs.world_ref().defer(Command::Spawn { bundle }).unwrap();
    }
    for event in w.ecs.apply_deferred_commands().unwrap().spawned {
        entities.push(event.entity);
    }
    for dead in [0, 2, 4] {
        let entity = entities[dead];
        w.ecs
            .world_ref()
            .defer(Command::Despawn { entity })
            .unwrap();
    }
    let values: Vec<Tracked> = (0..5).map(|i| tracked(i, &counts, false)).collect();
    w.ecs
        .world_ref()
        .defer(Command::AddComponentBatch {
            entities,
            component_id: w.tracked_id,
            values: Box::new(values),
            len: 5,
        })
        .unwrap();
    assert_eq!(w.ecs.apply_deferred_commands().unwrap().stale.adds, 3);
    assert_eq!(drop_counts(&counts), [1, 0, 1, 0, 1]);
    drop(w);
    assert_eq!(drop_counts(&counts), [1; 5]);
}

#[test]
fn empty_archetype_chunk_has_no_valid_rows() {
    let mut registry = ComponentRegistry::new();
    let marker_id = registry.register::<Marker>().unwrap();
    let mut signature = Signature::default();
    signature.set(marker_id);
    let archetype = Archetype::new(0, signature, &registry).unwrap();
    assert_eq!(archetype.chunk_valid_length(0).unwrap(), 0);
    assert_eq!(archetype.chunk_valid_length(5).unwrap(), 0);
}

#[test]
fn a_panicking_write_closure_does_not_poison_later_queries() {
    let w = tracked_world();
    spawn_tracked(&w, Vec::new());
    let world = w.ecs.world_ref();
    let mut bundle = Bundle::new();
    bundle.insert(w.marker_id, Marker(1));
    world.defer(Command::Spawn { bundle }).unwrap();
    w.ecs.apply_deferred_commands().unwrap();

    let query = world
        .query()
        .unwrap()
        .write::<Marker>()
        .unwrap()
        .build()
        .unwrap();
    let panicked = quietly(|| world.for_each_w1(query.clone(), |_: &mut Marker| panic!("boom")));
    assert!(panicked.is_err());
    let again = AtomicBool::new(false);
    world
        .for_each_w1(query, |_: &mut Marker| again.store(true, Ordering::SeqCst))
        .unwrap();
    assert!(again.load(Ordering::SeqCst));
}

#[cfg(feature = "messaging")]
mod messaging {
    use super::*;
    use std::sync::Mutex;
    use syren::advanced::ChannelAllocator;
    use syren::messaging::{
        BruteForceMessage, BucketMessage, Capacity, Message, MessageBufferSet, MessageRegistry,
        SpatialConfig, SpatialMessage,
    };
    use syren::{AccessSets, ECSResult, FnSystem, Scheduler};

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Shifty(u32);
    impl Message for Shifty {}
    impl BruteForceMessage for Shifty {}

    static SHIFT: AtomicU32 = AtomicU32::new(0);
    impl BucketMessage for Shifty {
        fn bucket_key(&self) -> u32 {
            // Returns a different key on every call.
            SHIFT.fetch_add(1, Ordering::Relaxed) % 4
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Located {
        x: f32,
        y: f32,
    }
    impl Message for Located {}
    impl SpatialMessage for Located {
        fn position(&self) -> (f32, f32) {
            (self.x, self.y)
        }
    }

    /// Runs one producer system and one consumer system across a boundary.
    fn round_trip(
        registry: MessageRegistry,
        produce: impl Fn(&MessageBufferSet) -> ECSResult<()> + Send + Sync + 'static,
        consume: impl Fn(&MessageBufferSet) -> ECSResult<()> + Send + Sync + 'static,
    ) -> ECSResult<()> {
        let channels: Vec<_> = registry
            .descriptors()
            .iter()
            .map(|d| d.channel_id)
            .collect();
        let shards = EntityShards::new(1).unwrap();
        let components = Arc::new(RwLock::new(ComponentRegistry::new()));
        components.write().unwrap().freeze();
        let ecs = ECSManager::with_registry(shards, components);
        let boundary = ecs
            .register_boundary(MessageBufferSet::new(Arc::new(registry))?)
            .unwrap();
        let mut producer = FnSystem::new(1, "produce", AccessSets::default(), move |world| {
            produce(&*world.boundary::<MessageBufferSet>(boundary)?)
        });
        let mut consumer = FnSystem::new(2, "consume", AccessSets::default(), move |world| {
            consume(&*world.boundary::<MessageBufferSet>(boundary)?)
        });
        for &channel in &channels {
            producer = producer.produces(channel);
            consumer = consumer.consumes(channel);
        }
        let mut scheduler = Scheduler::new();
        scheduler.add_system(producer);
        scheduler.add_system(consumer);
        ecs.run(&mut scheduler)
    }

    #[test]
    fn impure_bucket_keys_deliver_every_message_exactly_once() {
        let mut allocator = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let handle = registry
            .register_bucket::<Shifty>(&mut allocator, 4, Capacity::unbounded(8))
            .unwrap();
        registry.freeze();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        round_trip(
            registry,
            move |buffers| {
                for i in 0..1_000 {
                    buffers.emit(handle, Shifty(i))?;
                }
                Ok(())
            },
            move |buffers| {
                let mut out = sink.lock().unwrap();
                for key in 0..4 {
                    out.extend(buffers.bucket(handle, key)?.map(|m| m.0));
                }
                Ok(())
            },
        )
        .unwrap();
        let mut seen = seen.lock().unwrap().clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..1_000).collect::<Vec<_>>());
    }

    #[test]
    fn spatial_queries_do_not_return_cells_beyond_the_radius() {
        let mut allocator = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let config = SpatialConfig {
            width: 100.0,
            height: 100.0,
            cell_size: 10.0,
        };
        let handle = registry
            .register_spatial::<Located>(&mut allocator, config, Capacity::unbounded(8))
            .unwrap();
        registry.freeze();
        let found = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&found);
        round_trip(
            registry,
            move |buffers| buffers.emit(handle, Located { x: 35.0, y: 35.0 }),
            move |buffers| {
                sink.lock()
                    .unwrap()
                    .extend(buffers.spatial(handle, 15.0, 15.0, 10.0)?);
                Ok(())
            },
        )
        .unwrap();
        assert!(found.lock().unwrap().is_empty());
    }

    #[test]
    fn reading_with_the_wrong_specialisation_is_an_error() {
        let mut allocator = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let handle = registry
            .register_bucket::<Shifty>(&mut allocator, 4, Capacity::unbounded(8))
            .unwrap();
        registry.freeze();
        let buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();
        assert!(buffers.brute_force(handle).is_err());
    }

    #[test]
    fn non_finite_spatial_configs_are_rejected() {
        for (width, height, cell_size) in [
            (f32::NAN, 10.0, 1.0),
            (10.0, f32::INFINITY, 1.0),
            (10.0, 10.0, f32::NAN),
            (1.0e6, 1.0e6, 10.0),
        ] {
            let mut allocator = ChannelAllocator::new();
            let mut registry = MessageRegistry::new();
            let config = SpatialConfig {
                width,
                height,
                cell_size,
            };
            assert!(
                registry
                    .register_spatial::<Located>(&mut allocator, config, Capacity::unbounded(1))
                    .is_err(),
                "{config:?} must be rejected"
            );
        }
    }

    #[test]
    fn zero_sized_messages_are_rejected_at_registration() {
        #[derive(Clone, Copy)]
        struct Tick;
        impl Message for Tick {}
        impl BruteForceMessage for Tick {}

        let mut allocator = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        assert!(registry
            .register_brute_force::<Tick>(&mut allocator, Capacity::unbounded(1))
            .is_err());
    }
}
