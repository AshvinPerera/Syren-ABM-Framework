//! Thread-count and run-to-run invariance of model results.
//!
//! Every test here runs the same workload under Rayon pools of different
//! sizes (and repeatedly at one size) and asserts bit-identical results.
//! Populations exceed one chunk (`CHUNK_CAP` rows) so that work is split
//! across ranges and tasks.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use syren::{
    advanced::EntityShards, AccessSets, ActivationOrder, BatchColumn, Bundle, Command, ComponentID,
    ComponentRegistry, ECSError, ECSManager, ECSResult, Entity, ExecutionError, FnSystem, Read,
    Scheduler, Signature, SpawnBatch, Sum, Write, CHUNK_CAP,
};

const THREAD_COUNTS: [usize; 4] = [1, 2, 4, 8];

#[derive(Clone, Copy, Debug, PartialEq)]
struct Value(f64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Marker(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Payload(u64);

struct World {
    ecs: ECSManager,
    value_id: ComponentID,
    marker_id: ComponentID,
    payload_id: ComponentID,
}

fn world() -> World {
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let (value_id, marker_id, payload_id) = {
        let mut registry = registry.write().unwrap();
        let ids = (
            registry.register::<Value>().unwrap(),
            registry.register::<Marker>().unwrap(),
            registry.register::<Payload>().unwrap(),
        );
        registry.freeze();
        ids
    };
    World {
        ecs: ECSManager::with_registry(EntityShards::new(4).unwrap(), registry),
        value_id,
        marker_id,
        payload_id,
    }
}

fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
        .install(f)
}

fn spawn_column<T: Send + 'static>(w: &World, component_id: ComponentID, values: Vec<T>) {
    let mut signature = Signature::default();
    signature.set(component_id);
    let len = values.len();
    w.ecs
        .world_ref()
        .defer(Command::SpawnBatchTagged {
            batch: SpawnBatch {
                count: len,
                signature,
                columns: vec![BatchColumn {
                    component_id,
                    values: Box::new(values),
                    len,
                }],
            },
            template_id: syren::AgentTemplateId(0),
        })
        .unwrap();
    w.ecs.apply_deferred_commands().unwrap();
}

/// Values spanning sixteen orders of magnitude, so any change in summation
/// order changes the low bits of an f64 sum.
fn mixed_magnitudes(n: usize) -> Vec<Value> {
    (0..n)
        .map(|i| {
            let mantissa = ((i as u64).wrapping_mul(2_654_435_761) % 1000) as f64 + 0.123;
            let exponent = (i % 17) as i32 - 8;
            Value(mantissa * 10f64.powi(exponent))
        })
        .collect()
}

fn sum_values(rows: usize) -> u64 {
    let w = world();
    spawn_column(&w, w.value_id, mixed_magnitudes(rows));
    let world_ref = w.ecs.world_ref();
    let query = world_ref
        .query()
        .unwrap()
        .read::<Value>()
        .unwrap()
        .build()
        .unwrap();
    world_ref
        .reduce_read::<Value, Sum>(
            query,
            Sum::default,
            |acc, v| acc.0 += v.0,
            |a, b| a.0 += b.0,
        )
        .unwrap()
        .0
        .to_bits()
}

#[test]
fn f64_sum_is_bit_identical_at_every_thread_count() {
    let rows = 200_000;
    assert!(rows > CHUNK_CAP * 4);
    let reference = with_threads(1, || sum_values(rows));
    for threads in [2, 3, 4, 8, 16] {
        assert_eq!(
            with_threads(threads, || sum_values(rows)),
            reference,
            "sum differs at {threads} threads"
        );
    }
}

#[test]
fn sum_over_many_small_archetypes_is_bit_identical() {
    // Rows spread over several archetypes, each smaller than a chunk.
    let run = || {
        let w = world();
        let world_ref = w.ecs.world_ref();
        let values = mixed_magnitudes(30_000);
        for i in 0..30_000u32 {
            let mut bundle = Bundle::new();
            bundle.insert(w.value_id, values[i as usize]);
            if i % 3 == 0 {
                bundle.insert(w.marker_id, Marker(i));
            }
            if i % 5 == 0 {
                bundle.insert(w.payload_id, Payload(i as u64));
            }
            world_ref.defer(Command::Spawn { bundle }).unwrap();
        }
        w.ecs.apply_deferred_commands().unwrap();
        let query = world_ref
            .query()
            .unwrap()
            .read::<Value>()
            .unwrap()
            .build()
            .unwrap();
        world_ref
            .reduce_read::<Value, Sum>(
                query,
                Sum::default,
                |acc, v| acc.0 += v.0,
                |a, b| a.0 += b.0,
            )
            .unwrap()
            .0
            .to_bits()
    };
    let reference = with_threads(1, run);
    for threads in THREAD_COUNTS {
        assert_eq!(with_threads(threads, run), reference, "{threads} threads");
    }
}

fn first_failure(threads: usize) -> String {
    with_threads(threads, || {
        let w = world();
        spawn_column(&w, w.marker_id, (0..100_000u32).map(Marker).collect());
        let world_ref = w.ecs.world_ref();
        let query = world_ref
            .query()
            .unwrap()
            .write::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let err = world_ref
            .for_each_w1_fallible(query, |m: &mut Marker| {
                if m.0 == 70_000 || m.0 == 20_000 {
                    return Err(ECSError::from(ExecutionError::SystemRuntime(format!(
                        "row {}",
                        m.0
                    ))));
                }
                Ok(())
            })
            .unwrap_err();
        err.to_string()
    })
}

#[test]
fn fallible_iteration_surfaces_the_same_error_at_every_thread_count() {
    let reference = first_failure(1);
    assert!(reference.contains("row 20000"), "{reference}");
    for threads in THREAD_COUNTS {
        assert_eq!(first_failure(threads), reference, "{threads} threads");
    }
}

/// Spawns one child per parent from inside a parallel query and returns the
/// resulting `(entity, payload)` mapping and the storage order of payloads.
fn spawn_children(threads: usize) -> (Vec<(u64, u64)>, Vec<u64>) {
    with_threads(threads, || {
        let w = world();
        spawn_column(&w, w.marker_id, (0..100_000u32).map(Marker).collect());
        let world_ref = w.ecs.world_ref();
        let parents = world_ref
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let payload_id = w.payload_id;
        world_ref
            .for_each_r1(parents, |m: &Marker| {
                let mut bundle = Bundle::new();
                bundle.insert(payload_id, Payload(m.0 as u64));
                world_ref.defer(Command::Spawn { bundle }).unwrap();
            })
            .unwrap();
        w.ecs.apply_deferred_commands().unwrap();

        let children = world_ref
            .query()
            .unwrap()
            .read::<Payload>()
            .unwrap()
            .build()
            .unwrap();
        let mapping = Mutex::new(Vec::new());
        world_ref
            .for_each_entity_r1(children.clone(), |e: Entity, p: &Payload| {
                mapping.lock().unwrap().push((e.to_raw(), p.0));
            })
            .unwrap();
        let mut mapping = mapping.into_inner().unwrap();
        mapping.sort_unstable();

        // A reduction combines its per-block partials in storage order.
        let order = world_ref
            .reduce_read::<Payload, Vec<u64>>(
                children,
                Vec::new,
                |acc, p| acc.push(p.0),
                |a, b| a.extend(b),
            )
            .unwrap();
        (mapping, order)
    })
}

#[test]
fn deferred_spawns_from_parallel_queries_are_ordered_by_position() {
    let reference = spawn_children(1);
    // Spawns are applied in row order of the issuing query.
    assert_eq!(reference.1, (0..100_000u64).collect::<Vec<_>>());
    for threads in THREAD_COUNTS {
        for _ in 0..3 {
            assert!(spawn_children(threads) == reference, "{threads} threads");
        }
    }
}

#[test]
fn conflicting_deferred_sets_from_one_stage_resolve_by_system_id() {
    for _ in 0..20 {
        let w = world();
        let world_ref = w.ecs.world_ref();
        let mut bundle = Bundle::new();
        bundle.insert(w.marker_id, Marker(0));
        world_ref.defer(Command::Spawn { bundle }).unwrap();
        let target = w.ecs.apply_deferred_commands().unwrap().spawned[0].entity;

        let marker_id = w.marker_id;
        let mut scheduler = Scheduler::new();
        for id in [7u16, 3, 5] {
            scheduler.add_system(FnSystem::new(
                id,
                "setter",
                AccessSets::default(),
                move |ecs| {
                    ecs.defer(Command::Set {
                        entity: target,
                        component_id: marker_id,
                        value: Box::new(Marker(id as u32)),
                    })
                },
            ));
        }
        with_threads(4, || w.ecs.run(&mut scheduler)).unwrap();
        let value: Marker = world_ref.read_entity_component(target, marker_id).unwrap();
        assert_eq!(value, Marker(7), "the highest system id is applied last");
    }
}

/// Records the order in which a ShuffleFull system visits 64 agents on each
/// of `ticks` ticks.
fn shuffle_orders(ticks: u64) -> Vec<Vec<u32>> {
    let w = world();
    spawn_column(&w, w.marker_id, (0..64u32).map(Marker).collect());
    let query = w
        .ecs
        .world_ref()
        .query()
        .unwrap()
        .read::<Marker>()
        .unwrap()
        .build()
        .unwrap();
    let visits: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&visits);
    let mut scheduler = Scheduler::new();
    let run_query = query.clone();
    scheduler.add_system(FnSystem::from_queries(1, "visit", &[&query], move |ecs| {
        let query = &run_query;
        ecs.for_each::<(Read<Marker>,), _>(query.clone(), |(m,)| recorder.lock().unwrap().push(m.0))
    }));
    scheduler.set_activation_order(1, ActivationOrder::ShuffleFull);
    (0..ticks)
        .map(|tick| {
            visits.lock().unwrap().clear();
            scheduler
                .run_with_context(w.ecs.world_ref(), 42, tick)
                .unwrap();
            visits.lock().unwrap().clone()
        })
        .collect()
}

#[test]
fn full_shuffle_changes_between_ticks_and_repeats_within_a_tick() {
    let first = shuffle_orders(20);
    let second = shuffle_orders(20);
    assert_eq!(
        first, second,
        "the same tick must visit agents in the same order"
    );
    let leaders: std::collections::BTreeSet<u32> = first.iter().map(|order| order[0]).collect();
    assert!(
        leaders.len() > 5,
        "the first-visited agent must vary across ticks, saw {leaders:?}"
    );
    for order in &first {
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<_>>());
    }
}

#[test]
fn queries_from_user_threads_inherit_the_system_activation_order() {
    let w = world();
    spawn_column(&w, w.marker_id, (0..256u32).map(Marker).collect());
    let query = w
        .ecs
        .world_ref()
        .query()
        .unwrap()
        .read::<Marker>()
        .unwrap()
        .build()
        .unwrap();
    let orders: Arc<Mutex<Vec<Vec<u32>>>> = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&orders);
    let mut scheduler = Scheduler::new();
    let run_query = query.clone();
    scheduler.add_system(FnSystem::from_queries(2, "visit", &[&query], move |ecs| {
        let query = &run_query;
        let record = |q: syren::BuiltQuery| -> ECSResult<Vec<u32>> {
            let order = Mutex::new(Vec::new());
            ecs.for_each::<(Read<Marker>,), _>(q, |(m,)| order.lock().unwrap().push(m.0))?;
            Ok(order.into_inner().unwrap())
        };
        let direct = record(query.clone())?;
        let from_thread = std::thread::scope(|s| s.spawn(|| record(query.clone())).join())
            .expect("user thread")?;
        recorder.lock().unwrap().extend([direct, from_thread]);
        Ok(())
    }));
    scheduler.set_activation_order(2, ActivationOrder::ShuffleFull);
    scheduler.run_with_context(w.ecs.world_ref(), 9, 3).unwrap();
    let orders = orders.lock().unwrap();
    assert_ne!(orders[0], (0..256).collect::<Vec<_>>(), "order is shuffled");
    assert_eq!(orders[0], orders[1]);
}

#[test]
fn scheduler_run_advances_the_tick() {
    let ticks: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&ticks);
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(
        1,
        "tick",
        AccessSets::default(),
        move |ecs| {
            recorder.lock().unwrap().push(ecs.run_context().tick);
            Ok(())
        },
    ));
    let w = world();
    for _ in 0..3 {
        scheduler.run(w.ecs.world_ref()).unwrap();
    }
    assert_eq!(*ticks.lock().unwrap(), vec![0, 1, 2]);
}

#[test]
fn parallel_writes_visit_every_row_once_at_every_thread_count() {
    for threads in THREAD_COUNTS {
        with_threads(threads, || {
            let w = world();
            spawn_column(&w, w.marker_id, (0..70_000u32).map(Marker).collect());
            let world_ref = w.ecs.world_ref();
            let query = world_ref
                .query()
                .unwrap()
                .write::<Marker>()
                .unwrap()
                .build()
                .unwrap();
            world_ref
                .for_each::<(Write<Marker>,), _>(query, |(m,)| m.0 += 1_000_000)
                .unwrap();
            let query = world_ref
                .query()
                .unwrap()
                .read::<Marker>()
                .unwrap()
                .build()
                .unwrap();
            let total = AtomicU64::new(0);
            world_ref
                .for_each_r1(query, |m: &Marker| {
                    assert!(m.0 >= 1_000_000 && m.0 < 1_070_000);
                    total.fetch_add(1, Ordering::Relaxed);
                })
                .unwrap();
            assert_eq!(total.load(Ordering::Relaxed), 70_000);
        });
    }
}

#[cfg(feature = "model")]
mod model_defaults {
    use super::*;
    use syren::model::ModelBuilder;

    fn spawned_ids(threads: usize) -> Vec<u64> {
        with_threads(threads, || {
            let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
            let marker_id = registry.write().unwrap().register::<Marker>().unwrap();
            let model = ModelBuilder::new()
                .with_component_registry(registry)
                .build()
                .unwrap();
            let world = model.ecs().world_ref();
            for i in 0..1_000u32 {
                let mut bundle = Bundle::new();
                bundle.insert(marker_id, Marker(i));
                world.defer(Command::Spawn { bundle }).unwrap();
            }
            model
                .ecs()
                .apply_deferred_commands()
                .unwrap()
                .spawned
                .iter()
                .map(|event| event.entity.to_raw())
                .collect()
        })
    }

    #[test]
    fn default_model_entity_ids_do_not_depend_on_the_thread_count() {
        let reference = spawned_ids(1);
        for threads in [2, 4, 8] {
            assert_eq!(spawned_ids(threads), reference, "{threads} threads");
        }
    }
}

#[cfg(feature = "messaging")]
mod message_order {
    use super::*;
    use syren::advanced::ChannelAllocator;
    use syren::messaging::{
        BruteForceMessage, BucketMessage, Capacity, Message, MessageBufferSet, MessageHandle,
        MessageRegistry, TargetedMessage,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Note(u32);
    impl Message for Note {}
    impl BruteForceMessage for Note {}

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Binned(u32);
    impl Message for Binned {}
    impl BucketMessage for Binned {
        fn bucket_key(&self) -> u32 {
            self.0 % 7
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Letter {
        to: Entity,
        value: u32,
    }
    impl Message for Letter {}
    impl TargetedMessage for Letter {
        fn recipient(&self) -> Entity {
            self.to
        }
    }

    type Delivered = (Vec<u32>, Vec<u32>, Vec<u32>);

    fn delivered_order(threads: usize) -> Delivered {
        with_threads(threads, || {
            let w = world();
            spawn_column(&w, w.marker_id, (0..50_000u32).map(Marker).collect());
            let world_ref = w.ecs.world_ref();
            let mut targets = Vec::new();
            let target_query = world_ref
                .query()
                .unwrap()
                .read::<Marker>()
                .unwrap()
                .build()
                .unwrap();
            let collected = Mutex::new(Vec::new());
            world_ref
                .for_each_entity_r1(target_query, |e: Entity, m: &Marker| {
                    if m.0 < 3 {
                        collected.lock().unwrap().push((m.0, e));
                    }
                })
                .unwrap();
            let mut collected = collected.into_inner().unwrap();
            collected.sort_unstable_by_key(|(m, _)| *m);
            targets.extend(collected.into_iter().map(|(_, e)| e));

            let mut allocator = ChannelAllocator::new();
            let mut registry = MessageRegistry::new();
            let note: MessageHandle<Note> = registry
                .register_brute_force(&mut allocator, Capacity::unbounded(16))
                .unwrap();
            let binned: MessageHandle<Binned> = registry
                .register_bucket(&mut allocator, 7, Capacity::unbounded(16))
                .unwrap();
            let letter: MessageHandle<Letter> = registry
                .register_targeted(&mut allocator, Capacity::unbounded(16))
                .unwrap();
            registry.freeze();
            let buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();
            let boundary = w.ecs.register_boundary(buffers).unwrap();

            let query = world_ref
                .query()
                .unwrap()
                .read::<Marker>()
                .unwrap()
                .build()
                .unwrap();
            let delivered: Arc<Mutex<Delivered>> = Arc::default();
            let sink = Arc::clone(&delivered);
            let mut scheduler = Scheduler::new();
            let targets_for_emit = targets.clone();
            let run_query = query.clone();
            scheduler.add_system(
                FnSystem::from_queries(1, "emit", &[&query], move |ecs| {
                    let query = &run_query;
                    let buffers = ecs.boundary::<MessageBufferSet>(boundary)?;
                    ecs.for_each_r1(query.clone(), |m: &Marker| {
                        buffers.emit(note, Note(m.0)).unwrap();
                        buffers.emit(binned, Binned(m.0)).unwrap();
                        let to = targets_for_emit[(m.0 % 3) as usize];
                        buffers.emit(letter, Letter { to, value: m.0 }).unwrap();
                    })
                })
                .produces(note.channel_id())
                .produces(binned.channel_id())
                .produces(letter.channel_id()),
            );
            scheduler.add_system(
                FnSystem::new(2, "read", AccessSets::default(), move |ecs| {
                    let buffers = ecs.boundary::<MessageBufferSet>(boundary)?;
                    let mut out = sink.lock().unwrap();
                    out.0 = buffers.brute_force(note)?.map(|n| n.0).collect();
                    out.1 = buffers.bucket(binned, 3)?.map(|b| b.0).collect();
                    out.2 = buffers
                        .inbox(letter, targets[1])?
                        .map(|l| l.value)
                        .collect();
                    Ok(())
                })
                .consumes(note.channel_id())
                .consumes(binned.channel_id())
                .consumes(letter.channel_id()),
            );
            w.ecs.run(&mut scheduler).unwrap();
            let out = delivered.lock().unwrap().clone();
            out
        })
    }

    #[test]
    fn messages_from_parallel_queries_are_delivered_in_position_order() {
        let reference = delivered_order(1);
        assert_eq!(reference.0, (0..50_000).collect::<Vec<_>>());
        for threads in THREAD_COUNTS {
            for _ in 0..3 {
                assert!(delivered_order(threads) == reference, "{threads} threads");
            }
        }
    }
}
