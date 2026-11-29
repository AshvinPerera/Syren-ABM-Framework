//! Ordering and locking at the edges of the system model: reductions under
//! shuffled activation, nested queries, code outside any system, several
//! worlds, and failing stages.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use syren::{
    advanced::EntityShards, AccessSets, ActivationOrder, Bundle, Command, ComponentID,
    ComponentRegistry, ECSError, ECSManager, ExecutionError, FnSystem, Read, Scheduler, Sum,
};

#[derive(Clone, Copy)]
struct Value(u32);
#[derive(Clone, Copy)]
struct Payload(u64);

struct World {
    ecs: ECSManager,
    value: ComponentID,
    payload: ComponentID,
}

fn world() -> World {
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let (value, payload) = {
        let mut r = registry.write().unwrap();
        let ids = (
            r.register::<Value>().unwrap(),
            r.register::<Payload>().unwrap(),
        );
        r.freeze();
        ids
    };
    World {
        ecs: ECSManager::with_registry(EntityShards::new(2).unwrap(), registry),
        value,
        payload,
    }
}

fn spawn_payload(payload: ComponentID, v: u64) -> Command {
    let mut bundle = Bundle::new();
    bundle.insert(payload, Payload(v));
    Command::Spawn { bundle }
}

impl World {
    fn spawn_values(&self, n: u32) {
        for i in 0..n {
            let mut bundle = Bundle::new();
            bundle.insert(self.value, Value(i));
            self.ecs
                .world_ref()
                .defer(Command::Spawn { bundle })
                .unwrap();
        }
        self.ecs.apply_deferred_commands().unwrap();
    }

    fn values(&self) -> syren::BuiltQuery {
        let world = self.ecs.world_ref();
        let query = world.query().unwrap().read::<Value>().unwrap();
        query.build().unwrap()
    }

    /// Payloads in storage order.
    fn payloads(&self) -> Vec<u64> {
        let world = self.ecs.world_ref();
        let query = world.query().unwrap().read::<Payload>().unwrap();
        world
            .reduce_read::<Payload, Vec<u64>>(
                query.build().unwrap(),
                Vec::new,
                |a, p| a.push(p.0),
                |a, b| a.extend(b),
            )
            .unwrap()
    }
}

fn pool(n: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
}

#[test]
fn reductions_ignore_the_activation_order() {
    let w = world();
    w.spawn_values(40_000);
    let q = w.values();
    let mut bits = Vec::new();
    for order in [
        ActivationOrder::Sequential,
        ActivationOrder::ShuffleChunks,
        ActivationOrder::ShuffleFull,
    ] {
        let out = Arc::new(Mutex::new(0u64));
        let sink = Arc::clone(&out);
        let query = q.clone();
        let mut s = Scheduler::new();
        s.add_system(FnSystem::from_queries(1, "sum", &[&q], move |ecs| {
            let sum = ecs.reduce_read::<Value, Sum>(
                query.clone(),
                Sum::default,
                |a, v| a.0 += f64::from(v.0) * 0.1,
                |a, b| a.0 += b.0,
            )?;
            *sink.lock().unwrap() = sum.0.to_bits();
            Ok(())
        }));
        s.set_activation_order(1, order);
        w.ecs.run(&mut s).unwrap();
        bits.push(*out.lock().unwrap());
    }
    assert_ne!(f64::from_bits(bits[0]), 0.0);
    assert!(bits.iter().all(|b| *b == bits[0]), "{bits:?}");
}

#[test]
fn commands_issued_outside_systems_keep_program_order() {
    let w = world();
    w.spawn_values(5_000);
    let ecs = w.ecs.world_ref();
    let payload = w.payload;
    for round in 0..3u64 {
        ecs.for_each::<(Read<Value>,), _>(w.values(), |(v,)| {
            ecs.defer(spawn_payload(payload, round * 100_000 + u64::from(v.0)))
                .unwrap();
        })
        .unwrap();
        ecs.defer(spawn_payload(payload, round * 100_000 + 50_000))
            .unwrap();
    }
    w.ecs.apply_deferred_commands().unwrap();
    let mut expected = Vec::new();
    for round in 0..3u64 {
        expected.extend((0..5_000).map(|i| round * 100_000 + i));
        expected.push(round * 100_000 + 50_000);
    }
    assert!(w.payloads() == expected, "program order is lost");
}

fn nested_payloads(threads: usize) -> Vec<u64> {
    pool(threads).install(|| {
        let w = world();
        w.spawn_values(9_000);
        let q = w.values();
        let payload = w.payload;
        let (outer, inner) = (q.clone(), q.clone());
        let mut s = Scheduler::new();
        s.add_system(FnSystem::from_queries(1, "nest", &[&q], move |ecs| {
            let spawn = |v: u64| ecs.defer(spawn_payload(payload, v)).unwrap();
            ecs.for_each::<(Read<Value>,), _>(outer.clone(), |(v,)| {
                let id = u64::from(v.0) * 10;
                spawn(id);
                if v.0 % 1_500 == 7 {
                    ecs.for_each::<(Read<Value>,), _>(inner.clone(), |(u,)| {
                        if u.0 % 4_000 == 1 {
                            spawn(id + 1 + u64::from(u.0) / 4_000);
                        }
                    })
                    .unwrap();
                    spawn(id + 9);
                }
            })?;
            spawn(1_000_000);
            Ok(())
        }));
        w.ecs.run(&mut s).unwrap();
        w.payloads()
    })
}

#[test]
fn nested_queries_defer_in_program_order_at_every_thread_count() {
    let reference = nested_payloads(1);
    assert_eq!(*reference.last().unwrap(), 1_000_000);
    assert!(reference.windows(2).all(|p| p[0] < p[1]));
    for threads in [2, 4, 8] {
        for _ in 0..5 {
            assert!(nested_payloads(threads) == reference, "{threads} threads");
        }
    }
}

#[test]
fn deferring_to_a_second_world_from_a_query_is_safe() {
    let a = world();
    a.spawn_values(60_000);
    let b = world();
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (b, stop) = (&b, &stop);
        let drainer = scope.spawn(move || {
            let mut spawned = 0;
            while !stop.load(Ordering::Acquire) {
                if let Ok(events) = b.ecs.apply_deferred_commands() {
                    spawned += events.spawned.len();
                }
            }
            spawned
        });
        for _ in 0..5 {
            a.ecs
                .world_ref()
                .for_each::<(Read<Value>,), _>(a.values(), |(v,)| {
                    b.ecs
                        .world_ref()
                        .defer(spawn_payload(b.payload, u64::from(v.0)))
                        .unwrap();
                })
                .unwrap();
        }
        stop.store(true, Ordering::Release);
        let spawned = drainer.join().unwrap();
        let rest = b.ecs.apply_deferred_commands().unwrap().spawned.len();
        assert_eq!(spawned + rest, 300_000);
    });
}

#[test]
fn deferring_while_another_thread_is_exclusive_does_not_wait() {
    let w = world();
    w.ecs
        .world_ref()
        .with_exclusive(|_| {
            std::thread::scope(|scope| {
                let deferred = scope.spawn(|| w.ecs.world_ref().defer(spawn_payload(w.payload, 3)));
                deferred.join().unwrap()
            })
        })
        .unwrap();
    w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(w.payloads(), vec![3]);
}

#[test]
fn a_failing_stage_discards_only_its_own_commands() {
    let w = world();
    let payload = w.payload;
    w.ecs.world_ref().defer(spawn_payload(payload, 7)).unwrap();
    let mut s = Scheduler::new();
    for id in [4u16, 2] {
        s.add_system(FnSystem::new(
            id,
            "fails",
            AccessSets::default(),
            move |ecs| {
                ecs.defer(spawn_payload(payload, 99))?;
                Err(ECSError::from(ExecutionError::UnknownSystemId {
                    system_id: id,
                }))
            },
        ));
    }
    for _ in 0..10 {
        match w.ecs.run(&mut s) {
            Err(ECSError::Execute(ExecutionError::UnknownSystemId { system_id: 2 })) => {}
            other => panic!("expected the error of system 2, got {other:?}"),
        }
    }
    w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(w.payloads(), vec![7]);
}

#[test]
fn a_structural_change_never_blocks_a_nested_read() {
    use std::sync::Barrier;
    let w = world();
    w.spawn_values(1);
    let world_ref = w.ecs.world_ref();
    let query = world_ref.query().unwrap().read::<Value>().unwrap();
    let entity = Mutex::new(None);
    world_ref
        .for_each_entity_r1(query.build().unwrap(), |e, _: &Value| {
            *entity.lock().unwrap() = Some(e)
        })
        .unwrap();
    let entity = entity.lock().unwrap().unwrap();
    let (reading, refused) = (Barrier::new(2), Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            reading.wait();
            assert!(w.ecs.world_ref().with_exclusive(|_| Ok(())).is_err());
            refused.wait();
        });
        world_ref
            .for_each_r1(w.values(), |_: &Value| {
                reading.wait();
                refused.wait();
                let v: Value = world_ref.read_entity_component(entity, w.value).unwrap();
                assert_eq!(v.0, 0);
            })
            .unwrap();
    });
}
