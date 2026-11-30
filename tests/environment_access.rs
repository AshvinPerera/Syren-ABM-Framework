//! Declared access of systems to environment values.

#![cfg(feature = "model")]

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use syren::advanced::EntityShards;
use syren::environment::{
    EnvKey, EnvValue, Environment, EnvironmentBuilder, EnvironmentError, EnvironmentSystem,
};
use syren::model::{Model, ModelBuilder};
use syren::{
    AccessSets, Bundle, Command, ComponentID, ComponentRegistry, ECSError, ECSManager,
    ECSReference, ECSResult, ExecutionError, FnSystem, Read, Scheduler, System, SystemID,
};

const THREADS: [usize; 4] = [1, 2, 4, 8];

fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

fn spin(duration: Duration) {
    let start = Instant::now();
    while start.elapsed() < duration {
        std::hint::spin_loop();
    }
}

fn system(
    id: SystemID,
    f: impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static,
) -> FnSystem<impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static> {
    FnSystem::new(id, "system", AccessSets::default(), f)
}

fn environment_error(error: ECSError) -> EnvironmentError {
    match error {
        ECSError::Environment(error) => *error,
        other => panic!("not an environment error: {other}"),
    }
}

/// World with one component and `agents` entities.
fn world(agents: u32) -> (ECSManager, ComponentID) {
    let mut registry = ComponentRegistry::new();
    let component = registry.register::<u32>().unwrap();
    registry.freeze();
    let world = ECSManager::with_registry(
        EntityShards::new(1).unwrap(),
        Arc::new(RwLock::new(registry)),
    );
    for i in 0..agents {
        let mut bundle = Bundle::new();
        bundle.insert(component, i);
        world.world_ref().defer(Command::Spawn { bundle }).unwrap();
    }
    world.apply_deferred_commands().unwrap();
    (world, component)
}

/// Model in which system `id` runs `f` on key `x`, declared as `declare` says.
fn model_with<T: EnvValue>(
    default: T,
    systems: impl FnOnce(EnvKey<T>) -> Vec<Box<dyn System>>,
) -> Model {
    struct Boxed(Box<dyn System>);
    impl System for Boxed {
        fn id(&self) -> SystemID {
            self.0.id()
        }
        fn access(&self) -> &AccessSets {
            self.0.access()
        }
        fn run(&self, ecs: ECSReference<'_>) -> ECSResult<()> {
            self.0.run(ecs)
        }
    }

    let mut builder = ModelBuilder::new();
    let key = builder.register_environment("x", default).unwrap();
    for system in systems(key) {
        builder = builder.with_system(Boxed(system));
    }
    builder.build().unwrap()
}

#[test]
fn writers_of_one_key_run_in_system_id_order_at_any_thread_count() {
    for threads in THREADS {
        let results: BTreeSet<u64> = (0..200)
            .map(|_| {
                in_pool(threads, || {
                    let mut model = model_with(1u64, |x| {
                        vec![
                            Box::new(
                                system(2, move |ecs| {
                                    let env = ecs.env()?;
                                    let value = env.get(x)?;
                                    spin(Duration::from_micros(20));
                                    Ok(env.set(x, value * 3)?)
                                })
                                .writes_env(x.channel_id()),
                            ),
                            Box::new(
                                system(1, move |ecs| {
                                    let env = ecs.env()?;
                                    let value = env.get(x)?;
                                    spin(Duration::from_micros(20));
                                    Ok(env.set(x, value + 1)?)
                                })
                                .writes_env(x.channel_id())
                                .reads_env(x.channel_id()),
                            ),
                        ]
                    });
                    model.run(5).unwrap();
                    model.environment().get::<u64>("x").unwrap()
                })
            })
            .collect();
        // ((((1 + 1) * 3 + 1) * 3 ...
        assert_eq!(results, BTreeSet::from([606]), "{threads} threads");
    }
}

/// Without a channel between them, a reader with a lower id than the writer
/// sees the value of the previous tick; with a channel, the producer's value.
#[test]
fn a_channel_orders_a_writer_before_a_reader_with_a_lower_id() {
    for channel in [false, true] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_by_reader = Arc::clone(&seen);
        let mut model = model_with(0u64, |x| {
            let mut reader = system(1, move |ecs| {
                let value = ecs.env()?.get(x)?;
                seen_by_reader.lock().unwrap().push(value);
                Ok(())
            })
            .reads_env(x.channel_id());
            let mut writer = system(2, move |ecs| {
                spin(Duration::from_millis(1));
                Ok(ecs.env()?.update(x, |x| *x += 1)?)
            })
            .writes_env(x.channel_id());
            if channel {
                reader = reader.consumes(x.channel_id());
                writer = writer.produces(x.channel_id());
            }
            vec![Box::new(reader), Box::new(writer)]
        });
        model.run(3).unwrap();
        let expected: &[u64] = if channel { &[1, 2, 3] } else { &[0, 1, 2] };
        assert_eq!(*seen.lock().unwrap(), expected);
        let boundaries = model.execution_plan_text().matches("Boundary").count();
        assert_eq!(boundaries, if channel { 2 } else { 1 });
    }
}

#[test]
fn readers_of_one_key_share_a_stage() {
    let model = model_with(0u64, |x| {
        vec![
            Box::new(
                system(1, move |ecs| {
                    ecs.env()?.get(x).map(drop).map_err(Into::into)
                })
                .reads_env(x.channel_id()),
            ),
            Box::new(
                system(2, move |ecs| {
                    ecs.env()?.get(x).map(drop).map_err(Into::into)
                })
                .reads_env(x.channel_id()),
            ),
        ]
    });
    assert_eq!(model.execution_plan_text().matches("[CPU]").count(), 1);
}

#[test]
fn undeclared_access_is_an_error() {
    fn run(
        declare: fn(AccessSets, u32) -> AccessSets,
        access: fn(ECSReference<'_>, EnvKey<u64>) -> Result<(), EnvironmentError>,
    ) -> Result<(), EnvironmentError> {
        let mut builder = ModelBuilder::new();
        let x = builder.register_environment("x", 0u64).unwrap();
        let sets = declare(AccessSets::default(), x.channel_id());
        let mut model = builder
            .with_system(FnSystem::new(7, "system", sets, move |ecs| {
                Ok(access(ecs, x)?)
            }))
            .build()
            .unwrap();
        model.tick().map_err(environment_error)
    }
    let nothing: fn(AccessSets, u32) -> AccessSets = |sets, _| sets;
    let tokens: fn(AccessSets, u32) -> AccessSets = |mut sets, channel| {
        sets.produces.insert(channel);
        sets
    };
    let reads: fn(AccessSets, u32) -> AccessSets = |mut sets, channel| {
        sets.env_read.insert(channel);
        sets
    };
    let writes: fn(AccessSets, u32) -> AccessSets = |mut sets, channel| {
        sets.env_write.insert(channel);
        sets
    };
    let get: fn(ECSReference<'_>, EnvKey<u64>) -> Result<(), EnvironmentError> =
        |ecs, x| ecs.env().unwrap().get(x).map(drop);
    let read: fn(ECSReference<'_>, EnvKey<u64>) -> Result<(), EnvironmentError> =
        |ecs, x| ecs.env().unwrap().read(x).map(drop);
    let set: fn(ECSReference<'_>, EnvKey<u64>) -> Result<(), EnvironmentError> =
        |ecs, x| ecs.env().unwrap().set(x, 1);
    let update: fn(ECSReference<'_>, EnvKey<u64>) -> Result<(), EnvironmentError> =
        |ecs, x| ecs.env().unwrap().update(x, |x| *x += 1);

    for (declare, access, allowed) in [
        (nothing, get, false),
        (nothing, read, false),
        (nothing, set, false),
        (tokens, get, false),
        (tokens, set, false),
        (reads, get, true),
        (reads, read, true),
        (reads, set, false),
        (reads, update, false),
        (writes, get, true),
        (writes, read, true),
        (writes, set, true),
        (writes, update, true),
    ] {
        match run(declare, access) {
            Ok(()) => assert!(allowed),
            Err(EnvironmentError::UndeclaredAccess { system_id, key, .. }) => {
                assert!(!allowed);
                assert_eq!((system_id, key), (7, "x"));
            }
            Err(other) => panic!("{other}"),
        }
    }
}

#[test]
fn allowing_undeclared_access_covers_the_environment() {
    let env = EnvironmentBuilder::new()
        .register("x", 0u64)
        .unwrap()
        .build()
        .unwrap();
    let x = env.env_key::<u64>("x").unwrap();
    let (world, _) = world(0);
    world.attach_environment(Arc::clone(&env)).unwrap();
    let mut scheduler = Scheduler::new();
    scheduler.add_system(system(1, move |ecs| Ok(ecs.env()?.set(x, 5)?)));
    assert!(world.run(&mut scheduler).is_err());
    scheduler.allow_undeclared_access(true);
    world.run(&mut scheduler).unwrap();
    assert_eq!(env.get::<u64>("x").unwrap(), 5);
}

#[test]
fn a_value_cannot_be_written_from_a_query_closure() {
    for threads in THREADS {
        let (world, component) = world(20_000);
        let env = EnvironmentBuilder::new()
            .register("last", 0u32)
            .unwrap()
            .build()
            .unwrap();
        let last = env.env_key::<u32>("last").unwrap();
        world.attach_environment(Arc::clone(&env)).unwrap();
        let mut access = AccessSets::default();
        access.read.set(component);
        access.env_write.insert(last.channel_id());
        let mut scheduler = Scheduler::new();
        scheduler.add_system(FnSystem::new(1, "per agent", access, move |ecs| {
            let env = ecs.env()?;
            let query = ecs.query()?.read::<u32>()?.build()?;
            ecs.for_each_fallible::<(Read<u32>,), _>(query, |(value,)| Ok(env.set(last, *value)?))
        }));
        let error = in_pool(threads, || world.run(&mut scheduler)).unwrap_err();
        assert_eq!(
            environment_error(error),
            EnvironmentError::WriteOutsideSystemBody { key: "last" }
        );
        assert_eq!(env.get::<u32>("last").unwrap(), 0);
    }
}

#[test]
fn values_can_be_read_in_a_query_closure() {
    let (world, component) = world(100_000);
    let env = EnvironmentBuilder::new()
        .register("factor", 3u64)
        .unwrap()
        .register("table", vec![1u64, 2, 3])
        .unwrap()
        .build()
        .unwrap();
    let factor = env.env_key::<u64>("factor").unwrap();
    let table = env.env_key::<Vec<u64>>("table").unwrap();
    world.attach_environment(env).unwrap();
    let sum = Arc::new(AtomicU64::new(0));
    let sum_in_system = Arc::clone(&sum);
    let mut access = AccessSets::default();
    access.read.set(component);
    access.env_read.insert(factor.channel_id());
    access.env_read.insert(table.channel_id());
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(1, "reader", access, move |ecs| {
        let env = ecs.env()?;
        let table = env.read(table)?;
        let query = ecs.query()?.read::<u32>()?.build()?;
        ecs.for_each_fallible::<(Read<u32>,), _>(query, |(value,)| {
            let term = env.get(factor)? * table[*value as usize % 3];
            sum_in_system.fetch_add(term, Ordering::Relaxed);
            Ok(())
        })
    }));
    in_pool(8, || world.run(&mut scheduler)).unwrap();
    let expected: u64 = (0..100_000u64).map(|i| 3 * (i % 3 + 1)).sum();
    assert_eq!(sum.load(Ordering::Relaxed), expected);
}

/// Access by name inside a system of the world the environment is attached to
/// is rejected, also from query closures. Other environments are not affected.
#[test]
fn access_by_name_is_rejected_in_systems_of_the_attached_world() {
    let attached = EnvironmentBuilder::new()
        .register("x", 1u32)
        .unwrap()
        .build()
        .unwrap();
    let standalone = EnvironmentBuilder::new()
        .register("x", 2u32)
        .unwrap()
        .build()
        .unwrap();
    let (world, component) = world(10_000);
    world.attach_environment(Arc::clone(&attached)).unwrap();
    let other_model = ModelBuilder::new()
        .with_environment(EnvironmentBuilder::new().register("x", 3u32).unwrap())
        .unwrap()
        .build()
        .unwrap();
    let of_other_model = Arc::clone(other_model.environment());

    let expected = EnvironmentError::UseEnvView { key: "x".into() };
    let mut access = AccessSets::default();
    access.read.set(component);
    let in_system = {
        let attached = Arc::clone(&attached);
        FnSystem::new(1, "names", access, move |ecs| {
            assert_eq!(attached.get::<u32>("x").unwrap_err(), expected);
            assert_eq!(attached.set("x", 9u32).unwrap_err(), expected);
            assert_eq!(standalone.get::<u32>("x")?, 2);
            assert_eq!(of_other_model.get::<u32>("x")?, 3);
            let query = ecs.query()?.read::<u32>()?.build()?;
            ecs.for_each::<(Read<u32>,), _>(query, |_| {
                assert_eq!(attached.get::<u32>("x").unwrap_err(), expected);
            })
        })
    };
    let mut scheduler = Scheduler::new();
    scheduler.add_system(in_system);
    in_pool(8, || world.run(&mut scheduler)).unwrap();
    assert_eq!(attached.get::<u32>("x").unwrap(), 1);
    drop(other_model);
}

#[test]
fn environment_systems_access_a_standalone_environment() {
    let env = EnvironmentBuilder::new()
        .register("x", 1u64)
        .unwrap()
        .build()
        .unwrap();
    let x = env.env_key::<u64>("x").unwrap();
    let (world, _) = world(0);
    let double = |id, declare: bool| {
        let system = EnvironmentSystem::new(
            id,
            "double",
            AccessSets::default(),
            Arc::clone(&env),
            move |env, ecs| {
                assert!(ecs.env().is_err(), "no environment is attached");
                Ok(env.update(x, |x| *x *= 2)?)
            },
        );
        if declare {
            system.writes(x)
        } else {
            system
        }
    };
    let mut scheduler = Scheduler::new();
    scheduler.add_system(double(1, true));
    scheduler.add_system(double(2, true));
    world.run(&mut scheduler).unwrap();
    assert_eq!(env.get::<u64>("x").unwrap(), 4);
    scheduler.add_system(double(3, false));
    assert!(matches!(
        environment_error(world.run(&mut scheduler).unwrap_err()),
        EnvironmentError::UndeclaredAccess { system_id: 3, .. }
    ));
}

#[test]
fn a_world_has_one_environment() {
    let env = || EnvironmentBuilder::new().build().unwrap();
    let (first, second) = (world(0).0, world(0).0);
    let shared = env();
    first.attach_environment(Arc::clone(&shared)).unwrap();
    first.attach_environment(Arc::clone(&shared)).unwrap();
    assert!(first.attach_environment(env()).is_err());
    assert!(second.attach_environment(shared).is_err());
}

#[test]
fn registering_a_key_again_returns_the_same_key() {
    let mut builder = ModelBuilder::new();
    let first = builder.register_environment("p", 1u32).unwrap();
    let second = builder.register_environment("p", 2u32).unwrap();
    assert_eq!(first.channel_id(), second.channel_id());
    // A failed registration changes nothing.
    assert!(builder.register_environment("p", 1u64).is_err());
    assert!(builder.register_environment("", 1u64).is_err());
    let third = builder.register_environment("q", 1u64).unwrap();
    assert_ne!(third.channel_id(), first.channel_id());

    let model = builder
        .with_environment(
            EnvironmentBuilder::new()
                .register("q", 5u64)
                .unwrap()
                .register("r", 7u8)
                .unwrap(),
        )
        .unwrap()
        .build()
        .unwrap();
    let env = model.environment();
    assert_eq!(env.get::<u32>("p").unwrap(), 2);
    assert_eq!(env.get::<u64>("q").unwrap(), 5);
    assert_eq!(env.get::<u8>("r").unwrap(), 7);
    assert_eq!(env.channel_of("q"), Some(third.channel_id()));
    let channels: BTreeSet<_> = env.all_channel_ids().into_iter().collect();
    assert_eq!(channels.len(), 3);
}

#[test]
fn merging_an_environment_with_another_type_is_an_error() {
    let mut builder = ModelBuilder::new();
    builder.register_environment("p", 1u32).unwrap();
    let other = EnvironmentBuilder::new().register("p", 1u64).unwrap();
    assert!(builder.with_environment(other).is_err());
}

#[test]
fn writes_of_a_failing_stage_are_kept() {
    let mut model = model_with(1u64, |x| {
        vec![Box::new(
            system(1, move |ecs| {
                ecs.env()?.set(x, 99)?;
                Err(ECSError::from(ExecutionError::SchedulerInvariantViolation))
            })
            .writes_env(x.channel_id()),
        )]
    });
    assert!(model.tick().is_err());
    assert_eq!(model.environment().get::<u64>("x").unwrap(), 99);
}

/// The destructor of a replaced value may access the environment.
#[test]
fn a_destructor_can_read_the_key_it_is_removed_from() {
    #[derive(Clone)]
    struct Reader(Arc<Mutex<Option<Arc<Environment>>>>);
    impl Drop for Reader {
        fn drop(&mut self) {
            let env = self.0.lock().unwrap().take();
            if let Some(env) = env {
                env.get::<Reader>("a").unwrap();
            }
        }
    }
    let cell = Arc::new(Mutex::new(None));
    let env = EnvironmentBuilder::new()
        .register("a", Reader(Arc::clone(&cell)))
        .unwrap()
        .build()
        .unwrap();
    *cell.lock().unwrap() = Some(Arc::clone(&env));
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        env.set("a", Reader(Arc::new(Mutex::new(None)))).unwrap();
        done.send(()).unwrap();
    });
    finished.recv_timeout(Duration::from_secs(10)).unwrap();
}

#[test]
fn a_panicking_destructor_leaves_the_key_usable() {
    #[derive(Clone)]
    struct Panics(bool);
    impl Drop for Panics {
        fn drop(&mut self) {
            if self.0 && !std::thread::panicking() {
                panic!("drop");
            }
        }
    }
    let env = EnvironmentBuilder::new()
        .register("a", Panics(true))
        .unwrap()
        .build()
        .unwrap();
    let writer = Arc::clone(&env);
    let outcome = std::thread::spawn(move || writer.set("a", Panics(false))).join();
    assert!(outcome.is_err());
    assert!(!env.get::<Panics>("a").unwrap().0);
}

#[test]
fn concurrent_readers_and_writers_see_whole_values() {
    let env = EnvironmentBuilder::new()
        .register("pair", (0u64, 0u64))
        .unwrap()
        .register("scalar", 0u64)
        .unwrap()
        .build()
        .unwrap();
    in_pool(8, || {
        (0..20_000u64).into_par_iter().for_each(|i| {
            if i % 16 == 0 {
                env.set("pair", (i, i * 3)).unwrap();
                env.set("scalar", i << 32 | i).unwrap();
            }
            let (a, b) = env.get::<(u64, u64)>("pair").unwrap();
            assert_eq!(b, a * 3);
            let scalar = env.get::<u64>("scalar").unwrap();
            assert_eq!(scalar >> 32, scalar & u64::from(u32::MAX));
        });
    });
}
