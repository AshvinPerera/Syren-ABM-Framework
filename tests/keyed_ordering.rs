//! Commands and messages issued from tasks a system spawns itself: keyed ones
//! are ordered identically at every thread count, and every command belongs
//! to the system whose handle issued it, whichever thread ran the call.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use rayon::prelude::*;
use syren::{
    advanced::EntityShards, AccessSets, BatchColumn, BuiltQuery, Bundle, Command, ComponentID,
    ComponentRegistry, ECSManager, ECSResult, ExecutionError, FnSystem, Read, Scheduler, Signature,
    SpawnBatch, System,
};

#[derive(Clone, Copy)]
struct Value(u32);
#[derive(Clone, Copy)]
struct Payload(u64);

const REPETITIONS: usize = 40;

struct World {
    ecs: ECSManager,
    payload: ComponentID,
}

/// A world with `n` entities holding `Value(0..n)`.
fn world(n: u32) -> World {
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
    let ecs = ECSManager::with_registry(EntityShards::new(4).unwrap(), registry);
    let mut signature = Signature::default();
    signature.set(value);
    ecs.world_ref()
        .defer(Command::SpawnBatchTagged {
            batch: SpawnBatch {
                count: n as usize,
                signature,
                columns: vec![BatchColumn {
                    component_id: value,
                    values: Box::new((0..n).map(Value).collect::<Vec<_>>()),
                    len: n as usize,
                }],
            },
            template_id: syren::AgentTemplateId(0),
        })
        .unwrap();
    ecs.apply_deferred_commands().unwrap();
    World { ecs, payload }
}

impl World {
    fn values(&self) -> BuiltQuery {
        let query = self.ecs.world_ref().query().unwrap();
        query.read::<Value>().unwrap().build().unwrap()
    }

    /// Payloads in storage order, which is the order their spawns applied in.
    fn payloads(&self) -> Vec<u64> {
        let world = self.ecs.world_ref();
        let query = world.query().unwrap();
        let query = query.read::<Payload>().unwrap().build().unwrap();
        world
            .reduce_read::<Payload, Vec<u64>>(
                query,
                Vec::new,
                |out, p| out.push(p.0),
                |out, more| out.extend(more),
            )
            .unwrap()
    }
}

fn spawn(payload: ComponentID, value: u64) -> Command {
    let mut bundle = Bundle::new();
    bundle.insert(payload, Payload(value));
    Command::Spawn { bundle }
}

fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

fn spin() {
    for i in 0..2_000u64 {
        std::hint::black_box(i);
    }
}

/// Adds systems that keep the pool's threads inside other systems' queries.
fn add_busy_peers(scheduler: &mut Scheduler, w: &World) {
    for id in 3..7 {
        let query = w.values();
        let issued = query.clone();
        scheduler.add_system(FnSystem::from_queries(id, "busy", &[&query], move |ecs| {
            for _ in 0..3 {
                ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                    if v.0 % 64 == 0 {
                        spin();
                    }
                })?;
            }
            Ok(())
        }));
    }
}

/// Checks that `run(threads)` is `expected` at 1, 2, 4 and 8 threads,
/// repeatedly.
fn assert_invariant(expected: &[u64], run: impl Fn(usize) -> Vec<u64>) {
    assert_eq!(run(1), expected, "1 thread");
    for threads in [2, 4, 8] {
        for repetition in 0..REPETITIONS {
            let got = run(threads);
            let differs = got.iter().zip(expected).position(|(a, b)| a != b);
            assert!(
                got == expected,
                "{threads} threads, repetition {repetition}: {} items, first difference at {differs:?}",
                got.len(),
            );
        }
    }
}

fn ascending(n: u64) -> Vec<u64> {
    (0..n).collect()
}

/// Runs one system (id 2) next to optional busy peers and returns the
/// payloads it spawned.
fn run_system<S: System + 'static>(
    threads: usize,
    rows: u32,
    busy: bool,
    body: impl Fn(&World) -> S + Send + Sync,
) -> Vec<u64> {
    with_threads(threads, || {
        let w = world(rows);
        let mut scheduler = Scheduler::new();
        scheduler.add_system(body(&w));
        if busy {
            add_busy_peers(&mut scheduler, &w);
        }
        w.ecs.run(&mut scheduler).unwrap();
        w.payloads()
    })
}

fn defer_from_par_iter(w: &World) -> impl System {
    let payload = w.payload;
    FnSystem::new(2, "defer", AccessSets::default(), move |ecs| {
        (0..3_000u64).into_par_iter().for_each(|i| {
            spin();
            ecs.defer_keyed(i, spawn(payload, i)).unwrap();
        });
        Ok(())
    })
}

#[test]
fn keyed_commands_from_a_par_iter_apply_in_key_order() {
    assert_invariant(&ascending(3_000), |threads| {
        run_system(threads, 100, false, defer_from_par_iter)
    });
}

#[test]
fn keyed_commands_from_a_par_iter_apply_in_key_order_next_to_busy_systems() {
    assert_invariant(&ascending(3_000), |threads| {
        run_system(threads, 60_000, true, defer_from_par_iter)
    });
}

#[test]
fn keyed_commands_from_tasks_inside_a_query_closure_apply_in_key_order() {
    let body = |w: &World| {
        let (query, payload) = (w.values(), w.payload);
        let issued = query.clone();
        FnSystem::from_queries(2, "defer", &[&query], move |ecs| {
            ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                if v.0 % 500 == 0 {
                    (0..40u64).into_par_iter().for_each(|i| {
                        spin();
                        let key = u64::from(v.0 / 500) * 40 + i;
                        ecs.defer_keyed(key, spawn(payload, key)).unwrap();
                    });
                }
            })
        })
    };
    assert_invariant(&ascending(40 * 40), |threads| {
        run_system(threads, 20_000, false, body)
    });
}

#[test]
fn keyed_commands_of_concurrent_queries_apply_in_key_order() {
    let body = |w: &World| {
        let (query, payload) = (w.values(), w.payload);
        let issued = query.clone();
        FnSystem::from_queries(2, "defer", &[&query], move |ecs| {
            let arm = |offset: u64| {
                ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                    if v.0 % 100 == 0 {
                        let key = u64::from(v.0 / 100) + offset;
                        ecs.defer_keyed(key, spawn(payload, key)).unwrap();
                    }
                })
            };
            let delayed = || {
                std::thread::sleep(Duration::from_millis(1));
                arm(0)
            };
            let (a, b) = rayon::join(delayed, || arm(90));
            a.and(b)
        })
    };
    assert_invariant(&ascending(180), |threads| {
        run_system(threads, 9_000, false, body)
    });
}

#[test]
fn queries_issued_one_after_another_from_spawned_tasks_stay_ordered() {
    let body = |w: &World| {
        let (query, payload) = (w.values(), w.payload);
        let issued = query.clone();
        FnSystem::from_queries(2, "defer", &[&query], move |ecs| {
            for round in 0..6u64 {
                let mut result: ECSResult<()> = Ok(());
                rayon::join(spin, || {
                    result = ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                        if v.0 % 1_000 == 0 {
                            let value = round * 10 + u64::from(v.0 / 1_000);
                            ecs.defer(spawn(payload, value)).unwrap();
                        }
                    });
                });
                result?;
                ecs.defer(spawn(payload, round * 10 + 9))?;
            }
            Ok(())
        })
    };
    assert_invariant(&ascending(60), |threads| {
        run_system(threads, 9_000, true, body)
    });
}

#[test]
fn commands_after_concurrent_queries_come_after_both() {
    let body = |w: &World| {
        let (query, payload) = (w.values(), w.payload);
        let issued = query.clone();
        FnSystem::from_queries(2, "defer", &[&query], move |ecs| {
            let arm = |wait: u64| {
                std::thread::sleep(Duration::from_micros(wait));
                ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                    if v.0 == 0 {
                        ecs.defer(spawn(payload, 1)).unwrap();
                    }
                })
            };
            let (a, b) = rayon::join(|| arm(0), || arm(300));
            a.and(b)?;
            ecs.defer(spawn(payload, 2))
        })
    };
    assert_invariant(&[1, 1, 2], |threads| {
        run_system(threads, 9_000, false, body)
    });
}

#[test]
fn keyed_commands_follow_the_systems_unkeyed_ones_and_keep_program_order_within_a_key() {
    let body = |w: &World| {
        let (query, payload) = (w.values(), w.payload);
        let issued = query.clone();
        FnSystem::from_queries(2, "defer", &[&query], move |ecs| {
            ecs.defer_keyed(1, spawn(payload, 30))?;
            ecs.defer_keyed(0, spawn(payload, 20))?;
            ecs.defer(spawn(payload, 10))?;
            ecs.defer_keyed(1, spawn(payload, 31))?;
            ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                if v.0 % 4_000 == 0 {
                    let rank = u64::from(v.0 / 4_000);
                    ecs.defer_keyed(1, spawn(payload, 32 + rank)).unwrap();
                }
            })?;
            ecs.defer_keyed(1, spawn(payload, 35))?;
            ecs.defer(spawn(payload, 11))
        })
    };
    assert_invariant(&[10, 11, 20, 30, 31, 32, 33, 34, 35], |threads| {
        run_system(threads, 9_000, false, body)
    });
}

#[test]
fn keyed_commands_are_grouped_by_system() {
    let run = |threads| {
        with_threads(threads, || {
            let w = world(10);
            let payload = w.payload;
            let mut scheduler = Scheduler::new();
            for id in 1..4u16 {
                scheduler.add_system(FnSystem::new(id, "s", AccessSets::default(), move |ecs| {
                    let base = u64::from(id - 1) * 1_001;
                    (0..1_000u64).into_par_iter().for_each(|i| {
                        spin();
                        ecs.defer_keyed(i, spawn(payload, base + 1 + i)).unwrap();
                    });
                    ecs.defer(spawn(payload, base))
                }));
            }
            w.ecs.run(&mut scheduler).unwrap();
            w.payloads()
        })
    };
    assert_invariant(&ascending(3 * 1_001), run);
}

/// Two worlds running systems with the same ids in one pool execute each
/// other's tasks.
#[test]
fn worlds_sharing_a_pool_do_not_disturb_each_others_order() {
    fn one_world() -> Vec<u64> {
        let w = world(9_000);
        let (query, payload) = (w.values(), w.payload);
        let issued = query.clone();
        let mut scheduler = Scheduler::new();
        scheduler.add_system(FnSystem::from_queries(2, "s", &[&query], move |ecs| {
            for round in 0..4u64 {
                let mut result: ECSResult<()> = Ok(());
                rayon::join(spin, || {
                    result = ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                        if v.0 % 1_000 == 0 {
                            let value = round * 9 + u64::from(v.0 / 1_000);
                            ecs.defer(spawn(payload, value)).unwrap();
                            rayon::join(spin, spin);
                        }
                    });
                });
                result?;
            }
            (0..200u64).into_par_iter().for_each(|i| {
                spin();
                ecs.defer_keyed(i, spawn(payload, 36 + i)).unwrap();
            });
            Ok(())
        }));
        w.ecs.run(&mut scheduler).unwrap();
        w.payloads()
    }
    let expected: Vec<u64> = (0..6).flat_map(|_| ascending(236)).collect();
    assert_invariant(&expected, |threads| {
        with_threads(threads, || {
            let worlds: Vec<_> = (0..6).into_par_iter().map(|_| one_world()).collect();
            worlds.concat()
        })
    });
}

/// Runs a failing system whose tasks are stolen by threads inside another
/// world's systems, and returns the payloads that are left.
fn survivors(threads: usize, panics: bool) -> Vec<u64> {
    with_threads(threads, || {
        let w = world(100);
        let payload = w.payload;
        w.ecs.world_ref().defer(spawn(payload, 1)).unwrap();

        let mut failing = Scheduler::new();
        failing.add_system(FnSystem::new(
            1,
            "failing",
            AccessSets::default(),
            move |ecs| {
                (0..400u64).into_par_iter().for_each(|i| {
                    spin();
                    ecs.defer(spawn(payload, 1_000 + i)).unwrap();
                    ecs.defer_keyed(i, spawn(payload, 2_000 + i)).unwrap();
                });
                if panics {
                    std::panic::resume_unwind(Box::new("system failed"));
                }
                Err(ExecutionError::InternalExecutionError.into())
            },
        ));
        failing.add_system(FnSystem::new(
            2,
            "peer",
            AccessSets::default(),
            move |ecs| ecs.defer(spawn(payload, 3_000)),
        ));

        // Its systems are not part of the failing stage, so commands filed
        // under their ids would survive the discard.
        let other = world(60_000);
        let mut busy = Scheduler::new();
        add_busy_peers(&mut busy, &other);

        rayon::join(
            || {
                let run = std::panic::AssertUnwindSafe(|| w.ecs.run(&mut failing));
                match std::panic::catch_unwind(run) {
                    Ok(result) => assert!(!panics && result.is_err()),
                    Err(_) => assert!(panics),
                }
            },
            || other.ecs.run(&mut busy).unwrap(),
        );
        w.ecs.apply_deferred_commands().unwrap();
        w.payloads()
    })
}

#[test]
fn a_failing_stage_discards_exactly_its_systems_commands_when_tasks_are_stolen() {
    assert_invariant(&[1], |threads| survivors(threads, false));
}

#[test]
fn a_panicking_system_discards_exactly_its_stages_commands() {
    assert_invariant(&[1], |threads| survivors(threads, true));
}

#[test]
fn a_schedule_runs_normally_after_a_system_panicked() {
    with_threads(4, || {
        let w = world(100);
        let payload = w.payload;
        let fail = Arc::new(AtomicBool::new(true));
        let failing = fail.clone();
        let mut scheduler = Scheduler::new();
        scheduler.add_system(FnSystem::new(1, "s", AccessSets::default(), move |ecs| {
            ecs.defer(spawn(payload, 7))?;
            if failing.load(Ordering::SeqCst) {
                std::panic::resume_unwind(Box::new("system failed"));
            }
            Ok(())
        }));
        let run = std::panic::AssertUnwindSafe(|| w.ecs.run(&mut scheduler));
        let panic = std::panic::catch_unwind(run).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"system failed"));

        fail.store(false, Ordering::SeqCst);
        w.ecs.run(&mut scheduler).unwrap();
        assert_eq!(w.payloads(), [7]);
    });
}

#[cfg(feature = "messaging")]
mod messages {
    use super::*;
    use std::sync::Mutex;
    use syren::advanced::ChannelAllocator;
    use syren::messaging::{
        BruteForceMessage, Capacity, Message, MessageBufferSet, MessageHandle, MessageRegistry,
    };
    use syren::BoundaryID;

    #[derive(Clone, Copy)]
    struct Note(u64);
    impl Message for Note {}
    impl BruteForceMessage for Note {}

    /// Runs `emit` as a system next to optional busy peers and returns the
    /// notes in delivery order.
    fn delivered(
        threads: usize,
        busy: bool,
        emit: impl Fn(&MessageBufferSet, MessageHandle<Note>) + Send + Sync + Copy + 'static,
    ) -> Vec<u64> {
        with_threads(threads, || {
            let w = world(60_000);
            let mut allocator = ChannelAllocator::new();
            let mut registry = MessageRegistry::new();
            let note: MessageHandle<Note> = registry
                .register_brute_force(&mut allocator, Capacity::unbounded(16))
                .unwrap();
            registry.freeze();
            let set = MessageBufferSet::new(Arc::new(registry)).unwrap();
            let boundary: BoundaryID = w.ecs.register_boundary(set).unwrap();

            let mut scheduler = Scheduler::new();
            for id in [1, 2] {
                scheduler.add_system(
                    FnSystem::new(id, "emit", AccessSets::default(), move |ecs| {
                        if id == 2 {
                            emit(&*ecs.boundary::<MessageBufferSet>(boundary)?, note);
                        }
                        Ok(())
                    })
                    .produces(note.channel_id()),
                );
            }
            if busy {
                add_busy_peers(&mut scheduler, &w);
            }
            let out = Arc::new(Mutex::new(Vec::new()));
            let sink = out.clone();
            scheduler.add_system(
                FnSystem::new(20, "read", AccessSets::default(), move |ecs| {
                    let set = ecs.boundary::<MessageBufferSet>(boundary)?;
                    *sink.lock().unwrap() = set.brute_force(note)?.map(|n| n.0).collect();
                    Ok(())
                })
                .consumes(note.channel_id()),
            );
            w.ecs.run(&mut scheduler).unwrap();
            let notes = out.lock().unwrap().clone();
            notes
        })
    }

    fn emit_from_par_iter(set: &MessageBufferSet, note: MessageHandle<Note>) {
        (0..3_000u64).into_par_iter().for_each(|i| {
            spin();
            if i % 2 == 0 {
                set.emit_keyed(note, i, Note(i)).unwrap();
            } else {
                set.emitter(note).unwrap().emit_keyed(i, Note(i));
            }
        });
    }

    #[test]
    fn keyed_messages_from_a_par_iter_are_delivered_in_key_order() {
        assert_invariant(&ascending(3_000), |threads| {
            delivered(threads, false, emit_from_par_iter)
        });
    }

    #[test]
    fn keyed_messages_from_a_par_iter_are_delivered_in_key_order_next_to_busy_systems() {
        assert_invariant(&ascending(3_000), |threads| {
            delivered(threads, true, emit_from_par_iter)
        });
    }

    #[test]
    fn keyed_messages_follow_the_unkeyed_ones_and_keep_program_order_within_a_key() {
        let emit = |set: &MessageBufferSet, note: MessageHandle<Note>| {
            let emitter = set.emitter(note).unwrap();
            emitter.emit_keyed(1, Note(4));
            set.emit_keyed(note, 0, Note(3)).unwrap();
            emitter.emit(Note(1));
            set.emit_keyed(note, 1, Note(5)).unwrap();
            set.emit(note, Note(2)).unwrap();
            emitter.emit_keyed(1, Note(6));
        };
        assert_eq!(delivered(4, false, emit), [1, 2, 3, 4, 5, 6]);
    }

    /// Emits keyed messages from a query closure, with tasks spawned in it.
    #[test]
    fn keyed_messages_from_tasks_inside_a_query_closure_are_delivered_in_key_order() {
        let run = |threads| {
            with_threads(threads, || {
                let w = world(20_000);
                let mut allocator = ChannelAllocator::new();
                let mut registry = MessageRegistry::new();
                let note: MessageHandle<Note> = registry
                    .register_brute_force(&mut allocator, Capacity::unbounded(16))
                    .unwrap();
                registry.freeze();
                let set = MessageBufferSet::new(Arc::new(registry)).unwrap();
                let boundary: BoundaryID = w.ecs.register_boundary(set).unwrap();
                let query = w.values();
                let issued = query.clone();
                let mut scheduler = Scheduler::new();
                scheduler.add_system(
                    FnSystem::from_queries(1, "emit", &[&query], move |ecs| {
                        let set = ecs.boundary::<MessageBufferSet>(boundary)?;
                        let set = &*set;
                        ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                            if v.0 % 500 == 0 {
                                (0..40u64).into_par_iter().for_each(|i| {
                                    spin();
                                    let key = u64::from(v.0 / 500) * 40 + i;
                                    set.emit_keyed(note, key, Note(key)).unwrap();
                                });
                            }
                        })
                    })
                    .produces(note.channel_id()),
                );
                let out = Arc::new(Mutex::new(Vec::new()));
                let sink = out.clone();
                scheduler.add_system(
                    FnSystem::new(2, "read", AccessSets::default(), move |ecs| {
                        let set = ecs.boundary::<MessageBufferSet>(boundary)?;
                        *sink.lock().unwrap() = set.brute_force(note)?.map(|n| n.0).collect();
                        Ok(())
                    })
                    .consumes(note.channel_id()),
                );
                w.ecs.run(&mut scheduler).unwrap();
                let notes = out.lock().unwrap().clone();
                notes
            })
        };
        assert_invariant(&ascending(40 * 40), run);
    }
}
