//! A failing stage's commands are discarded even while a thread outside the
//! scheduler reads the world, and nothing else is discarded with them.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, RwLock};

use syren::{
    advanced::EntityShards, AccessSets, BatchColumn, BuiltQuery, Bundle, Command, ComponentID,
    ComponentRegistry, ECSManager, ECSReference, ECSResult, ExecutionError, FnSystem, Read,
    Scheduler, Signature, SpawnBatch, SystemID,
};

#[derive(Clone, Copy)]
struct Value(u32);

/// A component that counts its live values and can run code when dropped.
struct Payload {
    value: u64,
    live: Arc<AtomicUsize>,
    on_drop: Option<Box<dyn Fn() + Send + Sync>>,
}

impl Drop for Payload {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
        if let Some(on_drop) = &self.on_drop {
            on_drop();
        }
    }
}

const ROWS: u32 = 20_000;
/// Every `STEP`-th row defers a command, so that several blocks do.
const STEP: u32 = 100;
const PER_QUERY: usize = (ROWS / STEP) as usize;

struct World {
    ecs: Arc<ECSManager>,
    payload: ComponentID,
    live: Arc<AtomicUsize>,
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
    let ecs = ECSManager::with_registry(EntityShards::new(4).unwrap(), registry);
    let mut signature = Signature::default();
    signature.set(value);
    ecs.world_ref()
        .defer(Command::SpawnBatchTagged {
            batch: SpawnBatch {
                count: ROWS as usize,
                signature,
                columns: vec![BatchColumn {
                    component_id: value,
                    values: Box::new((0..ROWS).map(Value).collect::<Vec<_>>()),
                    len: ROWS as usize,
                }],
            },
            template_id: syren::AgentTemplateId(0),
        })
        .unwrap();
    ecs.apply_deferred_commands().unwrap();
    World {
        ecs: Arc::new(ecs),
        payload,
        live: Arc::new(AtomicUsize::new(0)),
    }
}

impl World {
    fn spawner(&self) -> Spawner {
        Spawner {
            payload: self.payload,
            live: self.live.clone(),
        }
    }

    fn values(&self) -> BuiltQuery {
        let query = self.ecs.world_ref().query().unwrap();
        query.read::<Value>().unwrap().build().unwrap()
    }

    /// Payloads in ascending order.
    fn payloads(&self) -> Vec<u64> {
        let world = self.ecs.world_ref();
        let query = world.query().unwrap();
        let query = query.read::<Payload>().unwrap().build().unwrap();
        let mut payloads = world
            .reduce_read::<Payload, Vec<u64>>(
                query,
                Vec::new,
                |out, p| out.push(p.value),
                |out, more| out.extend(more),
            )
            .unwrap();
        payloads.sort_unstable();
        payloads
    }

    /// Adds a system that defers `value` from its body, and from a query if
    /// `from_query` is set, and then fails as long as `failure` says so.
    fn add_system(
        &self,
        scheduler: &mut Scheduler,
        id: SystemID,
        value: u64,
        from_query: bool,
        failure: &Failure,
    ) {
        let (spawner, failure) = (self.spawner(), failure.clone());
        let query = self.values();
        let issued = query.clone();
        scheduler.add_system(FnSystem::from_queries(id, "s", &[&query], move |ecs| {
            ecs.defer(spawner.spawn(value))?;
            if from_query {
                spawner.spawn_from_query(ecs, &issued, value)?;
            }
            failure.maybe_fail()
        }));
    }

    /// Runs `f` while another thread is inside a query on this world. That
    /// thread defers `deferred` from inside its query.
    fn while_read_outside<R>(&self, deferred: &[u64], f: impl FnOnce() -> R) -> R {
        let (reading, done) = (Barrier::new(2), Barrier::new(2));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let first = AtomicBool::new(true);
                let world = self.ecs.world_ref();
                with_threads(1, || {
                    world.for_each::<(Read<Value>,), _>(self.values(), |_| {
                        if first.swap(false, Ordering::SeqCst) {
                            for &value in deferred {
                                world.defer(self.spawner().spawn(value)).unwrap();
                            }
                            reading.wait();
                            done.wait();
                        }
                    })
                })
                .unwrap();
            });
            reading.wait();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            done.wait();
            result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    }
}

struct Spawner {
    payload: ComponentID,
    live: Arc<AtomicUsize>,
}

impl Spawner {
    fn spawn(&self, value: u64) -> Command {
        self.spawn_with(value, None)
    }

    fn spawn_with(&self, value: u64, on_drop: Option<Box<dyn Fn() + Send + Sync>>) -> Command {
        self.live.fetch_add(1, Ordering::SeqCst);
        let mut bundle = Bundle::new();
        bundle.insert(
            self.payload,
            Payload {
                value,
                live: self.live.clone(),
                on_drop,
            },
        );
        Command::Spawn { bundle }
    }

    /// Defers `PER_QUERY` commands from inside a query.
    fn spawn_from_query(
        &self,
        ecs: ECSReference<'_>,
        query: &BuiltQuery,
        value: u64,
    ) -> ECSResult<()> {
        ecs.for_each::<(Read<Value>,), _>(query.clone(), |(v,)| {
            if v.0 % STEP == 0 {
                ecs.defer(self.spawn(value)).unwrap();
            }
        })
    }
}

/// Whether and how a system fails.
#[derive(Clone)]
struct Failure {
    active: Arc<AtomicBool>,
    panics: bool,
}

impl Failure {
    fn new(panics: bool) -> Self {
        Self {
            active: Arc::new(AtomicBool::new(true)),
            panics,
        }
    }

    fn never() -> Self {
        let failure = Self::new(false);
        failure.stop();
        failure
    }

    fn stop(&self) {
        self.active.store(false, Ordering::SeqCst);
    }

    fn maybe_fail(&self) -> ECSResult<()> {
        match (self.active.load(Ordering::SeqCst), self.panics) {
            (false, _) => Ok(()),
            (true, false) => Err(ExecutionError::InternalExecutionError.into()),
            (true, true) => std::panic::resume_unwind(Box::new("system failed")),
        }
    }
}

/// Runs `scheduler` and checks that it fails, by error or panic.
fn run_failing(w: &World, scheduler: &mut Scheduler) {
    let run = std::panic::AssertUnwindSafe(|| scheduler.run(w.ecs.world_ref()));
    if let Ok(result) = std::panic::catch_unwind(run) {
        result.unwrap_err();
    }
}

fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

fn check_rerun_after_failure(panics: bool) {
    with_threads(4, || {
        let w = world();
        let failure = Failure::new(panics);
        let mut scheduler = Scheduler::new();
        w.add_system(&mut scheduler, 1, 10, true, &failure);
        w.add_system(&mut scheduler, 2, 20, true, &Failure::never());
        w.ecs.world_ref().defer(w.spawner().spawn(1)).unwrap();

        w.while_read_outside(&[2, 3], || run_failing(&w, &mut scheduler));
        w.ecs.world_ref().defer(w.spawner().spawn(4)).unwrap();
        failure.stop();
        w.ecs.run(&mut scheduler).unwrap();

        let mut expected = vec![1, 2, 3, 4];
        expected.extend([10; PER_QUERY + 1]);
        expected.extend([20; PER_QUERY + 1]);
        assert_eq!(w.payloads(), expected);
        assert_eq!(w.live.load(Ordering::SeqCst), expected.len());
    });
}

#[test]
fn an_error_under_an_outside_reader_leaves_nothing_for_the_next_run() {
    check_rerun_after_failure(false);
}

#[test]
fn a_panic_under_an_outside_reader_leaves_nothing_for_the_next_run() {
    check_rerun_after_failure(true);
}

fn check_repeated_failures(panics: bool) {
    const THREADS: usize = 4;
    with_threads(THREADS, || {
        let w = world();
        let failure = Failure::new(panics);
        let mut scheduler = Scheduler::new();
        w.add_system(&mut scheduler, 1, 10, true, &failure);

        w.while_read_outside(&[2], || {
            for _ in 0..100 {
                run_failing(&w, &mut scheduler);
                // A thread's discarded commands wait at most for its next one,
                // so each thread holds no more than one run's commands.
                let queued = w.live.load(Ordering::SeqCst);
                assert!(queued <= 1 + THREADS * PER_QUERY, "{queued} commands");
            }
        });
        for _ in 0..20 {
            run_failing(&w, &mut scheduler);
            assert_eq!(w.live.load(Ordering::SeqCst), 1);
        }
        failure.stop();
        w.ecs.run(&mut scheduler).unwrap();

        let mut expected = vec![2];
        expected.extend([10; PER_QUERY + 1]);
        assert_eq!(w.payloads(), expected);
    });
}

#[test]
fn repeated_errors_do_not_accumulate_commands() {
    check_repeated_failures(false);
}

#[test]
fn repeated_panics_do_not_accumulate_commands() {
    check_repeated_failures(true);
}

/// A stage of one world fails while a stage of another world with the same
/// system ids runs on the same pool.
#[test]
fn failing_leaves_the_same_system_ids_of_another_world_alone() {
    with_threads(4, || {
        for panics in [false, true] {
            let (failing, healthy) = (world(), world());
            let failure = Failure::new(panics);
            let (mut a, mut b) = (Scheduler::new(), Scheduler::new());
            for id in [1, 2] {
                failing.add_system(&mut a, id, 10, true, &failure);
                healthy.add_system(&mut b, id, 20, true, &Failure::never());
            }
            for repetition in 1..=10 {
                failing.while_read_outside(&[], || {
                    rayon::join(
                        || run_failing(&failing, &mut a),
                        || healthy.ecs.run(&mut b).unwrap(),
                    )
                });
                failing.ecs.apply_deferred_commands().unwrap();
                assert_eq!(failing.payloads(), []);
                let expected = vec![20; 2 * (PER_QUERY + 1) * repetition];
                assert_eq!(healthy.payloads(), expected);
            }
        }
    });
}

/// A command deferred through another world's handle belongs to no system of
/// that world, so it outlives the failure of the system that issued it.
#[test]
fn commands_for_another_world_outlive_the_system_that_issued_them() {
    let (failing, other) = (world(), world());
    let (other_ecs, spawner) = (other.ecs.clone(), other.spawner());
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(1, "s", AccessSets::default(), move |_| {
        other_ecs.world_ref().defer(spawner.spawn(5))?;
        Err(ExecutionError::InternalExecutionError.into())
    }));
    run_failing(&failing, &mut scheduler);
    let mut same_id = Scheduler::new();
    other.add_system(&mut same_id, 1, 10, false, &Failure::new(false));
    run_failing(&other, &mut same_id);
    other.ecs.apply_deferred_commands().unwrap();
    assert_eq!(other.payloads(), [5]);
}

/// Only the failing run is discarded, not what the same systems deferred in an
/// earlier run that has not been applied yet.
#[test]
fn an_earlier_run_of_the_same_systems_keeps_its_commands() {
    with_threads(4, || {
        let w = world();
        let failure = Failure::new(false);
        failure.stop();
        let mut scheduler = Scheduler::new();
        w.add_system(&mut scheduler, 1, 10, true, &failure);

        w.while_read_outside(&[], || {
            // The systems succeed, but the drain at the end cannot run.
            scheduler.run(w.ecs.world_ref()).unwrap_err();
            failure.active.store(true, Ordering::SeqCst);
            run_failing(&w, &mut scheduler);
        });
        run_failing(&w, &mut scheduler);
        w.ecs.apply_deferred_commands().unwrap();
        assert_eq!(w.payloads(), [10; PER_QUERY + 1]);
    });
}

/// Commands a system issues through a captured manager, rather than the handle
/// it received, are discarded with it.
#[test]
fn commands_issued_through_the_manager_are_discarded_with_the_system() {
    let w = world();
    let (ecs, spawner, values) = (Arc::downgrade(&w.ecs), w.spawner(), w.values());
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(1, "s", AccessSets::default(), move |_| {
        let ecs = ecs.upgrade().unwrap();
        ecs.world_ref().defer(spawner.spawn(10))?;
        spawner.spawn_from_query(ecs.world_ref(), &values, 10)?;
        Err(ExecutionError::InternalExecutionError.into())
    }));
    w.while_read_outside(&[2], || run_failing(&w, &mut scheduler));
    w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(w.payloads(), [2]);
}

/// What a failed drain could not apply stays queued through a later failure of
/// the same system.
#[test]
fn leftovers_of_a_failed_drain_outlive_a_later_failure() {
    let w = world();
    let spawner = w.spawner();
    let runs = AtomicUsize::new(0);
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(1, "s", AccessSets::default(), move |ecs| {
        if runs.fetch_add(1, Ordering::SeqCst) > 0 {
            ecs.defer(spawner.spawn(11))?;
            return Err(ExecutionError::InternalExecutionError.into());
        }
        // An unregistered component makes the drain fail here.
        let mut invalid = Bundle::new();
        invalid.insert(60, Value(0));
        ecs.defer(Command::Spawn { bundle: invalid })?;
        ecs.defer(spawner.spawn(10))
    }));
    w.ecs.run(&mut scheduler).unwrap_err();
    w.while_read_outside(&[], || run_failing(&w, &mut scheduler));
    w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(w.payloads(), [10]);
}

/// Discarded payloads can use the world while they are dropped.
#[test]
fn discarded_payloads_are_dropped_outside_locks() {
    for read_outside in [false, true] {
        let w = world();
        let weak = Arc::downgrade(&w.ecs);
        let (spawner, query) = (Arc::new(w.spawner()), w.values());
        let issued = query.clone();
        let exclusive_drops = Arc::new(AtomicUsize::new(0));
        let drops = exclusive_drops.clone();
        let mut scheduler = Scheduler::new();
        scheduler.add_system(FnSystem::from_queries(1, "s", &[&query], move |ecs| {
            let noisy = || {
                let (weak, drops, spawner) = (weak.clone(), drops.clone(), spawner.clone());
                spawner.clone().spawn_with(
                    10,
                    Some(Box::new(move || {
                        let Some(ecs) = weak.upgrade() else { return };
                        let world = ecs.world_ref();
                        world.defer(spawner.spawn(2)).unwrap();
                        if world.with_exclusive(|_| Ok(())).is_ok() {
                            drops.fetch_add(1, Ordering::SeqCst);
                        }
                    })),
                )
            };
            ecs.defer(noisy())?;
            ecs.for_each::<(Read<Value>,), _>(issued.clone(), |(v,)| {
                if v.0 == 0 {
                    ecs.defer(noisy()).unwrap();
                }
            })?;
            Err(ExecutionError::InternalExecutionError.into())
        }));
        if read_outside {
            w.while_read_outside(&[], || run_failing(&w, &mut scheduler));
            assert_eq!(exclusive_drops.load(Ordering::SeqCst), 0);
            // Drops the payload that was still in a thread's buffer.
            w.ecs.apply_deferred_commands().unwrap();
            assert_eq!(exclusive_drops.load(Ordering::SeqCst), 1);
        } else {
            run_failing(&w, &mut scheduler);
            assert_eq!(exclusive_drops.load(Ordering::SeqCst), 2);
        }
        w.ecs.apply_deferred_commands().unwrap();
        assert_eq!(w.payloads(), [2, 2]);
    }
}
