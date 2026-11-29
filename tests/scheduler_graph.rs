use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use syren::{
    advanced::{ChannelAllocator, EntityShards},
    AccessSets, ActivationOrder, BoundaryContext, BoundaryResource, Bundle, ChannelID, Command,
    ComponentRegistry, Count, ECSError, ECSManager, ECSReference, ECSResult, ExecutionError,
    FnSystem, QueryBuilder, Scheduler, System, SystemID, CHUNK_CAP,
};

fn empty_world() -> ECSManager {
    let shards = EntityShards::new(2).expect("shards");
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    registry.write().unwrap().freeze();
    ECSManager::with_registry(shards, registry)
}

struct LogSystem {
    id: SystemID,
    access: AccessSets,
    log: Arc<Mutex<Vec<SystemID>>>,
}

impl LogSystem {
    fn new(id: SystemID, access: AccessSets, log: Arc<Mutex<Vec<SystemID>>>) -> Self {
        Self { id, access, log }
    }
}

impl System for LogSystem {
    fn id(&self) -> SystemID {
        self.id
    }
    fn access(&self) -> &AccessSets {
        &self.access
    }

    fn run(&self, _world: ECSReference<'_>) -> ECSResult<()> {
        self.log.lock().unwrap().push(self.id);
        Ok(())
    }
}

struct RecordingBoundary {
    channels: Vec<ChannelID>,
    log: Arc<Mutex<Vec<Vec<ChannelID>>>>,
}

impl RecordingBoundary {
    fn new(channels: Vec<ChannelID>, log: Arc<Mutex<Vec<Vec<ChannelID>>>>) -> Self {
        Self { channels, log }
    }
}

impl BoundaryResource for RecordingBoundary {
    fn name(&self) -> &str {
        "RecordingBoundary"
    }
    fn channels(&self) -> &[ChannelID] {
        &self.channels
    }
    fn begin_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        Ok(())
    }
    fn end_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        Ok(())
    }

    fn finalise(
        &mut self,
        _ctx: &mut BoundaryContext<'_>,
        channels: &[ChannelID],
    ) -> ECSResult<()> {
        self.log.lock().unwrap().push(channels.to_vec());
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

const BOUNDARY_EVENT: SystemID = 999;

struct EventBoundary {
    channels: Vec<ChannelID>,
    log: Arc<Mutex<Vec<SystemID>>>,
}

impl EventBoundary {
    fn new(channels: Vec<ChannelID>, log: Arc<Mutex<Vec<SystemID>>>) -> Self {
        Self { channels, log }
    }
}

impl BoundaryResource for EventBoundary {
    fn name(&self) -> &str {
        "EventBoundary"
    }
    fn channels(&self) -> &[ChannelID] {
        &self.channels
    }
    fn begin_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        Ok(())
    }
    fn end_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        Ok(())
    }

    fn finalise(
        &mut self,
        _ctx: &mut BoundaryContext<'_>,
        _channels: &[ChannelID],
    ) -> ECSResult<()> {
        self.log.lock().unwrap().push(BOUNDARY_EVENT);
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[test]
fn channel_producer_runs_before_lower_id_consumer() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut alloc = ChannelAllocator::new();
    let channel = alloc.alloc().unwrap();

    let mut consumer_access = AccessSets::default();
    consumer_access.consumes.insert(channel);
    let mut producer_access = AccessSets::default();
    producer_access.produces.insert(channel);

    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, consumer_access, Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(10, producer_access, Arc::clone(&log)));

    world.run(&mut scheduler).unwrap();

    assert_eq!(*log.lock().unwrap(), vec![10, 1]);
}

#[test]
fn channel_dependency_overrides_component_conflict_id_tiebreak() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut alloc = ChannelAllocator::new();
    let channel = alloc.alloc().unwrap();

    let mut consumer_access = AccessSets::default();
    consumer_access.consumes.insert(channel);
    consumer_access.read.set(0);

    let mut producer_access = AccessSets::default();
    producer_access.produces.insert(channel);
    producer_access.write.set(0);

    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, consumer_access, Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(10, producer_access, Arc::clone(&log)));

    world.run(&mut scheduler).unwrap();

    assert_eq!(*log.lock().unwrap(), vec![10, 1]);
}

#[test]
fn channel_dependency_cycle_is_rejected() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut alloc = ChannelAllocator::new();
    let a = alloc.alloc().unwrap();
    let b = alloc.alloc().unwrap();

    let mut access_a = AccessSets::default();
    access_a.produces.insert(a);
    access_a.consumes.insert(b);
    let mut access_b = AccessSets::default();
    access_b.produces.insert(b);
    access_b.consumes.insert(a);

    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, access_a, Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(2, access_b, log));

    let err = world.run(&mut scheduler).unwrap_err();
    assert!(matches!(
        err,
        ECSError::Execute(ExecutionError::SchedulerCycle)
    ));
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Marker(u8);

struct SpawnMarkerSystem {
    component_id: syren::ComponentID,
    access: AccessSets,
}

impl System for SpawnMarkerSystem {
    fn id(&self) -> SystemID {
        10
    }
    fn access(&self) -> &AccessSets {
        &self.access
    }

    fn run(&self, world: ECSReference<'_>) -> ECSResult<()> {
        let mut bundle = Bundle::new();
        bundle.insert(self.component_id, Marker(1));
        world.defer(Command::Spawn { bundle })
    }
}

struct CountMarkerSystem {
    access: AccessSets,
    observed: Arc<AtomicU64>,
}

impl System for CountMarkerSystem {
    fn id(&self) -> SystemID {
        1
    }
    fn access(&self) -> &AccessSets {
        &self.access
    }

    fn run(&self, world: ECSReference<'_>) -> ECSResult<()> {
        let query = world.query()?.read::<Marker>()?.build()?;
        let count = world.reduce_read::<Marker, Count>(
            query,
            Count::default,
            |acc, _| acc.0 += 1,
            |a, b| a.0 += b.0,
        )?;
        self.observed.store(count.0, Ordering::Release);
        Ok(())
    }
}

#[test]
fn explicit_ordering_applies_deferred_commands_before_dependent() {
    let shards = EntityShards::new(2).unwrap();
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let marker_id = {
        let mut reg = registry.write().unwrap();
        let id = reg.register::<Marker>().unwrap();
        reg.freeze();
        id
    };
    let world = ECSManager::with_registry(shards, registry);
    let observed = Arc::new(AtomicU64::new(0));

    let mut consumer_access = AccessSets::default();
    consumer_access.read.set(marker_id);

    let mut scheduler = Scheduler::new();
    scheduler.add_system(CountMarkerSystem {
        access: consumer_access,
        observed: Arc::clone(&observed),
    });
    scheduler.add_system(SpawnMarkerSystem {
        component_id: marker_id,
        access: AccessSets::default(),
    });
    scheduler.add_ordering(1, 10);

    world.run(&mut scheduler).unwrap();

    assert_eq!(observed.load(Ordering::Acquire), 1);
}

#[derive(Clone, Copy)]
struct Visit(u32);

struct FirstVisitErrorSystem {
    access: AccessSets,
}

impl System for FirstVisitErrorSystem {
    fn id(&self) -> SystemID {
        77
    }

    fn access(&self) -> &AccessSets {
        &self.access
    }

    fn run(&self, world: ECSReference<'_>) -> ECSResult<()> {
        let query = world.query()?.read::<Visit>()?.build()?;
        world.for_each_r1_fallible::<Visit>(query, |visit| {
            Err(ECSError::Execute(ExecutionError::UnknownSystemId {
                system_id: visit.0 as SystemID,
            }))
        })
    }
}

fn world_with_visits(n: usize) -> (ECSManager, syren::ComponentID) {
    let shards = EntityShards::new(2).unwrap();
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let visit_id = {
        let mut reg = registry.write().unwrap();
        let id = reg.register::<Visit>().unwrap();
        reg.freeze();
        id
    };
    let world = ECSManager::with_registry(shards, registry);
    let ecs = world.world_ref();
    for i in 0..n {
        let mut bundle = Bundle::new();
        bundle.insert(visit_id, Visit(i as u32));
        ecs.defer(Command::Spawn { bundle }).unwrap();
    }
    world.apply_deferred_commands().unwrap();
    (world, visit_id)
}

fn first_visit_error(order: ActivationOrder, seed: u64, n: usize) -> u32 {
    let (world, visit_id) = world_with_visits(n);
    let mut access = AccessSets::default();
    access.read.set(visit_id);
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FirstVisitErrorSystem { access });
    scheduler.set_seed(seed);
    scheduler.set_activation_order(77, order);

    let err = world.run(&mut scheduler).unwrap_err();
    match err {
        ECSError::Execute(ExecutionError::UnknownSystemId { system_id }) => system_id as u32,
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn activation_order_is_deterministic_for_fixed_seed_and_changes_with_seed() {
    let n = 64;
    let a = first_visit_error(ActivationOrder::ShuffleFull, 7, n);
    let b = first_visit_error(ActivationOrder::ShuffleFull, 7, n);
    let c = first_visit_error(ActivationOrder::ShuffleFull, 8, n);

    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn sequential_and_shuffled_activation_visit_different_first_work() {
    let sequential = first_visit_error(ActivationOrder::Sequential, 0, CHUNK_CAP + 1);
    let shuffled_rows = first_visit_error(ActivationOrder::ShuffleFull, 7, 64);

    assert_eq!(sequential, 0);
    // With two chunks, a given seed keeps the identity order half the time.
    assert!((1..32).any(|seed| {
        first_visit_error(ActivationOrder::ShuffleChunks, seed, CHUNK_CAP + 1) != sequential
    }));
    assert_ne!(shuffled_rows, sequential);
}

#[test]
fn component_conflicts_serialize_by_system_id_without_boundary() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut access = AccessSets::default();
    access.write.set(0);

    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(2, access.clone(), Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(1, access, Arc::clone(&log)));

    world.run(&mut scheduler).unwrap();

    assert_eq!(*log.lock().unwrap(), vec![1, 2]);

    let plan = scheduler.plan();
    assert_eq!(plan.iter().filter(|stage| !stage.is_boundary()).count(), 2);
    assert!(!plan[0].is_boundary());
    assert!(!plan[1].is_boundary());
}

#[test]
fn non_conflicting_cpu_systems_share_a_stage() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, AccessSets::default(), Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(2, AccessSets::default(), log));

    scheduler.rebuild();

    let non_boundary: Vec<_> = scheduler
        .plan()
        .iter()
        .filter(|stage| !stage.is_boundary())
        .collect();
    assert_eq!(non_boundary.len(), 1);
    assert_eq!(non_boundary[0].system_indices().len(), 2);
}

#[test]
fn channel_finalises_once_after_last_producer_before_consumer() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let boundary_log = Arc::new(Mutex::new(Vec::new()));
    let mut alloc = ChannelAllocator::new();
    let channel = alloc.alloc().unwrap();

    world
        .register_boundary(RecordingBoundary::new(
            vec![channel],
            Arc::clone(&boundary_log),
        ))
        .unwrap();

    let mut producer_access = AccessSets::default();
    producer_access.produces.insert(channel);
    let mut consumer_access = AccessSets::default();
    consumer_access.consumes.insert(channel);

    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(2, producer_access.clone(), Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(3, producer_access, Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(10, consumer_access, log));

    world.run(&mut scheduler).unwrap();

    let boundary_log = boundary_log.lock().unwrap();
    assert_eq!(boundary_log.len(), 1);
    assert_eq!(boundary_log[0], vec![channel]);
}

#[test]
fn unconsumed_channel_finalises_at_trailing_boundary() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut alloc = ChannelAllocator::new();
    let channel = alloc.alloc().unwrap();

    world
        .register_boundary(EventBoundary::new(vec![channel], Arc::clone(&log)))
        .unwrap();

    let mut producer_access = AccessSets::default();
    producer_access.produces.insert(channel);

    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, producer_access, Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(2, AccessSets::default(), Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(3, AccessSets::default(), Arc::clone(&log)));
    scheduler.add_ordering(3, 2);

    world.run(&mut scheduler).unwrap();

    let events = log.lock().unwrap();
    let boundary_pos = events
        .iter()
        .position(|id| *id == BOUNDARY_EVENT)
        .expect("channel finalise event");
    let dependent_pos = events
        .iter()
        .position(|id| *id == 3)
        .expect("dependent system event");

    assert!(
        dependent_pos < boundary_pos,
        "unconsumed channels should finalise at the trailing boundary"
    );
    assert_eq!(events.iter().filter(|id| **id == BOUNDARY_EVENT).count(), 1);
}

#[test]
fn duplicate_system_id_is_rejected() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, AccessSets::default(), Arc::clone(&log)));
    scheduler.add_system(LogSystem::new(1, AccessSets::default(), log));

    let err = world.run(&mut scheduler).unwrap_err();
    assert!(matches!(
        err,
        ECSError::Execute(ExecutionError::DuplicateSystemId { system_id: 1 })
    ));
}

#[test]
fn ordering_unknown_system_id_is_rejected() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, AccessSets::default(), log));
    scheduler.add_ordering(1, 99);

    let err = world.run(&mut scheduler).unwrap_err();
    assert!(matches!(
        err,
        ECSError::Execute(ExecutionError::UnknownSystemId { system_id: 99 })
    ));
}

#[test]
fn ordering_self_dependency_is_rejected() {
    let world = empty_world();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut scheduler = Scheduler::new();
    scheduler.add_system(LogSystem::new(1, AccessSets::default(), log));
    scheduler.add_ordering(1, 1);

    let err = world.run(&mut scheduler).unwrap_err();
    assert!(matches!(
        err,
        ECSError::Execute(ExecutionError::SelfSystemOrdering { system_id: 1 })
    ));
}

// ---------------------------------------------------------------------------
// Query-derived access sets (FnSystem::from_queries)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DerivedA(#[allow(dead_code)] u32);

#[derive(Clone, Copy)]
struct DerivedB(#[allow(dead_code)] u32);

fn derived_fixture() -> (
    ECSManager,
    std::sync::Arc<RwLock<ComponentRegistry>>,
    syren::ComponentID,
) {
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let a_id = {
        let mut reg = registry.write().unwrap();
        let a = reg.register::<DerivedA>().unwrap();
        reg.register::<DerivedB>().unwrap();
        reg.freeze();
        a
    };
    let world = ECSManager::with_registry(EntityShards::new(1).unwrap(), registry.clone());
    (world, registry, a_id)
}

#[test]
fn from_queries_packs_disjoint_writes_and_splits_conflicts() {
    let (world, registry, _a_id) = derived_fixture();
    let q_write_a = QueryBuilder::with_registry(registry.clone())
        .write::<DerivedA>()
        .unwrap()
        .build()
        .unwrap();
    let q_write_b = QueryBuilder::with_registry(registry.clone())
        .write::<DerivedB>()
        .unwrap()
        .build()
        .unwrap();
    let q_read_a = QueryBuilder::with_registry(registry)
        .read::<DerivedA>()
        .unwrap()
        .build()
        .unwrap();

    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::from_queries(1, "writes_a", &[&q_write_a], |_| {
        Ok(())
    }));
    scheduler.add_system(FnSystem::from_queries(2, "writes_b", &[&q_write_b], |_| {
        Ok(())
    }));
    scheduler.add_system(FnSystem::from_queries(3, "reads_a", &[&q_read_a], |_| {
        Ok(())
    }));
    scheduler.try_rebuild().unwrap();

    let stages: Vec<Vec<usize>> = scheduler
        .plan()
        .iter()
        .filter(|stage| !stage.is_boundary())
        .map(|stage| stage.system_indices().to_vec())
        .collect();

    // Disjoint writers share the first stage; the reader of A conflicts with
    // the writer of A and lands in the second.
    assert_eq!(stages.len(), 2, "expected two CPU stages, got {stages:?}");
    assert_eq!(stages[0], vec![0, 1]);
    assert_eq!(stages[1], vec![2]);

    world.run(&mut scheduler).unwrap();
}

#[test]
fn from_queries_normalises_read_write_overlap_to_write_only() {
    let (_world, registry, a_id) = derived_fixture();
    let q_read_a = QueryBuilder::with_registry(registry.clone())
        .read::<DerivedA>()
        .unwrap()
        .build()
        .unwrap();
    let q_write_a = QueryBuilder::with_registry(registry)
        .write::<DerivedA>()
        .unwrap()
        .build()
        .unwrap();

    let system =
        FnSystem::from_queries(9, "read_then_write_a", &[&q_read_a, &q_write_a], |_| Ok(()));

    // Write-only after normalisation, and the merged set passes validation
    // (a raw union would trip the read/write self-alias check).
    assert!(system.access().write.has(a_id));
    assert!(!system.access().read.has(a_id));
    system.access().validate().unwrap();
}

#[test]
fn from_queries_channels_order_producer_before_consumer() {
    let (world, registry, _a_id) = derived_fixture();
    let mut alloc = ChannelAllocator::new();
    let channel = alloc.alloc().unwrap();

    let q_write_a = QueryBuilder::with_registry(registry.clone())
        .write::<DerivedA>()
        .unwrap()
        .build()
        .unwrap();
    let q_write_b = QueryBuilder::with_registry(registry)
        .write::<DerivedB>()
        .unwrap()
        .build()
        .unwrap();

    let log: Arc<Mutex<Vec<SystemID>>> = Arc::new(Mutex::new(Vec::new()));
    let log_producer = Arc::clone(&log);
    let log_consumer = Arc::clone(&log);

    let mut scheduler = Scheduler::new();
    // Consumer has the LOWER id; only the channel edge can order it later.
    scheduler.add_system(
        FnSystem::from_queries(4, "consumer", &[&q_write_b], move |_| {
            log_consumer.lock().unwrap().push(4);
            Ok(())
        })
        .consumes(channel),
    );
    scheduler.add_system(
        FnSystem::from_queries(5, "producer", &[&q_write_a], move |_| {
            log_producer.lock().unwrap().push(5);
            Ok(())
        })
        .produces(channel),
    );

    world.run(&mut scheduler).unwrap();
    assert_eq!(*log.lock().unwrap(), vec![5, 4]);
}

/// Runs one system declared to read `DerivedA` that writes `DerivedB`.
fn run_undeclared_writer(allow: bool) -> ECSResult<()> {
    let (world, registry, a_id) = derived_fixture();
    let mut bundle = Bundle::new();
    bundle.insert(a_id, DerivedA(1));
    bundle.insert(
        registry.read().unwrap().id_of::<DerivedB>().unwrap(),
        DerivedB(2),
    );
    world.world_ref().defer(Command::Spawn { bundle }).unwrap();
    world.apply_deferred_commands().unwrap();

    let write_b = QueryBuilder::with_registry(registry)
        .write::<DerivedB>()
        .unwrap()
        .build()
        .unwrap();
    let mut access = AccessSets::default();
    access.read.set(a_id);
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(4, "sneaky", access, move |ecs| {
        ecs.for_each_w1(write_b.clone(), |b: &mut DerivedB| b.0 += 1)
    }));
    scheduler.allow_undeclared_access(allow);
    world.run(&mut scheduler)
}

#[test]
fn undeclared_component_access_is_rejected_unless_allowed() {
    match run_undeclared_writer(false) {
        Err(ECSError::Execute(ExecutionError::UndeclaredAccess {
            system_id: 4,
            kind: syren::AccessKind::Write,
            ..
        })) => {}
        other => panic!("expected UndeclaredAccess, got {other:?}"),
    }
    run_undeclared_writer(true).unwrap();
}

#[test]
fn structural_mutation_inside_a_query_fails_fast_and_nested_reads_work() {
    let (world, registry, a_id) = derived_fixture();
    let mut bundle = Bundle::new();
    bundle.insert(a_id, DerivedA(5));
    world.world_ref().defer(Command::Spawn { bundle }).unwrap();
    let entity = world.apply_deferred_commands().unwrap().spawned[0].entity;
    let read_a = QueryBuilder::with_registry(registry)
        .read::<DerivedA>()
        .unwrap()
        .build()
        .unwrap();
    let ecs = world.world_ref();
    ecs.for_each_r1(read_a, |a: &DerivedA| {
        // A nested read on the query's thread reuses the held phase.
        let again: DerivedA = ecs.read_entity_component(entity, a_id).unwrap();
        assert_eq!(again.0, a.0);
        // A structural change cannot start while the query runs.
        assert!(matches!(
            ecs.with_exclusive(|_| Ok(())),
            Err(ECSError::Execute(
                ExecutionError::StructuralMutationDuringIteration
            ))
        ));
        assert!(world.apply_deferred_commands().is_err());
    })
    .unwrap();
}

/// Whether two systems conflict on a component or an environment key.
fn state_conflict(a: &AccessSets, b: &AccessSets) -> bool {
    a.component_conflict(b) || a.env_conflict(b)
}

/// Random graphs: packing invariants hold for every plan the scheduler
/// accepts.
#[test]
fn packed_plans_respect_conflicts_channels_and_finalisation() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let mut accepted = 0;
    for _ in 0..300 {
        let n = 3 + next(10) as usize;
        let mut accesses: Vec<AccessSets> = Vec::new();
        let mut scheduler = Scheduler::new();
        let log = Arc::new(Mutex::new(Vec::new()));
        for id in 0..n {
            let mut access = AccessSets::default();
            for c in 0..4u16 {
                match next(4) {
                    0 => access.read.set(c),
                    1 => access.write.set(c),
                    _ => {}
                }
            }
            for key in 10..12u32 {
                match next(6) {
                    0 => access.env_read.insert(key),
                    1 => access.env_write.insert(key),
                    _ => {}
                }
            }
            for ch in 0..3u32 {
                match next(5) {
                    0 => access.produces.insert(ch),
                    1 => access.consumes.insert(ch),
                    _ => {}
                }
            }
            scheduler.add_system(LogSystem::new(
                id as SystemID,
                access.clone(),
                Arc::clone(&log),
            ));
            accesses.push(access);
        }
        let mut explicit: Vec<(usize, usize)> = Vec::new();
        if next(3) == 0 {
            let (a, b) = (next(n as u64) as usize, next(n as u64) as usize);
            if a != b {
                scheduler.add_ordering(a as SystemID, b as SystemID);
                explicit.push((b, a));
            }
        }
        if scheduler.try_rebuild().is_err() {
            continue;
        }
        accepted += 1;
        let plan = scheduler.plan();
        let mut stage_of = vec![usize::MAX; n];
        for (i, stage) in plan.iter().enumerate() {
            for &s in stage.system_indices() {
                stage_of[s] = i;
            }
        }
        assert!(stage_of.iter().all(|&s| s != usize::MAX));
        let boundary_between = |a: usize, b: usize| (a + 1..b).any(|i| plan[i].is_boundary());
        // The documented order graph: channel and explicit edges, then
        // conflicting pairs in id order unless already ordered the other way.
        let mut forced = vec![vec![false; n]; n];
        for a in 0..n {
            for b in 0..n {
                forced[a][b] = a != b
                    && (accesses[a].produces.intersects(&accesses[b].consumes)
                        || explicit.contains(&(a, b)));
            }
        }
        let close = |m: &mut Vec<Vec<bool>>| {
            for k in 0..n {
                for a in 0..n {
                    for b in 0..n {
                        if m[a][k] && m[k][b] {
                            m[a][b] = true;
                        }
                    }
                }
            }
        };
        close(&mut forced);
        for a in 0..n {
            for b in (a + 1)..n {
                if state_conflict(&accesses[a], &accesses[b]) && !forced[b][a] {
                    forced[a][b] = true;
                    close(&mut forced);
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                if forced[a][b] {
                    assert!(stage_of[a] < stage_of[b], "plan violates the order graph");
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                if a == b {
                    continue;
                }
                let conflict = state_conflict(&accesses[a], &accesses[b]);
                if conflict {
                    assert_ne!(
                        stage_of[a], stage_of[b],
                        "conflicting systems share a stage"
                    );
                }
                if accesses[a].produces.intersects(&accesses[b].consumes) {
                    assert!(
                        stage_of[a] < stage_of[b] && boundary_between(stage_of[a], stage_of[b])
                    );
                }
            }
            for &(dep, dependent) in &explicit {
                assert!(boundary_between(stage_of[dep], stage_of[dependent]));
            }
        }
        for ch in 0..3u32 {
            let producers: Vec<usize> = (0..n)
                .filter(|&i| accesses[i].produces.contains(ch))
                .collect();
            let consumers: Vec<usize> = (0..n)
                .filter(|&i| accesses[i].consumes.contains(ch))
                .collect();
            let finalised: Vec<usize> = (0..plan.len())
                .filter(|&i| plan[i].finalised_channels().contains(&ch))
                .collect();
            if producers.is_empty() {
                assert!(finalised.is_empty());
                continue;
            }
            assert_eq!(finalised.len(), 1, "channel finalised once");
            let last_producer = producers.iter().map(|&p| stage_of[p]).max().unwrap();
            assert!(finalised[0] > last_producer);
            if let Some(first_consumer) = consumers.iter().map(|&c| stage_of[c]).min() {
                assert!(finalised[0] < first_consumer);
            }
        }
    }
    assert!(accepted > 100);
}

/// Stage members are packed along the critical path, not in id order; the
/// error reported for a stage is nevertheless the lowest id's.
#[test]
fn a_failing_stage_reports_the_error_of_the_lowest_system_id() {
    for extra_dependency in [false, true] {
        let world = empty_world();
        let mut scheduler = Scheduler::new();
        for id in [1, 2] {
            scheduler.add_system(FnSystem::new(
                id,
                "fails",
                AccessSets::default(),
                move |_| {
                    Err(ECSError::from(ExecutionError::MissingComponent {
                        component_id: id,
                    }))
                },
            ));
        }
        scheduler.add_system(FnSystem::new(3, "dependent", AccessSets::default(), |_| {
            Ok(())
        }));
        if extra_dependency {
            // Puts system 2 first in its stage.
            scheduler.add_ordering(3, 2);
        }
        let error = world.run(&mut scheduler).unwrap_err();
        assert!(matches!(
            error,
            ECSError::Execute(ExecutionError::MissingComponent { component_id: 1 })
        ));
    }
}
