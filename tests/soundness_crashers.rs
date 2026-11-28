//! Safe-code misuse that must be rejected or handled without memory errors.
//!
//! These scenarios corrupt memory when a guard is missing, so they live in
//! their own test binary: a failure here aborts only this binary.

use std::sync::{Arc, RwLock};

use rayon::prelude::*;
use syren::{
    advanced::{EntityShards, WorkerStage},
    Bundle, Command, ComponentDesc, ComponentRegistry, ECSError, ECSManager, ExecutionError,
    QueryBuilder, Write,
};

#[test]
fn worker_stage_accepts_concurrent_pushes_from_two_pools() {
    let stage = WorkerStage::<u64>::new();
    let pool = || {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
    };
    let (a, b) = (pool(), pool());
    std::thread::scope(|scope| {
        let stage = &stage;
        let a = &a;
        let b = &b;
        scope.spawn(move || {
            a.install(|| (0..200_000u64).into_par_iter().for_each(|i| stage.push(i)))
        });
        scope.spawn(move || {
            b.install(|| {
                (200_000..400_000u64)
                    .into_par_iter()
                    .for_each(|i| stage.push(i))
            })
        });
    });
    let mut stage = stage;
    let mut out = Vec::new();
    stage.drain_into(&mut out);
    out.sort_unstable();
    assert_eq!(out, (0..400_000u64).collect::<Vec<_>>());
}

#[test]
fn worker_ids_are_unique_across_pools_and_the_main_thread() {
    let mut ids = vec![syren::worker_id()];
    // Every pool stays alive until the end: ids are unique among live threads.
    let mut pools = Vec::new();
    for _ in 0..3 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
        pool.broadcast(|_| {
            seen.lock().unwrap().insert(syren::worker_id());
        });
        ids.extend(seen.into_inner().unwrap());
        pools.push(pool);
    }
    let unique: std::collections::BTreeSet<u32> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "duplicate worker ids: {ids:?}");
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Small(u8);

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Big([u64; 64]);

fn small_world() -> (ECSManager, Arc<RwLock<ComponentRegistry>>) {
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let small_id = registry.write().unwrap().register::<Small>().unwrap();
    registry.write().unwrap().freeze();
    let ecs = ECSManager::with_registry(EntityShards::new(1).unwrap(), Arc::clone(&registry));
    let world = ecs.world_ref();
    for i in 0..1_000u32 {
        let mut bundle = Bundle::new();
        bundle.insert(small_id, Small(i as u8));
        world.defer(Command::Spawn { bundle }).unwrap();
    }
    ecs.apply_deferred_commands().unwrap();
    (ecs, registry)
}

fn assert_type_mismatch(result: syren::ECSResult<()>) {
    match result {
        Err(ECSError::Execute(ExecutionError::QueryTypeMismatch { .. })) => {}
        other => panic!("expected QueryTypeMismatch, got {other:?}"),
    }
}

#[test]
fn forged_component_descriptor_is_rejected() {
    let (ecs, registry) = small_world();
    let small_id = registry.read().unwrap().id_of::<Small>().unwrap();
    let mut forged = ComponentDesc::of::<Big>();
    forged.component_id = Some(small_id);
    let query = QueryBuilder::with_registry(registry)
        .write_id(&forged)
        .unwrap()
        .build()
        .unwrap();
    let result = ecs
        .world_ref()
        .for_each::<(Write<Big>,), _>(query, |(big,)| big.0[63] = u64::MAX);
    assert_type_mismatch(result);
}

#[test]
fn query_built_for_another_world_is_rejected() {
    let (small, _) = small_world();
    let other = Arc::new(RwLock::new(ComponentRegistry::new()));
    other.write().unwrap().register::<Big>().unwrap();
    other.write().unwrap().freeze();
    let query = QueryBuilder::with_registry(other)
        .write::<Big>()
        .unwrap()
        .build()
        .unwrap();
    let result = small
        .world_ref()
        .for_each::<(Write<Big>,), _>(query, |(big,)| big.0[63] = u64::MAX);
    assert_type_mismatch(result);
}

#[cfg(feature = "messaging")]
#[test]
fn oversized_message_capacity_is_rejected_at_registration() {
    use syren::advanced::ChannelAllocator;
    use syren::messaging::{BruteForceMessage, Capacity, Message, MessageRegistry};

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Wide(u64);
    impl Message for Wide {}
    impl BruteForceMessage for Wide {}

    let mut allocator = ChannelAllocator::new();
    let mut registry = MessageRegistry::new();
    let result =
        registry.register_brute_force::<Wide>(&mut allocator, Capacity::unbounded(1 << 61));
    assert!(
        result.is_err(),
        "a capacity of 2^61 messages cannot be allocated"
    );
}
