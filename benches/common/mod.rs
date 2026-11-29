//! Worlds, systems and thread pools shared by the benchmark targets.
//!
//! Every benchmark follows the same rules:
//!
//! - the world is built outside the timed region and either reused by every
//!   iteration or returned from the routine, so that dropping it is not timed;
//! - reused worlds run once before the first sample;
//! - a routine that reads asserts that it read something;
//! - benchmarks of parallel code run in pools of fixed size, and the number of
//!   threads is part of the benchmark id.

// Each benchmark target compiles this module and uses a part of it.
#![allow(dead_code)]

use std::sync::{Arc, RwLock};

use criterion::measurement::WallTime;
use criterion::{Bencher, BenchmarkGroup, BenchmarkId};
use rayon::ThreadPool;
use syren::{
    advanced::EntityShards, AccessSets, AgentTemplateId, BatchColumn, Command, ComponentID,
    ComponentRegistry, ECSManager, ECSReference, ECSResult, FnSystem, QueryBuilder, Scheduler,
    Signature, SpawnBatch, SystemID,
};

pub const AGENTS_SMALL: usize = 100_000;
pub const AGENTS: usize = 1_000_000;

#[derive(Clone, Copy)]
pub struct Position {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy)]
pub struct Wealth {
    pub value: f32,
}

#[derive(Clone, Copy)]
pub struct Productivity {
    pub rate: f32,
}

/// Component registry with `Position`, `Wealth` and `Productivity`.
#[derive(Clone)]
pub struct Components {
    pub registry: Arc<RwLock<ComponentRegistry>>,
    pub position: ComponentID,
    pub wealth: ComponentID,
    pub productivity: ComponentID,
}

impl Components {
    pub fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let position = registry.register::<Position>().unwrap();
        let wealth = registry.register::<Wealth>().unwrap();
        let productivity = registry.register::<Productivity>().unwrap();
        registry.freeze();
        Self {
            registry: Arc::new(RwLock::new(registry)),
            position,
            wealth,
            productivity,
        }
    }

    pub fn query(&self) -> QueryBuilder {
        QueryBuilder::with_registry(Arc::clone(&self.registry))
    }

    pub fn empty_world(&self) -> ECSManager {
        ECSManager::with_registry(EntityShards::new(4).unwrap(), Arc::clone(&self.registry))
    }

    /// The three component columns of `agents` agents.
    pub fn columns(&self, agents: usize) -> Vec<BatchColumn> {
        vec![
            column(self.position, vec![Position { x: 0.0, y: 0.0 }; agents]),
            column(self.wealth, vec![Wealth { value: 100.0 }; agents]),
            column(self.productivity, vec![Productivity { rate: 1.0 }; agents]),
        ]
    }

    /// World with `agents` agents that have all three components.
    pub fn world(&self, agents: usize) -> ECSManager {
        let world = self.empty_world();
        spawn_columns(&world, self.columns(agents)).unwrap();
        world
    }
}

pub fn column<T: Send + Sync + 'static>(component_id: ComponentID, values: Vec<T>) -> BatchColumn {
    BatchColumn {
        component_id,
        len: values.len(),
        values: Box::new(values),
    }
}

/// Spawns one batch with the given columns.
pub fn spawn_columns(world: &ECSManager, columns: Vec<BatchColumn>) -> ECSResult<()> {
    let mut signature = Signature::default();
    for column in &columns {
        signature.set(column.component_id);
    }
    world.world_ref().defer(Command::SpawnBatchTagged {
        batch: SpawnBatch {
            count: columns[0].len,
            signature,
            columns,
        },
        template_id: AgentTemplateId(0),
    })?;
    world.apply_deferred_commands().map(drop)
}

/// World without components or agents.
pub fn bare_world() -> ECSManager {
    let mut registry = ComponentRegistry::new();
    registry.freeze();
    ECSManager::with_registry(
        EntityShards::new(4).unwrap(),
        Arc::new(RwLock::new(registry)),
    )
}

/// Declaration of component reads and writes.
pub fn access(read: &[ComponentID], write: &[ComponentID]) -> AccessSets {
    let mut access = AccessSets::default();
    for &id in read {
        access.read.set(id);
    }
    for &id in write {
        access.write.set(id);
    }
    access
}

/// Scheduler with one CPU system.
pub fn single_system<F>(id: SystemID, access: AccessSets, f: F) -> Scheduler
where
    F: Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static,
{
    let mut scheduler = Scheduler::new();
    scheduler.add_system(FnSystem::new(id, "bench", access, f));
    scheduler
}

/// 1, 2, 4, 8 and all hardware threads.
pub fn thread_counts() -> Vec<usize> {
    let all = std::thread::available_parallelism().map_or(1, usize::from);
    let mut counts: Vec<usize> = [1, 2, 4, 8].into_iter().filter(|&n| n < all).collect();
    counts.push(all);
    counts
}

pub fn pool(threads: usize) -> ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// Runs `bench` once per thread count, inside a pool of that size, as
/// `name/<threads>t`.
pub fn bench_threads(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    threads: &[usize],
    bench: impl Fn(&mut Bencher<'_, WallTime>) + Sync,
) {
    for &count in threads {
        let pool = pool(count);
        group.bench_function(BenchmarkId::new(name, format!("{count}t")), |b| {
            pool.install(|| bench(b));
        });
    }
}

/// Deterministic pseudo-random sequence (multiplicative hash of the index).
pub fn scatter(i: usize) -> u32 {
    (i as u32).wrapping_mul(2_654_435_761)
}
