//! Ticks with GPU systems. Every benchmark is skipped when no adapter is
//! available.

use std::hint::black_box;
use std::sync::{Arc, RwLock};

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use syren::{
    advanced::EntityShards, AccessSets, Bundle, Command, ComponentID, ComponentRegistry, ECSError,
    ECSManager, ECSReference, ECSResult, Entity, ExecutionError, GPUPod, GpuSystem, Scheduler,
    System, SystemBackend, SystemID,
};

mod common;
use common::{access, column, spawn_columns};

#[repr(C)]
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy)]
struct Energy(u32);
// SAFETY: one u32 field, no padding.
unsafe impl GPUPod for Energy {}

#[repr(C)]
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy)]
struct Extra(u32);
// SAFETY: one u32 field, no padding.
unsafe impl GPUPod for Extra {}

#[derive(Clone, Copy)]
struct Tag<const BIT: usize> {
    _tag: u8,
}

const INCREMENT: &str = r#"
struct Params { entity_len: u32, archetype_base: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read_write> energy: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.entity_len) { energy[id.x] = energy[id.x] + 1u; }
}
"#;

const ADD_EXTRA: &str = r#"
struct Params { entity_len: u32, archetype_base: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> extra: array<u32>;
@group(0) @binding(1) var<storage, read_write> energy: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.entity_len) { energy[id.x] = energy[id.x] + extra[id.x]; }
}
"#;

struct Shader {
    id: SystemID,
    access: AccessSets,
    source: &'static str,
}

impl System for Shader {
    fn id(&self) -> SystemID {
        self.id
    }
    fn access(&self) -> &AccessSets {
        &self.access
    }
    fn backend(&self) -> SystemBackend {
        SystemBackend::GPU
    }
    fn run(&self, _: ECSReference<'_>) -> ECSResult<()> {
        Ok(())
    }
    fn gpu(&self) -> Option<&dyn GpuSystem> {
        Some(self)
    }
}

impl GpuSystem for Shader {
    fn shader(&self) -> &'static str {
        self.source
    }
}

struct Setup {
    registry: Arc<RwLock<ComponentRegistry>>,
    energy: ComponentID,
    extra: ComponentID,
    tags: [ComponentID; 5],
}

impl Setup {
    fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let energy = registry.register_gpu::<Energy>().unwrap();
        let extra = registry.register_gpu::<Extra>().unwrap();
        let tags = [
            registry.register::<Tag<0>>().unwrap(),
            registry.register::<Tag<1>>().unwrap(),
            registry.register::<Tag<2>>().unwrap(),
            registry.register::<Tag<3>>().unwrap(),
            registry.register::<Tag<4>>().unwrap(),
        ];
        registry.freeze();
        Self {
            registry: Arc::new(RwLock::new(registry)),
            energy,
            extra,
            tags,
        }
    }

    fn empty_world(&self) -> ECSManager {
        ECSManager::with_registry(EntityShards::new(4).unwrap(), Arc::clone(&self.registry))
    }

    fn world(&self, agents: usize) -> ECSManager {
        let world = self.empty_world();
        self.spawn_energy(&world, agents);
        world
    }

    fn spawn_energy(&self, world: &ECSManager, agents: usize) {
        spawn_columns(world, vec![column(self.energy, vec![Energy(1); agents])]).unwrap();
    }

    /// World with one archetype per subset of the five tags.
    fn world_32_archetypes(&self, rows: usize) -> ECSManager {
        let world = self.empty_world();
        for mask in 0..32usize {
            let mut columns = vec![column(self.energy, vec![Energy(1); rows])];
            let mut tag = |bit: usize, column: fn(ComponentID, usize) -> syren::BatchColumn| {
                if mask & (1 << bit) != 0 {
                    columns.push(column(self.tags[bit], rows));
                }
            };
            tag(0, |id, n| column(id, vec![Tag::<0> { _tag: 0 }; n]));
            tag(1, |id, n| column(id, vec![Tag::<1> { _tag: 0 }; n]));
            tag(2, |id, n| column(id, vec![Tag::<2> { _tag: 0 }; n]));
            tag(3, |id, n| column(id, vec![Tag::<3> { _tag: 0 }; n]));
            tag(4, |id, n| column(id, vec![Tag::<4> { _tag: 0 }; n]));
            spawn_columns(&world, columns).unwrap();
        }
        world
    }

    /// Scheduler with `systems` systems that each increment every energy.
    fn increments(&self, systems: u16) -> Scheduler {
        let mut scheduler = Scheduler::new();
        for id in 1..=systems {
            scheduler.add_system(Shader {
                id,
                access: access(&[], &[self.energy]),
                source: INCREMENT,
            });
        }
        scheduler
    }
}

/// Runs the scheduler until it is warm; `false` when there is no adapter.
fn warm_up(world: &ECSManager, scheduler: &mut Scheduler) -> bool {
    match world.run(scheduler) {
        Ok(()) => {
            world.run(scheduler).unwrap();
            true
        }
        Err(ECSError::Execute(ExecutionError::GpuInitFailed { message })) => {
            eprintln!("skipping GPU benchmarks: {message}");
            false
        }
        Err(error) => panic!("GPU warm-up failed: {error:?}"),
    }
}

fn adapter_present(setup: &Setup) -> bool {
    warm_up(&setup.world(16), &mut setup.increments(1))
}

fn tick_benchmarks(c: &mut Criterion) {
    let setup = Setup::new();
    if !adapter_present(&setup) {
        return;
    }

    let mut group = c.benchmark_group("gpu_tick");
    group.sample_size(20);
    for (name, agents, systems) in [
        ("1k_rows_1_system", 1_024usize, 1u16),
        ("65k_rows_1_system", 65_536, 1),
        ("1M_rows_1_system", 1_000_000, 1),
        ("1M_rows_4_systems_one_component", 1_000_000, 4),
    ] {
        let world = setup.world(agents);
        let mut scheduler = setup.increments(systems);
        warm_up(&world, &mut scheduler);
        group.throughput(Throughput::Elements(agents as u64));
        group.bench_function(name, |b| b.iter(|| world.run(&mut scheduler).unwrap()));
    }

    group.throughput(Throughput::Elements(32 * 64));
    let world = setup.world_32_archetypes(64);
    let mut scheduler = setup.increments(1);
    warm_up(&world, &mut scheduler);
    group.bench_function("32_archetypes_64_rows_each", |b| {
        b.iter(|| world.run(&mut scheduler).unwrap());
    });

    // The first tick of a new world creates and uploads its buffers; device
    // and pipelines already exist.
    group.throughput(Throughput::Elements(1_000_000));
    group.bench_function("first_tick_of_a_world_1M_rows", |b| {
        b.iter_batched(
            || (setup.world(1_000_000), setup.increments(1)),
            |(world, mut scheduler)| {
                world.run(&mut scheduler).unwrap();
                (world, scheduler)
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

/// Rows that a system's query does not match should not cost it anything.
fn unmatched_rows(c: &mut Criterion) {
    let setup = Setup::new();
    if !adapter_present(&setup) {
        return;
    }
    let mut group = c.benchmark_group("gpu_unmatched_rows");
    for unmatched in [0usize, 1_000_000] {
        let world = setup.empty_world();
        spawn_columns(
            &world,
            vec![
                column(setup.energy, vec![Energy(1); 1_000]),
                column(setup.extra, vec![Extra(1); 1_000]),
            ],
        )
        .unwrap();
        if unmatched > 0 {
            setup.spawn_energy(&world, unmatched);
        }
        let mut scheduler = Scheduler::new();
        scheduler.add_system(Shader {
            id: 1,
            access: access(&[setup.extra], &[setup.energy]),
            source: ADD_EXTRA,
        });
        warm_up(&world, &mut scheduler);
        group.bench_function(format!("1k_matched_rows/{unmatched}_unmatched"), |b| {
            b.iter(|| world.run(&mut scheduler).unwrap());
        });
    }
    group.finish();
}

/// Ticks over 1M rows after a change to a single row.
fn small_changes(c: &mut Criterion) {
    let setup = Setup::new();
    if !adapter_present(&setup) {
        return;
    }
    let world = setup.empty_world();
    for value in 0..1_000_000u32 {
        let mut bundle = Bundle::new();
        bundle.insert(setup.energy, Energy(value));
        world.world_ref().defer(Command::Spawn { bundle }).unwrap();
    }
    let entities: Vec<Entity> = world
        .apply_deferred_commands()
        .unwrap()
        .spawned
        .iter()
        .map(|event| event.entity)
        .collect();
    let mut scheduler = setup.increments(1);
    warm_up(&world, &mut scheduler);

    let mut group = c.benchmark_group("gpu_tick_1M_rows_after");
    group.sample_size(20);
    let apply = |command: Command| {
        world.world_ref().defer(command).unwrap();
        world.apply_deferred_commands().unwrap();
    };
    group.bench_function("no_change", |b| {
        b.iter(|| world.run(&mut scheduler).unwrap());
    });
    group.bench_function("one_set", |b| {
        let mut next = entities.iter().cycle();
        b.iter_batched(
            || {
                apply(Command::Set {
                    entity: *next.next().unwrap(),
                    component_id: setup.energy,
                    value: Box::new(Energy(3)),
                });
            },
            |()| world.run(&mut scheduler).unwrap(),
            BatchSize::PerIteration,
        );
    });
    group.bench_function("one_spawn", |b| {
        b.iter_batched(
            || {
                let mut bundle = Bundle::new();
                bundle.insert(setup.energy, Energy(5));
                apply(Command::Spawn { bundle });
            },
            |()| world.run(&mut scheduler).unwrap(),
            BatchSize::PerIteration,
        );
    });
    group.bench_function("one_despawn", |b| {
        let mut next = entities.iter();
        b.iter_batched(
            || {
                apply(Command::Despawn {
                    entity: *next.next().unwrap(),
                });
            },
            |()| world.run(&mut scheduler).unwrap(),
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

#[cfg(all(feature = "model", feature = "messaging_gpu"))]
mod messages {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use syren::messaging::{
        BruteForceMessage, BucketMessage, Capacity, GpuBucketMessage, GpuFinalisePolicy,
        GpuMessage, GpuMessageHandle, GpuMessageOptions, Message, MessageBufferSet,
    };
    use syren::model::{Model, ModelBuilder};
    use syren::{FnSystem, GPUResourceUse};

    const MESSAGES: usize = 4_096;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Order {
        agent: u32,
        quantity: u32,
    }
    impl Message for Order {}
    impl BruteForceMessage for Order {}
    // SAFETY: two u32 fields, no padding.
    unsafe impl GpuMessage for Order {}
    impl BucketMessage for Order {
        fn bucket_key(&self) -> u32 {
            self.agent
        }
    }
    // SAFETY: word 0 is `agent`.
    unsafe impl GpuBucketMessage for Order {
        const BUCKET_KEY_WORD_OFFSET: u32 = 0;
    }

    const EMIT: &str = r#"
struct Params { entity_len: u32, archetype_base: u32, pad0: u32, pad1: u32 };
struct Order { agent: u32, quantity: u32 };
@group(0) @binding(0) var<storage, read> energy: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read_write> raw: array<Order>;
@group(1) @binding(1) var<storage, read_write> flags: array<u32>;
@group(1) @binding(2) var<storage, read_write> control: array<atomic<u32>>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.entity_len) { return; }
    let slot = params.archetype_base + id.x;
    if (slot >= arrayLength(&raw) || slot >= arrayLength(&flags)) {
        atomicStore(&control[4], 1u);
        return;
    }
    raw[slot] = Order(id.x, energy[id.x]);
    flags[slot] = 1u;
}
"#;

    /// System that uses one kind of messages.
    struct Messaging {
        inner: Shader,
        resources: [GPUResourceUse; 1],
    }

    impl Messaging {
        fn producer(energy: ComponentID, orders: GpuMessageHandle<Order>) -> Self {
            let mut access = access(&[energy], &[]);
            access.produces.insert(orders.channel_id());
            Self {
                inner: Shader {
                    id: 1,
                    access,
                    source: EMIT,
                },
                resources: [orders.producer()],
            }
        }
    }

    impl System for Messaging {
        fn id(&self) -> SystemID {
            self.inner.id
        }
        fn access(&self) -> &AccessSets {
            &self.inner.access
        }
        fn backend(&self) -> SystemBackend {
            SystemBackend::GPU
        }
        fn run(&self, _: ECSReference<'_>) -> ECSResult<()> {
            Ok(())
        }
        fn gpu(&self) -> Option<&dyn GpuSystem> {
            Some(self)
        }
    }

    impl GpuSystem for Messaging {
        fn shader(&self) -> &'static str {
            self.inner.source
        }
        fn uses_resources(&self) -> &[GPUResourceUse] {
            &self.resources
        }
    }

    /// One GPU producer and one CPU consumer of brute-force messages.
    fn model(setup: &Setup) -> (Model, Arc<AtomicUsize>) {
        let mut builder = ModelBuilder::new()
            .with_component_registry(Arc::clone(&setup.registry))
            .with_shards(EntityShards::new(4).unwrap());
        let boundary = builder.message_boundary_id();
        let orders = builder
            .register_gpu_brute_force_message::<Order>(Capacity::bounded(MESSAGES, MESSAGES))
            .unwrap();
        let seen = Arc::new(AtomicUsize::new(0));
        let seen_by_system = Arc::clone(&seen);
        let mut consume = AccessSets::default();
        consume.consumes.insert(orders.channel_id());
        let model = builder
            .with_system(Messaging::producer(setup.energy, orders))
            .with_system(FnSystem::new(2, "count", consume, move |ecs| {
                let buffers = ecs.boundary::<MessageBufferSet>(boundary)?;
                let count = buffers.brute_force(orders.cpu())?.count();
                seen_by_system.store(count, Ordering::Relaxed);
                Ok(())
            }))
            .build()
            .unwrap();
        for _ in 0..MESSAGES {
            let mut bundle = Bundle::new();
            bundle.insert(setup.energy, Energy(1));
            model
                .ecs()
                .world_ref()
                .defer(Command::Spawn { bundle })
                .unwrap();
        }
        (model, seen)
    }

    pub fn benchmarks(c: &mut Criterion) {
        let setup = Setup::new();
        if !adapter_present(&setup) {
            return;
        }
        let (mut model, seen) = model(&setup);
        model.tick().unwrap();
        let mut group = c.benchmark_group("gpu_message_tick");
        group.throughput(Throughput::Elements(MESSAGES as u64));
        group.bench_function("brute_force_4096_gpu_producer_cpu_consumer", |b| {
            b.iter(|| model.tick().unwrap());
        });
        assert_eq!(black_box(seen.load(Ordering::Relaxed)), MESSAGES);
        group.finish();
        finalise_routes(c, &setup);
    }

    /// Ticks in which a GPU system emits bucketed messages and a GPU or CPU system
    /// consumes them, for both places of finalisation.
    fn finalise_routes(c: &mut Criterion, setup: &Setup) {
        let mut group = c.benchmark_group("message_finalise");
        group.sample_size(20);
        for n in [4_096, 65_536] {
            group.throughput(Throughput::Elements(n as u64));
            for gpu_consumer in [true, false] {
                for (route, policy) in [
                    ("on_cpu", GpuFinalisePolicy::AlwaysCpu),
                    ("on_gpu", GpuFinalisePolicy::AlwaysGpu),
                ] {
                    let mut model = bucket_model(setup, n, gpu_consumer, policy);
                    model.tick().unwrap();
                    let consumer = if gpu_consumer { "gpu" } else { "cpu" };
                    let name = format!("bucket_{n}_gpu_producer_{consumer}_consumer/{route}");
                    group.bench_function(name, |b| b.iter(|| model.tick().unwrap()));
                }
            }
        }
        group.finish();
    }

    /// Shader that reads one order and one index word per row.
    const READ: &str = r#"
struct Params { entity_len: u32, archetype_base: u32, pad0: u32, pad1: u32 };
struct Order { agent: u32, quantity: u32 };
@group(0) @binding(0) var<storage, read_write> energy: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read> orders: array<Order>;
@group(1) @binding(1) var<storage, read> index: array<u32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.entity_len) { return; }
    energy[id.x] = orders[id.x].quantity + (index[id.x] & 1u);
}
"#;

    fn bucket_model(
        setup: &Setup,
        n: usize,
        gpu_consumer: bool,
        finalise_policy: GpuFinalisePolicy,
    ) -> Model {
        let mut builder = ModelBuilder::new()
            .with_component_registry(Arc::clone(&setup.registry))
            .with_shards(EntityShards::new(4).unwrap());
        let options = GpuMessageOptions {
            finalise_policy,
            ..GpuMessageOptions::default()
        };
        let orders = builder
            .register_gpu_bucket_message_with_options::<Order>(
                n as u32,
                Capacity::unbounded(n),
                options,
            )
            .unwrap();
        builder = builder.with_system(Messaging::producer(setup.energy, orders));
        if gpu_consumer {
            let mut access = access(&[], &[setup.energy]);
            access.consumes.insert(orders.channel_id());
            builder = builder.with_system(Messaging {
                inner: Shader {
                    id: 2,
                    access,
                    source: READ,
                },
                resources: [orders.consumer()],
            });
        } else {
            let mut access = AccessSets::default();
            access.consumes.insert(orders.channel_id());
            builder = builder.with_system(FnSystem::new(2, "read", access, |_| Ok(())));
        }
        let model = builder.build().unwrap();
        for _ in 0..n {
            let mut bundle = Bundle::new();
            bundle.insert(setup.energy, Energy(1));
            let ecs = model.ecs().world_ref();
            ecs.defer(Command::Spawn { bundle }).unwrap();
        }
        model
    }
}

#[cfg(not(all(feature = "model", feature = "messaging_gpu")))]
mod messages {
    pub fn benchmarks(_: &mut criterion::Criterion) {}
}

criterion_group!(
    benches,
    tick_benchmarks,
    unmatched_rows,
    small_changes,
    messages::benchmarks
);
criterion_main!(benches);
