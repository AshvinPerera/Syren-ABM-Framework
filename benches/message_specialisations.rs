#![cfg(feature = "messaging")]

use std::hint::black_box;
use std::sync::{Arc, RwLock};

use criterion::{criterion_group, criterion_main, BatchSize, Criterion};
use syren::advanced::{ChannelAllocator, EntityShards};
use syren::messaging::{
    BruteForceMessage, BucketMessage, Capacity, Message, MessageBufferSet, MessageRegistry,
    SpatialConfig, SpatialMessage, TargetedMessage,
};
use syren::{
    AccessSets, BoundaryContext, BoundaryResource, Bundle, ChannelID, Command, ComponentRegistry,
    ECSManager, Entity, FnSystem, Read, Scheduler,
};

const N: u32 = 4096;

#[derive(Clone, Copy)]
struct BruteMsg {
    _value: u32,
}
impl Message for BruteMsg {}
impl BruteForceMessage for BruteMsg {}

#[derive(Clone, Copy)]
struct BucketMsg {
    bucket: u32,
    _value: u32,
}
impl Message for BucketMsg {}
impl BucketMessage for BucketMsg {
    fn bucket_key(&self) -> u32 {
        self.bucket
    }
}

#[derive(Clone, Copy)]
struct SpatialMsg {
    x: f32,
    y: f32,
    _value: u32,
}
impl Message for SpatialMsg {}
impl SpatialMessage for SpatialMsg {
    fn position(&self) -> (f32, f32) {
        (self.x, self.y)
    }
}

#[derive(Clone, Copy)]
struct TargetMsg {
    to: Entity,
    _value: u32,
}
impl Message for TargetMsg {}
impl TargetedMessage for TargetMsg {
    fn recipient(&self) -> Entity {
        self.to
    }
}

fn empty_world(registry: Arc<MessageRegistry>) -> ECSManager {
    let components = Arc::new(RwLock::new(ComponentRegistry::new()));
    components.write().unwrap().freeze();
    let world = ECSManager::with_registry(EntityShards::new(4).unwrap(), components);
    world
        .register_boundary(MessageBufferSet::new(registry).unwrap())
        .unwrap();
    world
}

fn message_specialisation_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("message_specialisations");

    // Per-call emit vs cached emitter, 1M messages on one thread.
    group.bench_function("emit_per_call_1M", |b| {
        b.iter_batched(
            || {
                let mut alloc = ChannelAllocator::new();
                let mut registry = MessageRegistry::new();
                let handle = registry
                    .register_brute_force::<BruteMsg>(&mut alloc, Capacity::unbounded(1_000_000))
                    .unwrap();
                registry.freeze();
                (MessageBufferSet::new(Arc::new(registry)).unwrap(), handle)
            },
            |(buffers, handle)| {
                for i in 0..1_000_000u32 {
                    buffers.emit(handle, BruteMsg { _value: i }).unwrap();
                }
                black_box(buffers)
            },
            BatchSize::LargeInput,
        );
    });

    group.bench_function("emit_cached_emitter_1M", |b| {
        b.iter_batched(
            || {
                let mut alloc = ChannelAllocator::new();
                let mut registry = MessageRegistry::new();
                let handle = registry
                    .register_brute_force::<BruteMsg>(&mut alloc, Capacity::unbounded(1_000_000))
                    .unwrap();
                registry.freeze();
                (MessageBufferSet::new(Arc::new(registry)).unwrap(), handle)
            },
            |(buffers, handle)| {
                {
                    let emitter = buffers.emitter(handle).unwrap();
                    for i in 0..1_000_000u32 {
                        emitter.emit(BruteMsg { _value: i });
                    }
                }
                black_box(buffers)
            },
            BatchSize::LargeInput,
        );
    });

    group.bench_function("brute_force_4096", |b| {
        b.iter_batched(
            || {
                let mut alloc = ChannelAllocator::new();
                let mut registry = MessageRegistry::new();
                let handle = registry
                    .register_brute_force::<BruteMsg>(&mut alloc, Capacity::unbounded(N as usize))
                    .unwrap();
                registry.freeze();
                let world = empty_world(Arc::new(registry));
                let mut access = AccessSets::default();
                access.produces.insert(handle.channel_id());
                let mut scheduler = Scheduler::new();
                scheduler.add_system(FnSystem::new(1, "produce_brute", access, move |ecs| {
                    let buffers = ecs.boundary::<MessageBufferSet>(0)?;
                    for i in 0..N {
                        buffers.emit(handle, BruteMsg { _value: i })?;
                    }
                    Ok(())
                }));
                (world, scheduler)
            },
            |(world, mut scheduler)| {
                world.run(&mut scheduler).unwrap();
                black_box(world);
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("bucket_4096_64_buckets", |b| {
        b.iter_batched(
            || {
                let mut alloc = ChannelAllocator::new();
                let mut registry = MessageRegistry::new();
                let handle = registry
                    .register_bucket::<BucketMsg>(&mut alloc, 64, Capacity::unbounded(N as usize))
                    .unwrap();
                registry.freeze();
                let world = empty_world(Arc::new(registry));
                let mut access = AccessSets::default();
                access.produces.insert(handle.channel_id());
                let mut scheduler = Scheduler::new();
                scheduler.add_system(FnSystem::new(1, "produce_bucket", access, move |ecs| {
                    let buffers = ecs.boundary::<MessageBufferSet>(0)?;
                    for i in 0..N {
                        buffers.emit(
                            handle,
                            BucketMsg {
                                bucket: i % 64,
                                _value: i,
                            },
                        )?;
                    }
                    Ok(())
                }));
                (world, scheduler)
            },
            |(world, mut scheduler)| {
                world.run(&mut scheduler).unwrap();
                black_box(world);
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("spatial_4096", |b| {
        b.iter_batched(
            || {
                let mut alloc = ChannelAllocator::new();
                let mut registry = MessageRegistry::new();
                let handle = registry
                    .register_spatial::<SpatialMsg>(
                        &mut alloc,
                        SpatialConfig {
                            width: 256.0,
                            height: 256.0,
                            cell_size: 8.0,
                        },
                        Capacity::unbounded(N as usize),
                    )
                    .unwrap();
                registry.freeze();
                let world = empty_world(Arc::new(registry));
                let mut access = AccessSets::default();
                access.produces.insert(handle.channel_id());
                let mut scheduler = Scheduler::new();
                scheduler.add_system(FnSystem::new(1, "produce_spatial", access, move |ecs| {
                    let buffers = ecs.boundary::<MessageBufferSet>(0)?;
                    for i in 0..N {
                        buffers.emit(
                            handle,
                            SpatialMsg {
                                x: (i % 256) as f32,
                                y: ((i / 256) % 256) as f32,
                                _value: i,
                            },
                        )?;
                    }
                    Ok(())
                }));
                (world, scheduler)
            },
            |(world, mut scheduler)| {
                world.run(&mut scheduler).unwrap();
                black_box(world);
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("targeted_4096", |b| {
        b.iter_batched(
            || {
                let mut alloc = ChannelAllocator::new();
                let mut registry = MessageRegistry::new();
                let handle = registry
                    .register_targeted::<TargetMsg>(&mut alloc, Capacity::unbounded(N as usize))
                    .unwrap();
                registry.freeze();
                let world = empty_world(Arc::new(registry));
                let mut access = AccessSets::default();
                access.produces.insert(handle.channel_id());
                let mut scheduler = Scheduler::new();
                scheduler.add_system(FnSystem::new(1, "produce_targeted", access, move |ecs| {
                    let buffers = ecs.boundary::<MessageBufferSet>(0)?;
                    for i in 0..N {
                        buffers.emit(
                            handle,
                            TargetMsg {
                                to: Entity::from_raw((i % 64) as u64),
                                _value: i,
                            },
                        )?;
                    }
                    Ok(())
                }));
                (world, scheduler)
            },
            |(world, mut scheduler)| {
                world.run(&mut scheduler).unwrap();
                black_box(world);
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

/// World with `N` entities, for systems that emit from a parallel query.
#[derive(Clone, Copy)]
struct Agent(u32);

fn parallel_emit_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("message_parallel_emit");
    group.bench_function("emitter_in_for_each_1M", |b| {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let handle = registry
            .register_brute_force::<BruteMsg>(&mut alloc, Capacity::unbounded(1 << 16))
            .unwrap();
        registry.freeze();
        let components = Arc::new(RwLock::new(ComponentRegistry::new()));
        let agent = {
            let mut components = components.write().unwrap();
            let agent = components.register::<Agent>().unwrap();
            components.freeze();
            agent
        };
        let world = ECSManager::with_registry(EntityShards::new(4).unwrap(), components);
        world
            .register_boundary(MessageBufferSet::new(Arc::new(registry)).unwrap())
            .unwrap();
        for i in 0..1_000_000u32 {
            let mut bundle = Bundle::new();
            bundle.insert(agent, Agent(i));
            world.world_ref().defer(Command::Spawn { bundle }).unwrap();
        }
        world.apply_deferred_commands().unwrap();
        let query = {
            let builder = world.world_ref().query().unwrap();
            builder.read::<Agent>().unwrap().build().unwrap()
        };
        let mut access = AccessSets::default();
        access.read.set(agent);
        access.produces.insert(handle.channel_id());
        let mut scheduler = Scheduler::new();
        scheduler.add_system(FnSystem::new(1, "emit", access, move |ecs| {
            let buffers = ecs.boundary::<MessageBufferSet>(0)?;
            ecs.for_each::<(Read<Agent>,), _>(query.clone(), |(a,)| {
                if let Ok(emitter) = buffers.emitter(handle) {
                    emitter.emit(BruteMsg { _value: a.0 });
                }
            })
        }));
        b.iter(|| world.run(&mut scheduler).unwrap());
    });
    group.finish();
}

const FINALISE: u32 = 200_000;

/// Boundary finalisation alone: emission happens in the untimed setup.
fn finalise_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("message_finalise_200k");
    let mut alloc = ChannelAllocator::new();
    let mut registry = MessageRegistry::new();
    let capacity = Capacity::unbounded(FINALISE as usize);
    let brute = registry
        .register_brute_force::<BruteMsg>(&mut alloc, capacity)
        .unwrap();
    let bucket = registry
        .register_bucket::<BucketMsg>(&mut alloc, 64, capacity)
        .unwrap();
    let grid = SpatialConfig {
        width: 256.0,
        height: 256.0,
        cell_size: 2.0,
    };
    let spatial = registry
        .register_spatial::<SpatialMsg>(&mut alloc, grid, capacity)
        .unwrap();
    let targeted = registry
        .register_targeted::<TargetMsg>(&mut alloc, capacity)
        .unwrap();
    registry.freeze();
    let mut buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();
    let channels = [
        ("brute_force", brute.channel_id()),
        ("bucket", bucket.channel_id()),
        ("spatial", spatial.channel_id()),
        ("targeted", targeted.channel_id()),
    ];
    let fill = |buffers: &MessageBufferSet| {
        for i in 0..FINALISE {
            let scattered = i.wrapping_mul(2_654_435_761);
            buffers.emit(brute, BruteMsg { _value: i }).unwrap();
            let message = BucketMsg {
                bucket: scattered % 64,
                _value: i,
            };
            buffers.emit(bucket, message).unwrap();
            let message = SpatialMsg {
                x: (scattered % 256) as f32,
                y: (scattered / 256 % 256) as f32,
                _value: i,
            };
            buffers.emit(spatial, message).unwrap();
            let message = TargetMsg {
                to: Entity::from_raw(u64::from(scattered % 20_000)),
                _value: i,
            };
            buffers.emit(targeted, message).unwrap();
        }
    };
    let all: Vec<ChannelID> = channels.iter().map(|c| c.1).collect();
    let cases = channels
        .iter()
        .map(|&(name, channel)| (name, vec![channel]))
        .chain(std::iter::once(("all_four", all)));
    // Finalising does not consume the staged messages, so one fill serves
    // every iteration.
    let mut ctx = BoundaryContext::empty();
    buffers.begin_tick(&mut ctx).unwrap();
    fill(&buffers);
    for (name, list) in cases {
        group.bench_function(name, |b| {
            b.iter(|| buffers.finalise(&mut ctx, &list).unwrap());
        });
    }
    group.finish();

    let mut group = c.benchmark_group("message_read_200k");
    group.bench_function("spatial_radius_8_x1000", |b| {
        b.iter(|| {
            let mut seen = 0usize;
            for i in 0..1_000u32 {
                let (x, y) = ((i * 37 % 256) as f32, (i * 101 % 256) as f32);
                seen += buffers.spatial(spatial, x, y, 8.0).unwrap().count();
            }
            black_box(seen)
        });
    });
    group.bench_function("inbox_x20000", |b| {
        b.iter(|| {
            let mut seen = 0usize;
            for id in 0..20_000u64 {
                let recipient = Entity::from_raw(id);
                seen += buffers.inbox(targeted, recipient).unwrap().len();
            }
            black_box(seen)
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    message_specialisation_benchmarks,
    parallel_emit_benchmark,
    finalise_benchmark
);
criterion_main!(benches);
