//! Emitting, finalising and reading messages on the CPU.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use syren::advanced::ChannelAllocator;
use syren::messaging::{
    BruteForceMessage, BucketMessage, Capacity, Message, MessageBufferSet, MessageHandle,
    MessageRegistry, SpatialConfig, SpatialMessage, TargetedMessage,
};
use syren::{BoundaryContext, BoundaryResource, ChannelID, Entity, Read};

mod common;
use common::*;

#[derive(Clone, Copy)]
struct Brute {
    value: u32,
}
impl Message for Brute {}
impl BruteForceMessage for Brute {}

#[derive(Clone, Copy)]
struct Bucket {
    bucket: u32,
    _value: u32,
}
impl Message for Bucket {}
impl BucketMessage for Bucket {
    fn bucket_key(&self) -> u32 {
        self.bucket
    }
}

#[derive(Clone, Copy)]
struct Spatial {
    x: f32,
    y: f32,
    _value: u32,
}
impl Message for Spatial {}
impl SpatialMessage for Spatial {
    fn position(&self) -> (f32, f32) {
        (self.x, self.y)
    }
}

#[derive(Clone, Copy)]
struct Targeted {
    to: Entity,
    _value: u32,
}
impl Message for Targeted {}
impl TargetedMessage for Targeted {
    fn recipient(&self) -> Entity {
        self.to
    }
}

/// Number of distinct recipients of the targeted messages.
const RECIPIENTS: u32 = 20_000;

#[derive(Clone, Copy)]
struct Handles {
    brute: MessageHandle<Brute>,
    bucket: MessageHandle<Bucket>,
    spatial: MessageHandle<Spatial>,
    targeted: MessageHandle<Targeted>,
}

impl Handles {
    fn channels(&self) -> [(&'static str, ChannelID); 4] {
        [
            ("brute_force", self.brute.channel_id()),
            ("bucket", self.bucket.channel_id()),
            ("spatial", self.spatial.channel_id()),
            ("targeted", self.targeted.channel_id()),
        ]
    }

    /// One message of each type, derived from `i`.
    fn messages(i: u32) -> (Brute, Bucket, Spatial, Targeted) {
        let scattered = scatter(i as usize);
        (
            Brute { value: i },
            Bucket {
                bucket: scattered % 64,
                _value: i,
            },
            Spatial {
                x: (scattered % 256) as f32,
                y: (scattered / 256 % 256) as f32,
                _value: i,
            },
            Targeted {
                to: Entity::from_raw(u64::from(scattered % RECIPIENTS)),
                _value: i,
            },
        )
    }
}

/// Buffers for one message type of each kind.
fn buffers(capacity: usize) -> (MessageBufferSet, Handles) {
    let mut allocator = ChannelAllocator::new();
    let mut registry = MessageRegistry::new();
    let capacity = Capacity::unbounded(capacity);
    let grid = SpatialConfig {
        width: 256.0,
        height: 256.0,
        cell_size: 2.0,
    };
    let handles = Handles {
        brute: registry
            .register_brute_force(&mut allocator, capacity)
            .unwrap(),
        bucket: registry
            .register_bucket(&mut allocator, 64, capacity)
            .unwrap(),
        spatial: registry
            .register_spatial(&mut allocator, grid, capacity)
            .unwrap(),
        targeted: registry
            .register_targeted(&mut allocator, capacity)
            .unwrap(),
    };
    registry.freeze();
    (MessageBufferSet::new(Arc::new(registry)).unwrap(), handles)
}

fn single_thread_emit(c: &mut Criterion) {
    let mut group = c.benchmark_group("message_emit");
    group.throughput(Throughput::Elements(AGENTS as u64));
    group.bench_function("emit_1M", |b| {
        b.iter_batched(
            || buffers(AGENTS),
            |(buffers, handles)| {
                for value in 0..AGENTS as u32 {
                    buffers.emit(handles.brute, Brute { value }).unwrap();
                }
                buffers
            },
            BatchSize::PerIteration,
        );
    });
    group.bench_function("emitter_1M", |b| {
        b.iter_batched(
            || buffers(AGENTS),
            |(buffers, handles)| {
                {
                    let emitter = buffers.emitter(handles.brute).unwrap();
                    for value in 0..AGENTS as u32 {
                        emitter.emit(Brute { value });
                    }
                }
                buffers
            },
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

/// A system that emits from a parallel query, plus the boundary that finalises
/// what it emitted.
fn parallel_emit(c: &mut Criterion) {
    let components = Components::new();
    let mut group = c.benchmark_group("message_emit_and_finalise");
    for (name, agents) in [
        ("emit_1M", AGENTS),
        ("emitter_1M", AGENTS),
        ("emit_keyed_100k", AGENTS_SMALL),
        ("four_types_100k", AGENTS_SMALL),
    ] {
        let world = components.world(agents);
        let (buffers, handles) = buffers(1 << 16);
        let boundary = world.register_boundary(buffers).unwrap();
        let query = components
            .query()
            .read::<Wealth>()
            .unwrap()
            .build()
            .unwrap();
        group.throughput(Throughput::Elements(agents as u64));
        bench_threads(&mut group, name, &thread_counts(), |b| {
            let query = query.clone();
            let mut access = query.access_sets();
            for (_, channel) in handles.channels() {
                access.produces.insert(channel);
            }
            let mut scheduler = single_system(1, access, move |ecs| {
                let buffers = ecs.boundary::<MessageBufferSet>(boundary)?;
                ecs.for_each_entity::<(Read<Wealth>,), _>(query.clone(), |(entity, _)| {
                    let raw = entity.to_raw() as u32;
                    match name {
                        "emit_1M" => buffers.emit(handles.brute, Brute { value: raw }).unwrap(),
                        "emitter_1M" => buffers
                            .emitter(handles.brute)
                            .unwrap()
                            .emit(Brute { value: raw }),
                        "emit_keyed_100k" => buffers
                            .emit_keyed(handles.brute, entity.to_raw(), Brute { value: raw })
                            .unwrap(),
                        _ => {
                            let (brute, bucket, spatial, targeted) = Handles::messages(raw);
                            buffers.emit(handles.brute, brute).unwrap();
                            buffers.emit(handles.bucket, bucket).unwrap();
                            buffers.emit(handles.spatial, spatial).unwrap();
                            buffers.emit(handles.targeted, targeted).unwrap();
                        }
                    }
                })
            });
            world.run(&mut scheduler).unwrap();
            b.iter(|| world.run(&mut scheduler).unwrap());
        });
    }
    group.finish();
}

const FINALISE: u32 = 200_000;

/// Boundary finalisation and reads. Finalising does not consume the staged
/// messages, so one fill serves every iteration.
fn finalise_and_read(c: &mut Criterion) {
    let (mut buffers, handles) = buffers(FINALISE as usize);
    let mut context = BoundaryContext::empty();
    buffers.begin_tick(&mut context).unwrap();
    for i in 0..FINALISE {
        let (brute, bucket, spatial, targeted) = Handles::messages(i);
        buffers.emit(handles.brute, brute).unwrap();
        buffers.emit(handles.bucket, bucket).unwrap();
        buffers.emit(handles.spatial, spatial).unwrap();
        buffers.emit(handles.targeted, targeted).unwrap();
    }
    let all: Vec<ChannelID> = handles.channels().iter().map(|c| c.1).collect();
    let cases = handles
        .channels()
        .into_iter()
        .map(|(name, channel)| (name, vec![channel]))
        .chain(std::iter::once(("all_four", all.clone())));

    let mut group = c.benchmark_group("message_finalise_200k");
    for (name, channels) in cases {
        for threads in thread_counts() {
            let pool = pool(threads);
            group.bench_function(format!("{name}/{threads}t"), |b| {
                b.iter(|| {
                    pool.install(|| {
                        buffers
                            .finalise(&mut BoundaryContext::empty(), &channels)
                            .unwrap()
                    })
                });
            });
        }
    }
    group.finish();

    buffers.finalise(&mut context, &all).unwrap();
    let mut group = c.benchmark_group("message_read_200k");
    group.bench_function("brute_force", |b| {
        b.iter(|| {
            let sum: u64 = buffers
                .brute_force(handles.brute)
                .unwrap()
                .map(|m| u64::from(m.value))
                .sum();
            assert!(sum > 0);
            black_box(sum)
        });
    });
    group.bench_function("spatial_radius_8_x1000", |b| {
        b.iter(|| {
            let mut seen = 0usize;
            for i in 0..1_000u32 {
                let (x, y) = ((i * 37 % 256) as f32, (i * 101 % 256) as f32);
                seen += buffers.spatial(handles.spatial, x, y, 8.0).unwrap().count();
            }
            assert!(seen > 0);
            black_box(seen)
        });
    });
    group.bench_function("inbox_x20000", |b| {
        b.iter(|| {
            let mut seen = 0usize;
            for id in 0..RECIPIENTS {
                let recipient = Entity::from_raw(u64::from(id));
                seen += buffers.inbox(handles.targeted, recipient).unwrap().len();
            }
            assert_eq!(seen, FINALISE as usize);
            black_box(seen)
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    single_thread_emit,
    parallel_emit,
    finalise_and_read
);
criterion_main!(benches);
