//! Messages emitted or read by GPU systems. Skipped without an adapter; see
//! `gpu_support`.

#![cfg(all(feature = "messaging_gpu", feature = "model"))]

mod gpu_support;

use std::sync::{Arc, Mutex, RwLock};

use gpu_support::{gpu_available, leak, Shader};
use syren::advanced::EntityShards;
use syren::messaging::*;
use syren::model::{Model, ModelBuilder, ModelError};
use syren::{
    AccessSets, Bundle, ChannelID, Command, ComponentID, ComponentRegistry, ECSError, ECSResult,
    Entity, FnSystem, GPUPod, GPUResourceUse, SystemID,
};

/// A message of every kind, and the component it is made from.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Note {
    to: [u32; 2],
    key: u32,
    x: f32,
    y: f32,
    value: u32,
}
// SAFETY: 32-bit fields, as in the shaders.
unsafe impl GPUPod for Note {}
impl Message for Note {}
// SAFETY: as above.
unsafe impl GpuMessage for Note {}
impl BruteForceMessage for Note {}
impl BucketMessage for Note {
    fn bucket_key(&self) -> u32 {
        self.key
    }
}
// SAFETY: word 2 is `key`.
unsafe impl GpuBucketMessage for Note {
    const BUCKET_KEY_WORD_OFFSET: u32 = 2;
}
impl SpatialMessage for Note {
    fn position(&self) -> (f32, f32) {
        (self.x, self.y)
    }
}
// SAFETY: words 3 and 4 are `x` and `y`.
unsafe impl GpuSpatialMessage for Note {
    const X_WORD_OFFSET: u32 = 3;
    const Y_WORD_OFFSET: u32 = 4;
}
impl TargetedMessage for Note {
    fn recipient(&self) -> Entity {
        Entity::from_raw(u64::from(self.to[0]) | u64::from(self.to[1]) << 32)
    }
}
// SAFETY: words 0 and 1 are the recipient.
unsafe impl GpuTargetedMessage for Note {
    const TARGET_KEY_LAYOUT: GpuTargetKeyLayout = GpuTargetKeyLayout::U32Pair {
        low_word_offset: 0,
        high_word_offset: 1,
    };
}

/// A second message type.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Reply(u32);
impl Message for Reply {}
impl BruteForceMessage for Reply {}
// SAFETY: one `u32`, as in the shaders.
unsafe impl GpuMessage for Reply {}

/// What a GPU consumer saw.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Seen(u32);
// SAFETY: one `u32`, as in the shaders.
unsafe impl GPUPod for Seen {}

/// A component that only separates archetypes.
#[derive(Clone, Copy)]
struct Tag(#[allow(dead_code)] u32);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    BruteForce,
    Bucket,
    Spatial,
    Targeted,
}

const KINDS: [Kind; 4] = [
    Kind::BruteForce,
    Kind::Bucket,
    Kind::Spatial,
    Kind::Targeted,
];
const BUCKETS: u32 = 300;
const CELL: f32 = 0.7;
const GRID: SpatialConfig = SpatialConfig {
    width: CELL * 20.0,
    height: CELL * 15.0,
    cell_size: CELL,
};

fn options(finalise_policy: GpuFinalisePolicy) -> GpuMessageOptions {
    GpuMessageOptions {
        finalise_policy,
        ..GpuMessageOptions::default()
    }
}

fn register(
    builder: &mut ModelBuilder,
    kind: Kind,
    capacity: Capacity,
    options: GpuMessageOptions,
) -> Result<GpuMessageHandle<Note>, ModelError> {
    match kind {
        Kind::BruteForce => {
            builder.register_gpu_brute_force_message_with_options(capacity, options)
        }
        Kind::Bucket => {
            builder.register_gpu_bucket_message_with_options(BUCKETS, capacity, options)
        }
        Kind::Spatial => builder.register_gpu_spatial_message_with_options(GRID, capacity, options),
        Kind::Targeted => builder.register_gpu_targeted_message_with_options(capacity, options),
    }
}

/// Everything a CPU consumer can read of the messages.
fn read_all(
    messages: &MessageBufferSet,
    kind: Kind,
    handle: MessageHandle<Note>,
    recipients: &[Entity],
) -> ECSResult<Vec<Note>> {
    let mut out = Vec::new();
    match kind {
        Kind::BruteForce => out.extend(messages.brute_force(handle)?),
        Kind::Bucket => {
            for key in 0..BUCKETS {
                out.extend(messages.bucket(handle, key)?);
            }
        }
        Kind::Spatial => {
            for row in 0..15 {
                for column in 0..20 {
                    let centre = |c: i32| (c as f32 + 0.5) * CELL;
                    out.extend(messages.spatial(handle, centre(column), centre(row), 0.0)?);
                }
            }
        }
        Kind::Targeted => {
            for &recipient in recipients {
                out.extend(messages.inbox(handle, recipient)?);
            }
        }
    }
    Ok(out)
}

struct Components {
    registry: Arc<RwLock<ComponentRegistry>>,
    note: ComponentID,
    seen: ComponentID,
    tag: ComponentID,
}

impl Components {
    fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let note = registry.register_gpu::<Note>().unwrap();
        let seen = registry.register_gpu::<Seen>().unwrap();
        let tag = registry.register::<Tag>().unwrap();
        Self {
            registry: Arc::new(RwLock::new(registry)),
            note,
            seen,
            tag,
        }
    }

    fn builder(&self) -> ModelBuilder {
        ModelBuilder::new()
            .with_component_registry(Arc::clone(&self.registry))
            .with_shards(EntityShards::new(3).unwrap())
    }

    /// Spawns one agent per note, in two archetypes.
    fn spawn(&self, model: &Model, notes: &[Note]) -> Vec<Entity> {
        let ecs = model.ecs();
        for (i, &note) in notes.iter().enumerate() {
            let mut bundle = Bundle::new();
            bundle.insert(self.note, note);
            bundle.insert(self.seen, Seen(0));
            if i % 3 == 0 {
                bundle.insert(self.tag, Tag(0));
            }
            ecs.world_ref().defer(Command::Spawn { bundle }).unwrap();
        }
        let events = ecs.apply_deferred_commands().unwrap();
        events.spawned.iter().map(|event| event.entity).collect()
    }

    fn seen(&self, model: &Model, agents: &[Entity]) -> Vec<u32> {
        let ecs = model.ecs().world_ref();
        let seen = |&agent| {
            ecs.read_entity_component::<Seen>(agent, self.seen)
                .unwrap()
                .0
        };
        agents.iter().map(seen).collect()
    }
}

const NOTE: &str = "struct Note { to: vec2<u32>, key: u32, x: f32, y: f32, value: u32 };
struct Params { entity_len: u32, archetype_base: u32 };
";

/// GPU system that emits `note[i]` with `value + add` if `keep` holds for `n`.
fn producer(
    c: &Components,
    id: SystemID,
    channel: ChannelID,
    used: GPUResourceUse,
    keep: &str,
    add: u32,
) -> Shader {
    let source = leak(format!(
        "{NOTE}
@group(0) @binding(0) var<storage, read> note: array<Note>;
@group(0) @binding(1) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read_write> raw: array<Note>;
@group(1) @binding(1) var<storage, read_write> flags: array<u32>;
@group(1) @binding(2) var<storage, read_write> control: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= params.entity_len) {{ return; }}
    var n = note[id.x];
    if (!({keep})) {{ return; }}
    let slot = params.archetype_base + id.x;
    n.value = n.value + {add}u;
    raw[slot] = n;
    flags[slot] = 1u;
}}"
    ));
    let mut shader = Shader::new(id, &[c.note], &[], source).uses(&[used]);
    shader.access.produces.insert(channel);
    shader
}

/// GPU system that mixes the message and the index word with the number of its row
/// into `Seen`.
fn consumer(c: &Components, id: SystemID, channel: ChannelID, used: GPUResourceUse) -> Shader {
    let source = leak(format!(
        "{NOTE}{WGSL_MESSAGE_CONTROL}
@group(0) @binding(0) var<storage, read_write> seen: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read> messages: array<Note>;
@group(1) @binding(1) var<storage, read> index: array<u32>;
@group(1) @binding(2) var<storage, read> control: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= params.entity_len) {{ return; }}
    let i = params.archetype_base + id.x;
    var mixed = control[SYREN_FINAL_COUNT] * 31u + control[SYREN_INDEX_WORDS];
    if (i < control[SYREN_FINAL_COUNT]) {{
        mixed = mixed * 31u + messages[i].value * 7u + messages[i].key;
    }}
    if (i < control[SYREN_INDEX_WORDS]) {{ mixed = mixed * 31u + index[i]; }}
    seen[id.x] = mixed;
}}"
    ));
    let mut shader = Shader::new(id, &[], &[c.seen], source).uses(&[used]);
    shader.access.consumes.insert(channel);
    shader
}

fn produces(channel: ChannelID) -> AccessSets {
    let mut access = AccessSets::default();
    access.produces.insert(channel);
    access
}

fn consumes(channel: ChannelID) -> AccessSets {
    let mut access = AccessSets::default();
    access.consumes.insert(channel);
    access
}

type Log = Arc<Mutex<Vec<Note>>>;

/// Who produces and consumes the messages of a [`Setup`].
#[derive(Clone, Copy, Debug)]
struct Roles {
    cpu_producer: bool,
    gpu_producer: bool,
    cpu_consumer: bool,
    gpu_consumer: bool,
}

/// A model with one message type and the systems of `roles`.
struct Setup {
    components: Components,
    model: Model,
    log: Log,
    recipients: Arc<Mutex<Vec<Entity>>>,
    agents: Vec<Entity>,
}

impl Setup {
    fn new(
        kind: Kind,
        roles: Roles,
        capacity: Capacity,
        options: GpuMessageOptions,
        notes: &[Note],
    ) -> Self {
        let components = Components::new();
        let mut builder = components.builder();
        let boundary = builder.message_boundary_id();
        let handle = register(&mut builder, kind, capacity, options).unwrap();
        let channel = handle.channel_id();
        let (log, recipients) = (Log::default(), Arc::new(Mutex::new(Vec::new())));
        if roles.cpu_producer {
            let notes = notes.to_vec();
            builder =
                builder.with_system(FnSystem::new(1, "emit", produces(channel), move |ecs| {
                    let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                    for &note in &notes {
                        messages.emit(handle.cpu(), note)?;
                    }
                    Ok(())
                }));
        }
        if roles.gpu_producer {
            let keep = "n.value % 4u != 1u";
            let used = handle.producer();
            builder = builder.with_system(producer(&components, 2, channel, used, keep, 10_000));
        }
        if roles.cpu_consumer {
            let (log, recipients) = (Arc::clone(&log), Arc::clone(&recipients));
            builder =
                builder.with_system(FnSystem::new(3, "read", consumes(channel), move |ecs| {
                    let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                    let recipients = recipients.lock().unwrap();
                    *log.lock().unwrap() = read_all(&messages, kind, handle.cpu(), &recipients)?;
                    Ok(())
                }));
        }
        if roles.gpu_consumer {
            builder = builder.with_system(consumer(&components, 4, channel, handle.consumer()));
        }
        let model = builder.build().unwrap();
        let agents = components.spawn(&model, notes);
        *recipients.lock().unwrap() = agents.clone();
        Self {
            components,
            model,
            log,
            recipients,
            agents,
        }
    }

    fn seen(&self) -> Vec<u32> {
        self.components.seen(&self.model, &self.agents)
    }

    fn messages(&self) -> Vec<Note> {
        self.log.lock().unwrap().clone()
    }
}

/// Entities that the first `n` spawns of a [`Setup`] create.
fn future_agents(n: usize) -> Vec<Entity> {
    let components = Components::new();
    let model = components.builder().build().unwrap();
    components.spawn(&model, &vec![note(0, Entity::from_raw(0)); n])
}

/// The `i`-th note of a sequence.
fn note(i: u32, to: Entity) -> Note {
    let mut random = i.wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
    random ^= random >> 15;
    let coordinate = |bits: u32, cells: f32| match bits % 64 {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        3 => -0.0,
        // Exactly on an edge, and next to it.
        4..=20 => (bits % 23) as f32 * CELL,
        21..=40 => f32::from_bits(((bits % 23) as f32 * CELL).to_bits().saturating_sub(1)),
        _ => (bits % 10_007) as f32 / 10_007.0 * cells * CELL,
    };
    Note {
        to: [to.to_raw() as u32, (to.to_raw() >> 32) as u32],
        key: random % BUCKETS,
        x: coordinate(random >> 3, 20.0),
        y: coordinate(random >> 9, 15.0),
        value: i,
    }
}

fn notes(n: usize) -> Vec<Note> {
    let agents = future_agents(n);
    (0..n as u32)
        .map(|i| note(i, agents[(i.wrapping_mul(7_919) as usize) % (n / 3 + 1)]))
        .collect()
}

/// Bytes, so that NaN equals itself.
fn bytes(notes: &[Note]) -> &[u8] {
    bytemuck::cast_slice(notes)
}

fn message_error(error: ECSError) -> MessagingError {
    match error {
        ECSError::Messaging(error) => *error,
        other => panic!("not a message error: {other}"),
    }
}

fn is_adapter_missing() -> bool {
    !gpu_available()
}

#[test]
fn every_route_gives_the_same_messages() {
    if is_adapter_missing() {
        return;
    }
    let producers = [(true, false), (false, true), (true, true)];
    let consumers = [(true, false), (false, true), (true, true)];
    // The last size needs three levels of sums in the kernels, for which one
    // combination of producers and consumers is enough.
    for n in [1, 5, 255, 1_000, 70_000] {
        let notes = notes(n);
        for kind in KINDS {
            for (cpu_producer, gpu_producer) in producers {
                for (cpu_consumer, gpu_consumer) in consumers {
                    let roles = Roles {
                        cpu_producer,
                        gpu_producer,
                        cpu_consumer,
                        gpu_consumer,
                    };
                    if n == 70_000
                        && !(cpu_producer && gpu_producer && cpu_consumer && gpu_consumer)
                    {
                        continue;
                    }
                    let capacity = Capacity::unbounded(4);
                    let run = |policy| {
                        let mut setup = Setup::new(kind, roles, capacity, options(policy), &notes);
                        for _ in 0..2 {
                            setup.model.tick().unwrap();
                        }
                        (setup.messages(), setup.seen())
                    };
                    let (cpu_messages, cpu_seen) = run(GpuFinalisePolicy::AlwaysCpu);
                    for policy in [GpuFinalisePolicy::AlwaysGpu, GpuFinalisePolicy::default()] {
                        let (messages, seen) = run(policy);
                        let case = format!("{n} {kind:?} {roles:?} {policy:?}");
                        assert!(bytes(&messages) == bytes(&cpu_messages), "{case}");
                        assert!(seen == cpu_seen, "{case}");
                    }
                    if cpu_consumer {
                        let emitted = notes.iter().filter(|note| note.value % 4 != 1).count();
                        let expected =
                            usize::from(cpu_producer) * n + usize::from(gpu_producer) * emitted;
                        assert_eq!(cpu_messages.len(), expected);
                    }
                }
            }
        }
    }
}

#[test]
fn messages_of_the_cpu_precede_those_of_the_gpu() {
    if is_adapter_missing() {
        return;
    }
    let roles = Roles {
        cpu_producer: true,
        gpu_producer: true,
        cpu_consumer: true,
        gpu_consumer: false,
    };
    let notes = notes(8);
    let mut setup = Setup::new(
        Kind::BruteForce,
        roles,
        Capacity::bounded(1, 14),
        GpuMessageOptions::default(),
        &notes,
    );
    setup.model.tick().unwrap();
    let values: Vec<u32> = setup.messages().iter().map(|note| note.value).collect();
    // Rows 0, 3 and 6 are in the archetype that was created first.
    let cpu = 0..8;
    let gpu = [0, 3, 6, 2, 4, 7].map(|i| 10_000 + i);
    assert_eq!(values, cpu.chain(gpu).collect::<Vec<_>>());
}

/// The cap counts messages, not slots, and is the same on both routes.
#[test]
fn the_capacity_limits_the_messages_of_all_producers_together() {
    if is_adapter_missing() {
        return;
    }
    let roles = Roles {
        cpu_producer: true,
        gpu_producer: true,
        cpu_consumer: true,
        gpu_consumer: false,
    };
    let notes = notes(8);
    for policy in [GpuFinalisePolicy::AlwaysCpu, GpuFinalisePolicy::AlwaysGpu] {
        for (max, fails) in [(14, false), (13, true)] {
            let capacity = Capacity::bounded(4, max);
            let mut setup = Setup::new(Kind::BruteForce, roles, capacity, options(policy), &notes);
            match setup.model.tick() {
                Ok(()) => assert!(!fails),
                Err(error) => {
                    let error = message_error(error);
                    let MessagingError::EmitCapacityExceeded {
                        len, max: limit, ..
                    } = error
                    else {
                        panic!("{error}");
                    };
                    assert_eq!((len, limit, fails), (14, max, true));
                }
            }
        }
    }
}

#[test]
fn an_invalid_bucket_is_the_same_error_on_every_route() {
    if is_adapter_missing() {
        return;
    }
    let mut notes = notes(100);
    notes[42].key = BUCKETS + 5;
    notes[50].key = u32::MAX;
    for gpu_producer in [false, true] {
        for policy in [GpuFinalisePolicy::AlwaysCpu, GpuFinalisePolicy::AlwaysGpu] {
            let roles = Roles {
                cpu_producer: !gpu_producer,
                gpu_producer,
                cpu_consumer: false,
                gpu_consumer: true,
            };
            let capacity = Capacity::unbounded(4);
            let mut setup = Setup::new(Kind::Bucket, roles, capacity, options(policy), &notes);
            for _ in 0..2 {
                let error = message_error(setup.model.tick().unwrap_err());
                let MessagingError::BucketKeyOutOfRange { key, max } = error else {
                    panic!("{error}");
                };
                assert_eq!((key, max), (BUCKETS + 5, BUCKETS));
            }
        }
    }
}

/// Recipients that are not entities of the world are delivered to like others.
#[test]
fn recipients_that_do_not_exist_have_inboxes_too() {
    if is_adapter_missing() {
        return;
    }
    let mut notes = notes(40);
    let absent = Entity::from_raw(u64::MAX - 1);
    for i in [3, 17] {
        notes[i].to = [absent.to_raw() as u32, (absent.to_raw() >> 32) as u32];
    }
    for gpu_producer in [false, true] {
        let roles = Roles {
            cpu_producer: !gpu_producer,
            gpu_producer,
            cpu_consumer: true,
            gpu_consumer: true,
        };
        let run = |policy| {
            let capacity = Capacity::unbounded(4);
            let mut setup = Setup::new(Kind::Targeted, roles, capacity, options(policy), &notes);
            setup.recipients.lock().unwrap().push(absent);
            setup.model.tick().unwrap();
            (setup.messages(), setup.seen())
        };
        let (messages, seen) = run(GpuFinalisePolicy::AlwaysGpu);
        let (cpu_messages, cpu_seen) = run(GpuFinalisePolicy::AlwaysCpu);
        assert_eq!(bytes(&messages), bytes(&cpu_messages));
        assert_eq!(seen, cpu_seen);
        assert!(messages.iter().any(|note| note.recipient() == absent));
    }
}

/// Slots are reserved per dispatch, also if the producers run in different stages;
/// the order is by system id either way.
#[test]
fn producers_do_not_overwrite_each_other() {
    if is_adapter_missing() {
        return;
    }
    for policy in [GpuFinalisePolicy::AlwaysCpu, GpuFinalisePolicy::AlwaysGpu] {
        for last_first in [false, true] {
            let c = Components::new();
            let mut builder = c.builder();
            let boundary = builder.message_boundary_id();
            let capacity = Capacity::bounded(8, 64);
            let handle =
                register(&mut builder, Kind::BruteForce, capacity, options(policy)).unwrap();
            let (channel, used) = (handle.channel_id(), handle.producer());
            let log = Log::default();
            let seen = Arc::clone(&log);
            builder = builder
                .with_system(producer(&c, 1, channel, used, "true", 100))
                .with_system(producer(&c, 2, channel, used, "n.value != 1u", 200))
                .with_system(FnSystem::new(3, "read", consumes(channel), move |ecs| {
                    let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                    *seen.lock().unwrap() = messages.brute_force(handle.cpu())?.collect();
                    Ok(())
                }));
            if last_first {
                builder = builder.with_ordering(1, 2);
            }
            let mut model = builder.build().unwrap();
            c.spawn(&model, &notes(4));
            for _ in 0..3 {
                model.tick().unwrap();
                let values: Vec<u32> = log.lock().unwrap().iter().map(|n| n.value).collect();
                assert_eq!(values, [100, 103, 101, 102, 200, 203, 202], "{last_first}");
            }
        }
    }
}

#[test]
fn a_system_may_consume_one_type_and_produce_another() {
    if is_adapter_missing() {
        return;
    }
    let c = Components::new();
    let mut builder = c.builder();
    let boundary = builder.message_boundary_id();
    let notes_handle = builder
        .register_gpu_brute_force_message::<Note>(Capacity::unbounded(1))
        .unwrap();
    let replies = builder
        .register_gpu_brute_force_message::<Reply>(Capacity::unbounded(1))
        .unwrap();
    let source = leak(format!(
        "{NOTE}
@group(0) @binding(0) var<storage, read> seen: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read_write> raw: array<u32>;
@group(1) @binding(1) var<storage, read_write> flags: array<u32>;
@group(1) @binding(3) var<storage, read> messages: array<Note>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= params.entity_len) {{ return; }}
    let slot = params.archetype_base + id.x;
    raw[slot] = messages[slot].value * 2u;
    flags[slot] = 1u;
}}"
    ));
    let uses = [replies.producer(), notes_handle.consumer()];
    let mut shader = Shader::new(2, &[c.seen], &[], source).uses(&uses);
    shader.access.consumes.insert(notes_handle.channel_id());
    shader.access.produces.insert(replies.channel_id());
    let notes = notes(50);
    let emitted = notes.clone();
    let log = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&log);
    let mut model = builder
        .with_system(FnSystem::new(
            1,
            "emit",
            produces(notes_handle.channel_id()),
            move |ecs| {
                let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                for &note in &emitted {
                    messages.emit(notes_handle.cpu(), note)?;
                }
                Ok(())
            },
        ))
        .with_system(shader)
        .with_system(FnSystem::new(
            3,
            "read",
            consumes(replies.channel_id()),
            move |ecs| {
                let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                *seen.lock().unwrap() = messages.brute_force(replies.cpu())?.collect();
                Ok(())
            },
        ))
        .build()
        .unwrap();
    c.spawn(&model, &notes);
    model.tick().unwrap();
    let expected: Vec<Reply> = (0..50).map(|i| Reply(2 * i)).collect();
    assert_eq!(*log.lock().unwrap(), expected);
}

/// Builds a model whose GPU system appends a message for every row.
fn appending(policy: GpuFinalisePolicy, max: usize, rows: usize) -> (Model, Log) {
    let c = Components::new();
    let mut builder = c.builder();
    let boundary = builder.message_boundary_id();
    let options = GpuMessageOptions {
        emission_mode: GpuEmissionMode::AppendUnordered,
        finalise_policy: policy,
    };
    let capacity = Capacity::bounded(1, max);
    let handle = register(&mut builder, Kind::Bucket, capacity, options).unwrap();
    let source = leak(format!(
        "{NOTE}{WGSL_MESSAGE_CONTROL}
@group(0) @binding(0) var<storage, read> note: array<Note>;
@group(0) @binding(1) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read_write> raw: array<Note>;
@group(1) @binding(2) var<storage, read_write> control: array<atomic<u32>>;
{WGSL_APPEND_SLOT}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= params.entity_len) {{ return; }}
    let slot = syren_append_slot();
    if (slot != 0xffffffffu) {{ raw[slot] = note[id.x]; }}
}}"
    ));
    let mut shader = Shader::new(1, &[c.note], &[], source).uses(&[handle.producer()]);
    shader.access.produces.insert(handle.channel_id());
    let log = Log::default();
    let seen = Arc::clone(&log);
    let model = builder
        .with_system(shader)
        .with_system(FnSystem::new(
            2,
            "read",
            consumes(handle.channel_id()),
            move |ecs| {
                let messages = ecs.boundary::<MessageBufferSet>(boundary)?;
                *seen.lock().unwrap() = read_all(&messages, Kind::Bucket, handle.cpu(), &[])?;
                Ok(())
            },
        ))
        .build()
        .unwrap();
    c.spawn(&model, &notes(rows));
    (model, log)
}

#[test]
fn appended_messages_are_delivered_up_to_the_capacity() {
    if is_adapter_missing() {
        return;
    }
    for policy in [GpuFinalisePolicy::AlwaysCpu, GpuFinalisePolicy::AlwaysGpu] {
        let (mut model, log) = appending(policy, 300, 200);
        for _ in 0..2 {
            model.tick().unwrap();
            let mut values: Vec<u32> = log.lock().unwrap().iter().map(|n| n.value).collect();
            values.sort_unstable();
            assert_eq!(values, (0..200).collect::<Vec<_>>());
        }
        let (mut model, _) = appending(policy, 199, 200);
        let error = message_error(model.tick().unwrap_err());
        assert!(
            matches!(
                error,
                MessagingError::GpuEmitCapacityExceeded {
                    len: 200,
                    max: 199,
                    ..
                }
            ),
            "{error}"
        );
    }
}

#[test]
fn registrations_the_gpu_cannot_serve_are_rejected() {
    let append = GpuMessageOptions {
        emission_mode: GpuEmissionMode::AppendUnordered,
        ..GpuMessageOptions::default()
    };
    let mut builder = ModelBuilder::new();
    let error = register(&mut builder, Kind::Bucket, Capacity::unbounded(8), append).unwrap_err();
    assert!(matches!(
        error,
        ModelError::Messaging(MessagingError::AppendNeedsCapacity { .. })
    ));
    // Nothing of the failed registration remains.
    let notes = builder
        .register_gpu_brute_force_message::<Note>(Capacity::unbounded(8))
        .unwrap();
    let replies = builder
        .register_gpu_brute_force_message::<Reply>(Capacity::unbounded(8))
        .unwrap();
    assert_eq!((notes.producer().id, replies.producer().id), (0, 1));
    builder.build().unwrap();
}
