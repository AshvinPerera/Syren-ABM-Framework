//! GPU systems and GPU messages. Skipped without an adapter; see `gpu_support`.

#![cfg(feature = "gpu")]

mod gpu_support;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gpu_support::*;
use syren::gpu::{
    GPUBindingDesc, GPUBindingKind, GPUBindingSet, GPUContext, GPUResource, GPUResourceUse,
};
use syren::{
    AccessSets, Command, ComponentID, ECSReference, ECSResult, ExecutionError, FnSystem, GpuLimit,
    Scheduler, SystemID,
};

/// Number of rows that needs more workgroups of one invocation than a device
/// dispatches at once.
const MANY_ROWS: u32 = 70_000;

#[test]
fn rows_beyond_the_workgroup_limit_are_dispatched_in_parts() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a(0..MANY_ROWS);
    for tick in 1..=2 {
        world
            .run(Shader::new(1, &[], &[world.a], increment(1)).own_row_only())
            .unwrap();
        let expected: Vec<u32> = (0..MANY_ROWS).map(|v| v + tick).collect();
        assert!(world.read_a(&agents) == expected);
    }

    // `archetype_base` counts the rows before the part.
    let source = r#"
struct Params { entity_len: u32, archetype_base: u32 };
@group(0) @binding(0) var<storage, read_write> column: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.entity_len) { column[id.x] = params.archetype_base + id.x; }
}
"#;
    world
        .run(Shader::new(1, &[], &[world.a], source).own_row_only())
        .unwrap();
    let mut values = world.read_a(&agents);
    values.sort_unstable();
    assert!(values == (0..MANY_ROWS).collect::<Vec<_>>());
}

/// A shader that may read other rows is never split.
#[test]
fn rows_beyond_the_workgroup_limit_are_an_error_by_default() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a(0..MANY_ROWS);
    let error = world
        .run(Shader::new(1, &[], &[world.a], increment(1)))
        .unwrap_err();
    let ExecutionError::GpuLimitExceeded { limit } = execution_error(error) else {
        panic!("not a limit error");
    };
    let GpuLimit {
        needed,
        limit,
        remedy,
        ..
    } = *limit;
    assert!(needed == u64::from(MANY_ROWS) && limit < needed);
    let remedy = remedy.unwrap();
    assert!(remedy.contains("workgroup size of at least 2"), "{remedy}");
    assert!(world.read_a(&agents) == (0..MANY_ROWS).collect::<Vec<_>>());

    world
        .run(Shader::new(1, &[], &[world.a], increment(2)))
        .unwrap();
    assert!(world.read_a(&agents) == (1..=MANY_ROWS).collect::<Vec<_>>());
}

#[test]
fn the_workgroup_size_is_the_shaders() {
    if !gpu_available() {
        return;
    }
    for size in [1, 7, 64, 256] {
        let world = World::new();
        let agents = world.spawn_a(std::iter::repeat_n(0, 1_000));
        world
            .run(Shader::new(1, &[], &[world.a], increment(size)))
            .unwrap();
        assert!(world.read_a(&agents).iter().all(|&v| v == 1), "{size}");
    }
}

#[test]
fn invalid_shaders_are_errors_and_other_worlds_keep_working() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([1, 2]);
    // Syntax, a missing entry point, and a binding the system does not have.
    let wrong_binding = r#"
@group(0) @binding(5) var<storage, read_write> column: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { column[id.x] = 1u; }
"#;
    for (source, is_mismatch) in [
        ("not wgsl", true),
        ("fn other() {}", true),
        (wrong_binding, false),
    ] {
        let error = world
            .run(Shader::new(1, &[], &[world.a], source))
            .unwrap_err();
        match execution_error(error) {
            ExecutionError::GpuShaderMismatch { .. } => assert!(is_mismatch),
            ExecutionError::GpuDispatchFailed { .. } => assert!(!is_mismatch),
            other => panic!("{other}"),
        }
    }
    assert_eq!(world.read_a(&agents), [1, 2]);

    for world in [world, World::new()] {
        let agents = world.spawn_a([10]);
        world
            .run(Shader::new(1, &[], &[world.a], increment(64)))
            .unwrap();
        assert_eq!(world.read_a(&agents), [11]);
    }
}

fn reading(id: ComponentID) -> AccessSets {
    let mut access = AccessSets::default();
    access.read.set(id);
    access
}

fn cpu(
    id: SystemID,
    access: AccessSets,
    body: impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static,
) -> FnSystem<impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static> {
    FnSystem::new(id, "cpu", access, body)
}

/// Systems 1, 2, … of the list, each with a boundary to the next.
macro_rules! chain {
    ($($system:expr),+ $(,)?) => {{
        let mut scheduler = Scheduler::new();
        let mut id = 0;
        $(
            id += 1;
            scheduler.add_system($system);
            if id > 1 {
                scheduler.add_ordering(id, id - 1);
            }
        )+
        scheduler
    }};
}

#[test]
fn rows_that_structural_changes_moved_are_uploaded() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a((1..=6).map(|i| 100 * i));
    let tick = || {
        world
            .run(Shader::new(1, &[], &[world.a], increment(64)))
            .unwrap()
    };
    let add = |agent| {
        let ecs = world.manager.world_ref();
        ecs.with_exclusive(|data| data.add_component(agent, world.tag, Box::new(Tag(1))))
            .unwrap()
    };
    tick();
    add(agents[0]);
    tick();
    add(agents[1]);
    tick();
    assert_eq!(world.read_a(&agents), [103, 203, 303, 403, 503, 603]);

    // The same through every command that moves or changes rows.
    let spawn = |value| world.spawn_a([value])[0];
    let mut kept = vec![agents[2], agents[4], agents[5]];
    world.defer(Command::Despawn { entity: agents[3] });
    world.defer(Command::Set {
        entity: agents[2],
        component_id: world.a,
        value: Box::new(A(900)),
    });
    world.drain();
    kept.push(spawn(10));
    tick();
    assert_eq!(world.read_a(&kept), [901, 504, 604, 11]);
    world.defer(Command::AddComponentBatch {
        entities: vec![kept[1], kept[2]],
        component_id: world.b,
        values: Box::new(vec![B(1), B(2)]),
        len: 2,
    });
    world.defer(Command::RemoveComponentBatch {
        entities: vec![agents[0], agents[1]],
        component_id: world.tag,
    });
    world.drain();
    tick();
    assert_eq!(world.read_a(&kept), [902, 505, 605, 12]);
    assert_eq!(world.read_a(&agents[..2]), [105, 205]);
    world.defer(Command::DespawnBatch {
        entities: vec![kept[0], agents[0]],
    });
    world.defer(Command::Remove {
        entity: kept[1],
        component_id: world.b,
    });
    world.drain();
    tick();
    assert_eq!(world.read_a(&kept[1..]), [506, 606, 13]);
    assert_eq!(world.read_a(&agents[1..2]), [206]);
}

#[test]
fn archetypes_of_several_chunks_keep_their_values_when_they_grow() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let mut expected = Vec::new();
    let mut agents = Vec::new();
    let mut scheduler = Scheduler::new();
    scheduler.add_system(Shader::new(1, &[], &[world.a], increment(64)));
    for round in 0..4u32 {
        for i in 0..20_000 {
            world.defer_spawn(|w, bundle| {
                bundle.insert(w.a, A(round * 100_000 + i));
                if i % 2 == 0 {
                    bundle.insert(w.b, B(7));
                }
            });
            expected.push(round * 100_000 + i);
        }
        agents.extend(world.drain());
        world.manager.run(&mut scheduler).unwrap();
        expected.iter_mut().for_each(|v| *v += 1);
        assert!(world.read_a(&agents) == expected, "round {round}");
    }
}

#[test]
fn a_failed_run_keeps_what_the_gpu_systems_before_it_wrote() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([100, 200]);
    world.defer_spawn(|w, bundle| bundle.insert(w.cpu_only, CpuOnly(1)));
    world.drain();
    let mut failing = Scheduler::new();
    failing.add_system(Shader::new(1, &[], &[world.a], increment(64)));
    failing.add_system(Shader::new(2, &[], &[world.cpu_only], increment(64)));
    let mut idle = Scheduler::new();
    idle.add_system(cpu(9, AccessSets::default(), |_| Ok(())));
    let error = world.manager.run(&mut failing).unwrap_err();
    assert!(matches!(
        execution_error(error),
        ExecutionError::GpuUnsupportedComponent { .. }
    ));
    assert_eq!(world.read_a(&agents), [101, 201]);

    let ecs = world.manager.world_ref();
    let query = ecs.query().unwrap().write::<A>().unwrap().build().unwrap();
    ecs.for_each_w1::<A>(query, |a| a.0 += 5_000).unwrap();
    world.manager.run(&mut idle).unwrap();
    assert_eq!(world.read_a(&agents), [5_101, 5_201]);
    world.manager.run(&mut failing).unwrap_err();
    let later = world.spawn_a([777, 777]);
    world.manager.run(&mut idle).unwrap();
    assert_eq!(world.read_a(&agents), [5_102, 5_202]);
    assert_eq!(world.read_a(&later), [777, 777]);
}

#[test]
fn a_panicking_run_gives_up_what_is_on_the_device() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([100, 200]);
    let mut panicking = chain![
        Shader::new(1, &[], &[world.a], increment(64)),
        cpu(2, AccessSets::default(), |_| panic!("expected")),
    ];
    let run = std::panic::AssertUnwindSafe(|| world.manager.run(&mut panicking));
    assert!(std::panic::catch_unwind(run).is_err());
    assert_eq!(world.read_a(&agents), [100, 200]);
    world
        .run(Shader::new(1, &[], &[world.a], increment(64)))
        .unwrap();
    assert_eq!(world.read_a(&agents), [101, 201]);
}

#[test]
fn cpu_stages_read_and_write_what_gpu_systems_wrote() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([100, 200]);
    let mut writing = AccessSets::default();
    writing.write.set(world.a);
    let mut scheduler = chain![
        Shader::new(1, &[], &[world.a], increment(64)),
        cpu(2, writing, |ecs| {
            let query = ecs.query()?.write::<A>()?.build()?;
            ecs.for_each_w1::<A>(query, |a| a.0 *= 10)
        }),
        Shader::new(3, &[], &[world.a], increment(64)),
        Shader::new(4, &[], &[world.a], increment(64)),
    ];
    for expected in [[1_012, 2_012], [10_132, 20_132]] {
        world.manager.run(&mut scheduler).unwrap();
        assert_eq!(world.read_a(&agents), expected);
    }
}

#[test]
fn commands_between_gpu_systems_apply_to_what_they_wrote() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([100, 200, 300]);
    let (a, tag) = (world.a, world.tag);
    let (first, second) = (agents[0], agents[1]);
    let mut scheduler = chain![
        Shader::new(1, &[], &[a], increment(64)),
        cpu(2, AccessSets::default(), move |ecs| {
            ecs.defer(Command::Set {
                entity: second,
                component_id: a,
                value: Box::new(A(5)),
            })?;
            ecs.defer(Command::Add {
                entity: first,
                component_id: tag,
                value: Box::new(Tag(0)),
            })
        }),
        Shader::new(3, &[], &[a], increment(64)),
    ];
    world.manager.run(&mut scheduler).unwrap();
    assert_eq!(world.read_a(&agents), [102, 6, 302]);
}

#[test]
fn exclusive_access_between_gpu_systems_sees_what_they_wrote() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([100, 200]);
    let (a, first) = (world.a, agents[0]);
    let mut scheduler = chain![
        Shader::new(1, &[], &[a], increment(64)),
        cpu(2, AccessSets::default(), move |ecs| {
            ecs.with_exclusive(|data| {
                assert_eq!(data.read_component::<A>(first, a)?.0, 101);
                Ok(())
            })
        }),
        Shader::new(3, &[], &[a], increment(64)),
    ];
    world.manager.run(&mut scheduler).unwrap();
    assert_eq!(world.read_a(&agents), [102, 202]);
}

#[test]
fn undeclared_reads_of_what_a_gpu_system_wrote_fail_or_are_served() {
    if !gpu_available() {
        return;
    }
    let world = Arc::new(World::new());
    let agent = world.spawn_a([100])[0];
    let outside = Arc::clone(&world);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let mut scheduler = chain![
        Shader::new(1, &[], &[world.a], increment(64)),
        cpu(2, AccessSets::default(), move |_| {
            // Not through the system's own handle, which would refuse.
            let ecs = outside.manager.world_ref();
            let direct = ecs.read_entity_component::<A>(agent, outside.a);
            let query = ecs.query()?.read::<A>()?.build()?;
            let queried = ecs.for_each_r1::<A>(query, |_| {});
            let mut log = log.lock().unwrap();
            log.push(direct.map(|a| a.0).map_err(execution_error));
            log.push(queried.map(|()| 0).map_err(execution_error));
            Ok(())
        }),
        cpu(3, reading(world.a), |_| Ok(())),
    ];
    world.manager.run(&mut scheduler).unwrap();
    let mut first = std::mem::take(&mut *seen.lock().unwrap()).into_iter();
    let not_synced = |r| matches!(r, Err(ExecutionError::GpuColumnNotSynced { .. }));
    assert!(first.next().is_some_and(not_synced) && first.next().is_some_and(not_synced));

    scheduler.allow_undeclared_access(true);
    world.manager.run(&mut scheduler).unwrap();
    let second = std::mem::take(&mut *seen.lock().unwrap());
    assert!(matches!(second[..], [Ok(102), Ok(0)]));
}

/// A buffer of one `u32` that counts its downloads.
struct Counter {
    buffer: Option<wgpu::Buffer>,
    downloads: Arc<AtomicUsize>,
}

impl GPUResource for Counter {
    fn name(&self) -> &str {
        "counter"
    }
    fn create_gpu(&mut self, ctx: &GPUContext) -> ECSResult<()> {
        self.buffer = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }));
        Ok(())
    }
    fn upload(&mut self, _: &GPUContext) -> ECSResult<()> {
        Ok(())
    }
    fn download(&mut self, _: &GPUContext) -> ECSResult<()> {
        self.downloads.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn bindings(&self, _: GPUBindingSet) -> &[GPUBindingDesc] {
        &[GPUBindingDesc {
            kind: GPUBindingKind::StorageReadWrite,
        }]
    }
    fn encode_bind_group_entries<'a>(
        &'a self,
        _: GPUBindingSet,
        base: u32,
        out: &mut Vec<wgpu::BindGroupEntry<'a>>,
    ) -> ECSResult<()> {
        out.extend(self.buffer.iter().map(|buffer| wgpu::BindGroupEntry {
            binding: base,
            resource: buffer.as_entire_binding(),
        }));
        Ok(())
    }
    fn binding_generation(&self) -> u64 {
        u64::from(self.buffer.is_some())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Shader that applies `statement` to the counter `c` and the first row of `A`.
fn counting(statement: &str) -> &'static str {
    leak(format!(
        r#"
@group(0) @binding(0) var<storage, read_write> a: array<u32>;
@group(1) @binding(0) var<storage, read_write> c: u32;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x == 0u) {{ {statement} }} else {{ a[id.x] = 0u; }}
}}
"#
    ))
}

#[test]
fn only_resources_declared_as_written_are_downloaded() {
    if !gpu_available() {
        return;
    }
    for (written, expected) in [(false, 0), (true, 3)] {
        let world = World::new();
        world.spawn_a([1]);
        let downloads = Arc::new(AtomicUsize::new(0));
        let ecs = world.manager.world_ref();
        let counter = ecs
            .register_gpu_resource(Counter {
                buffer: None,
                downloads: Arc::clone(&downloads),
            })
            .unwrap();
        let used = match written {
            true => GPUResourceUse::write(counter),
            false => GPUResourceUse::read(counter),
        };
        for _ in 0..3 {
            world
                .run(Shader::new(1, &[], &[world.a], counting("a[0] = c;")).uses(&[used]))
                .unwrap();
        }
        assert_eq!(downloads.load(Ordering::Relaxed), expected);
    }
}

/// Systems that share nothing but a resource run in id order, also when the
/// second one starts a longer chain of systems.
#[test]
fn systems_that_share_a_resource_run_in_id_order() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([1, 1]);
    let other = {
        world.defer_spawn(|w, bundle| bundle.insert(w.b, B(0)));
        world.drain()
    };
    let ecs = world.manager.world_ref();
    let counter = ecs
        .register_gpu_resource(Counter {
            buffer: None,
            downloads: Arc::default(),
        })
        .unwrap();
    let write = [GPUResourceUse::write(counter)];
    let mut scheduler = Scheduler::new();
    scheduler
        .add_system(Shader::new(2, &[], &[world.b], counting("c = c * 10u + 2u;")).uses(&write));
    scheduler
        .add_system(Shader::new(1, &[], &[world.a], counting("c = c * 10u + 1u;")).uses(&write));
    scheduler.add_system(cpu(3, AccessSets::default(), |_| Ok(())));
    scheduler.add_ordering(3, 2);
    scheduler.add_system(
        Shader::new(4, &[], &[world.a], counting("a[0] = c;"))
            .uses(&[GPUResourceUse::read(counter)]),
    );
    world.manager.run(&mut scheduler).unwrap();
    assert_eq!(world.read_a(&agents), [12, 0]);
    assert_eq!(other.len(), 1);
}
