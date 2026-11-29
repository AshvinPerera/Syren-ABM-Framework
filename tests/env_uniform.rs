//! Environment values in uniform buffers of GPU systems.

#![cfg(all(feature = "gpu", feature = "model"))]

mod gpu_support;

use std::sync::{Arc, RwLock};

use gpu_support::{gpu_available, leak, Shader, A};
use syren::environment::{
    EnvKey, EnvUniformLayout, Environment, EnvironmentBuilder, EnvironmentError,
};
use syren::gpu::GPUResourceUse;
use syren::model::{Model, ModelBuilder, ModelError};
use syren::{
    AccessSets, Bundle, Command, ComponentID, ComponentRegistry, ECSResult, Entity, ExecutionError,
    FnSystem, SystemID,
};

fn environment() -> Arc<Environment> {
    EnvironmentBuilder::new()
        .register("a f32", 1.5_f32)
        .unwrap()
        .register("wind", [2.0_f32, 3.0])
        .unwrap()
        .register("flag", true)
        .unwrap()
        .register("cell", [4_i32, -5, 6])
        .unwrap()
        .register("rate", 0.1_f64)
        .unwrap()
        .register("mask", [7_u32, 8, 9, 10])
        .unwrap()
        .register("seed", 11_u32)
        .unwrap()
        .build()
        .unwrap()
}

/// A layout with fields of every size and alignment.
fn layout(e: &Environment) -> EnvUniformLayout {
    EnvUniformLayout::new()
        .include(e.env_key::<f32>("a f32").unwrap())
        .unwrap()
        .include(e.env_key::<[f32; 2]>("wind").unwrap())
        .unwrap()
        .include_bool_as_u32(e.env_key::<bool>("flag").unwrap())
        .unwrap()
        .include(e.env_key::<[i32; 3]>("cell").unwrap())
        .unwrap()
        .include_f64_as_f32(e.env_key::<f64>("rate").unwrap())
        .unwrap()
        .include(e.env_key::<[u32; 4]>("mask").unwrap())
        .unwrap()
        .include(e.env_key::<u32>("seed").unwrap())
        .unwrap()
}

/// The declaration that is generated has the offsets that WGSL gives its fields.
#[test]
fn the_fields_are_where_wgsl_expects_them() {
    let layout = layout(&environment());
    let source = layout.wgsl_struct("Env")
        + "@group(0) @binding(0) var<uniform> env: Env;
        @compute @workgroup_size(1) fn main() { _ = env.seed; }";
    let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
    let members = module
        .types
        .iter()
        .find_map(|(_, ty)| match &ty.inner {
            wgpu::naga::TypeInner::Struct { members, .. } => Some(members.clone()),
            _ => None,
        })
        .unwrap();
    let offsets: Vec<u32> = members.iter().map(|member| member.offset).collect();
    assert_eq!(offsets, [0, 8, 16, 32, 44, 48, 64]);
    let names: Vec<_> = members.iter().flat_map(|m| m.name.as_deref()).collect();
    assert_eq!(
        names,
        ["a_f32", "wind", "flag", "cell", "rate", "mask", "seed"]
    );
    assert_eq!(layout.byte_size(), 80);
}

#[test]
fn invalid_layouts_are_rejected() {
    let (e, other) = (environment(), environment());
    let seed = |e: &Environment| e.env_key::<u32>("seed").unwrap();
    let mixed = EnvUniformLayout::new()
        .include(seed(&e))
        .unwrap()
        .include(seed(&other));
    assert!(matches!(
        mixed.err(),
        Some(EnvironmentError::ForeignKey { .. })
    ));
    assert!(matches!(
        e.env_key::<u32>("a f32"),
        Err(EnvironmentError::TypeMismatch { .. })
    ));
    assert!(matches!(
        layout(&e).validate_byte_size(64).err(),
        Some(EnvironmentError::UniformLayoutMismatch {
            expected: 64,
            actual: 80
        })
    ));
    assert!(matches!(
        EnvUniformLayout::new().build(Arc::clone(&e)).err(),
        Some(EnvironmentError::EmptyUniform)
    ));
    assert!(matches!(
        layout(&other).build(e).err(),
        Some(EnvironmentError::ForeignKey { .. })
    ));
    let mut builder = ModelBuilder::new();
    assert!(matches!(
        builder.register_env_uniform(layout(&other)),
        Err(ModelError::Environment(EnvironmentError::ForeignKey { .. }))
    ));
}

/// A model in which a GPU system copies a uniform value to component `A`.
struct Setup {
    builder: ModelBuilder,
    a: ComponentID,
    width: EnvKey<u32>,
    used: GPUResourceUse,
}

impl Setup {
    fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let a = registry.register_gpu::<A>().unwrap();
        let registry = Arc::new(RwLock::new(registry));
        let mut builder = ModelBuilder::new().with_component_registry(registry);
        let rate = builder.register_environment("rate", 0.5_f32).unwrap();
        let width = builder.register_environment("width", 100_u32).unwrap();
        let layout = EnvUniformLayout::new().include(rate).unwrap();
        let layout = layout.include(width).unwrap();
        let used = builder.register_env_uniform(layout).unwrap();
        Self {
            builder,
            a,
            width,
            used,
        }
    }

    /// GPU system that writes `width` to every `A`.
    fn reader(&self, id: SystemID, declares: bool) -> Shader {
        let source = leak(
            "struct Env { rate: f32, width: u32 };
            @group(0) @binding(0) var<storage, read_write> values: array<u32>;
            @group(1) @binding(0) var<uniform> env: Env;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x < arrayLength(&values)) { values[id.x] = env.width; }
            }"
            .to_owned(),
        );
        let mut shader = Shader::new(id, &[], &[self.a], source).uses(&[self.used]);
        if declares {
            shader.access.env_read.insert(self.width.channel_id());
            shader.access.env_read.insert(self.width.channel_id() - 1);
        }
        shader
    }
}

fn spawn(model: &Model, a: ComponentID) -> Entity {
    let mut bundle = Bundle::new();
    bundle.insert(a, A(0));
    let ecs = model.ecs();
    ecs.world_ref().defer(Command::Spawn { bundle }).unwrap();
    ecs.apply_deferred_commands().unwrap().spawned[0].entity
}

#[test]
fn every_dispatch_sees_the_last_write() {
    if !gpu_available() {
        return;
    }
    let setup = Setup::new();
    let (a, width) = (setup.a, setup.width);
    let reader = setup.reader(2, true);
    let mut model = setup
        .builder
        .with_system(
            FnSystem::new(
                1,
                "write",
                AccessSets::default(),
                move |ecs| -> ECSResult<()> {
                    if ecs.run_context().tick == 1 {
                        ecs.env()?.set(width, 7)?;
                    }
                    Ok(())
                },
            )
            .writes_env(width.channel_id()),
        )
        .with_system(reader)
        .build()
        .unwrap();
    let agent = spawn(&model, a);
    let read = |model: &Model| {
        let ecs = model.ecs().world_ref();
        ecs.read_entity_component::<A>(agent, a).unwrap().0
    };
    model.tick().unwrap();
    assert_eq!(read(&model), 100);
    // Written by a CPU system in the same tick, then by the host between ticks.
    model.tick().unwrap();
    assert_eq!(read(&model), 7);
    model.environment().set("width", 9_u32).unwrap();
    model.tick().unwrap();
    assert_eq!(read(&model), 9);
}

#[test]
fn a_system_must_declare_the_keys_of_its_uniform() {
    let setup = Setup::new();
    let reader = setup.reader(2, false);
    let error = setup.builder.with_system(reader).build().err().unwrap();
    assert!(matches!(
        error,
        ModelError::Environment(EnvironmentError::UndeclaredAccess {
            system_id: 2,
            key: "rate",
            ..
        })
    ));
}

/// The largest uniform buffers have 64 KiB on most devices.
#[test]
fn a_uniform_beyond_the_limit_is_an_error() {
    if !gpu_available() {
        return;
    }
    let mut registry = ComponentRegistry::new();
    let a = registry.register_gpu::<A>().unwrap();
    let registry = Arc::new(RwLock::new(registry));
    let mut builder = ModelBuilder::new().with_component_registry(registry);
    let big = builder.register_environment("big", [0_u32; 4]).unwrap();
    let mut layout = EnvUniformLayout::new();
    for _ in 0..70_000 {
        layout = layout.include(big).unwrap();
    }
    let used = builder.register_env_uniform(layout).unwrap();
    let mut shader = Shader::new(1, &[], &[a], gpu_support::increment(64)).uses(&[used]);
    shader.access.env_read.insert(big.channel_id());
    let mut model = builder.with_system(shader).build().unwrap();
    let _ = spawn(&model, a);
    let Err(error) = model.tick() else {
        eprintln!("the adapter has a larger limit");
        return;
    };
    match gpu_support::execution_error(error) {
        ExecutionError::GpuLimitExceeded { limit } => assert_eq!(limit.needed, 1_120_000),
        other => panic!("{other}"),
    }
}
