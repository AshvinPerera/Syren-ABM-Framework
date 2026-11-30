//! Worlds and systems shared by the GPU tests.

// Each test target compiles this module and uses a part of it.
#![allow(dead_code)]

use std::sync::{Arc, Mutex, RwLock};

use syren::advanced::EntityShards;
use syren::{
    AccessSets, Bundle, Command, ComponentID, ComponentRegistry, ECSError, ECSManager,
    ECSReference, ECSResult, Entity, ExecutionError, GPUPod, GPUResourceUse, GpuSystem, Scheduler,
    System, SystemBackend, SystemID,
};

/// Whether GPU tests can run. Without an adapter they are skipped, unless the
/// environment variable `SYREN_REQUIRE_GPU` is set. `SYREN_GPU_BACKEND` and
/// `SYREN_GPU_ADAPTER` select the backend and the adapter.
pub fn gpu_available() -> bool {
    static CONFIGURED: Mutex<bool> = Mutex::new(false);
    let mut configured = CONFIGURED.lock().unwrap();
    if !*configured {
        let mut options = syren::gpu::GpuOptions::default();
        if let Ok(backend) = std::env::var("SYREN_GPU_BACKEND") {
            options.backends = wgpu::Backends::from_comma_list(&backend);
        }
        options.adapter_name = std::env::var("SYREN_GPU_ADAPTER").ok();
        syren::gpu::configure(options).unwrap();
        *configured = true;
    }
    match syren::gpu::adapter_info() {
        Ok(info) => {
            eprintln!("GPU adapter: {info:?}");
            true
        }
        Err(error) if std::env::var_os("SYREN_REQUIRE_GPU").is_some() => {
            panic!("SYREN_REQUIRE_GPU is set, but: {error}")
        }
        Err(error) => {
            eprintln!("skipping: {error}");
            false
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct A(pub u32);
// SAFETY: one `u32`, as in the shaders.
unsafe impl GPUPod for A {}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct B(pub u32);
// SAFETY: one `u32`, as in the shaders.
unsafe impl GPUPod for B {}

/// A component that is not registered for GPU use.
#[derive(Clone, Copy)]
pub struct CpuOnly(pub u32);

#[derive(Clone, Copy)]
pub struct Tag(pub u32);

pub struct World {
    pub manager: ECSManager,
    pub a: ComponentID,
    pub b: ComponentID,
    pub cpu_only: ComponentID,
    pub tag: ComponentID,
}

impl World {
    pub fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let a = registry.register_gpu::<A>().unwrap();
        let b = registry.register_gpu::<B>().unwrap();
        let cpu_only = registry.register::<CpuOnly>().unwrap();
        let tag = registry.register::<Tag>().unwrap();
        registry.freeze();
        let registry = Arc::new(RwLock::new(registry));
        Self {
            manager: ECSManager::with_registry(EntityShards::new(4).unwrap(), registry),
            a,
            b,
            cpu_only,
            tag,
        }
    }

    /// Spawns one entity with the components that `fill` inserts.
    pub fn defer_spawn(&self, fill: impl FnOnce(&Self, &mut Bundle)) {
        let mut bundle = Bundle::new();
        fill(self, &mut bundle);
        self.defer(Command::Spawn { bundle });
    }

    pub fn defer(&self, command: Command) {
        self.manager.world_ref().defer(command).unwrap();
    }

    /// Applies the deferred commands and returns the spawned entities.
    pub fn drain(&self) -> Vec<Entity> {
        let events = self.manager.apply_deferred_commands().unwrap();
        events.spawned.iter().map(|event| event.entity).collect()
    }

    /// Spawns entities with component `A` of the given values.
    pub fn spawn_a(&self, values: impl IntoIterator<Item = u32>) -> Vec<Entity> {
        for value in values {
            self.defer_spawn(|w, bundle| bundle.insert(w.a, A(value)));
        }
        self.drain()
    }

    pub fn read_a(&self, entities: &[Entity]) -> Vec<u32> {
        let ecs = self.manager.world_ref();
        let read = |&entity| ecs.read_entity_component::<A>(entity, self.a).unwrap().0;
        entities.iter().map(read).collect()
    }

    /// Runs one system for one tick.
    pub fn run(&self, system: Shader) -> ECSResult<()> {
        let mut scheduler = Scheduler::new();
        scheduler.add_system(system);
        self.manager.run(&mut scheduler)
    }
}

pub fn execution_error(error: ECSError) -> ExecutionError {
    match error {
        ECSError::Execute(error) => error,
        other => panic!("not an execution error: {other}"),
    }
}

/// A GPU system given by its parts.
pub struct Shader {
    pub id: SystemID,
    pub access: AccessSets,
    pub source: &'static str,
    pub own_row_only: bool,
    pub uses: Vec<GPUResourceUse>,
}

impl Shader {
    pub fn new(
        id: SystemID,
        reads: &[ComponentID],
        writes: &[ComponentID],
        source: &'static str,
    ) -> Self {
        let mut access = AccessSets::default();
        reads.iter().for_each(|&id| access.read.set(id));
        writes.iter().for_each(|&id| access.write.set(id));
        Self {
            id,
            access,
            source,
            own_row_only: false,
            uses: Vec::new(),
        }
    }

    pub fn uses(mut self, uses: &[GPUResourceUse]) -> Self {
        self.uses = uses.to_vec();
        self
    }

    pub fn own_row_only(mut self) -> Self {
        self.own_row_only = true;
        self
    }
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
    fn uses_resources(&self) -> &[GPUResourceUse] {
        &self.uses
    }
    fn accesses_own_row_only(&self) -> bool {
        self.own_row_only
    }
}

/// Shader that adds one to a column, with the given workgroup size.
pub fn increment(workgroup_size: u32) -> &'static str {
    leak(format!(
        r#"
struct Params {{ entity_len: u32, archetype_base: u32 }};
@group(0) @binding(0) var<storage, read_write> column: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@compute @workgroup_size({workgroup_size})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x < params.entity_len) {{ column[id.x] = column[id.x] + 1u; }}
}}
"#
    ))
}

/// Shaders are `'static` texts.
pub fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}
