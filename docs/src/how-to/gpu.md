# Add a GPU component and system

_Requires the `gpu` feature; the examples also use `model`._

A GPU system runs as a WGSL compute shader on the columns of the components it
declares.

## Make the component GPU-safe

Implement [`GPUPod`] for the component and register it with
`ComponentRegistry::register_gpu`. `GPUPod` requires [`bytemuck::Pod`]: a fixed
layout without padding in which every bit pattern is valid. The layout must be the
one of the WGSL type.

## Write a GPU system

A GPU system implements [`System`] with the GPU backend, and [`GpuSystem`]:

```rust
use std::sync::{Arc, RwLock};

use syren::model::ModelBuilder;
use syren::{
    AccessSets, Bundle, Command, ComponentID, ComponentRegistry, ECSReference, ECSResult, GPUPod,
    GpuSystem, System, SystemBackend, SystemID,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, syren::bytemuck::Pod, syren::bytemuck::Zeroable)]
#[bytemuck(crate = "syren::bytemuck")]
struct Energy(f32);
// SAFETY: one `f32`, as in the shader.
unsafe impl GPUPod for Energy {}

struct Metabolism {
    access: AccessSets,
}

impl Metabolism {
    fn new(energy: ComponentID) -> Self {
        let mut access = AccessSets::default();
        access.write.set(energy);
        Self { access }
    }
}

impl System for Metabolism {
    fn id(&self) -> SystemID {
        1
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

impl GpuSystem for Metabolism {
    fn shader(&self) -> &'static str {
        r#"
struct Params {
    entity_len: u32,
    archetype_base: u32,
    seed_low: u32,
    seed_high: u32,
    tick_low: u32,
    tick_high: u32,
    system_id: u32,
    unused: u32,
};
@group(0) @binding(0) var<storage, read_write> energy: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.entity_len) {
        energy[id.x] = energy[id.x] * 0.5;
    }
}
"#
    }
}

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let mut registry = ComponentRegistry::new();
let energy = registry.register_gpu::<Energy>()?;
let mut model = ModelBuilder::new()
    .with_component_registry(Arc::new(RwLock::new(registry)))
    .with_system(Metabolism::new(energy))
    .build()?;

let mut bundle = Bundle::new();
bundle.insert(energy, Energy(8.0));
model.ecs().world_ref().defer(Command::Spawn { bundle })?;
let agent = model.apply_deferred_commands()?.spawned[0].entity;

# if syren::gpu::adapter_info().is_err() { return Ok(()) }
model.run(2)?;
let ecs = model.ecs().world_ref();
assert_eq!(ecs.read_entity_component::<Energy>(agent, energy)?, Energy(2.0));
# Ok(())
# }
```

### What the shader receives

The shader is dispatched once for each archetype that has all declared components.

- **Group 0** holds the columns: first those the system only reads, then those it
  writes, each by ascending component id. Read columns are `var<storage, read>`,
  written ones `var<storage, read_write>`. The last binding is the uniform `Params`
  with the fields shown above, in this order.
- **Group 1** holds the bindings of the resources in `uses_resources`, numbered
  consecutively in that order.
- **`params.entity_len`** is the number of rows. Every invocation must check it:
  invocations come in whole workgroups, and the buffers can be longer than the
  column, so do not use `arrayLength`.
- **`params.archetype_base`** is the number of rows of the archetypes dispatched
  before, plus the first message slot of the system (see below).
- The seed, the tick and the system id are those of `ECSReference::run_context`.

The workgroup size and the entry point (`main` by default) are read from the shader.
A shader that is invalid, writes a resource that the system only reads, or does not
fit its bindings is an error of the tick. So is an archetype that needs more
workgroups than the device dispatches at once (65,535 on most devices): use a larger
workgroup size, or return `true` from `GpuSystem::accesses_own_row_only`.

## Environment values

`ModelBuilder::register_env_uniform` makes environment values available as a
uniform buffer. [`EnvUniformLayout`] lists the keys; its `wgsl_struct` returns the
matching WGSL declaration. Add the returned use to `uses_resources` and declare the
keys in `AccessSets::env_read`. Before every dispatch, values that changed are
uploaded, whoever wrote them.

## GPU messages

_Requires the `messaging_gpu` feature._

Register a message type with one of the `register_gpu_*_message` methods. A GPU
system lists `handle.producer()` or `handle.consumer()` in `uses_resources`, and the
channel in `produces` or `consumes`. The module documentation of
[`syren::messaging::gpu`] describes the bindings. A producer looks like this:

```wgsl
@group(1) @binding(0) var<storage, read_write> raw: array<Order>;
@group(1) @binding(1) var<storage, read_write> flags: array<u32>;
// ... in the entry point:
let slot = params.archetype_base + id.x;
raw[slot] = Order(id.x, quantity);
flags[slot] = 1u;
```

Every dispatch has its own slots, so several systems may produce one type. The
messages of CPU systems are delivered first, then those of GPU systems by system id,
archetype and row.

Where the messages are finalised depends on the [`GpuFinalisePolicy`]: by default
on the GPU when there are many and GPU systems produce or consume them, as measured
for the type of adapter. The result is the same on both. Finalising on the GPU needs
the place of the key in the message (the `_with_options` methods).

## Resources of your own

Implement [`GPUResource`] for buffers that belong to the world and register it with
`ECSReference::register_gpu_resource`. Systems use it through
`GPUResourceUse::read(id)` or `GPUResourceUse::write(id)`. Two systems that use a
resource run in id order if one of them writes it, and a written resource is
downloaded after the stage.

## Adapters, fallback and testing

`syren::gpu::configure` selects the adapter before the first use, and
`adapter_info` reports it. Without an adapter, GPU systems return `GpuInitFailed`;
provide a CPU path if the model must run on such machines. A lost device is reported
as `GpuDeviceLost`.

The GPU tests are skipped without an adapter, unless `SYREN_REQUIRE_GPU` is set;
`SYREN_VERIFY_ROUTES` makes debug builds finalise messages on both the CPU and the
GPU and compare the results. The manual `GPU tests` workflow sets both. See
[CPU and GPU state](../concepts/cpu-gpu.md).

For a model with a GPU system and a CPU fallback, see the metabolism system in the
Sugarscape example.

[`GPUPod`]: https://docs.rs/syren/latest/syren/trait.GPUPod.html
[`bytemuck::Pod`]: https://docs.rs/bytemuck/latest/bytemuck/trait.Pod.html
[`System`]: https://docs.rs/syren/latest/syren/trait.System.html
[`GpuSystem`]: https://docs.rs/syren/latest/syren/trait.GpuSystem.html
[`EnvUniformLayout`]: https://docs.rs/syren/latest/syren/environment/struct.EnvUniformLayout.html
[`syren::messaging::gpu`]: https://docs.rs/syren/latest/syren/messaging/gpu/index.html
[`GpuFinalisePolicy`]: https://docs.rs/syren/latest/syren/messaging/enum.GpuFinalisePolicy.html
[`GPUResource`]: https://docs.rs/syren/latest/syren/gpu/trait.GPUResource.html
