# CPU and GPU state

_Requires the `gpu` feature._

Syren can run selected systems on the GPU while the rest of the model runs on the
CPU. The device holds copies of the component columns that GPU systems use.

## GPU components

A component that a GPU system reads or writes must be **GPU-safe**: a fixed-layout,
plain-old-data type. Such a type implements [`GPUPod`] and is registered with
`ComponentRegistry::register_gpu` or [`register_gpu_component`].

## GPU systems

A GPU system implements the [`GpuSystem`] trait, which provides the shader and the
resources it uses. The scheduler treats it like any other system for ordering — it
participates in stages and channels — but dispatches it to the device rather than
running a CPU closure. The GPU systems of a stage run one after another, by id. Two
GPU systems that use the same GPU resource run in id order if one of them writes it.

## When columns are copied

- **To the device**, before a dispatch: the chunks (16,384 rows) that the CPU changed
  since the last upload, of the columns the system declares, in the archetypes it
  matches. Changing one value, or adding or removing one agent, uploads one chunk per
  column.
- **To the CPU**, columns that a GPU system wrote: before a CPU stage, those that its
  systems declare; all of them before deferred commands are applied, before
  `with_exclusive`, and at the end of the run. Consecutive GPU systems therefore
  exchange columns without a copy.

After a run, the CPU has all values. During a run, code that accesses a component
without declaring it can meet values that are still on the device; the access then
returns `GpuColumnNotSynced`. With undeclared access allowed, every CPU stage copies
all columns back first.

If a run fails, what earlier GPU systems wrote is copied back, like the writes of
earlier CPU systems. If that fails too, or a system panics, those writes are given
up and the CPU's values count.

Buffers, bind groups and pipelines are kept from tick to tick. Buffers grow with
their contents, and a steady tick creates no bind groups.

## Messages

Message buffers of types registered for the GPU are on the device, and systems on the
CPU and the GPU can exchange messages in both directions. A boundary that finalises
messages on the device, or reads messages that GPU systems emitted, waits for the
device once for all channels.

## Building versus running

Enabling the `gpu` feature requires only that the wgpu crate compiles. Running a
GPU system requires a working graphics adapter. Where no adapter is available,
GPU execution is unavailable and the test suite reports a skip rather than
failing. A model that must run on machines without a GPU needs a CPU fallback
path.

See [add a GPU component and system](../how-to/gpu.md).

[`GPUPod`]: https://docs.rs/syren/latest/syren/trait.GPUPod.html
[`register_gpu_component`]: https://docs.rs/syren/latest/syren/fn.register_gpu_component.html
[`GpuSystem`]: https://docs.rs/syren/latest/syren/trait.GpuSystem.html
