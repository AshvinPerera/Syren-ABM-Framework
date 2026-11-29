//! Execution of systems on a GPU.
//!
//! A system that implements [`GpuSystem`](crate::GpuSystem) and reports
//! [`SystemBackend::GPU`](crate::SystemBackend::GPU) is run by the scheduler as a
//! compute shader, once per archetype that has the components the system declares.
//!
//! - Component columns are mirrored in storage buffers. Before a dispatch, rows
//!   that CPU code changed are uploaded.
//! - Columns that a system wrote stay on the device. They are copied back before
//!   a CPU stage that declares them, before deferred commands are applied,
//!   before [`with_exclusive`](crate::ECSReference::with_exclusive), and at the
//!   end of the run.
//! - Everything happens in the world's exclusive phase, so no query runs at the
//!   same time.
//!
//! Errors of the shader, the device or its limits are returned from the tick. The
//! device is shared by the worlds of a process; see [`configure`] and
//! [`adapter_info`].

mod buffer;
mod context;
mod dispatch;
mod mirror;
mod pipeline;
mod readback;
mod resource;
pub(crate) mod runtime;
mod shader;

pub use context::GPUContext;
pub use resource::{
    GPUBindingDesc, GPUBindingKind, GPUBindingSet, GPUResource, GPUResourceRegistry, GPUResourceUse,
};
pub use runtime::{adapter_info, configure, release, GpuAdapterInfo, GpuOptions};

#[cfg(feature = "messaging_gpu")]
pub(crate) use buffer::{create_storage, grow_storage, STORAGE_USAGE};
pub(crate) use dispatch::{execute_gpu_system, GpuWorldState};
#[cfg(feature = "messaging_gpu")]
pub(crate) use pipeline::KernelPipeline;
#[cfg(feature = "messaging_gpu")]
pub(crate) use readback::{Readback, Source};
pub(crate) use resource::uses_conflict;
#[cfg(feature = "environment")]
pub(crate) use runtime::check_limit;
#[cfg(feature = "messaging_gpu")]
pub(crate) use runtime::DeviceRuntime;
