//! The GPU device shared by the worlds of a process.
//!
//! The device is created on first use and kept until [`release`] is called and
//! no world uses it any more, or until it is lost. A world keeps the device it
//! first used: after a loss it reports [`ExecutionError::GpuDeviceLost`], while
//! a new world creates a new device. A failed attempt to create a device is not
//! remembered.
//!
//! wgpu reports errors of a call either to an error scope or, outside every
//! scope, to a handler. [`DeviceRuntime::scope`] wraps the calls that can fail
//! for reasons the engine does not control and returns such an error.

use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use crate::engine::error::{ECSError, ECSResult, ExecutionError, GpuLimit};
use crate::gpu::pipeline::PipelineCache;
use crate::gpu::GPUContext;

/// Selection of the GPU adapter; see [`configure`].
#[derive(Clone, Debug, PartialEq)]
pub struct GpuOptions {
    /// Preference between integrated and discrete adapters.
    pub power_preference: wgpu::PowerPreference,
    /// Backends to consider.
    pub backends: wgpu::Backends,
    /// Text that the adapter's name must contain, ignoring case.
    pub adapter_name: Option<String>,
}

impl Default for GpuOptions {
    /// The most powerful adapter of any backend.
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            backends: wgpu::Backends::all(),
            adapter_name: None,
        }
    }
}

/// The adapter in use, for the provenance of results and timings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    /// Name of the adapter.
    pub name: String,
    /// Backend, for example `vulkan`.
    pub backend: String,
    /// Driver name and version, as far as the backend reports them.
    pub driver: String,
}

struct Shared {
    options: Option<GpuOptions>,
    runtime: Option<Arc<DeviceRuntime>>,
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    options: None,
    runtime: None,
});

/// Sets how the adapter is selected. Call it before the first use of the GPU,
/// or after [`release`].
///
/// # Errors
/// [`ExecutionError::GpuInitFailed`] if a device exists.
pub fn configure(options: GpuOptions) -> ECSResult<()> {
    let mut shared = SHARED.lock();
    if shared.runtime.as_ref().is_some_and(|r| !r.is_lost()) {
        return Err(init_failed("the GPU device already exists"));
    }
    shared.options = Some(options);
    Ok(())
}

/// Returns the adapter, creating the device if it does not exist.
///
/// # Errors
/// [`ExecutionError::GpuInitFailed`] if no device can be created.
pub fn adapter_info() -> ECSResult<GpuAdapterInfo> {
    Ok(shared_runtime()?.adapter_info())
}

/// Gives up the shared device. It is destroyed once no world uses it; a world
/// that uses the GPU for the first time creates a new one.
pub fn release() {
    SHARED.lock().runtime = None;
}

/// Returns the shared device, creating it if there is none.
pub(crate) fn shared_runtime() -> ECSResult<Arc<DeviceRuntime>> {
    let mut shared = SHARED.lock();
    if let Some(runtime) = &shared.runtime {
        if !runtime.is_lost() {
            return Ok(Arc::clone(runtime));
        }
    }
    let options = shared.options.clone().unwrap_or_default();
    let runtime = Arc::new(DeviceRuntime::new(&options)?);
    shared.runtime = Some(Arc::clone(&runtime));
    Ok(runtime)
}

/// A device with its pipelines.
pub(crate) struct DeviceRuntime {
    pub(crate) context: GPUContext,
    pub(crate) limits: wgpu::Limits,
    pub(crate) pipelines: Mutex<PipelineCache>,
    info: wgpu::AdapterInfo,
    /// Reason of the loss, once the device is lost.
    lost: Arc<OnceLock<String>>,
    /// First error reported outside every scope since it was last returned.
    uncaptured: Arc<Mutex<Option<String>>>,
}

impl DeviceRuntime {
    fn new(options: &GpuOptions) -> ECSResult<Self> {
        let adapter = pollster::block_on(select_adapter(options))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("syren_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&descriptor)).map_err(init_failed)?;

        let lost = Arc::new(OnceLock::new());
        let reason = Arc::clone(&lost);
        device.set_device_lost_callback(move |kind, message| {
            // Only the first loss is reported.
            let _ = reason.set(format!("{kind:?}: {message}"));
        });
        let uncaptured = Arc::new(Mutex::new(None));
        let first = Arc::clone(&uncaptured);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            first.lock().get_or_insert_with(|| error.to_string());
        }));

        Ok(Self {
            context: GPUContext { device, queue },
            limits,
            pipelines: Mutex::new(PipelineCache::new()),
            info,
            lost,
            uncaptured,
        })
    }

    fn adapter_info(&self) -> GpuAdapterInfo {
        GpuAdapterInfo {
            name: self.info.name.clone(),
            backend: self.info.backend.to_string(),
            driver: format!("{} {}", self.info.driver, self.info.driver_info),
        }
    }

    /// Whether the adapter is a discrete GPU.
    #[cfg(feature = "messaging_gpu")]
    pub(crate) fn is_discrete(&self) -> bool {
        self.info.device_type == wgpu::DeviceType::DiscreteGpu
    }

    fn is_lost(&self) -> bool {
        self.lost.get().is_some()
    }

    /// Fails if the device is lost or wgpu reported an error outside every
    /// scope.
    pub(crate) fn check(&self) -> ECSResult<()> {
        if let Some(reason) = self.lost.get() {
            return Err(ECSError::from(ExecutionError::GpuDeviceLost {
                message: reason.as_str().into(),
            }));
        }
        match self.uncaptured.lock().take() {
            Some(message) => Err(dispatch_failed("GPU operation", &message)),
            None => Ok(()),
        }
    }

    /// Runs wgpu calls and returns the validation or out-of-memory error they
    /// reported, if any. `what` describes the calls.
    pub(crate) fn scope<R>(&self, what: &str, f: impl FnOnce() -> R) -> ECSResult<R> {
        let device = &self.context.device;
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = f();
        let validation = pollster::block_on(validation.pop());
        let memory = pollster::block_on(memory.pop());
        match validation.or(memory) {
            Some(error) => Err(dispatch_failed(what, &error)),
            None => self.check().map(|()| result),
        }
    }

    /// Waits until every submission has finished.
    pub(crate) fn wait(&self) -> ECSResult<()> {
        #[cfg(test)]
        WAITS.set(WAITS.get() + 1);
        self.context
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|error| dispatch_failed("waiting for the GPU", &error))?;
        self.check()
    }

    /// Checks that a buffer of `size` bytes can be created and bound as a
    /// storage buffer.
    pub(crate) fn check_storage_size(&self, size: u64) -> ECSResult<()> {
        check_limit("bytes of a storage buffer", size, self.max_storage_size())
    }

    /// Size of the largest buffer that can be bound as a storage buffer.
    pub(crate) fn max_storage_size(&self) -> u64 {
        let limits = &self.limits;
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
    }
}

/// Fails if `needed` exceeds `limit`.
pub(crate) fn check_limit(what: &'static str, needed: u64, limit: u64) -> ECSResult<()> {
    if needed <= limit {
        return Ok(());
    }
    Err(ECSError::from(ExecutionError::GpuLimitExceeded {
        limit: Box::new(GpuLimit {
            what,
            needed,
            limit,
            remedy: None,
        }),
    }))
}

async fn select_adapter(options: &GpuOptions) -> ECSResult<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: options.backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let Some(name) = &options.adapter_name else {
        let request = wgpu::RequestAdapterOptions {
            power_preference: options.power_preference,
            compatible_surface: None,
            force_fallback_adapter: false,
        };
        return instance
            .request_adapter(&request)
            .await
            .map_err(init_failed);
    };
    let wanted = name.to_lowercase();
    instance
        .enumerate_adapters(options.backends)
        .await
        .into_iter()
        .find(|adapter| adapter.get_info().name.to_lowercase().contains(&wanted))
        .ok_or_else(|| init_failed(format!("no adapter whose name contains {name:?}")))
}

fn init_failed(error: impl std::fmt::Display) -> ECSError {
    ECSError::from(ExecutionError::GpuInitFailed {
        message: error.to_string().into(),
    })
}

/// Error of the GPU operation `what`.
pub(crate) fn dispatch_failed(what: &str, error: &dyn std::fmt::Display) -> ECSError {
    ECSError::from(ExecutionError::GpuDispatchFailed {
        message: format!("{what}: {error}").into(),
    })
}

#[cfg(test)]
thread_local! {
    /// Number of calls of [`DeviceRuntime::wait`] on this thread.
    pub(crate) static WAITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Device for unit tests, or `None` if there is no adapter. With the environment
/// variable `SYREN_REQUIRE_GPU` set, a missing adapter is a failure.
#[cfg(test)]
pub(crate) fn test_runtime() -> Option<Arc<DeviceRuntime>> {
    match shared_runtime() {
        Ok(runtime) => Some(runtime),
        Err(error) if std::env::var_os("SYREN_REQUIRE_GPU").is_some() => panic!("{error}"),
        Err(_) => None,
    }
}
