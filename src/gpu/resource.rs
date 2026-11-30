//! Buffers that belong to a world rather than to a component.
//!
//! A [`GPUResource`] is registered once and used by the GPU systems that list it
//! in [`GpuSystem::uses_resources`](crate::GpuSystem::uses_resources). It is
//! created before the first dispatch of the world, uploaded before a dispatch if
//! its CPU data changed, and downloaded at the boundary after a system that
//! declares to write it.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::engine::error::{ECSError, ECSResult, ExecutionError};
use crate::engine::types::{GPUResourceID, SystemID};

use crate::gpu::runtime::{check_limit, shared_runtime, DeviceRuntime};
use crate::gpu::GPUContext;

/// How a shader accesses a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GPUBindingKind {
    /// `var<uniform>`.
    Uniform,
    /// `var<storage, read>`.
    StorageRead,
    /// `var<storage, read_write>`.
    StorageReadWrite,
}

impl GPUBindingKind {
    pub(crate) fn binding_type(self) -> wgpu::BufferBindingType {
        match self {
            Self::Uniform => wgpu::BufferBindingType::Uniform,
            Self::StorageRead => wgpu::BufferBindingType::Storage { read_only: true },
            Self::StorageReadWrite => wgpu::BufferBindingType::Storage { read_only: false },
        }
    }
}

/// Describes one bindable GPU buffer entry for a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GPUBindingDesc {
    /// How shaders access the buffer.
    pub kind: GPUBindingKind,
}

/// Names a set of bindings of a resource. A resource with several sets defines
/// what their numbers mean.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GPUBindingSet(pub u32);

/// Use of a GPU resource by a system.
///
/// Two GPU systems that use the same resource run in system-id order if one of
/// them writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GPUResourceUse {
    /// The resource.
    pub id: GPUResourceID,
    /// Bindings of the resource that the shader receives.
    pub set: GPUBindingSet,
    /// Whether the shader writes the resource, so that it is downloaded after
    /// the system's stage.
    pub write: bool,
}

impl GPUResourceUse {
    /// The shader reads the resource.
    pub fn read(id: GPUResourceID) -> Self {
        Self {
            id,
            set: GPUBindingSet::default(),
            write: false,
        }
    }

    /// The shader reads and writes the resource.
    pub fn write(id: GPUResourceID) -> Self {
        Self {
            write: true,
            ..Self::read(id)
        }
    }

    /// The same use with another set of bindings.
    pub fn with_set(self, set: GPUBindingSet) -> Self {
        Self { set, ..self }
    }
}

/// Whether the order of two systems with these uses matters.
pub(crate) fn uses_conflict(a: &[GPUResourceUse], b: &[GPUResourceUse]) -> bool {
    a.iter()
        .any(|x| b.iter().any(|y| x.id == y.id && (x.write || y.write)))
}

/// Buffers owned by a world; see the [registry](GPUResourceRegistry).
pub trait GPUResource: Send + Sync {
    /// Human-readable name for diagnostics.
    fn name(&self) -> &str;

    /// Creates the buffers. Called once per world.
    fn create_gpu(&mut self, ctx: &GPUContext) -> ECSResult<()>;

    /// Writes the CPU data to the buffers.
    fn upload(&mut self, ctx: &GPUContext) -> ECSResult<()>;

    /// Reads the data that the GPU wrote.
    fn download(&mut self, ctx: &GPUContext) -> ECSResult<()>;

    /// Whether the CPU data changed since the last [`upload`](Self::upload).
    /// Asked before every dispatch, in addition to
    /// [`GPUResourceRegistry::mark_cpu_dirty`].
    fn needs_upload(&self) -> bool {
        false
    }

    /// Whether [`download`](Self::download) is called after a system that writes
    /// the resource.
    fn automatic_download(&self) -> bool {
        true
    }

    /// Returns the layout of a set of bindings.
    fn bindings(&self, set: GPUBindingSet) -> &[GPUBindingDesc];

    /// Appends the buffers of a set of bindings, numbered from `base` on.
    ///
    /// There must be one entry per element of [`bindings`](Self::bindings).
    fn encode_bind_group_entries<'a>(
        &'a self,
        set: GPUBindingSet,
        base: u32,
        out: &mut Vec<wgpu::BindGroupEntry<'a>>,
    ) -> ECSResult<()>;

    /// A number that changes whenever
    /// [`encode_bind_group_entries`](Self::encode_bind_group_entries) would append
    /// other buffers than before. Writing to a buffer does not change it.
    fn binding_generation(&self) -> u64;

    /// Downcasts to `Any`.
    fn as_any(&self) -> &dyn Any;

    /// Downcasts to mutable `Any`.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

struct GPUResourceEntry {
    resource: Box<dyn GPUResource>,
    created: bool,
    cpu_dirty: bool,
    pending_download: bool,
}

/// The GPU resources of a world.
///
/// A resource is created before the first dispatch, uploaded before a dispatch
/// if its CPU data changed, and downloaded at the boundary after a system that
/// declares to write it.
#[derive(Default)]
pub struct GPUResourceRegistry {
    entries: Vec<GPUResourceEntry>,
    /// The device of this world, once it has used the GPU.
    runtime: Option<Arc<DeviceRuntime>>,
}

impl GPUResourceRegistry {
    /// Creates an empty registry.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the device of this world, which is the shared device at the time
    /// of the first call.
    pub(crate) fn runtime(&mut self) -> ECSResult<Arc<DeviceRuntime>> {
        let runtime = match &self.runtime {
            Some(runtime) => Arc::clone(runtime),
            None => Arc::clone(self.runtime.insert(shared_runtime()?)),
        };
        runtime.check()?;
        Ok(runtime)
    }

    /// Registers a resource and returns its id.
    ///
    /// # Errors
    /// [`ExecutionError::GpuDispatchFailed`] if there are too many resources.
    pub fn register<R: GPUResource + 'static>(&mut self, r: R) -> ECSResult<GPUResourceID> {
        let id = GPUResourceID::try_from(self.entries.len()).map_err(|_| {
            ECSError::from(ExecutionError::GpuDispatchFailed {
                message: "GPU resource id space exhausted".into(),
            })
        })?;
        self.entries.push(GPUResourceEntry {
            resource: Box::new(r),
            created: false,
            cpu_dirty: true,
            pending_download: false,
        });
        Ok(id)
    }

    fn entry(&self, id: GPUResourceID) -> ECSResult<&GPUResourceEntry> {
        self.entries.get(id as usize).ok_or_else(|| missing(id))
    }

    fn entry_mut(&mut self, id: GPUResourceID) -> ECSResult<&mut GPUResourceEntry> {
        self.entries.get_mut(id as usize).ok_or_else(|| missing(id))
    }

    /// Makes the resource be uploaded before the next dispatch.
    pub fn mark_cpu_dirty(&mut self, id: GPUResourceID) -> ECSResult<()> {
        self.entry_mut(id)?.cpu_dirty = true;
        Ok(())
    }

    /// Records that a dispatch wrote the resource.
    pub(crate) fn mark_pending_download(&mut self, id: GPUResourceID) -> ECSResult<()> {
        self.entry_mut(id)?.pending_download = true;
        Ok(())
    }

    /// Creates the resources that do not exist yet and uploads those whose CPU
    /// data changed.
    pub(crate) fn prepare(&mut self, runtime: &DeviceRuntime) -> ECSResult<()> {
        let context = &runtime.context;
        for entry in &mut self.entries {
            if entry.created && !entry.cpu_dirty && !entry.resource.needs_upload() {
                continue;
            }
            runtime.scope("preparing a GPU resource", || {
                if !entry.created {
                    entry.resource.create_gpu(context)?;
                }
                entry.resource.upload(context)
            })??;
            entry.created = true;
            entry.cpu_dirty = false;
        }
        Ok(())
    }

    /// Reserves slots for the messages of a dispatch of `rows` rows in every
    /// message type it produces, and returns the first one, which is the same in
    /// all types.
    #[cfg(feature = "messaging_gpu")]
    pub(crate) fn reserve_slots(
        &mut self,
        runtime: &DeviceRuntime,
        system_id: SystemID,
        uses: &[GPUResourceUse],
        rows: u64,
    ) -> ECSResult<u32> {
        use crate::messaging::gpu::{GpuMessageResource, PRODUCER};

        let mut produced: SmallVec<[GPUResourceID; 4]> = SmallVec::new();
        let mut base = 0;
        for used in uses.iter().filter(|used| used.set == PRODUCER) {
            if let Some(messages) = self.get_typed::<GpuMessageResource>(used.id) {
                base = base.max(messages.next_slot());
                produced.push(used.id);
            }
        }
        let max = u64::from(u32::MAX);
        check_limit("rows and message slots", u64::from(base) + rows, max)?;
        for id in produced {
            if let Some(messages) = self.get_mut_typed::<GpuMessageResource>(id) {
                messages.reserve(runtime, system_id, base, rows as u32)?;
            }
        }
        Ok(base)
    }

    #[cfg(not(feature = "messaging_gpu"))]
    pub(crate) fn reserve_slots(
        &mut self,
        _runtime: &DeviceRuntime,
        _system_id: SystemID,
        _uses: &[GPUResourceUse],
        rows: u64,
    ) -> ECSResult<u32> {
        check_limit("rows", rows, u64::from(u32::MAX)).map(|()| 0)
    }

    /// Downloads those of `ids` that a dispatch wrote.
    pub(crate) fn download_pending(
        &mut self,
        context: &GPUContext,
        ids: &[GPUResourceID],
    ) -> ECSResult<()> {
        for &id in ids {
            let entry = self.entry_mut(id)?;
            if entry.pending_download && entry.resource.automatic_download() {
                entry.resource.download(context)?;
            }
            entry.pending_download = false;
        }
        Ok(())
    }

    /// Layout of the bindings of `uses`, one after another.
    pub(crate) fn binding_descs(
        &self,
        uses: &[GPUResourceUse],
    ) -> ECSResult<SmallVec<[GPUBindingDesc; 8]>> {
        let mut out = SmallVec::new();
        for used in uses {
            out.extend_from_slice(self.entry(used.id)?.resource.bindings(used.set));
        }
        Ok(out)
    }

    /// Buffers of the bindings of `uses`, one after another.
    pub(crate) fn bind_group_entries(
        &self,
        uses: &[GPUResourceUse],
    ) -> ECSResult<Vec<wgpu::BindGroupEntry<'_>>> {
        let mut out = Vec::new();
        for used in uses {
            let base = out.len() as u32;
            let resource = &self.entry(used.id)?.resource;
            resource.encode_bind_group_entries(used.set, base, &mut out)?;
        }
        Ok(out)
    }

    /// Generations of the buffers of `uses`.
    pub(crate) fn binding_generations(
        &self,
        uses: &[GPUResourceUse],
    ) -> ECSResult<SmallVec<[u64; 4]>> {
        uses.iter()
            .map(|used| Ok(self.entry(used.id)?.resource.binding_generation()))
            .collect()
    }

    /// Returns a mutable reference to a resource of type `R`.
    pub fn get_mut_typed<R: 'static>(&mut self, id: GPUResourceID) -> Option<&mut R> {
        self.entries
            .get_mut(id as usize)
            .and_then(|e| e.resource.as_any_mut().downcast_mut::<R>())
    }

    /// Returns a reference to a resource of type `R`.
    pub fn get_typed<R: 'static>(&self, id: GPUResourceID) -> Option<&R> {
        self.entries
            .get(id as usize)
            .and_then(|e| e.resource.as_any().downcast_ref::<R>())
    }
}

fn missing(id: GPUResourceID) -> ECSError {
    ECSError::from(ExecutionError::GpuDispatchFailed {
        message: format!("missing gpu resource id {id}").into(),
    })
}

impl fmt::Debug for GPUResourceRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GPUResourceRegistry")
            .field("entry_count", &self.entries.len())
            .finish()
    }
}
