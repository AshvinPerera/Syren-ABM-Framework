//! Execution of GPU systems.
//!
//! A system is dispatched once per matching archetype, in archetype order. All
//! dispatches of a system are encoded into one submission, which is not waited
//! for.

use std::collections::HashMap;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::engine::activation::RunContext;
use crate::engine::archetype::Archetype;
use crate::engine::component::{iter_bits_from_words, or_signature_in_place, Signature};
use crate::engine::error::{ECSError, ECSResult, ExecutionError, GpuLimit};
use crate::engine::manager::ECSReference;
use crate::engine::systems::{AccessSets, GpuSystem, System};
use crate::engine::types::{ArchetypeID, ComponentID, GPUAccessMode, GPUResourceID, SystemID};

use crate::gpu::mirror::Mirror;
use crate::gpu::pipeline::{SystemPipeline, SystemPipelineDesc};
use crate::gpu::resource::{GPUBindingDesc, GPUBindingKind, GPUResourceRegistry};
use crate::gpu::runtime::{check_limit, DeviceRuntime};

/// Uniform parameters of one dispatch, as shaders see them.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    entity_len: u32,
    archetype_base: u32,
    simulation_seed_lo: u32,
    simulation_seed_hi: u32,
    tick_lo: u32,
    tick_hi: u32,
    system_id: u32,
    _pad0: u32,
}

const PARAMS_SIZE: u64 = size_of::<Params>() as u64;

/// GPU state owned by one ECS world.
pub(crate) struct GpuWorldState {
    pub(crate) mirror: Mirror,
    pub(crate) pending_download: Signature,
    params: Option<wgpu::Buffer>,
    /// Changes when the parameter buffer is replaced.
    params_generation: u64,
    bind_groups: BindGroupCache,
}

impl GpuWorldState {
    /// Creates empty world-local GPU state.
    pub(crate) fn new() -> Self {
        Self {
            mirror: Mirror::new(),
            pending_download: Signature::default(),
            params: None,
            params_generation: 0,
            bind_groups: BindGroupCache::default(),
        }
    }

    /// Ensures that the parameter buffer holds `bytes` bytes.
    fn reserve_params(&mut self, runtime: &DeviceRuntime, bytes: u64) -> ECSResult<()> {
        if self.params.as_ref().is_some_and(|b| b.size() >= bytes) {
            return Ok(());
        }
        let buffer = runtime.scope("creating the parameter buffer", || {
            runtime
                .context
                .device
                .create_buffer(&wgpu::BufferDescriptor {
                    label: Some("syren_params"),
                    size: bytes.next_power_of_two(),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
        })?;
        self.params = Some(buffer);
        self.params_generation += 1;
        Ok(())
    }
}

/// Components a system binds, in binding order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Columns {
    /// Components that are only read.
    reads: SmallVec<[ComponentID; 8]>,
    writes: SmallVec<[ComponentID; 8]>,
}

impl Columns {
    fn of(access: &AccessSets) -> Self {
        let writes: SmallVec<[ComponentID; 8]> =
            iter_bits_from_words(&access.write.components).collect();
        let reads = iter_bits_from_words(&access.read.components)
            .filter(|id| !writes.contains(id))
            .collect();
        Self { reads, writes }
    }

    fn all(&self) -> impl Iterator<Item = (ComponentID, GPUAccessMode)> + '_ {
        let reads = self.reads.iter().map(|&id| (id, GPUAccessMode::Read));
        let writes = self.writes.iter().map(|&id| (id, GPUAccessMode::Write));
        reads.chain(writes)
    }

    fn signature(&self) -> Signature {
        let mut signature = Signature::default();
        self.all().for_each(|(id, _)| signature.set(id));
        signature
    }
}

/// Rows of one archetype that one dispatch processes.
#[derive(Clone, Copy, Debug)]
struct Part {
    archetype: ArchetypeID,
    first_row: u32,
    rows: u32,
    /// Whether these are all rows of the archetype.
    is_whole: bool,
}

impl Part {
    /// Rows to which the bound columns are limited. The columns of a whole
    /// archetype are bound as they are, so that their bind group stays valid
    /// when rows are added.
    fn bound_rows(self) -> Option<(u32, u32)> {
        (!self.is_whole).then_some((self.first_row, self.rows))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ColumnGroupKey {
    system_id: SystemID,
    columns: Columns,
    archetype: ArchetypeID,
    bound_rows: Option<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ResourceGroupKey {
    system_id: SystemID,
    resources: SmallVec<[GPUResourceID; 4]>,
    bindings: SmallVec<[GPUBindingKind; 8]>,
}

/// Bind groups of previous dispatches, valid for one generation of buffers.
#[derive(Default)]
struct BindGroupCache {
    columns: HashMap<ColumnGroupKey, Arc<wgpu::BindGroup>>,
    resources: HashMap<ResourceGroupKey, Arc<wgpu::BindGroup>>,
    column_generation: (u64, u64),
    resource_generation: u64,
}

impl BindGroupCache {
    fn sync(&mut self, column_generation: (u64, u64), resource_generation: u64) {
        if self.column_generation != column_generation {
            self.columns.clear();
            self.column_generation = column_generation;
        }
        if self.resource_generation != resource_generation {
            self.resources.clear();
            self.resource_generation = resource_generation;
        }
    }
}

/// Synchronize pending GPU downloads into ECS storage.
pub(crate) fn sync_pending_to_cpu(
    ecs: ECSReference<'_>,
    affected_resources: &[GPUResourceID],
) -> ECSResult<()> {
    ecs.with_exclusive(|data| {
        // A CPU-only model has no GPU work to synchronise. Return before
        // touching the device so a model that uses no GPU resources never
        // initialises a GPU adapter, which fails on machines without one.
        let pending = data.gpu_world_state().pending_download;
        let no_columns = pending.components.iter().all(|&w| w == 0);
        if affected_resources.is_empty() && no_columns {
            return Ok(());
        }

        let runtime = data.gpu_resources_mut().runtime()?;
        let resources = data.gpu_resources_mut();
        resources.ensure_created(&runtime.context)?;
        if affected_resources.is_empty() {
            resources.download_pending(&runtime.context)?;
        } else {
            resources.download_pending_filtered(&runtime.context, affected_resources)?;
        }
        if no_columns {
            return Ok(());
        }

        let registry = data.registry().clone();
        let registry = registry.read().map_err(|_| {
            ECSError::from(ExecutionError::LockPoisoned {
                what: "component registry",
            })
        })?;
        let (archetypes, world_state) = data.gpu_download_parts();
        world_state
            .mirror
            .download_signature(&runtime, archetypes, &pending, &registry)?;
        world_state.pending_download = Signature::default();
        Ok(())
    })
}

/// Executes a single GPU-backed ECS system with exclusive world access.
pub(crate) fn execute_gpu_system(
    ecs: ECSReference<'_>,
    system: &dyn System,
    gpu: &dyn GpuSystem,
    run_context: RunContext,
) -> ECSResult<()> {
    ecs.with_exclusive(|data| {
        let columns = Columns::of(system.access());
        let runtime = data.gpu_resources_mut().runtime()?;
        data.gpu_resources_mut().ensure_created(&runtime.context)?;
        data.gpu_resources_mut().upload_dirty(&runtime.context)?;

        let registry = data.registry().clone();
        let registry = registry.read().map_err(|_| {
            ECSError::from(ExecutionError::LockPoisoned {
                what: "component registry",
            })
        })?;
        {
            let (archetypes, dirty_chunks, world_state, gpu_resources) = data.gpu_execution_parts();
            world_state.mirror.upload_signature_dirty_chunks(
                &runtime,
                archetypes,
                &columns.signature(),
                dirty_chunks,
                &registry,
            )?;
            let dispatch = Dispatch {
                runtime: &runtime,
                system_id: system.id(),
                gpu,
                run_context,
                columns: &columns,
                resources: gpu_resources,
            };
            dispatch.run(world_state, archetypes)?;
        }

        or_signature_in_place(
            &mut data.gpu_world_state_mut().pending_download,
            &system.access().write,
        );
        let writes = gpu.writes_resources();
        let written = if writes.is_empty() {
            gpu.uses_resources()
        } else {
            writes
        };
        for &resource_id in written {
            data.gpu_resources_mut()
                .mark_pending_download(resource_id)?;
        }
        Ok(())
    })
}

/// One run of a GPU system.
struct Dispatch<'a> {
    runtime: &'a DeviceRuntime,
    system_id: SystemID,
    gpu: &'a dyn GpuSystem,
    run_context: RunContext,
    columns: &'a Columns,
    resources: &'a GPUResourceRegistry,
}

impl Dispatch<'_> {
    fn run(&self, world: &mut GpuWorldState, archetypes: &[Archetype]) -> ECSResult<()> {
        let mut resource_ids: SmallVec<[GPUResourceID; 4]> = SmallVec::new();
        for &id in self.gpu.uses_resources() {
            if !resource_ids.contains(&id) {
                resource_ids.push(id);
            }
        }
        let bindings = self.resources.flattened_binding_descs(&resource_ids);
        let pipeline = self.runtime.pipelines.lock().system(
            self.runtime,
            &SystemPipelineDesc {
                shader: self.gpu.shader(),
                entry_point: self.gpu.entry_point(),
                reads: self.columns.reads.len(),
                writes: self.columns.writes.len(),
                resources: &bindings,
            },
        )?;

        let parts = self.parts(&pipeline, world, archetypes)?;
        if parts.is_empty() {
            return Ok(());
        }
        let stride = self.write_params(world, &parts)?;
        world.bind_groups.sync(
            (world.mirror.binding_generation(), world.params_generation),
            self.resources.binding_generation(),
        );

        self.runtime.scope("dispatching a GPU system", || {
            let resource_group = match &pipeline.resources {
                Some(layout) => {
                    Some(self.resource_group(world, layout, &resource_ids, &bindings)?)
                }
                None => None,
            };
            let groups = parts
                .iter()
                .map(|&part| self.column_group(world, &pipeline.columns, part))
                .collect::<ECSResult<Vec<_>>>()?;
            self.submit(
                &pipeline,
                &parts,
                &groups,
                resource_group.as_deref(),
                stride,
            );
            Ok(())
        })?
    }

    /// Splits the matching archetypes into dispatches.
    fn parts(
        &self,
        pipeline: &SystemPipeline,
        world: &GpuWorldState,
        archetypes: &[Archetype],
    ) -> ECSResult<Vec<Part>> {
        let workgroup = u64::from(pipeline.shader.workgroup_size[0]);
        let max_groups = u64::from(self.runtime.limits.max_compute_workgroups_per_dimension);
        let max_rows = workgroup * max_groups;
        let signature = self.columns.signature();
        let mut parts = Vec::new();
        for archetype in archetypes {
            let rows = archetype.length()? as u64;
            if rows == 0 || !archetype.signature().contains_all(&signature) {
                continue;
            }
            check_limit("rows of an archetype", rows, u64::from(u32::MAX))?;
            let rows_per_part = if rows <= max_rows {
                rows
            } else if self.gpu.accesses_own_row_only() {
                let step = self.row_alignment(world, archetype)?;
                max_rows / step * step
            } else {
                return Err(too_many_workgroups(rows, workgroup, max_groups));
            };
            let mut first_row = 0;
            while first_row < rows {
                let count = rows_per_part.min(rows - first_row);
                parts.push(Part {
                    archetype: archetype.archetype_id(),
                    first_row: first_row as u32,
                    rows: count as u32,
                    is_whole: rows_per_part == rows,
                });
                first_row += count;
            }
        }
        Ok(parts)
    }

    /// Smallest number of rows whose size is a valid buffer offset for every
    /// column of the system.
    fn row_alignment(&self, world: &GpuWorldState, archetype: &Archetype) -> ECSResult<u64> {
        let alignment = u64::from(self.runtime.limits.min_storage_buffer_offset_alignment);
        let mut rows = 1;
        for (component, access) in self.columns.all() {
            let size = world
                .mirror
                .row_size(archetype.archetype_id(), component)
                .ok_or_else(|| missing_buffer(archetype.archetype_id(), component, access))?;
            rows = lcm(rows, alignment / gcd(alignment, size));
        }
        Ok(rows)
    }

    /// Writes the parameters of all parts and returns the distance between
    /// them in the parameter buffer.
    fn write_params(&self, world: &mut GpuWorldState, parts: &[Part]) -> ECSResult<u32> {
        let alignment = self.runtime.limits.min_uniform_buffer_offset_alignment;
        let stride = (PARAMS_SIZE as u32).next_multiple_of(alignment);
        let mut bytes = vec![0u8; stride as usize * parts.len()];
        let mut archetype_base = 0u32;
        for (slot, part) in bytes.chunks_exact_mut(stride as usize).zip(parts) {
            let params = Params {
                entity_len: part.rows,
                archetype_base,
                simulation_seed_lo: self.run_context.simulation_seed as u32,
                simulation_seed_hi: (self.run_context.simulation_seed >> 32) as u32,
                tick_lo: self.run_context.tick as u32,
                tick_hi: (self.run_context.tick >> 32) as u32,
                system_id: u32::from(self.run_context.system_id),
                _pad0: 0,
            };
            slot[..size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&params));
            archetype_base = archetype_base.saturating_add(part.rows);
        }
        world.reserve_params(self.runtime, bytes.len() as u64)?;
        if let Some(buffer) = &world.params {
            self.runtime.context.queue.write_buffer(buffer, 0, &bytes);
        }
        Ok(stride)
    }

    fn column_group(
        &self,
        world: &mut GpuWorldState,
        layout: &wgpu::BindGroupLayout,
        part: Part,
    ) -> ECSResult<Arc<wgpu::BindGroup>> {
        let key = ColumnGroupKey {
            system_id: self.system_id,
            columns: self.columns.clone(),
            archetype: part.archetype,
            bound_rows: part.bound_rows(),
        };
        if let Some(group) = world.bind_groups.columns.get(&key) {
            return Ok(Arc::clone(group));
        }
        let params = world
            .params
            .as_ref()
            .ok_or_else(|| ECSError::from(ExecutionError::SchedulerInvariantViolation))?;
        let mut entries: SmallVec<[wgpu::BindGroupEntry; 8]> = SmallVec::new();
        for (component, access) in self.columns.all() {
            let binding = world
                .mirror
                .binding(part.archetype, component, part.bound_rows())
                .ok_or_else(|| missing_buffer(part.archetype, component, access))?;
            entries.push(wgpu::BindGroupEntry {
                binding: entries.len() as u32,
                resource: wgpu::BindingResource::Buffer(binding),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: entries.len() as u32,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: params,
                offset: 0,
                size: wgpu::BufferSize::new(PARAMS_SIZE),
            }),
        });
        let group = self.create_group("syren_columns", layout, &entries);
        world.bind_groups.columns.insert(key, Arc::clone(&group));
        Ok(group)
    }

    fn resource_group(
        &self,
        world: &mut GpuWorldState,
        layout: &wgpu::BindGroupLayout,
        ids: &[GPUResourceID],
        bindings: &[GPUBindingDesc],
    ) -> ECSResult<Arc<wgpu::BindGroup>> {
        let key = ResourceGroupKey {
            system_id: self.system_id,
            resources: ids.into(),
            bindings: bindings.iter().map(|desc| desc.kind).collect(),
        };
        if let Some(group) = world.bind_groups.resources.get(&key) {
            return Ok(Arc::clone(group));
        }
        let mut entries = Vec::with_capacity(bindings.len());
        self.resources
            .append_bind_group_entries(ids, 0, &mut entries)?;
        let group = self.create_group("syren_resources", layout, &entries);
        world.bind_groups.resources.insert(key, Arc::clone(&group));
        Ok(group)
    }

    fn create_group(
        &self,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> Arc<wgpu::BindGroup> {
        let descriptor = wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries,
        };
        Arc::new(self.runtime.context.device.create_bind_group(&descriptor))
    }

    fn submit(
        &self,
        pipeline: &SystemPipeline,
        parts: &[Part],
        column_groups: &[Arc<wgpu::BindGroup>],
        resource_group: Option<&wgpu::BindGroup>,
        stride: u32,
    ) {
        let context = &self.runtime.context;
        let mut encoder = context.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline.pipeline);
            if let Some(group) = resource_group {
                pass.set_bind_group(1, group, &[]);
            }
            for (i, (part, group)) in parts.iter().zip(column_groups).enumerate() {
                pass.set_bind_group(0, group.as_ref(), &[i as u32 * stride]);
                let groups = part.rows.div_ceil(pipeline.shader.workgroup_size[0]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        context.queue.submit(Some(encoder.finish()));
    }
}

fn missing_buffer(
    archetype_id: ArchetypeID,
    component_id: ComponentID,
    access: GPUAccessMode,
) -> ECSError {
    ECSError::from(ExecutionError::GpuMissingBuffer {
        archetype_id,
        component_id,
        access,
    })
}

fn too_many_workgroups(rows: u64, workgroup: u64, max_groups: u64) -> ECSError {
    let fitting = rows.div_ceil(max_groups);
    let remedy = format!(
        "use a workgroup size of at least {fitting}, or declare `GpuSystem::accesses_own_row_only`"
    );
    ECSError::from(ExecutionError::GpuLimitExceeded {
        limit: Box::new(GpuLimit {
            what: "workgroups of one dispatch",
            needed: rows.div_ceil(workgroup),
            limit: max_groups,
            remedy: Some(remedy.into()),
        }),
    })
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn lcm(a: u64, b: u64) -> u64 {
    a / gcd(a, b) * b
}

/// Description of one framework-owned compute dispatch.
#[cfg(feature = "messaging_gpu")]
pub(crate) struct BoundaryKernelDesc<'a> {
    /// WGSL shader source.
    pub shader: &'static str,
    /// Compute entry point.
    pub entry_point: &'static str,
    /// Binding layout of group 0.
    pub bindings: &'a [GPUBindingDesc],
    /// Bind group entries of group 0.
    pub entries: &'a [wgpu::BindGroupEntry<'a>],
    /// Number of workgroups in x.
    pub workgroups_x: u32,
}

/// Access of boundary work to the device.
#[cfg(feature = "messaging_gpu")]
pub(crate) struct BoundaryGpuDispatch {
    runtime: Arc<DeviceRuntime>,
}

#[cfg(feature = "messaging_gpu")]
impl BoundaryGpuDispatch {
    /// The device and queue.
    #[inline]
    pub(crate) fn context(&self) -> &crate::gpu::GPUContext {
        &self.runtime.context
    }

    /// Runs an engine kernel and waits for it.
    pub(crate) fn dispatch(&self, desc: BoundaryKernelDesc<'_>) -> ECSResult<()> {
        let runtime = &self.runtime;
        check_limit(
            "workgroups of one dispatch",
            u64::from(desc.workgroups_x),
            u64::from(runtime.limits.max_compute_workgroups_per_dimension),
        )?;
        let pipeline = runtime.pipelines.lock().kernel(
            runtime,
            desc.shader,
            desc.entry_point,
            desc.bindings,
        )?;
        let device = &runtime.context.device;
        runtime.scope(desc.entry_point, || {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(desc.entry_point),
                layout: &pipeline.bindings,
                entries: desc.entries,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(desc.workgroups_x.max(1), 1, 1);
            }
            runtime.context.queue.submit(Some(encoder.finish()));
        })?;
        runtime.wait()
    }
}

/// Runs framework-owned boundary GPU work.
#[cfg(feature = "messaging_gpu")]
pub(crate) fn with_boundary_dispatch<R>(
    gpu_resources: &mut GPUResourceRegistry,
    f: impl FnOnce(&mut BoundaryGpuDispatch, &mut GPUResourceRegistry) -> ECSResult<R>,
) -> ECSResult<R> {
    let runtime = gpu_resources.runtime()?;
    gpu_resources.ensure_created(&runtime.context)?;
    gpu_resources.upload_dirty(&runtime.context)?;
    f(&mut BoundaryGpuDispatch { runtime }, gpu_resources)
}
