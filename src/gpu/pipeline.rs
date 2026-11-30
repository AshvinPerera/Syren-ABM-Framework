//! Compute pipelines of systems and of the engine's own kernels.
//!
//! # Binding model of systems
//!
//! Group 0 holds the component columns the system reads, then those it writes
//! (both by ascending component id), then the uniform `Params`. Group 1 holds
//! the bindings of the system's GPU resources, in declaration order.

use std::collections::HashMap;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::engine::error::ECSResult;
use crate::gpu::resource::{GPUBindingDesc, GPUBindingKind};
use crate::gpu::runtime::DeviceRuntime;
use crate::gpu::shader::{mismatch, ShaderInfo};

/// Identity of a `'static` string: its address and length.
type TextKey = (usize, usize);

fn text_key(text: &'static str) -> TextKey {
    (text.as_ptr() as usize, text.len())
}

type Layout = SmallVec<[GPUBindingDesc; 8]>;

/// Identity of a system's pipeline. Equal shader texts at different addresses
/// have different keys, which costs a second pipeline and nothing else.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SystemKey {
    shader: TextKey,
    entry_point: TextKey,
    reads: usize,
    writes: usize,
    resources: Layout,
}

/// Pipeline of a GPU system.
#[derive(Debug)]
pub(crate) struct SystemPipeline {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) columns: wgpu::BindGroupLayout,
    pub(crate) resources: Option<wgpu::BindGroupLayout>,
    pub(crate) shader: ShaderInfo,
}

/// What a system's pipeline depends on.
pub(crate) struct SystemPipelineDesc<'a> {
    pub(crate) shader: &'static str,
    pub(crate) entry_point: &'static str,
    /// Number of columns that are only read.
    pub(crate) reads: usize,
    /// Number of columns that are written.
    pub(crate) writes: usize,
    /// Bindings of group 1.
    pub(crate) resources: &'a [GPUBindingDesc],
}

/// Pipeline of an engine kernel. Its bind group starts with the parameters, which
/// have a dynamic offset.
#[cfg(feature = "messaging_gpu")]
#[derive(Debug)]
pub(crate) struct KernelPipeline {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bindings: wgpu::BindGroupLayout,
}

/// Pipelines of one device, created on first use.
#[derive(Debug, Default)]
pub(crate) struct PipelineCache {
    systems: HashMap<SystemKey, Arc<SystemPipeline>>,
    #[cfg(feature = "messaging_gpu")]
    kernels: HashMap<(TextKey, TextKey, Layout), Arc<KernelPipeline>>,
}

impl PipelineCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Returns the pipeline of a system.
    ///
    /// # Errors
    /// [`ExecutionError::GpuShaderMismatch`](crate::ExecutionError::GpuShaderMismatch)
    /// if the shader is invalid or writes a read-only resource, and
    /// [`ExecutionError::GpuDispatchFailed`](crate::ExecutionError::GpuDispatchFailed)
    /// with wgpu's message if the shader does not fit the bindings.
    pub(crate) fn system(
        &mut self,
        runtime: &DeviceRuntime,
        desc: &SystemPipelineDesc<'_>,
    ) -> ECSResult<Arc<SystemPipeline>> {
        let key = SystemKey {
            shader: text_key(desc.shader),
            entry_point: text_key(desc.entry_point),
            reads: desc.reads,
            writes: desc.writes,
            resources: desc.resources.into(),
        };
        if let Some(pipeline) = self.systems.get(&key) {
            return Ok(Arc::clone(pipeline));
        }
        let pipeline = Arc::new(create_system_pipeline(runtime, desc)?);
        self.systems.insert(key, Arc::clone(&pipeline));
        Ok(pipeline)
    }

    /// Returns the pipeline of an engine kernel.
    #[cfg(feature = "messaging_gpu")]
    pub(crate) fn kernel(
        &mut self,
        runtime: &DeviceRuntime,
        shader: &'static str,
        entry_point: &'static str,
        bindings: &[GPUBindingDesc],
    ) -> ECSResult<Arc<KernelPipeline>> {
        let key = (text_key(shader), text_key(entry_point), bindings.into());
        if let Some(pipeline) = self.kernels.get(&key) {
            return Ok(Arc::clone(pipeline));
        }
        let pipeline = runtime.scope(entry_point, || {
            let layout = bind_group_layout(runtime, entry_point, bindings, Some(0));
            KernelPipeline {
                pipeline: compute_pipeline(runtime, shader, entry_point, &[Some(&layout)]),
                bindings: layout,
            }
        })?;
        let pipeline = Arc::new(pipeline);
        self.kernels.insert(key, Arc::clone(&pipeline));
        Ok(pipeline)
    }
}

fn create_system_pipeline(
    runtime: &DeviceRuntime,
    desc: &SystemPipelineDesc<'_>,
) -> ECSResult<SystemPipeline> {
    let shader = ShaderInfo::parse(desc.shader, desc.entry_point)?;
    for &binding in &shader.writable_resources {
        let declared = desc.resources.get(binding as usize).map(|d| d.kind);
        if declared.is_some_and(|kind| kind != GPUBindingKind::StorageReadWrite) {
            return Err(mismatch(format!(
                "group 1 binding {binding} is read_write in the shader, but the system only reads the resource"
            )));
        }
    }

    let column = |kind| GPUBindingDesc { kind };
    let mut columns: Layout = SmallVec::new();
    columns.resize(desc.reads, column(GPUBindingKind::StorageRead));
    columns.resize(
        desc.reads + desc.writes,
        column(GPUBindingKind::StorageReadWrite),
    );
    columns.push(column(GPUBindingKind::Uniform));
    let params = columns.len() - 1;

    runtime.scope("creating the pipeline of a GPU system", || {
        let columns = bind_group_layout(runtime, "syren_columns", &columns, Some(params));
        let resources = (!desc.resources.is_empty())
            .then(|| bind_group_layout(runtime, "syren_resources", desc.resources, None));
        let layouts: Vec<Option<&wgpu::BindGroupLayout>> = std::iter::once(&columns)
            .chain(&resources)
            .map(Some)
            .collect();
        let pipeline = compute_pipeline(runtime, desc.shader, desc.entry_point, &layouts);
        SystemPipeline {
            pipeline,
            columns,
            resources,
            shader,
        }
    })
}

/// Layout of buffers at consecutive bindings; the one at `dynamic` has a
/// dynamic offset.
fn bind_group_layout(
    runtime: &DeviceRuntime,
    label: &str,
    bindings: &[GPUBindingDesc],
    dynamic: Option<usize>,
) -> wgpu::BindGroupLayout {
    let entries: SmallVec<[wgpu::BindGroupLayoutEntry; 8]> = bindings
        .iter()
        .enumerate()
        .map(|(binding, desc)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: desc.kind.binding_type(),
                has_dynamic_offset: dynamic == Some(binding),
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    runtime
        .context
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        })
}

fn compute_pipeline(
    runtime: &DeviceRuntime,
    shader: &'static str,
    entry_point: &'static str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::ComputePipeline {
    let device = &runtime.context.device;
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry_point),
        bind_group_layouts: layouts,
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry_point),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}
