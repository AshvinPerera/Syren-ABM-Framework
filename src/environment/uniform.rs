//! Environment values as a uniform buffer of GPU systems.
//!
//! An [`EnvUniformLayout`] lists the keys. A model registers it with
//! [`ModelBuilder::register_env_uniform`](crate::model::ModelBuilder::register_env_uniform)
//! and the GPU systems that list the returned use bind it as
//! `var<uniform>`. Before every dispatch, the values that were written since the
//! last one are uploaded, whoever wrote them.

use std::any::Any;
use std::sync::Arc;

use crate::engine::error::{ECSError, ECSResult, ExecutionError};
use crate::engine::types::ChannelID;
use crate::gpu::{
    check_limit, GPUBindingDesc, GPUBindingKind, GPUBindingSet, GPUContext, GPUResource,
};

use super::error::{EnvironmentError, EnvironmentResult};
use super::handle::EnvKey;
use super::store::{EnvValue, Environment, EnvironmentId};

mod sealed {
    pub trait Sealed {}
}

/// Types with the same layout in Rust and in a WGSL uniform buffer.
pub trait EnvPod: EnvValue + bytemuck::Pod + sealed::Sealed {
    /// Name of the type in WGSL.
    const WGSL_TYPE: &'static str;
    /// Alignment in a uniform buffer.
    const ALIGN: usize;
}

macro_rules! env_pod {
    ($($rust:ty, $wgsl:literal, $align:literal;)*) => {
        $(
            impl sealed::Sealed for $rust {}
            impl EnvPod for $rust {
                const WGSL_TYPE: &'static str = $wgsl;
                const ALIGN: usize = $align;
            }
        )*
    };
}

env_pod! {
    f32, "f32", 4;
    u32, "u32", 4;
    i32, "i32", 4;
    [f32; 2], "vec2<f32>", 8;
    [u32; 2], "vec2<u32>", 8;
    [i32; 2], "vec2<i32>", 8;
    [f32; 3], "vec3<f32>", 16;
    [u32; 3], "vec3<u32>", 16;
    [i32; 3], "vec3<i32>", 16;
    [f32; 4], "vec4<f32>", 16;
    [u32; 4], "vec4<u32>", 16;
    [i32; 4], "vec4<i32>", 16;
}

/// Size of a uniform buffer is a multiple of this.
const STRUCT_ALIGN: usize = 16;

/// Writes the value of a slot to the bytes of its field.
type Encode = fn(&Environment, u32, &mut [u8]) -> EnvironmentResult<()>;

fn encode_pod<T: EnvPod>(env: &Environment, slot: u32, out: &mut [u8]) -> EnvironmentResult<()> {
    out.copy_from_slice(bytemuck::bytes_of(&env.value_at::<T>(slot)?));
    Ok(())
}

fn encode_f64(env: &Environment, slot: u32, out: &mut [u8]) -> EnvironmentResult<()> {
    let value = env.value_at::<f64>(slot)? as f32;
    out.copy_from_slice(bytemuck::bytes_of(&value));
    Ok(())
}

fn encode_bool(env: &Environment, slot: u32, out: &mut [u8]) -> EnvironmentResult<()> {
    let value = u32::from(env.value_at::<bool>(slot)?);
    out.copy_from_slice(bytemuck::bytes_of(&value));
    Ok(())
}

struct Field {
    name: &'static str,
    slot: u32,
    channel: ChannelID,
    offset: usize,
    size: usize,
    wgsl_type: &'static str,
    encode: Encode,
}

/// Fields of a uniform buffer, in order.
///
/// ```
/// use syren::environment::{EnvUniformLayout, EnvironmentBuilder};
///
/// let environment = EnvironmentBuilder::new()
///     .register("rate", 0.05_f32)?
///     .register("wind", [1.0_f32, 0.0])?
///     .build()?;
/// let layout = EnvUniformLayout::new()
///     .include(environment.env_key::<f32>("rate")?)?
///     .include(environment.env_key::<[f32; 2]>("wind")?)?;
/// assert_eq!(layout.byte_size(), 16);
/// assert_eq!(
///     layout.wgsl_struct("Env"),
///     "struct Env {\n    rate: f32,\n    wind: vec2<f32>,\n};\n"
/// );
/// # Ok::<(), syren::ECSError>(())
/// ```
#[derive(Default)]
pub struct EnvUniformLayout {
    environment: Option<EnvironmentId>,
    fields: Vec<Field>,
    /// End of the last field.
    end: usize,
}

impl EnvUniformLayout {
    /// A layout without fields.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the value of `key`.
    ///
    /// # Errors
    /// [`EnvironmentError::ForeignKey`] if the key belongs to another environment
    /// than those before it.
    pub fn include<T: EnvPod>(self, key: EnvKey<T>) -> EnvironmentResult<Self> {
        self.add(key, size_of::<T>(), T::ALIGN, T::WGSL_TYPE, encode_pod::<T>)
    }

    /// Adds the value of `key`, rounded to the nearest `f32`.
    ///
    /// # Errors
    /// As for [`include`](Self::include).
    pub fn include_f64_as_f32(self, key: EnvKey<f64>) -> EnvironmentResult<Self> {
        self.add(key, 4, 4, "f32", encode_f64)
    }

    /// Adds the value of `key` as 0 or 1.
    ///
    /// # Errors
    /// As for [`include`](Self::include).
    pub fn include_bool_as_u32(self, key: EnvKey<bool>) -> EnvironmentResult<Self> {
        self.add(key, 4, 4, "u32", encode_bool)
    }

    fn add<T>(
        mut self,
        key: EnvKey<T>,
        size: usize,
        align: usize,
        wgsl_type: &'static str,
        encode: Encode,
    ) -> EnvironmentResult<Self> {
        let environment = *self.environment.get_or_insert(key.env);
        if key.env != environment {
            return Err(foreign(key.name));
        }
        let offset = self.end.next_multiple_of(align);
        self.end = offset + size;
        self.fields.push(Field {
            name: key.name,
            slot: key.slot,
            channel: key.channel_id(),
            offset,
            size,
            wgsl_type,
            encode,
        });
        Ok(self)
    }

    /// Size of the buffer in bytes.
    pub fn byte_size(&self) -> usize {
        self.end.next_multiple_of(STRUCT_ALIGN)
    }

    /// Checks that [`byte_size`](Self::byte_size) is `expected`.
    ///
    /// # Errors
    /// [`EnvironmentError::UniformLayoutMismatch`].
    pub fn validate_byte_size(self, expected: usize) -> EnvironmentResult<Self> {
        let actual = self.byte_size();
        if actual != expected {
            return Err(EnvironmentError::UniformLayoutMismatch { expected, actual });
        }
        Ok(self)
    }

    /// Declaration of the struct in WGSL. The fields have the names of the keys,
    /// with `_` for every character that WGSL does not allow.
    pub fn wgsl_struct(&self, name: &str) -> String {
        let mut out = format!("struct {name} {{\n");
        for field in &self.fields {
            let identifier: String = field
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            let prefix = if identifier.starts_with(|c: char| c.is_ascii_digit()) {
                "n"
            } else {
                ""
            };
            out += &format!("    {prefix}{identifier}: {},\n", field.wgsl_type);
        }
        out + "};\n"
    }

    /// Channels and names of the keys. Systems that use the buffer declare the
    /// channels in [`AccessSets::env_read`](crate::AccessSets::env_read).
    pub fn channels(&self) -> impl Iterator<Item = (ChannelID, &'static str)> + '_ {
        self.fields.iter().map(|field| (field.channel, field.name))
    }

    /// Checks that the keys belong to `environment` and that there is one.
    pub(crate) fn check(&self, environment: EnvironmentId) -> EnvironmentResult<()> {
        match (self.environment, self.fields.first()) {
            (Some(id), _) if id == environment => Ok(()),
            (_, Some(field)) => Err(foreign(field.name)),
            (_, None) => Err(EnvironmentError::EmptyUniform),
        }
    }

    /// Creates the resource, for a world without a model. Register it with
    /// [`ECSReference::register_gpu_resource`](crate::ECSReference::register_gpu_resource);
    /// its bindings are those of
    /// [`GPUResourceUse::read`](crate::GPUResourceUse::read).
    ///
    /// # Errors
    /// [`EnvironmentError::EmptyUniform`] without fields, and
    /// [`EnvironmentError::ForeignKey`] if the keys belong to another environment.
    pub fn build(self, environment: Arc<Environment>) -> EnvironmentResult<EnvUniformBuffer> {
        self.check(environment.id())?;
        Ok(EnvUniformBuffer {
            uploaded: vec![None; self.fields.len()],
            bytes: vec![0; self.byte_size()],
            environment,
            fields: self.fields,
            buffer: None,
        })
    }
}

fn foreign(key: &'static str) -> EnvironmentError {
    EnvironmentError::ForeignKey { key }
}

/// Uniform buffer with values of an environment.
pub struct EnvUniformBuffer {
    environment: Arc<Environment>,
    fields: Vec<Field>,
    /// Version of each field's value on the device.
    uploaded: Vec<Option<u64>>,
    bytes: Vec<u8>,
    buffer: Option<wgpu::Buffer>,
}

impl GPUResource for EnvUniformBuffer {
    fn name(&self) -> &str {
        "environment uniform"
    }

    fn create_gpu(&mut self, ctx: &GPUContext) -> ECSResult<()> {
        let size = self.bytes.len() as u64;
        let limits = ctx.device.limits();
        let max = limits.max_uniform_buffer_binding_size;
        check_limit("bytes of a uniform buffer", size, max)?;
        self.buffer = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("syren_env_uniform"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        Ok(())
    }

    fn upload(&mut self, ctx: &GPUContext) -> ECSResult<()> {
        let Some(buffer) = &self.buffer else {
            return Err(not_created());
        };
        for (field, uploaded) in self.fields.iter().zip(&mut self.uploaded) {
            // Read before the value: a write in between is uploaded again.
            let version = self.environment.version_at(field.slot);
            let bytes = &mut self.bytes[field.offset..][..field.size];
            (field.encode)(&self.environment, field.slot, bytes)?;
            *uploaded = Some(version);
        }
        ctx.queue.write_buffer(buffer, 0, &self.bytes);
        Ok(())
    }

    fn needs_upload(&self) -> bool {
        let is_old = |(field, uploaded): (&Field, &Option<u64>)| {
            *uploaded != Some(self.environment.version_at(field.slot))
        };
        self.fields.iter().zip(&self.uploaded).any(is_old)
    }

    fn download(&mut self, _: &GPUContext) -> ECSResult<()> {
        Ok(())
    }

    fn bindings(&self, _: GPUBindingSet) -> &[GPUBindingDesc] {
        &[GPUBindingDesc {
            kind: GPUBindingKind::Uniform,
        }]
    }

    fn encode_bind_group_entries<'a>(
        &'a self,
        _: GPUBindingSet,
        base: u32,
        out: &mut Vec<wgpu::BindGroupEntry<'a>>,
    ) -> ECSResult<()> {
        let buffer = self.buffer.as_ref().ok_or_else(not_created)?;
        out.push(wgpu::BindGroupEntry {
            binding: base,
            resource: buffer.as_entire_binding(),
        });
        Ok(())
    }

    fn binding_generation(&self) -> u64 {
        u64::from(self.buffer.is_some())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn not_created() -> ECSError {
    ECSError::from(ExecutionError::GpuDispatchFailed {
        message: "the environment uniform buffer does not exist".into(),
    })
}
