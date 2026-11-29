//! Buffers of one GPU message type.

use std::any::Any;

use crate::engine::error::{ECSError, ECSResult, ExecutionError};
use crate::engine::types::SystemID;
use crate::gpu::{
    grow_storage, DeviceRuntime, GPUBindingDesc, GPUBindingKind, GPUBindingSet, GPUContext,
    GPUResource,
};
use crate::messaging::error::MessagingError;
use crate::messaging::registry::{Capacity, Specialisation};

use super::layout::{
    self, GpuKeyMetadata, APPEND_COUNTER, CAPACITY, CONTROL_BYTES, CONTROL_WORDS, FINAL_COUNT,
    FIRST_INVALID, INDEX_WORDS, ITEM_SIZE, NONE_INVALID, OVERFLOW,
};
use super::{GpuEmissionMode, GpuFinalisePolicy, GpuMessageOptions, CONSUMER, PRODUCER};

/// Slots that one dispatch may fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SlotRange {
    system_id: SystemID,
    pub(super) base: u32,
    pub(super) len: u32,
}

/// Buffers of a message type on the device.
#[derive(Debug)]
pub(super) struct Buffers {
    pub(super) control: wgpu::Buffer,
    /// Messages of the slots.
    pub(super) raw: wgpu::Buffer,
    /// One word per slot, nonzero if it holds a message.
    pub(super) flags: wgpu::Buffer,
    /// Finalised messages.
    pub(super) messages: wgpu::Buffer,
    pub(super) index: wgpu::Buffer,
    /// CPU messages to finalise on the device.
    pub(super) upload: wgpu::Buffer,
    /// First coordinates of the cells of spatial messages.
    pub(super) edges: wgpu::Buffer,
}

/// The messages of one type on the device.
#[derive(Debug)]
pub(crate) struct GpuMessageResource {
    name: String,
    pub(super) item_size: usize,
    /// Number of messages to make room for at first.
    initial: usize,
    /// Number of messages that may be taken by appending.
    max: Option<usize>,
    pub(super) specialisation: Specialisation,
    options: GpuMessageOptions,
    /// Words of the key, if the kernels can find it.
    pub(super) key_words: Option<[u32; 2]>,
    /// Ranges filled in this tick, in the order of their dispatches.
    ranges: Vec<SlotRange>,
    /// Number of slots whose flags may be set from earlier ticks.
    stale_flags: u32,
    /// Whether the device holds the control words of an earlier tick.
    control_stale: bool,
    pub(super) buffers: Option<Buffers>,
    generation: u64,
}

impl GpuMessageResource {
    /// # Errors
    /// [`MessagingError::InvalidGpuMessageLayout`],
    /// [`MessagingError::AppendNeedsCapacity`], or
    /// [`MessagingError::GpuFinaliseUnsupported`].
    pub(crate) fn new(
        type_name: &'static str,
        item_size: usize,
        capacity: Capacity,
        specialisation: Specialisation,
        options: GpuMessageOptions,
        key: GpuKeyMetadata,
    ) -> Result<Self, MessagingError> {
        layout::validate(type_name, item_size, specialisation, key)?;
        let key_words = key.words(specialisation);
        if options.emission_mode == GpuEmissionMode::AppendUnordered && capacity.max.is_none() {
            return Err(MessagingError::AppendNeedsCapacity { type_name });
        }
        if options.finalise_policy == GpuFinalisePolicy::AlwaysGpu && key_words.is_none() {
            return Err(MessagingError::GpuFinaliseUnsupported { type_name });
        }
        Ok(Self {
            name: format!("messages of type {type_name}"),
            item_size,
            initial: capacity
                .initial
                .min(capacity.max.unwrap_or(usize::MAX))
                .max(1),
            max: capacity.max,
            specialisation,
            options,
            key_words,
            ranges: Vec::new(),
            stale_flags: 0,
            control_stale: false,
            buffers: None,
            generation: 0,
        })
    }

    pub(crate) fn policy(&self) -> GpuFinalisePolicy {
        self.options.finalise_policy
    }

    pub(super) fn is_append(&self) -> bool {
        self.options.emission_mode == GpuEmissionMode::AppendUnordered
    }

    /// Forgets the messages of the last tick.
    pub(crate) fn begin_tick(&mut self) {
        self.forget_slots();
        self.control_stale = self.buffers.is_some();
    }

    /// Forgets the slots.
    pub(super) fn forget_slots(&mut self) {
        self.stale_flags = self.stale_flags.max(self.slot_count());
        self.ranges.clear();
    }

    /// Number of slots reserved in this tick.
    pub(crate) fn slot_count(&self) -> u32 {
        self.ranges
            .iter()
            .map(|range| range.base + range.len)
            .max()
            .unwrap_or(0)
    }

    /// Ranges of slots in the order of delivery.
    pub(super) fn ranges(&self) -> Vec<SlotRange> {
        let mut ranges = self.ranges.clone();
        ranges.sort_by_key(|range| range.system_id);
        ranges
    }

    /// First slot that a dispatch may use.
    pub(crate) fn next_slot(&self) -> u32 {
        if self.is_append() {
            0
        } else {
            self.slot_count()
        }
    }

    /// Reserves the slots `base..base + rows` for a dispatch.
    pub(crate) fn reserve(
        &mut self,
        runtime: &DeviceRuntime,
        system_id: SystemID,
        base: u32,
        rows: u32,
    ) -> ECSResult<()> {
        let (base, len) = match self.max {
            Some(max) if self.is_append() => (0, u32::try_from(max).unwrap_or(u32::MAX)),
            _ => (base, rows),
        };
        let range = SlotRange {
            system_id,
            base,
            len,
        };
        // Appending dispatches share all slots.
        if self.is_append() && !self.ranges.is_empty() {
            return Ok(());
        }
        let (slots, kept) = (u64::from(base + len), u64::from(self.slot_count()));
        let item = self.item_size as u64;
        let Some(buffers) = &mut self.buffers else {
            return Err(not_created(&self.name));
        };
        let grew = grow_storage(runtime, &mut buffers.raw, slots * item, kept * item)?
            | grow_storage(runtime, &mut buffers.flags, slots * 4, kept * 4)?;
        self.generation += u64::from(grew);
        self.ranges.push(range);
        let capacity = [self.slot_count()];
        let control = &self.buffers()?.control;
        write_words(&runtime.context, control, CAPACITY, &capacity);
        Ok(())
    }

    /// Makes room for finalised messages and index words, and for CPU messages to
    /// finalise on the device.
    pub(super) fn reserve_final(
        &mut self,
        runtime: &DeviceRuntime,
        messages: usize,
        index_words: usize,
        upload: usize,
    ) -> ECSResult<()> {
        let item = self.item_size as u64;
        let Some(buffers) = &mut self.buffers else {
            return Err(not_created(&self.name));
        };
        let grew = grow_storage(runtime, &mut buffers.messages, messages as u64 * item, 0)?
            | grow_storage(runtime, &mut buffers.index, index_words as u64 * 4, 0)?
            | grow_storage(runtime, &mut buffers.upload, upload as u64 * item, 0)?;
        self.generation += u64::from(grew);
        Ok(())
    }

    /// Writes messages and index finalised on the CPU.
    pub(super) fn publish(
        &mut self,
        runtime: &DeviceRuntime,
        messages: &[u8],
        index: &[u32],
    ) -> ECSResult<()> {
        let count = messages.len() / self.item_size;
        self.reserve_final(runtime, count, index.len(), 0)?;
        let buffers = self.buffers()?;
        let queue = &runtime.context.queue;
        if !messages.is_empty() {
            queue.write_buffer(&buffers.messages, 0, messages);
        }
        if !index.is_empty() {
            queue.write_buffer(&buffers.index, 0, bytemuck::cast_slice(index));
        }
        let words = [count as u32, index.len() as u32];
        write_words(&runtime.context, &buffers.control, FINAL_COUNT, &words);
        Ok(())
    }

    /// Writes the control words that the kernels start from.
    pub(super) fn begin_finalise(
        &self,
        runtime: &DeviceRuntime,
        index_words: u32,
    ) -> ECSResult<()> {
        let control = &self.buffers()?.control;
        let context = &runtime.context;
        write_words(context, control, FINAL_COUNT, &[0, index_words]);
        write_words(context, control, FIRST_INVALID, &[NONE_INVALID, 0]);
        Ok(())
    }

    pub(super) fn buffers(&self) -> ECSResult<&Buffers> {
        self.buffers.as_ref().ok_or_else(|| not_created(&self.name))
    }

    /// Fails if a shader found no slot for a message.
    pub(super) fn check_emission(&self, control: &[u32]) -> ECSResult<()> {
        let max = self.slot_count() as usize;
        let appended = control[APPEND_COUNTER] as usize;
        let len = if self.is_append() { appended } else { max };
        if control[OVERFLOW] == 0 && len <= max {
            return Ok(());
        }
        Err(MessagingError::GpuEmitCapacityExceeded {
            resource: self.name.clone(),
            len: len.max(max + 1),
            max,
        }
        .into())
    }

    fn initial_control(&self) -> [u32; CONTROL_WORDS] {
        let mut control = [0; CONTROL_WORDS];
        control[ITEM_SIZE] = self.item_size as u32;
        control[INDEX_WORDS] = 1;
        control[FIRST_INVALID] = NONE_INVALID;
        control
    }

    /// First coordinates of the columns and rows of spatial messages.
    fn edges(&self) -> Vec<u32> {
        let axes = match self.specialisation {
            Specialisation::Spatial(config) if self.key_words.is_some() => config.axes(),
            _ => None,
        };
        match axes {
            Some((columns, rows)) => [columns.edges(), rows.edges()].concat(),
            None => vec![0],
        }
    }
}

impl GPUResource for GpuMessageResource {
    fn name(&self) -> &str {
        &self.name
    }

    fn create_gpu(&mut self, ctx: &GPUContext) -> ECSResult<()> {
        let buffer = |size: u64| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&self.name),
                size,
                usage: crate::gpu::STORAGE_USAGE,
                mapped_at_creation: false,
            })
        };
        let item = self.item_size as u64;
        let edges = self.edges();
        let buffers = Buffers {
            control: buffer(CONTROL_BYTES),
            raw: buffer(self.initial as u64 * item),
            flags: buffer(self.initial as u64 * 4),
            messages: buffer(self.initial as u64 * item),
            index: buffer(8),
            upload: buffer(item),
            edges: buffer(edges.len() as u64 * 4),
        };
        ctx.queue
            .write_buffer(&buffers.edges, 0, bytemuck::cast_slice(&edges));
        self.buffers = Some(buffers);
        self.control_stale = true;
        self.generation += 1;
        Ok(())
    }

    fn upload(&mut self, ctx: &GPUContext) -> ECSResult<()> {
        let buffers = self.buffers()?;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffers.flags, 0, Some(u64::from(self.stale_flags) * 4));
        encoder.clear_buffer(&buffers.index, 0, None);
        ctx.queue.submit(Some(encoder.finish()));
        write_words(ctx, &buffers.control, 0, &self.initial_control());
        self.stale_flags = 0;
        self.control_stale = false;
        Ok(())
    }

    fn needs_upload(&self) -> bool {
        self.control_stale
    }

    fn download(&mut self, _: &GPUContext) -> ECSResult<()> {
        Ok(())
    }

    fn automatic_download(&self) -> bool {
        // The boundary that finalises the messages reads what it needs.
        false
    }

    fn bindings(&self, set: GPUBindingSet) -> &[GPUBindingDesc] {
        const fn bindings(kind: GPUBindingKind) -> [GPUBindingDesc; 3] {
            [GPUBindingDesc { kind }; 3]
        }
        const WRITE: [GPUBindingDesc; 3] = bindings(GPUBindingKind::StorageReadWrite);
        const READ: [GPUBindingDesc; 3] = bindings(GPUBindingKind::StorageRead);
        match set {
            PRODUCER => &WRITE,
            CONSUMER => &READ,
            _ => &[],
        }
    }

    fn encode_bind_group_entries<'a>(
        &'a self,
        set: GPUBindingSet,
        base: u32,
        out: &mut Vec<wgpu::BindGroupEntry<'a>>,
    ) -> ECSResult<()> {
        let buffers = self.buffers()?;
        let bound = match set {
            PRODUCER => [&buffers.raw, &buffers.flags, &buffers.control],
            CONSUMER => [&buffers.messages, &buffers.index, &buffers.control],
            _ => return Ok(()),
        };
        out.extend(
            bound
                .into_iter()
                .zip(base..)
                .map(|(buffer, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }),
        );
        Ok(())
    }

    fn binding_generation(&self) -> u64 {
        self.generation
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Writes consecutive control words.
fn write_words(context: &GPUContext, control: &wgpu::Buffer, first: usize, words: &[u32]) {
    let bytes = bytemuck::cast_slice(words);
    context.queue.write_buffer(control, first as u64 * 4, bytes);
}

fn not_created(name: &str) -> ECSError {
    ECSError::from(ExecutionError::GpuDispatchFailed {
        message: format!("the buffers of {name} do not exist").into(),
    })
}
