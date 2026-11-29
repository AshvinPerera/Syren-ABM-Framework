//! Storage buffers that grow.

use crate::engine::error::ECSResult;
use crate::gpu::runtime::DeviceRuntime;

/// Usage of the engine's storage buffers.
pub(crate) const STORAGE_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

/// Creates a storage buffer of `size` bytes, rounded up to a multiple of 4.
pub(crate) fn create_storage(
    runtime: &DeviceRuntime,
    label: &'static str,
    size: u64,
) -> ECSResult<wgpu::Buffer> {
    let size = size.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
    runtime.check_storage_size(size)?;
    let descriptor = wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: STORAGE_USAGE,
        mapped_at_creation: false,
    };
    runtime.scope("creating a storage buffer", || {
        runtime.context.device.create_buffer(&descriptor)
    })
}

/// Replaces `buffer` by a larger one if it has fewer than `needed` bytes, keeping
/// the first `kept` bytes. Returns whether it was replaced.
///
/// The new size is half as large again, as far as the device can bind it, so that
/// steady growth copies every byte a bounded number of times.
pub(crate) fn grow_storage(
    runtime: &DeviceRuntime,
    buffer: &mut wgpu::Buffer,
    needed: u64,
    kept: u64,
) -> ECSResult<bool> {
    let old = buffer.size();
    if old >= needed {
        return Ok(false);
    }
    let max = runtime.max_storage_size() & !(wgpu::COPY_BUFFER_ALIGNMENT - 1);
    let size = needed.max((old + old / 2).min(max));
    let grown = create_storage(runtime, "syren_grown", size)?;
    if kept > 0 {
        let device = &runtime.context.device;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &grown, 0, kept);
        // Submitted now, so that it precedes the writes of new contents.
        runtime.context.queue.submit(Some(encoder.finish()));
    }
    *buffer = grown;
    Ok(true)
}
