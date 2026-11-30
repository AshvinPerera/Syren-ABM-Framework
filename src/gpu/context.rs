//! Device and queue, as GPU resources receive them.

/// The GPU device and its queue.
///
/// Created by the engine; GPU resources receive it to create and fill their
/// buffers.
#[derive(Debug)]
pub struct GPUContext {
    /// The device.
    pub device: wgpu::Device,

    /// The queue of the device.
    pub queue: wgpu::Queue,
}
