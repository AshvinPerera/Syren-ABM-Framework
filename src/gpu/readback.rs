//! Copies of device memory to the CPU.

use crate::engine::error::ECSResult;
use crate::gpu::runtime::{dispatch_failed, DeviceRuntime};

/// Bytes of a buffer to copy. Offset and size are multiples of 4.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    pub(crate) buffer: &'a wgpu::Buffer,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// Place of a source in the staging buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Slot {
    staging: usize,
    offset: u64,
}

/// Staging buffers, kept from one readback to the next.
#[derive(Default)]
pub(crate) struct Readback {
    staging: Vec<wgpu::Buffer>,
}

impl Readback {
    /// Submits `encoder`, followed by copies of `sources`, waits once, and calls
    /// `read` with the bytes of each source.
    ///
    /// # Errors
    /// Errors of the device, and those of `read`. The staging buffers can be used
    /// again in every case.
    pub(crate) fn read<R>(
        &mut self,
        runtime: &DeviceRuntime,
        mut encoder: wgpu::CommandEncoder,
        sources: &[Source<'_>],
        read: impl FnOnce(&[&[u8]]) -> ECSResult<R>,
    ) -> ECSResult<R> {
        let sizes: Vec<u64> = sources.iter().map(|source| source.size).collect();
        let (slots, used) = place(&sizes, runtime.limits.max_buffer_size);
        self.reserve(runtime, &used)?;
        runtime.scope("copying device memory", || {
            for (source, slot) in sources.iter().zip(&slots) {
                let staging = &self.staging[slot.staging];
                encoder.copy_buffer_to_buffer(
                    source.buffer,
                    source.offset,
                    staging,
                    slot.offset,
                    source.size,
                );
            }
            runtime.context.queue.submit(Some(encoder.finish()));
        })?;

        let mapped = Mapped::new(runtime, &self.staging[..used.len()], &used)?;
        let views: Vec<wgpu::BufferView> = mapped
            .buffers
            .iter()
            .zip(&used)
            .map(|(buffer, &size)| buffer.slice(..size).get_mapped_range())
            .collect();
        let bytes: Vec<&[u8]> = slots
            .iter()
            .zip(&sizes)
            .map(|(slot, &size)| &views[slot.staging][slot.offset as usize..][..size as usize])
            .collect();
        read(&bytes)
    }

    /// Makes staging buffer `i` hold `used[i]` bytes.
    fn reserve(&mut self, runtime: &DeviceRuntime, used: &[u64]) -> ECSResult<()> {
        for (i, &size) in used.iter().enumerate() {
            if self.staging.get(i).is_some_and(|b| b.size() >= size) {
                continue;
            }
            let size = size
                .checked_next_power_of_two()
                .map_or(size, |power| power.min(runtime.limits.max_buffer_size));
            let buffer = runtime.scope("creating a readback buffer", || {
                let device = &runtime.context.device;
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("syren_readback"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })?;
            match self.staging.get_mut(i) {
                Some(slot) => *slot = buffer,
                None => self.staging.push(buffer),
            }
        }
        Ok(())
    }
}

/// Places sources of the given sizes one after another in buffers of at most
/// `max` bytes. Returns the places and the bytes used in each buffer.
fn place(sizes: &[u64], max: u64) -> (Vec<Slot>, Vec<u64>) {
    let mut used: Vec<u64> = Vec::new();
    let mut slots = Vec::with_capacity(sizes.len());
    for &size in sizes {
        match used.last() {
            Some(&bytes) if bytes + size <= max => {}
            _ => used.push(0),
        }
        let staging = used.len() - 1;
        slots.push(Slot {
            staging,
            offset: used[staging],
        });
        used[staging] += size;
    }
    (slots, used)
}

/// Mapped buffers, unmapped when dropped.
struct Mapped<'a> {
    buffers: &'a [wgpu::Buffer],
}

impl<'a> Mapped<'a> {
    /// Maps the first `sizes[i]` bytes of `buffers[i]` once all submissions have
    /// finished.
    fn new(runtime: &DeviceRuntime, buffers: &'a [wgpu::Buffer], sizes: &[u64]) -> ECSResult<Self> {
        let (sender, receiver) = std::sync::mpsc::channel();
        for (buffer, &size) in buffers.iter().zip(sizes) {
            let sender = sender.clone();
            buffer
                .slice(..size)
                .map_async(wgpu::MapMode::Read, move |result| {
                    // The receiver outlives the wait below.
                    let _ = sender.send(result);
                });
        }
        drop(sender);
        // From here on every return unmaps the buffers.
        let mapped = Self { buffers };
        runtime.wait()?;
        let failed = |error: &dyn std::fmt::Display| dispatch_failed("mapping a buffer", error);
        for _ in buffers {
            let result = receiver.recv().map_err(|error| failed(&error))?;
            result.map_err(|error| failed(&error))?;
        }
        #[cfg(test)]
        if tests::FAIL_MAP.take() {
            return Err(failed(&"injected"));
        }
        Ok(mapped)
    }
}

impl Drop for Mapped<'_> {
    fn drop(&mut self) {
        self.buffers.iter().for_each(wgpu::Buffer::unmap);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    use super::*;

    thread_local! {
        /// Makes the next mapping on this thread fail.
        pub(crate) static FAIL_MAP: Cell<bool> = const { Cell::new(false) };
    }

    #[test]
    fn sources_are_placed_in_buffers_of_limited_size() {
        let slot = |staging, offset| Slot { staging, offset };
        let (slots, used) = place(&[4, 8, 8, 16], 16);
        assert_eq!(slots, [slot(0, 0), slot(0, 4), slot(1, 0), slot(2, 0)]);
        assert_eq!(used, [12, 8, 16]);
        assert_eq!(place(&[], 16), (vec![], vec![]));
    }

    #[test]
    fn a_failed_map_is_an_error_and_the_next_readback_works() {
        let Some(runtime) = crate::gpu::runtime::test_runtime() else {
            return;
        };
        let device = &runtime.context.device;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        runtime.context.queue.write_buffer(&buffer, 0, &[7; 8]);
        let source = |offset| Source {
            buffer: &buffer,
            offset,
            size: 4,
        };
        let mut readback = Readback::default();
        let mut run = |read: fn(&[&[u8]]) -> ECSResult<usize>| {
            let encoder = device.create_command_encoder(&Default::default());
            readback.read(&runtime, encoder, &[source(0), source(4)], read)
        };
        let lengths = |bytes: &[&[u8]]| Ok(bytes.iter().filter(|b| **b == [7; 4]).count());

        FAIL_MAP.set(true);
        assert!(run(lengths).is_err());
        assert_eq!(run(lengths).unwrap(), 2);
        assert!(run(|_| Err(dispatch_failed("reading", &"refused"))).is_err());
        assert_eq!(run(lengths).unwrap(), 2);
    }
}
