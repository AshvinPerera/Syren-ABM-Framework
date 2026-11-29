//! Messages that GPU systems emit or read.
//!
//! A message type registered with one of the `register_gpu_*_message` functions
//! of [`ModelBuilder`](crate::model::ModelBuilder) has buffers on the device. A
//! GPU system lists [`GpuMessageHandle::producer`] or
//! [`GpuMessageHandle::consumer`] in its resources and finds these bindings in
//! group 1, after those of the resources listed before:
//!
//! | Binding | Producer | Consumer |
//! |---|---|---|
//! | 0 | `raw: array<M>` (read_write) | `messages: array<M>` (read) |
//! | 1 | `flags: array<u32>` (read_write) | `index: array<u32>` (read) |
//! | 2 | `control: array<atomic<u32>>` (read_write) | `control: array<u32>` (read) |
//!
//! The words of `control` are given by [`WGSL_MESSAGE_CONTROL`].
//!
//! # Emission
//! With [`GpuEmissionMode::FixedSlots`], the invocation of row `i` may write one
//! message to `raw[archetype_base + i]` and set `flags[archetype_base + i]` to 1.
//! Every dispatch has its own slots. Slots whose flag is 0 hold no message.
//! With [`GpuEmissionMode::AppendUnordered`], a shader takes a slot by adding 1 to
//! the append counter; see [`WGSL_APPEND_SLOT`].
//!
//! # Reading
//! `messages` holds `control[SYREN_FINAL_COUNT]` messages. `index` depends on the
//! kind of message: messages with bucket or cell `k` are those from `index[k]` to
//! `index[k + 1]`; for targeted messages, it holds one row (low word of the
//! recipient, high word, start, end) per recipient, by ascending recipient.
//!
//! # Delivery order
//! The messages that CPU systems emitted come first, in their usual order. Those of
//! GPU systems follow by system id, then in slot order: by archetype and row.
//! Neither the order nor the result depends on where a channel is finalised.

mod finalise;
mod kernels;
mod layout;
mod resource;
mod route;

use std::marker::PhantomData;

use bytemuck::{Pod, Zeroable};

use crate::engine::types::{ChannelID, GPUResourceID};
use crate::gpu::{GPUBindingSet, GPUResourceUse};

use super::message::{Message, MessageHandle};
use super::registry::Specialisation;

pub use layout::{WGSL_APPEND_SLOT, WGSL_MESSAGE_CONTROL};
pub use route::{GpuFinalisePolicy, GpuRouteTable, GpuRouteThresholds};

pub(crate) use finalise::{finalise_channels, GpuFinaliser, GpuJob};
#[cfg(any(test, feature = "model"))]
pub(crate) use layout::GpuKeyMetadata;
pub(crate) use resource::GpuMessageResource;
pub(crate) use route::uses_gpu;

/// Marker for messages whose memory layout is valid in GPU storage buffers.
///
/// # Safety
///
/// Implementors must use a stable representation such as `#[repr(C)]` and
/// ensure every field has the same layout in WGSL as it does in Rust. Prefer
/// deriving `bytemuck::Pod` and `bytemuck::Zeroable` on simple scalar/vector
/// payload structs.
pub unsafe trait GpuMessage: Message + Pod + Zeroable {}

/// How shaders emit messages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuEmissionMode {
    /// Every row has a slot for one message. The order of the messages does not
    /// depend on how the device runs the shader.
    #[default]
    FixedSlots,
    /// Shaders take slots from a counter. The order of the messages depends on
    /// how the device runs the shader. The message type needs a maximum capacity.
    AppendUnordered,
}

/// Options of a GPU message type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMessageOptions {
    /// How shaders emit messages.
    pub emission_mode: GpuEmissionMode,
    /// Where the messages are finalised.
    pub finalise_policy: GpuFinalisePolicy,
}

/// GPU key metadata for bucketed messages.
///
/// # Safety
///
/// `BUCKET_KEY_WORD_OFFSET` must point to a `u32` field within the `#[repr(C)]`
/// payload layout used by WGSL.
pub unsafe trait GpuBucketMessage: GpuMessage {
    /// Offset, in 32-bit words from the start of the payload, of the bucket key.
    const BUCKET_KEY_WORD_OFFSET: u32;
}

/// GPU key metadata for spatial messages.
///
/// # Safety
///
/// The offsets must point to `f32` fields within the `#[repr(C)]` payload
/// layout used by WGSL.
pub unsafe trait GpuSpatialMessage: GpuMessage {
    /// Offset, in 32-bit words, of the x coordinate.
    const X_WORD_OFFSET: u32;
    /// Offset, in 32-bit words, of the y coordinate.
    const Y_WORD_OFFSET: u32;
}

/// GPU layout for the packed targeted recipient key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTargetKeyLayout {
    /// A contiguous `u64` key beginning at this 32-bit word offset.
    U64Word {
        /// Offset of the low 32 bits; the high 32 bits follow immediately.
        word_offset: u32,
    },
    /// Separate low/high `u32` key words.
    U32Pair {
        /// Offset of the low 32 bits.
        low_word_offset: u32,
        /// Offset of the high 32 bits.
        high_word_offset: u32,
    },
}

/// GPU key metadata for targeted messages.
///
/// # Safety
///
/// The key layout must expose the full packed [`Entity`](crate::Entity) value,
/// including shard and version bits.
pub unsafe trait GpuTargetedMessage: GpuMessage {
    /// Layout of the full packed recipient key.
    const TARGET_KEY_LAYOUT: GpuTargetKeyLayout;
}

/// Bindings of a system that emits messages.
pub(crate) const PRODUCER: GPUBindingSet = GPUBindingSet(1);
/// Bindings of a system that reads messages.
pub(crate) const CONSUMER: GPUBindingSet = GPUBindingSet(2);

/// Handle of a GPU message type, returned by the `register_gpu_*_message`
/// functions of [`ModelBuilder`](crate::model::ModelBuilder).
#[derive(Debug)]
pub struct GpuMessageHandle<M: GpuMessage> {
    cpu: MessageHandle<M>,
    specialisation: Specialisation,
    resource: GPUResourceID,
    _marker: PhantomData<fn() -> M>,
}

impl<M: GpuMessage> GpuMessageHandle<M> {
    #[cfg(feature = "model")]
    pub(crate) fn new(
        cpu: MessageHandle<M>,
        specialisation: Specialisation,
        resource: GPUResourceID,
    ) -> Self {
        Self {
            cpu,
            specialisation,
            resource,
            _marker: PhantomData,
        }
    }

    /// Handle for emitting and reading on the CPU.
    #[inline]
    pub fn cpu(self) -> MessageHandle<M> {
        self.cpu
    }

    /// Channel that producers and consumers declare.
    #[inline]
    pub fn channel_id(self) -> ChannelID {
        self.cpu.channel_id()
    }

    /// Kind of the messages.
    #[inline]
    pub fn specialisation(&self) -> Specialisation {
        self.specialisation
    }

    /// Use of the messages by a GPU system that emits them.
    #[inline]
    pub fn producer(&self) -> GPUResourceUse {
        GPUResourceUse::write(self.resource).with_set(PRODUCER)
    }

    /// Use of the messages by a GPU system that reads them.
    #[inline]
    pub fn consumer(&self) -> GPUResourceUse {
        GPUResourceUse::read(self.resource).with_set(CONSUMER)
    }
}

impl<M: GpuMessage> Clone for GpuMessageHandle<M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M: GpuMessage> Copy for GpuMessageHandle<M> {}

#[cfg(test)]
mod tests;
