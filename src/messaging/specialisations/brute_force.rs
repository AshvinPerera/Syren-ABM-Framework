//! [`BruteForceBuffer`] - a flat message store.
//!
//! Every consumer iterates all messages in delivery order. This is the
//! simplest specialisation and has the best cache behaviour when the
//! consumer-to-message ratio is high (e.g. broadcast notifications).

use crate::messaging::aligned_buffer::AlignedBuffer;

use super::sort::slice_iter;

/// Stores all messages for a `BruteForce`-specialised type.
pub(crate) struct BruteForceBuffer {
    /// Message storage in delivery order.
    pub(crate) data: AlignedBuffer,
}

impl BruteForceBuffer {
    /// Creates a new buffer pre-allocated for `capacity` messages.
    pub(crate) fn new(item_size: usize, item_align: usize, capacity: usize) -> Self {
        BruteForceBuffer {
            data: AlignedBuffer::with_capacity(item_size, item_align, capacity),
        }
    }

    /// Clears stored messages for a new tick.
    pub(crate) fn begin_tick(&mut self) {
        self.data.clear();
    }

    /// Returns the stored messages.
    ///
    /// # Safety
    /// `M` must be the type this buffer was created for.
    pub(crate) unsafe fn messages<M>(&self) -> &[M] {
        // SAFETY: forwarded from the caller.
        unsafe { self.data.as_slice() }
    }
}

slice_iter!(
    /// An iterator over all messages of a brute-force message type, in
    /// delivery order.
    ///
    /// Produced by [`MessageBufferSet::brute_force`](crate::messaging::MessageBufferSet::brute_force).
    BruteForceIter
);
