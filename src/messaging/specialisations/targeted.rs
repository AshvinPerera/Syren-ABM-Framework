//! [`TargetedBuffer`] - per-recipient inboxes keyed on the full [`Entity`].
//!
//! Finalisation pairs each message's recipient (evaluated once) with its
//! position, stably radix-sorts the pairs by the recipient's raw bits, and
//! gathers the messages into one buffer, so each recipient's inbox is a
//! contiguous slice in delivery order. Lookups binary-search the sorted
//! recipient list; no hashing is involved and every buffer is reused across
//! ticks.
//!
//! The key is the full packed entity (shard, index and version), so two
//! entities that share an index in different shards, or a stale and a live
//! handle for one slot, never share an inbox.

use crate::engine::entity::Entity;
use crate::messaging::aligned_buffer::AlignedBuffer;
use crate::messaging::error::MessagingError;
use crate::messaging::registry::ErasedFns;
use crate::ECSResult;

use super::sort::{radix_sort_by_key, slice_iter};

/// Stores all messages for a `Targeted`-specialised type, sorted by recipient.
pub(crate) struct TargetedBuffer {
    /// Messages grouped by recipient.
    pub(crate) data: AlignedBuffer,
    /// Distinct recipients' raw ids, ascending.
    pub(crate) recipients: Vec<u64>,
    /// `ranges[i]` is recipient `i`'s `start..end` range in `data`.
    pub(crate) ranges: Vec<(u32, u32)>,
    pairs: Vec<(u64, u32)>,
    pairs_scratch: Vec<(u64, u32)>,
}

impl TargetedBuffer {
    pub(crate) fn new(item_size: usize, item_align: usize, capacity: usize) -> Self {
        TargetedBuffer {
            data: AlignedBuffer::with_capacity(item_size, item_align, capacity),
            recipients: Vec::new(),
            ranges: Vec::new(),
            pairs: Vec::new(),
            pairs_scratch: Vec::new(),
        }
    }

    /// Clears for a new tick.
    pub(crate) fn begin_tick(&mut self) {
        self.data.clear();
        self.recipients.clear();
        self.ranges.clear();
    }

    /// Groups `raw` (messages in delivery order) by recipient into `self.data`.
    ///
    /// # Safety
    /// `fns.recipient` must read items of the registered type.
    pub(crate) unsafe fn finalise(
        &mut self,
        raw: &AlignedBuffer,
        fns: &ErasedFns,
    ) -> ECSResult<()> {
        let recipient_fn = fns.recipient.ok_or(MessagingError::MissingErasedFunction {
            specialisation: "Targeted",
            function: "recipient",
        })?;
        let n = raw.len();
        self.pairs.clear();
        self.pairs.reserve(n);
        for i in 0..n {
            // SAFETY: `i < raw.len()`, so the pointer addresses a valid item.
            let recipient = unsafe { recipient_fn(raw.as_ptr_at(i)) };
            self.pairs.push((recipient.to_raw(), i as u32));
        }
        radix_sort_by_key(&mut self.pairs, &mut self.pairs_scratch);

        self.data.clear();
        self.data.reserve(n);
        self.recipients.clear();
        self.ranges.clear();
        let item_size = raw.item_size();
        let dst = self.data.as_mut_base_ptr();
        for (k, &(key, src)) in self.pairs.iter().enumerate() {
            if self.recipients.last() != Some(&key) {
                if let Some(last) = self.ranges.last_mut() {
                    last.1 = k as u32;
                }
                self.recipients.push(key);
                self.ranges.push((k as u32, n as u32));
            }
            // SAFETY: `src < n` and `k < n <= capacity`; distinct buffers.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr_at(src as usize),
                    dst.add(k * item_size),
                    item_size,
                );
            }
        }
        // SAFETY: every slot in `0..n` was written above.
        unsafe { self.data.set_len(n) };
        Ok(())
    }

    /// Returns the inbox of `recipient` (empty if it received nothing).
    ///
    /// # Safety
    /// `M` must be the type this buffer was created for.
    pub(crate) unsafe fn inbox<M>(&self, recipient: Entity) -> &[M] {
        match self.recipients.binary_search(&recipient.to_raw()) {
            Ok(i) => {
                let (start, end) = (self.ranges[i].0 as usize, self.ranges[i].1 as usize);
                // SAFETY: forwarded from the caller; the range lies in `data`.
                unsafe { &self.data.as_slice::<M>()[start..end] }
            }
            Err(_) => &[],
        }
    }
}

slice_iter!(
    /// An iterator over all messages addressed to one [`Entity`], in delivery
    /// order.
    ///
    /// Produced by [`MessageBufferSet::inbox`](crate::messaging::MessageBufferSet::inbox).
    InboxIter
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::error::ECSError;

    #[derive(Clone, Copy)]
    struct TestMsg {
        _value: u32,
    }

    #[test]
    fn missing_recipient_accessor_returns_error() {
        let mut raw = AlignedBuffer::with_capacity(
            std::mem::size_of::<TestMsg>(),
            std::mem::align_of::<TestMsg>(),
            1,
        );
        unsafe { raw.push(TestMsg { _value: 1 }) };
        let mut buf = TargetedBuffer::new(
            std::mem::size_of::<TestMsg>(),
            std::mem::align_of::<TestMsg>(),
            1,
        );
        let fns = ErasedFns {
            bucket_key: None,
            position: None,
            recipient: None,
        };

        let err = unsafe { buf.finalise(&raw, &fns) }.unwrap_err();
        assert!(matches!(
            err,
            ECSError::Messaging(ref inner) if matches!(**inner, MessagingError::MissingErasedFunction {
                specialisation: "Targeted",
                function: "recipient"
            })
        ));
    }
}
