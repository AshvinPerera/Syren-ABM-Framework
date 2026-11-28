//! [`BucketBuffer`] - a counting-sort index over integer bucket keys.
//!
//! Each message's `bucket_key()` is evaluated exactly once, into a scratch
//! key array. A stable counting sort then places every bucket's messages in
//! one contiguous slice, in delivery order, so reading a bucket is a slice
//! lookup.

use crate::messaging::aligned_buffer::AlignedBuffer;
use crate::messaging::error::MessagingError;
use crate::messaging::registry::ErasedFns;
use crate::ECSResult;

use super::sort::{counting_scatter, slice_iter};

/// Stores all messages for a `Bucket`-specialised type, sorted by bucket key.
pub(crate) struct BucketBuffer {
    /// Sorted message storage.
    pub(crate) data: AlignedBuffer,
    /// `bucket_starts[k]` = index of the first message in bucket `k`; length
    /// `max_buckets + 1`.
    pub(crate) bucket_starts: Vec<u32>,
    /// Number of distinct bucket keys (exclusive upper bound).
    pub(crate) max_buckets: u32,
    /// One key per raw message, reused across ticks.
    scratch_keys: Vec<u32>,
}

impl BucketBuffer {
    pub(crate) fn new(
        item_size: usize,
        item_align: usize,
        max_buckets: u32,
        capacity: usize,
    ) -> Self {
        BucketBuffer {
            data: AlignedBuffer::with_capacity(item_size, item_align, capacity),
            bucket_starts: vec![0u32; max_buckets as usize + 1],
            max_buckets,
            scratch_keys: Vec::new(),
        }
    }

    /// Clears for a new tick.
    pub(crate) fn begin_tick(&mut self) {
        self.data.clear();
        self.bucket_starts.fill(0);
    }

    /// Sorts `raw` (messages in delivery order) into `self.data` by bucket.
    ///
    /// # Safety
    /// `fns.bucket_key` must read items of the type this buffer was created
    /// for.
    pub(crate) unsafe fn finalise(
        &mut self,
        raw: &AlignedBuffer,
        fns: &ErasedFns,
    ) -> ECSResult<()> {
        let bucket_key_fn = fns
            .bucket_key
            .ok_or(MessagingError::MissingErasedFunction {
                specialisation: "Bucket",
                function: "bucket_key",
            })?;
        self.scratch_keys.clear();
        self.scratch_keys.reserve(raw.len());
        for i in 0..raw.len() {
            // SAFETY: `i < raw.len()`, so the pointer addresses a valid item.
            let key = unsafe { bucket_key_fn(raw.as_ptr_at(i)) };
            if key >= self.max_buckets {
                return Err(MessagingError::BucketKeyOutOfRange {
                    key,
                    max: self.max_buckets,
                }
                .into());
            }
            self.scratch_keys.push(key);
        }
        counting_scatter(
            raw,
            &self.scratch_keys,
            self.max_buckets as usize,
            &mut self.bucket_starts,
            &mut self.data,
        );
        Ok(())
    }

    /// Returns the messages of bucket `key` (empty for an unknown key).
    ///
    /// # Safety
    /// `M` must be the type this buffer was created for.
    pub(crate) unsafe fn bucket<M>(&self, key: u32) -> &[M] {
        let key = key as usize;
        if key >= self.max_buckets as usize {
            return &[];
        }
        let (start, end) = (
            self.bucket_starts[key] as usize,
            self.bucket_starts[key + 1] as usize,
        );
        // SAFETY: forwarded from the caller; the range lies within `data`.
        unsafe { &self.data.as_slice::<M>()[start..end] }
    }
}

slice_iter!(
    /// An iterator over the messages of one bucket, in delivery order.
    BucketIter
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
    fn missing_bucket_accessor_returns_error() {
        let mut raw = AlignedBuffer::with_capacity(4, 4, 1);
        unsafe { raw.push(TestMsg { _value: 1 }) };
        let mut buf = BucketBuffer::new(4, 4, 2, 1);
        let fns = ErasedFns {
            bucket_key: None,
            position: None,
            recipient: None,
        };
        let err = unsafe { buf.finalise(&raw, &fns) }.unwrap_err();
        assert!(matches!(
            err,
            ECSError::Messaging(ref inner) if matches!(**inner, MessagingError::MissingErasedFunction {
                specialisation: "Bucket",
                function: "bucket_key"
            })
        ));
    }
}
