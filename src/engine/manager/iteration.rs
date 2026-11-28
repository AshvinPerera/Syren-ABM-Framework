//! Internal iteration primitives for chunk-parallel ECS queries.
//!
//! Contains the RAII iteration scope guard (`IterationScope`), which keeps the
//! world's active-iteration counter raised for the duration of a query.

use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct IterationScope<'a>(pub &'a AtomicUsize);

impl<'a> IterationScope<'a> {
    #[inline]
    pub fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for IterationScope<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}
