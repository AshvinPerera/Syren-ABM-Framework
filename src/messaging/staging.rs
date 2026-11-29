//! Per-worker message staging and the ordered drain.
//!
//! # Emission
//!
//! While systems run, each thread appends messages to its own slot of a
//! [`WorkerSlots`] table owned by the [`MessageBufferSet`]; no lock is taken.
//! Alongside the bytes, a slot records *runs*: maximal stretches of messages
//! emitted under one order key. The key is the thread's current
//! [`OrderKey`](crate::engine::activation::OrderKey) - which system, which
//! query of that system, and which work block of the query - plus the user
//! key for messages emitted with `emit_keyed`.
//!
//! # Drain
//!
//! At the boundary that finalises a channel, the runs of every slot are
//! sorted and copied out: first the unkeyed messages by order key, then the
//! keyed ones by user key (and by order key among equal user keys). Inside one
//! work block a single thread emits in program order, so the delivered order
//! is a function of the data and the schedule, not of which thread ran which
//! block: it is identical at any thread count. The order key of a task the
//! caller spawned depends on the thread that ran it, so only distinct user
//! keys order such messages.
//!
//! [`MessageBufferSet`]: crate::messaging::MessageBufferSet

use crate::engine::activation::{current_order_key, OrderKey};
use crate::engine::worker_stage::WorkerSlots;

use super::aligned_buffer::AlignedBuffer;
use super::message::{Message, MessageTypeID};

/// Delivery order of a message: unkeyed messages (`user` is `None`) first by
/// position, then keyed ones by key.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MessageOrder {
    user: Option<u64>,
    position: OrderKey,
}

/// A stretch of consecutive messages sharing one order.
#[derive(Clone, Copy)]
struct Run {
    order: MessageOrder,
    start: usize,
}

/// One thread's staged messages of one type.
#[derive(Default)]
struct TypeStage {
    buffer: Option<AlignedBuffer>,
    runs: Vec<Run>,
}

/// Byte layout of a message type, taken from its descriptor.
#[derive(Clone, Copy)]
pub(crate) struct ItemLayout {
    pub(crate) size: usize,
    pub(crate) align: usize,
    pub(crate) initial_capacity: usize,
}

/// One thread's staged messages of every type.
#[derive(Default)]
pub(crate) struct WorkerStaging {
    types: Vec<TypeStage>,
}

impl WorkerStaging {
    /// Appends `msg` under the thread's current order key and `user`.
    ///
    /// # Safety
    /// `M` must be the type registered for `mtid`, with the given layout.
    #[inline]
    pub(crate) unsafe fn push<M: Message>(
        &mut self,
        mtid: MessageTypeID,
        layout: ItemLayout,
        user: Option<u64>,
        msg: M,
    ) {
        let index = mtid.index();
        if index >= self.types.len() {
            self.types.resize_with(index + 1, TypeStage::default);
        }
        let stage = &mut self.types[index];
        let buffer = stage.buffer.get_or_insert_with(|| {
            AlignedBuffer::with_capacity(layout.size, layout.align, layout.initial_capacity)
        });
        let order = MessageOrder {
            user,
            position: current_order_key(),
        };
        let start = buffer.len();
        match stage.runs.last() {
            Some(run) if run.order == order => {}
            _ => stage.runs.push(Run { order, start }),
        }
        // SAFETY: forwarded from the caller.
        unsafe { buffer.push(msg) };
    }
}

/// Per-worker staging for every message type of one buffer set.
#[derive(Default)]
pub(crate) struct Staging {
    slots: WorkerSlots<WorkerStaging>,
}

impl Staging {
    /// Appends `msg` to the calling thread's slot.
    ///
    /// # Safety
    /// `M` must be the type registered for `mtid`, with the given layout.
    #[inline]
    pub(crate) unsafe fn emit<M: Message>(
        &self,
        mtid: MessageTypeID,
        layout: ItemLayout,
        user: Option<u64>,
        msg: M,
    ) {
        // SAFETY: forwarded from the caller; `push` does not re-enter.
        self.slots
            .with_local(|staging| unsafe { staging.push(mtid, layout, user, msg) });
    }

    /// Returns a pointer to the calling thread's slot; see
    /// [`WorkerSlots::local_ptr`] for the access rules.
    #[inline]
    pub(crate) fn local_ptr(&self) -> *mut WorkerStaging {
        self.slots.local_ptr()
    }

    /// Read-only view of every thread's staged messages, shared by the
    /// channels one boundary finalises.
    pub(crate) fn snapshot(&mut self) -> StagedMessages<'_> {
        StagedMessages {
            workers: self.slots.iter_mut().map(|w| w as &WorkerStaging).collect(),
        }
    }

    /// Discards every staged message, keeping buffer capacity.
    pub(crate) fn clear(&mut self) {
        for worker in self.slots.iter_mut() {
            for stage in &mut worker.types {
                if let Some(buffer) = stage.buffer.as_mut() {
                    buffer.clear();
                }
                stage.runs.clear();
            }
        }
    }
}

/// Read-only view of a [`Staging`]; see [`Staging::snapshot`].
pub(crate) struct StagedMessages<'a> {
    workers: Vec<&'a WorkerStaging>,
}

impl StagedMessages<'_> {
    /// Number of messages of `mtid` staged by all threads.
    pub(crate) fn pending(&self, mtid: MessageTypeID) -> usize {
        self.workers
            .iter()
            .filter_map(|w| w.types.get(mtid.index()))
            .filter_map(|t| t.buffer.as_ref())
            .map(AlignedBuffer::len)
            .sum()
    }

    /// Appends every staged message of `mtid` to `out` in delivery order.
    pub(crate) fn drain_into(&self, mtid: MessageTypeID, out: &mut AlignedBuffer) {
        let stages: Vec<&TypeStage> = self
            .workers
            .iter()
            .filter_map(|w| w.types.get(mtid.index()))
            .filter(|t| t.buffer.as_ref().is_some_and(|b| !b.is_empty()))
            .collect();

        // (order, stage, start, end); the stable sort keeps each stage's runs
        // in program order.
        let mut segments: Vec<(MessageOrder, usize, usize, usize)> = Vec::new();
        for (s, stage) in stages.iter().enumerate() {
            let len = stage.buffer.as_ref().map_or(0, AlignedBuffer::len);
            for (r, run) in stage.runs.iter().enumerate() {
                let end = stage.runs.get(r + 1).map_or(len, |next| next.start);
                segments.push((run.order, s, run.start, end));
            }
        }
        segments.sort_by_key(|&(order, _, _, _)| order);
        let total: usize = segments.iter().map(|&(_, _, a, b)| b - a).sum();
        out.reserve(out.len() + total);
        for (_, s, start, end) in segments {
            if let Some(buffer) = stages[s].buffer.as_ref() {
                out.extend_from_range(buffer, start, end);
            }
        }
    }
}

/// Marker bundling the emitter's auto-trait shape: `*mut ()` pins it to its
/// constructing thread (`!Send + !Sync`); `fn() -> M` binds the message type.
type EmitterMarker<M> = std::marker::PhantomData<(*mut (), fn() -> M)>;

/// Cached per-thread emitter for one message type.
///
/// [`MessageBufferSet::emit`](crate::messaging::MessageBufferSet::emit)
/// validates the handle and looks up the calling thread's slot on every call.
/// A `MessageEmitter` does that once, so each [`emit`](Self::emit) is a
/// buffer push. Delivery order is the same for both paths.
///
/// The cached slot belongs to the constructing thread, so the emitter is
/// `!Send + !Sync`: construct it on the thread that emits (inside a parallel
/// closure, one per closure invocation, or at the top of a system body). It
/// borrows the buffer set and therefore cannot outlive the boundary handle.
pub struct MessageEmitter<'a, M: Message> {
    slot: *mut WorkerStaging,
    mtid: MessageTypeID,
    layout: ItemLayout,
    _owner: std::marker::PhantomData<&'a Staging>,
    _marker: EmitterMarker<M>,
}

impl<'a, M: Message> MessageEmitter<'a, M> {
    pub(crate) fn new(staging: &'a Staging, mtid: MessageTypeID, layout: ItemLayout) -> Self {
        Self {
            slot: staging.local_ptr(),
            mtid,
            layout,
            _owner: std::marker::PhantomData,
            _marker: std::marker::PhantomData,
        }
    }

    /// Emits one message into the calling thread's staging buffer.
    #[inline]
    pub fn emit(&self, msg: M) {
        self.push(None, msg);
    }

    /// Emits one message ordered by `key`; see
    /// [`MessageBufferSet::emit_keyed`](crate::messaging::MessageBufferSet::emit_keyed).
    #[inline]
    pub fn emit_keyed(&self, key: u64, msg: M) {
        self.push(Some(key), msg);
    }

    #[inline]
    fn push(&self, user: Option<u64>, msg: M) {
        // SAFETY: the emitter is `!Send`, so `slot` is the calling thread's
        // slot; the borrow of the buffer set excludes the drain (`&mut`);
        // `push` does not re-enter; `M` is the type registered for `mtid`.
        unsafe { (*self.slot).push(self.mtid, self.layout, user, msg) };
    }
}
