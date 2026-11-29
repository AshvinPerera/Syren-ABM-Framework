//! Runtime storage and boundary lifecycle for typed messages.
//!
//! Emission stages messages per worker thread (see the staging module); the
//! boundary that finalises a channel drains them in delivery order and builds
//! the specialisation's index. Readers then borrow the finalised buffers until
//! the next tick begins.

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;

use crate::engine::boundary::{BoundaryContext, BoundaryResource};
use crate::engine::entity::Entity;
use crate::engine::error::ECSResult;
use crate::engine::types::ChannelID;

use super::aligned_buffer::AlignedBuffer;
use super::error::MessagingError;
use super::message::{
    BruteForceMessage, BucketMessage, Message, MessageHandle, MessageTypeID, SpatialMessage,
    TargetedMessage,
};
use super::registry::{MessageDescriptor, MessageRegistry, Specialisation};
use super::specialisations::brute_force::{BruteForceBuffer, BruteForceIter};
use super::specialisations::bucket::{BucketBuffer, BucketIter};
use super::specialisations::spatial::{SpatialBuffer, SpatialQueryIter};
use super::specialisations::targeted::{InboxIter, TargetedBuffer};
use super::staging::{ItemLayout, MessageEmitter, StagedMessages, Staging};

#[cfg(feature = "messaging_gpu")]
use super::gpu::{finalise_channels, uses_gpu, GpuFinaliser, GpuJob, GpuMessageResource};

pub(crate) struct MessageBufferSetInner {
    brute_force: Vec<Option<BruteForceBuffer>>,
    bucket: Vec<Option<BucketBuffer>>,
    spatial: Vec<Option<SpatialBuffer>>,
    targeted: Vec<Option<TargetedBuffer>>,
    /// Drain target for keyed specialisations, reused across ticks.
    raw: Vec<AlignedBuffer>,
    channel_to_mtid: HashMap<ChannelID, MessageTypeID>,
}

impl MessageBufferSetInner {
    fn new(registry: &MessageRegistry) -> Self {
        let n = registry.descriptors().len();
        let mut inner = MessageBufferSetInner {
            brute_force: (0..n).map(|_| None).collect(),
            bucket: (0..n).map(|_| None).collect(),
            spatial: (0..n).map(|_| None).collect(),
            targeted: (0..n).map(|_| None).collect(),
            raw: registry
                .descriptors()
                .iter()
                .map(|d| AlignedBuffer::new(d.item_size, d.item_align))
                .collect(),
            channel_to_mtid: HashMap::new(),
        };

        for desc in registry.descriptors() {
            let idx = desc.message_type_id.index();
            inner
                .channel_to_mtid
                .insert(desc.channel_id, desc.message_type_id);
            let (size, align, cap) = (desc.item_size, desc.item_align, desc.capacity.initial);
            match desc.specialisation {
                Specialisation::BruteForce => {
                    inner.brute_force[idx] = Some(BruteForceBuffer::new(size, align, cap));
                }
                Specialisation::Bucket { max_buckets } => {
                    inner.bucket[idx] = Some(BucketBuffer::new(size, align, max_buckets, cap));
                }
                Specialisation::Spatial(cfg) => {
                    inner.spatial[idx] = Some(SpatialBuffer::new(size, align, cfg, cap));
                }
                Specialisation::Targeted => {
                    inner.targeted[idx] = Some(TargetedBuffer::new(size, align, cap));
                }
            }
        }
        inner
    }
}

/// Index storage of one channel, borrowed for finalisation.
pub(super) enum ChannelBuffer<'a> {
    BruteForce(&'a mut BruteForceBuffer),
    Bucket(&'a mut BucketBuffer),
    Spatial(&'a mut SpatialBuffer),
    Targeted(&'a mut TargetedBuffer),
}

#[cfg(feature = "messaging_gpu")]
impl ChannelBuffer<'_> {
    /// Finalised messages.
    pub(super) fn data(&self) -> &AlignedBuffer {
        match self {
            Self::BruteForce(buffer) => &buffer.data,
            Self::Bucket(buffer) => &buffer.data,
            Self::Spatial(buffer) => &buffer.data,
            Self::Targeted(buffer) => &buffer.data,
        }
    }

    /// Index in the form that GPU systems read.
    pub(super) fn index_words(&self) -> std::borrow::Cow<'_, [u32]> {
        match self {
            Self::BruteForce(buffer) => vec![0, buffer.data.len() as u32].into(),
            Self::Bucket(buffer) => (&buffer.bucket_starts[..]).into(),
            Self::Spatial(buffer) => (&buffer.cell_starts[..]).into(),
            Self::Targeted(buffer) => {
                let rows = buffer.recipients.iter().zip(&buffer.ranges);
                rows.flat_map(|(&recipient, &(start, end))| {
                    [recipient as u32, (recipient >> 32) as u32, start, end]
                })
                .collect()
            }
        }
    }

    /// Stores messages and an index finalised on the GPU.
    pub(super) fn set_finalised(&mut self, messages: &[u8], index: &[u32]) {
        let data = match self {
            Self::BruteForce(buffer) => &mut buffer.data,
            Self::Bucket(buffer) => {
                buffer.bucket_starts.copy_from_slice(index);
                &mut buffer.data
            }
            Self::Spatial(buffer) => {
                buffer.cell_starts.copy_from_slice(index);
                &mut buffer.data
            }
            Self::Targeted(buffer) => {
                let rows = index.chunks_exact(4);
                let recipient = |row: &[u32]| u64::from(row[0]) | u64::from(row[1]) << 32;
                buffer.recipients = rows.clone().map(recipient).collect();
                buffer.ranges = rows.map(|row| (row[2], row[3])).collect();
                &mut buffer.data
            }
        };
        data.clear();
        data.extend_from_bytes(messages);
    }
}

/// Finalisation of one channel.
pub(super) struct CpuJob<'a> {
    /// Index of the channel in the list being finalised.
    position: usize,
    pub(super) desc: &'a MessageDescriptor,
    pub(super) raw: &'a mut AlignedBuffer,
    pub(super) buffer: ChannelBuffer<'a>,
}

impl CpuJob<'_> {
    fn run(&mut self, staged: &StagedMessages<'_>) -> ECSResult<()> {
        let mtid = self.desc.message_type_id;
        // Limits are checked before anything is copied.
        check_count(self.desc, staged.pending(mtid))?;
        if let ChannelBuffer::BruteForce(buffer) = &mut self.buffer {
            buffer.data.clear();
            staged.drain_into(mtid, &mut buffer.data);
            return Ok(());
        }
        self.drain(staged);
        self.finalise_raw()
    }

    /// Moves the staged messages to `raw`, in delivery order.
    fn drain(&mut self, staged: &StagedMessages<'_>) {
        self.raw.clear();
        staged.drain_into(self.desc.message_type_id, self.raw);
    }

    /// Finalises the messages in `raw`.
    pub(super) fn finalise_raw(&mut self) -> ECSResult<()> {
        let fns = &self.desc.erased_fns;
        // SAFETY: the erased accessors belong to the buffer's message type.
        unsafe {
            match &mut self.buffer {
                ChannelBuffer::BruteForce(buffer) => {
                    buffer.data.clear();
                    buffer.data.extend_from_range(self.raw, 0, self.raw.len());
                    Ok(())
                }
                ChannelBuffer::Bucket(buffer) => buffer.finalise(self.raw, fns),
                ChannelBuffer::Spatial(buffer) => buffer.finalise(self.raw, fns),
                ChannelBuffer::Targeted(buffer) => buffer.finalise(self.raw, fns),
            }
        }
    }
}

impl MessageBufferSetInner {
    /// Pairs each of `channels` with its buffers, in their order.
    fn jobs<'a>(
        &'a mut self,
        registry: &'a MessageRegistry,
        channels: &[ChannelID],
    ) -> Vec<CpuJob<'a>> {
        let descriptors = registry.descriptors();
        let mut positions: Vec<Option<usize>> = vec![None; descriptors.len()];
        for (position, channel) in channels.iter().enumerate() {
            if let Some(mtid) = self.channel_to_mtid.get(channel) {
                positions[mtid.index()].get_or_insert(position);
            }
        }
        let mut jobs = Vec::with_capacity(channels.len());
        let buffers = self
            .brute_force
            .iter_mut()
            .zip(&mut self.bucket)
            .zip(&mut self.spatial)
            .zip(&mut self.targeted)
            .zip(&mut self.raw);
        for (((((brute, bucket), spatial), targeted), raw), (desc, position)) in
            buffers.zip(descriptors.iter().zip(positions))
        {
            let Some(position) = position else { continue };
            let buffer = brute
                .as_mut()
                .map(ChannelBuffer::BruteForce)
                .or(bucket.as_mut().map(ChannelBuffer::Bucket))
                .or(spatial.as_mut().map(ChannelBuffer::Spatial))
                .or(targeted.as_mut().map(ChannelBuffer::Targeted));
            if let Some(buffer) = buffer {
                jobs.push(CpuJob {
                    position,
                    desc,
                    raw,
                    buffer,
                });
            }
        }
        jobs.sort_unstable_by_key(|job| job.position);
        jobs
    }
}

/// Checks a channel's message count against its per-tick cap and against the
/// 32-bit indices of the keyed specialisations.
pub(super) fn check_count(desc: &MessageDescriptor, len: usize) -> ECSResult<()> {
    if let Some(max) = desc.capacity.max.filter(|&max| len > max) {
        return Err(MessagingError::EmitCapacityExceeded {
            channel_id: desc.channel_id,
            len,
            max,
        }
        .into());
    }
    if !matches!(desc.specialisation, Specialisation::BruteForce) && u32::try_from(len).is_err() {
        return Err(MessagingError::FinaliseInvariant {
            specialisation: desc.specialisation.name(),
            reason: "more than u32::MAX messages in one channel",
        }
        .into());
    }
    Ok(())
}

/// Runtime container for all message buffers in one model.
///
/// # Delivery order
///
/// Messages are delivered in the order of where they were emitted: by system
/// id, then by the query within the system's run, then by the data block of
/// that query (blocks follow storage order, or the system's activation
/// order), and within a block in program order. Messages emitted from a
/// system body between queries come after the previous query's messages.
/// This order does not depend on the thread count or on work stealing.
/// A query issued inside another query's closure delivers at that point of the
/// outer block. Keyed specialisations keep delivery order inside each bucket,
/// cell and inbox.
///
/// Messages emitted with [`emit_keyed`](Self::emit_keyed) are delivered after
/// all other messages of their type, in ascending key order, wherever they
/// were emitted.
///
/// Two kinds of code have no position the data defines, so where [`emit`]
/// and [`MessageEmitter::emit`] deliver their messages is unspecified; use
/// `emit_keyed` there:
/// - tasks and threads the caller spawns (for example a `par_iter` in a
///   system body or a query closure);
/// - queries one system issues concurrently (for example in both arms of a
///   `rayon::join`), and code of that system body after them until its next
///   query. Queries issued one after another are ordered.
///
/// [`emit`]: Self::emit
pub struct MessageBufferSet {
    registry: Arc<MessageRegistry>,
    inner: MessageBufferSetInner,
    staging: Staging,
    channels: Vec<ChannelID>,
    #[cfg(feature = "messaging_gpu")]
    gpu: GpuFinaliser,
}

impl MessageBufferSet {
    /// Creates a new buffer set from a frozen registry.
    pub fn new(registry: Arc<MessageRegistry>) -> ECSResult<Self> {
        if !registry.is_frozen() {
            return Err(MessagingError::RegistryNotFrozen.into());
        }
        let channels = registry
            .descriptors()
            .iter()
            .map(|d| d.channel_id)
            .collect();
        Ok(Self {
            inner: MessageBufferSetInner::new(&registry),
            registry,
            staging: Staging::default(),
            channels,
            #[cfg(feature = "messaging_gpu")]
            gpu: GpuFinaliser::default(),
        })
    }

    /// Returns the message registry used by this runtime.
    pub fn registry(&self) -> &Arc<MessageRegistry> {
        &self.registry
    }

    fn layout(desc: &MessageDescriptor) -> ItemLayout {
        ItemLayout {
            size: desc.item_size,
            align: desc.item_align,
            initial_capacity: desc.capacity.initial,
        }
    }

    /// Emits one message into the calling thread's staging buffer.
    ///
    /// Validates the handle on every call; an [`emitter`](Self::emitter)
    /// validates once. Both deliver in the same order.
    #[inline]
    pub fn emit<M: Message>(&self, handle: MessageHandle<M>, msg: M) -> ECSResult<()> {
        self.emit_ordered(handle, None, msg)
    }

    /// Emits one message with a caller-chosen ordering key.
    ///
    /// The keyed messages of a type are delivered after all its unkeyed ones,
    /// in ascending `key` order. The order does not depend on the system,
    /// query, block or thread that emitted them, so distinct keys order
    /// messages from spawned tasks and from concurrent queries identically at
    /// any thread count.
    ///
    /// Messages that share a key are ordered by position as for
    /// [`emit`](Self::emit): in program order when one task or one query block
    /// emitted them, by query and block for queries issued one after another,
    /// and in an unspecified order between spawned tasks or concurrent
    /// queries.
    #[inline]
    pub fn emit_keyed<M: Message>(
        &self,
        handle: MessageHandle<M>,
        key: u64,
        msg: M,
    ) -> ECSResult<()> {
        self.emit_ordered(handle, Some(key), msg)
    }

    #[inline]
    fn emit_ordered<M: Message>(
        &self,
        handle: MessageHandle<M>,
        key: Option<u64>,
        msg: M,
    ) -> ECSResult<()> {
        let desc = self.validate_handle(handle)?;
        // SAFETY: `M` is the type registered for this handle, whose layout is
        // `desc`'s.
        unsafe {
            self.staging
                .emit(handle.message_type_id, Self::layout(desc), key, msg)
        };
        Ok(())
    }

    /// Returns a cached per-thread emitter for `handle`'s message type.
    ///
    /// The emitter resolves the calling thread's staging slot once; each
    /// [`MessageEmitter::emit`] is then a direct buffer push. It is `!Send`:
    /// construct it on the thread that emits.
    pub fn emitter<M: Message>(
        &self,
        handle: MessageHandle<M>,
    ) -> ECSResult<MessageEmitter<'_, M>> {
        let desc = self.validate_handle(handle)?;
        Ok(MessageEmitter::new(
            &self.staging,
            handle.message_type_id,
            Self::layout(desc),
        ))
    }

    /// Iterates all messages for a brute-force message type.
    ///
    /// # Errors
    /// [`MessagingError::WrongSpecialisation`] if the type was registered
    /// under another specialisation.
    pub fn brute_force<M: BruteForceMessage>(
        &self,
        handle: MessageHandle<M>,
    ) -> ECSResult<BruteForceIter<'_, M>> {
        self.check_specialisation(handle, "BruteForce")?;
        let buf = self.inner.brute_force[handle.message_type_id.index()]
            .as_ref()
            .ok_or(MessagingError::NotRegistered(std::any::type_name::<M>()))?;
        // SAFETY: the handle's type is the buffer's type.
        Ok(BruteForceIter::from_slice(unsafe { buf.messages::<M>() }))
    }

    /// Iterates all messages in one bucket (empty for a key outside
    /// `0..max_buckets`).
    ///
    /// # Errors
    /// [`MessagingError::WrongSpecialisation`] if the type was registered
    /// under another specialisation.
    pub fn bucket<M: BucketMessage>(
        &self,
        handle: MessageHandle<M>,
        key: u32,
    ) -> ECSResult<BucketIter<'_, M>> {
        self.check_specialisation(handle, "Bucket")?;
        let buf = self.inner.bucket[handle.message_type_id.index()]
            .as_ref()
            .ok_or(MessagingError::NotRegistered(std::any::type_name::<M>()))?;
        // SAFETY: the handle's type is the buffer's type.
        Ok(BucketIter::from_slice(unsafe { buf.bucket::<M>(key) }))
    }

    /// Returns the messages in the cells overlapping the bounding box of the
    /// circle at `(cx, cy)` with radius `r` (no exact distance filter).
    ///
    /// # Errors
    /// [`MessagingError::WrongSpecialisation`] if the type was registered
    /// under another specialisation.
    pub fn spatial<M: SpatialMessage>(
        &self,
        handle: MessageHandle<M>,
        cx: f32,
        cy: f32,
        r: f32,
    ) -> ECSResult<SpatialQueryIter<'_, M>> {
        self.check_specialisation(handle, "Spatial")?;
        let buf = self.inner.spatial[handle.message_type_id.index()]
            .as_ref()
            .ok_or(MessagingError::NotRegistered(std::any::type_name::<M>()))?;
        Ok(SpatialQueryIter::new(buf, cx, cy, r))
    }

    /// Iterates all messages addressed to `recipient`.
    ///
    /// # Errors
    /// [`MessagingError::WrongSpecialisation`] if the type was registered
    /// under another specialisation.
    pub fn inbox<M: TargetedMessage>(
        &self,
        handle: MessageHandle<M>,
        recipient: Entity,
    ) -> ECSResult<InboxIter<'_, M>> {
        self.check_specialisation(handle, "Targeted")?;
        let buf = self.inner.targeted[handle.message_type_id.index()]
            .as_ref()
            .ok_or(MessagingError::NotRegistered(std::any::type_name::<M>()))?;
        // SAFETY: the handle's type is the buffer's type.
        Ok(InboxIter::from_slice(unsafe { buf.inbox::<M>(recipient) }))
    }

    fn validate_handle<M: Message>(
        &self,
        handle: MessageHandle<M>,
    ) -> ECSResult<&MessageDescriptor> {
        if handle.registry_id != self.registry.registry_id() {
            return Err(MessagingError::WrongRegistry.into());
        }
        self.registry
            .descriptors()
            .get(handle.message_type_id.index())
            .ok_or_else(|| MessagingError::WrongRegistry.into())
    }

    fn check_specialisation<M: Message>(
        &self,
        handle: MessageHandle<M>,
        requested: &'static str,
    ) -> ECSResult<()> {
        let actual = self.validate_handle(handle)?.specialisation.name();
        if actual != requested {
            return Err(MessagingError::WrongSpecialisation { requested, actual }.into());
        }
        Ok(())
    }

    fn tick_begin(&mut self, ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        #[cfg(not(feature = "messaging_gpu"))]
        let _ = ctx;

        self.staging.clear();
        #[cfg(feature = "messaging_gpu")]
        if let Some(resources) = ctx.gpu_resources_mut() {
            for gpu in self.registry.descriptors().iter().filter_map(|d| d.gpu) {
                let resource = resources.get_mut_typed::<GpuMessageResource>(gpu.resource);
                if let Some(resource) = resource {
                    resource.begin_tick();
                }
            }
        }

        for buf in self.inner.brute_force.iter_mut().flatten() {
            buf.begin_tick();
        }
        for buf in self.inner.bucket.iter_mut().flatten() {
            buf.begin_tick();
        }
        for buf in self.inner.spatial.iter_mut().flatten() {
            buf.begin_tick();
        }
        for buf in self.inner.targeted.iter_mut().flatten() {
            buf.begin_tick();
        }
        Ok(())
    }

    fn tick_finalise(
        &mut self,
        ctx: &mut BoundaryContext<'_>,
        channels: &[ChannelID],
    ) -> ECSResult<()> {
        #[cfg(not(feature = "messaging_gpu"))]
        let _ = ctx;

        let staged = self.staging.snapshot();

        let jobs = self.inner.jobs(&self.registry, channels);
        #[cfg(feature = "messaging_gpu")]
        let (gpu_jobs, jobs) = split_gpu_jobs(jobs, ctx);
        run_cpu_jobs(jobs, &staged)?;
        #[cfg(feature = "messaging_gpu")]
        run_gpu_jobs(&mut self.gpu, gpu_jobs, &staged, ctx)?;
        Ok(())
    }

    fn tick_end(&self) -> ECSResult<()> {
        Ok(())
    }
}

/// Finalises channels in parallel, since each touches only its own buffers.
///
/// # Errors
/// The error of the first failing channel.
fn run_cpu_jobs(mut jobs: Vec<CpuJob<'_>>, staged: &StagedMessages<'_>) -> ECSResult<()> {
    let failure = jobs
        .par_iter_mut()
        .filter_map(|job| job.run(staged).err().map(|error| (job.position, error)))
        .min_by_key(|&(position, _)| position);
    failure.map_or(Ok(()), |(_, error)| Err(error))
}

/// Separates the channels whose finalisation involves the GPU.
#[cfg(feature = "messaging_gpu")]
fn split_gpu_jobs<'a>(
    jobs: Vec<CpuJob<'a>>,
    ctx: &BoundaryContext<'_>,
) -> (Vec<GpuJob<'a>>, Vec<CpuJob<'a>>) {
    let mut gpu_jobs = Vec::new();
    let mut cpu_jobs = Vec::with_capacity(jobs.len());
    for job in jobs {
        let profile = ctx
            .channel_profile(job.desc.channel_id)
            .filter(|_| ctx.has_gpu());
        match (job.desc.gpu, profile) {
            (Some(gpu), Some(profile)) if uses_gpu(gpu.policy, profile) => {
                gpu_jobs.push(GpuJob::new(job, gpu.resource, profile));
            }
            _ => cpu_jobs.push(job),
        }
    }
    (gpu_jobs, cpu_jobs)
}

/// Finalises the channels that involve the GPU.
#[cfg(feature = "messaging_gpu")]
fn run_gpu_jobs(
    finaliser: &mut GpuFinaliser,
    mut jobs: Vec<GpuJob<'_>>,
    staged: &StagedMessages<'_>,
    ctx: &mut BoundaryContext<'_>,
) -> ECSResult<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    let needs_device = jobs.iter().any(GpuJob::needs_device);
    match ctx.device() {
        Some(Err(error)) if needs_device => Err(error),
        Some(Ok((runtime, resources, entities))) => {
            jobs.iter_mut().for_each(|job| job.job.drain(staged));
            let bounds = entities.key_bounds()?;
            finalise_channels(finaliser, &runtime, resources, bounds, &mut jobs)
        }
        // No GPU system takes part, so the CPU has everything it needs.
        _ => run_cpu_jobs(jobs.into_iter().map(|job| job.job).collect(), staged),
    }
}

impl BoundaryResource for MessageBufferSet {
    fn name(&self) -> &str {
        "MessageBufferSet"
    }

    fn channels(&self) -> &[ChannelID] {
        &self.channels
    }

    fn begin_tick(&mut self, ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        self.tick_begin(ctx)
    }

    fn end_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        self.tick_end()
    }

    fn finalise(&mut self, ctx: &mut BoundaryContext<'_>, channels: &[ChannelID]) -> ECSResult<()> {
        self.tick_finalise(ctx, channels)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::channel_allocator::ChannelAllocator;
    use crate::engine::error::ECSError;
    use crate::messaging::error::MessagingError;
    use crate::messaging::{BucketMessage, Capacity, SpatialConfig};

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct GlobalMsg(u32);
    impl Message for GlobalMsg {}
    impl BruteForceMessage for GlobalMsg {}

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct BucketMsg {
        bucket: u32,
        value: u32,
    }
    impl Message for BucketMsg {}
    impl BucketMessage for BucketMsg {
        fn bucket_key(&self) -> u32 {
            self.bucket
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct SpatialMsg {
        x: f32,
        y: f32,
        value: u32,
    }
    impl Message for SpatialMsg {}
    impl SpatialMessage for SpatialMsg {
        fn position(&self) -> (f32, f32) {
            (self.x, self.y)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct DirectMsg {
        to: Entity,
        value: u32,
    }
    impl Message for DirectMsg {}
    impl TargetedMessage for DirectMsg {
        fn recipient(&self) -> Entity {
            self.to
        }
    }

    #[test]
    fn brute_force_roundtrip_and_clear() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let handle = registry
            .register_brute_force::<GlobalMsg>(&mut alloc, Capacity::unbounded(4))
            .unwrap();
        registry.freeze();
        let mut buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();

        buffers.emit(handle, GlobalMsg(7)).unwrap();
        let mut ctx = BoundaryContext::empty();
        buffers
            .tick_finalise(&mut ctx, &[handle.channel_id()])
            .unwrap();
        let got: Vec<_> = buffers.brute_force(handle).unwrap().collect();
        assert_eq!(got, vec![GlobalMsg(7)]);

        buffers.tick_begin(&mut ctx).unwrap();
        buffers
            .tick_finalise(&mut ctx, &[handle.channel_id()])
            .unwrap();
        assert_eq!(buffers.brute_force(handle).unwrap().count(), 0);
    }

    #[test]
    fn emitter_matches_per_call_emit() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let handle = registry
            .register_brute_force::<GlobalMsg>(&mut alloc, Capacity::unbounded(8))
            .unwrap();
        registry.freeze();
        let mut buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();

        // Interleave the cached-emitter path with the per-call path; the
        // drained result must contain every message exactly once.
        {
            let emitter = buffers.emitter(handle).unwrap();
            for i in 0..64u32 {
                if i % 2 == 0 {
                    emitter.emit(GlobalMsg(i));
                } else {
                    buffers.emit(handle, GlobalMsg(i)).unwrap();
                }
            }
        }

        let mut ctx = BoundaryContext::empty();
        buffers
            .tick_finalise(&mut ctx, &[handle.channel_id()])
            .unwrap();
        let mut got: Vec<u32> = buffers
            .brute_force(handle)
            .unwrap()
            .map(|message| message.0)
            .collect();
        got.sort_unstable();
        let expected: Vec<u32> = (0..64).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn channels_of_one_boundary_are_finalised_independently() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let global = registry
            .register_brute_force::<GlobalMsg>(&mut alloc, Capacity::unbounded(4))
            .unwrap();
        let bucket = registry
            .register_bucket::<BucketMsg>(&mut alloc, 3, Capacity::bounded(4, 5_000))
            .unwrap();
        let direct = registry
            .register_targeted::<DirectMsg>(&mut alloc, Capacity::bounded(4, 5_000))
            .unwrap();
        registry.freeze();
        let mut buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();
        let channels = [
            global.channel_id(),
            bucket.channel_id(),
            direct.channel_id(),
        ];
        let mut ctx = BoundaryContext::empty();
        for (count, fails) in [(5_000u32, false), (5_001, true)] {
            buffers.tick_begin(&mut ctx).unwrap();
            for value in 0..count {
                let to = Entity::from_raw(u64::from(value % 7));
                buffers.emit(global, GlobalMsg(value)).unwrap();
                let message = BucketMsg {
                    bucket: value % 3,
                    value,
                };
                buffers.emit(bucket, message).unwrap();
                buffers.emit(direct, DirectMsg { to, value }).unwrap();
            }
            let result = buffers.tick_finalise(&mut ctx, &channels);
            if fails {
                let Err(ECSError::Messaging(error)) = result else {
                    panic!("expected a messaging error");
                };
                assert!(matches!(
                    *error,
                    MessagingError::EmitCapacityExceeded { channel_id, .. }
                        if channel_id == bucket.channel_id()
                ));
                continue;
            }
            result.unwrap();
            assert_eq!(buffers.brute_force(global).unwrap().count(), 5_000);
            let ones: Vec<u32> = buffers
                .bucket(bucket, 1)
                .unwrap()
                .map(|m| m.value)
                .collect();
            assert_eq!(ones, (0..5_000).filter(|v| v % 3 == 1).collect::<Vec<_>>());
            let sixth = Entity::from_raw(6);
            let inbox: Vec<u32> = buffers
                .inbox(direct, sixth)
                .unwrap()
                .map(|m| m.value)
                .collect();
            assert_eq!(inbox, (0..5_000).filter(|v| v % 7 == 6).collect::<Vec<_>>());
        }
    }

    #[test]
    fn new_rejects_unfrozen_registry() {
        let registry = MessageRegistry::new();
        let err = match MessageBufferSet::new(Arc::new(registry)) {
            Ok(_) => panic!("expected unfrozen registry to be rejected"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            ECSError::Messaging(ref inner) if matches!(**inner, MessagingError::RegistryNotFrozen)
        ));
    }

    #[test]
    fn bucket_spatial_and_targeted_roundtrip() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let bucket = registry
            .register_bucket::<BucketMsg>(&mut alloc, 3, Capacity::unbounded(4))
            .unwrap();
        let spatial = registry
            .register_spatial::<SpatialMsg>(
                &mut alloc,
                SpatialConfig {
                    width: 100.0,
                    height: 100.0,
                    cell_size: 10.0,
                },
                Capacity::unbounded(4),
            )
            .unwrap();
        let direct = registry
            .register_targeted::<DirectMsg>(&mut alloc, Capacity::unbounded(4))
            .unwrap();
        registry.freeze();
        let mut buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();
        let recipient = Entity::from_raw(42);

        buffers
            .emit(
                bucket,
                BucketMsg {
                    bucket: 2,
                    value: 11,
                },
            )
            .unwrap();
        buffers
            .emit(
                spatial,
                SpatialMsg {
                    x: 15.0,
                    y: 15.0,
                    value: 22,
                },
            )
            .unwrap();
        buffers
            .emit(
                direct,
                DirectMsg {
                    to: recipient,
                    value: 33,
                },
            )
            .unwrap();

        buffers
            .tick_finalise(
                &mut BoundaryContext::empty(),
                &[
                    bucket.channel_id(),
                    spatial.channel_id(),
                    direct.channel_id(),
                ],
            )
            .unwrap();

        assert_eq!(
            buffers.bucket(bucket, 2).unwrap().collect::<Vec<_>>()[0].value,
            11
        );
        assert_eq!(
            buffers
                .spatial(spatial, 15.0, 15.0, 1.0)
                .unwrap()
                .collect::<Vec<_>>()[0]
                .value,
            22
        );
        assert_eq!(
            buffers
                .inbox(direct, recipient)
                .unwrap()
                .collect::<Vec<_>>()[0]
                .value,
            33
        );
    }

    #[test]
    fn bucket_out_of_range_fails_at_finalise() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let handle = registry
            .register_bucket::<BucketMsg>(&mut alloc, 2, Capacity::unbounded(4))
            .unwrap();
        registry.freeze();
        let mut buffers = MessageBufferSet::new(Arc::new(registry)).unwrap();
        buffers
            .emit(
                handle,
                BucketMsg {
                    bucket: 9,
                    value: 1,
                },
            )
            .unwrap();

        assert!(buffers
            .tick_finalise(&mut BoundaryContext::empty(), &[handle.channel_id()])
            .is_err());
    }

    #[test]
    fn independent_runtimes_do_not_cross_drain() {
        let mut alloc_a = ChannelAllocator::new();
        let mut reg_a = MessageRegistry::new();
        let handle_a = reg_a
            .register_brute_force::<GlobalMsg>(&mut alloc_a, Capacity::unbounded(4))
            .unwrap();
        reg_a.freeze();
        let mut a = MessageBufferSet::new(Arc::new(reg_a)).unwrap();

        let mut alloc_b = ChannelAllocator::new();
        let mut reg_b = MessageRegistry::new();
        let handle_b = reg_b
            .register_brute_force::<GlobalMsg>(&mut alloc_b, Capacity::unbounded(4))
            .unwrap();
        reg_b.freeze();
        let mut b = MessageBufferSet::new(Arc::new(reg_b)).unwrap();

        a.emit(handle_a, GlobalMsg(1)).unwrap();
        a.tick_finalise(&mut BoundaryContext::empty(), &[handle_a.channel_id()])
            .unwrap();
        b.tick_finalise(&mut BoundaryContext::empty(), &[handle_b.channel_id()])
            .unwrap();

        assert_eq!(a.brute_force(handle_a).unwrap().count(), 1);
        assert_eq!(b.brute_force(handle_b).unwrap().count(), 0);
    }

    #[test]
    fn handle_from_wrong_registry_is_rejected() {
        let mut alloc_a = ChannelAllocator::new();
        let mut reg_a = MessageRegistry::new();
        let handle_a = reg_a
            .register_brute_force::<GlobalMsg>(&mut alloc_a, Capacity::unbounded(4))
            .unwrap();
        reg_a.freeze();

        let mut alloc_b = ChannelAllocator::new();
        let mut reg_b = MessageRegistry::new();
        reg_b
            .register_brute_force::<GlobalMsg>(&mut alloc_b, Capacity::unbounded(4))
            .unwrap();
        reg_b.freeze();
        let buffers_b = MessageBufferSet::new(Arc::new(reg_b)).unwrap();

        let err = buffers_b.emit(handle_a, GlobalMsg(1)).unwrap_err();
        assert!(matches!(
            err,
            ECSError::Messaging(ref inner) if matches!(**inner, MessagingError::WrongRegistry)
        ));
    }
}
