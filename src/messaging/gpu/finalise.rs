//! Finalisation of the channels of a boundary that involve the GPU.
//!
//! Everything the CPU needs from the device is read after one wait: the messages
//! that GPU systems emitted into channels finalised on the CPU, and the results and
//! error words of channels finalised on the device. Only a channel that turns out to
//! need the CPU after all causes a second wait.

use std::collections::HashMap;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::engine::boundary::BoundaryChannelProfile;
use crate::engine::entity::KeyBounds;
use crate::engine::error::ECSResult;
use crate::engine::types::GPUResourceID;
use crate::gpu::{DeviceRuntime, GPUResourceRegistry, Readback, Source};
use crate::messaging::aligned_buffer::AlignedBuffer;
use crate::messaging::buffer_set::{check_count, CpuJob};
use crate::messaging::error::MessagingError;
use crate::messaging::registry::Specialisation;

use super::kernels::{ChannelPlan, Kernels};
use super::layout::{
    APPEND_COUNTER, CONTROL_BYTES, FINAL_COUNT, FIRST_INVALID, INDEX_WORDS, NEEDS_CPU, NONE_INVALID,
};
use super::resource::GpuMessageResource;
use super::route;

/// Reusable state of the finalisation of one world.
#[derive(Default)]
pub(crate) struct GpuFinaliser {
    kernels: Kernels,
    readback: Readback,
    /// Generation of the buffers of each resource that the kernels have bound.
    generations: HashMap<GPUResourceID, u64>,
}

/// Where a channel is finalised.
enum Route {
    Cpu {
        /// Whether `raw` holds the messages of GPU systems, too.
        is_complete: bool,
    },
    Gpu {
        plan: ChannelPlan,
        /// Whether the CPU finalises the messages, too, to compare the results.
        is_verified: bool,
    },
    /// The channel is finalised.
    Done,
}

/// Finalisation of one channel of a [`GpuMessage`](super::GpuMessage) type.
/// `job.raw` holds its CPU messages.
pub(crate) struct GpuJob<'a> {
    pub(in crate::messaging) job: CpuJob<'a>,
    pub(crate) resource: GPUResourceID,
    pub(crate) profile: BoundaryChannelProfile,
    route: Route,
}

impl<'a> GpuJob<'a> {
    pub(in crate::messaging) fn new(
        job: CpuJob<'a>,
        resource: GPUResourceID,
        profile: BoundaryChannelProfile,
    ) -> Self {
        Self {
            job,
            resource,
            profile,
            route: Route::Cpu {
                is_complete: !profile.gpu_producer,
            },
        }
    }

    /// Whether the GPU takes part in what comes before or after.
    pub(crate) fn needs_device(&self) -> bool {
        self.profile.gpu_producer || self.profile.gpu_consumer
    }
}

fn resource_mut(
    resources: &mut GPUResourceRegistry,
    id: GPUResourceID,
) -> ECSResult<&mut GpuMessageResource> {
    resources.get_mut_typed(id).ok_or_else(missing)
}

fn resource(resources: &GPUResourceRegistry, id: GPUResourceID) -> ECSResult<&GpuMessageResource> {
    resources.get_typed(id).ok_or_else(missing)
}

fn missing() -> crate::ECSError {
    MessagingError::FinaliseInvariant {
        specialisation: "GPU",
        reason: "a message type has no GPU resource",
    }
    .into()
}

/// Whether every channel finalised on the device is finalised on the CPU, too, and
/// the results compared. Set by the environment variable `SYREN_VERIFY_ROUTES` in
/// builds with debug assertions.
fn verifies_routes() -> bool {
    static VERIFIES: OnceLock<bool> = OnceLock::new();
    cfg!(debug_assertions)
        && *VERIFIES.get_or_init(|| std::env::var_os("SYREN_VERIFY_ROUTES").is_some())
}

/// Finalises channels, given in the order in which their errors count.
pub(crate) fn finalise_channels(
    finaliser: &mut GpuFinaliser,
    runtime: &DeviceRuntime,
    resources: &mut GPUResourceRegistry,
    bounds: KeyBounds,
    jobs: &mut [GpuJob<'_>],
) -> ECSResult<()> {
    for job in jobs.iter_mut() {
        choose_route(runtime, resources, bounds, job)?;
    }
    prepare_kernels(finaliser, runtime, resources, jobs)?;
    let mut encoder = runtime
        .context
        .device
        .create_command_encoder(&Default::default());
    let mut channels = Vec::new();
    for job in jobs.iter() {
        if let Route::Gpu { plan, .. } = &job.route {
            channels.push((resource(resources, job.resource)?, plan));
        }
    }
    runtime.scope("finalising messages", || {
        let kernels = &mut finaliser.kernels;
        kernels.encode(runtime, &mut encoder, &channels)
    })??;

    let readback = &mut finaliser.readback;
    let needs_cpu = read_back(readback, runtime, resources, encoder, jobs)?;
    if needs_cpu {
        let encoder = runtime
            .context
            .device
            .create_command_encoder(&Default::default());
        read_back(readback, runtime, resources, encoder, jobs)?;
    }
    finalise_on_cpu(jobs)?;
    for job in jobs.iter() {
        let target = resource_mut(resources, job.resource)?;
        if matches!(job.route, Route::Cpu { .. }) && job.profile.gpu_consumer {
            publish(target, runtime, &job.job)?;
        }
        target.forget_slots();
    }
    Ok(())
}

/// Decides where a channel is finalised.
fn choose_route(
    runtime: &DeviceRuntime,
    resources: &GPUResourceRegistry,
    bounds: KeyBounds,
    job: &mut GpuJob<'_>,
) -> ECSResult<()> {
    let resource = resource(resources, job.resource)?;
    let cpu_count = job.job.raw.len();
    let n = cpu_count + resource.slot_count() as usize;
    let kind = resource.specialisation;
    let is_discrete = runtime.is_discrete();
    if !route::prefers_gpu(resource.policy(), is_discrete, kind, job.profile, n) {
        return Ok(());
    }
    let plan = ChannelPlan::new(resource, cpu_count, bounds);
    if let Some(plan) = plan.filter(|plan| plan.fits(runtime, resource)) {
        job.route = Route::Gpu {
            plan,
            is_verified: verifies_routes(),
        };
    }
    Ok(())
}

/// Makes room for the kernels and writes what they start from.
fn prepare_kernels(
    finaliser: &mut GpuFinaliser,
    runtime: &DeviceRuntime,
    resources: &mut GPUResourceRegistry,
    jobs: &[GpuJob<'_>],
) -> ECSResult<()> {
    let mut plans = Vec::new();
    for job in jobs {
        let Route::Gpu { plan, .. } = &job.route else {
            continue;
        };
        plans.push(plan);
        let resource = resource_mut(resources, job.resource)?;
        resource.reserve_final(
            runtime,
            plan.len as usize,
            plan.index_words as usize,
            plan.cpu_count as usize,
        )?;
        let words = match resource.specialisation {
            // The kernels count the recipients.
            Specialisation::Targeted => 0,
            _ => plan.index_words,
        };
        resource.begin_finalise(runtime, words)?;
        if plan.cpu_count > 0 {
            let buffers = resource.buffers()?;
            let queue = &runtime.context.queue;
            queue.write_buffer(&buffers.upload, 0, bytes_of(job.job.raw));
        }
        let generation = crate::gpu::GPUResource::binding_generation(resource);
        if finaliser.generations.insert(job.resource, generation) != Some(generation) {
            finaliser.kernels.forget_groups();
        }
    }
    if plans.is_empty() {
        return Ok(());
    }
    finaliser.kernels.reserve(runtime, &plans)
}

/// What is read of one channel, as positions in the list of sources.
#[derive(Default)]
struct Parts {
    control: Option<usize>,
    flags: Option<usize>,
    raw: Option<usize>,
    messages: Option<usize>,
    index: Option<usize>,
}

/// Submits `encoder` and reads what the CPU needs of every channel. Returns whether
/// the route of some channel changed from the device to the CPU.
fn read_back(
    readback: &mut Readback,
    runtime: &DeviceRuntime,
    resources: &GPUResourceRegistry,
    encoder: wgpu::CommandEncoder,
    jobs: &mut [GpuJob<'_>],
) -> ECSResult<bool> {
    let mut sources = Vec::new();
    let mut parts = Vec::with_capacity(jobs.len());
    for job in jobs.iter() {
        parts.push(parts_of(
            resource(resources, job.resource)?,
            job,
            &mut sources,
        )?);
    }
    if sources.is_empty() {
        return Ok(false);
    }
    readback.read(runtime, encoder, &sources, |bytes| {
        let mut needs_cpu = false;
        for (job, parts) in jobs.iter_mut().zip(&parts) {
            let resource = resource(resources, job.resource)?;
            needs_cpu |= take_parts(resource, job, parts, bytes)?;
        }
        Ok(needs_cpu)
    })
}

/// Lists what the CPU needs of a channel.
fn parts_of<'a>(
    resource: &'a GpuMessageResource,
    job: &GpuJob<'_>,
    sources: &mut Vec<Source<'a>>,
) -> ECSResult<Parts> {
    let mut parts = Parts::default();
    let buffers = resource.buffers()?;
    let item = resource.item_size as u64;
    let slots = u64::from(resource.slot_count());
    let mut add = |buffer, size| {
        (size > 0).then(|| {
            sources.push(Source {
                buffer,
                offset: 0,
                size,
            });
            sources.len() - 1
        })
    };
    let (reads_slots, results) = match &job.route {
        Route::Done => return Ok(parts),
        Route::Cpu { is_complete } => (!is_complete, None),
        Route::Gpu { plan, is_verified } => {
            let reads_results = job.profile.cpu_consumer || *is_verified;
            (*is_verified, reads_results.then_some(plan))
        }
    };
    if reads_slots || matches!(job.route, Route::Gpu { .. }) {
        parts.control = add(&buffers.control, CONTROL_BYTES);
    }
    if reads_slots {
        parts.raw = add(&buffers.raw, slots * item);
        if !resource.is_append() {
            parts.flags = add(&buffers.flags, slots * 4);
        }
    }
    if let Some(plan) = results {
        parts.messages = add(&buffers.messages, u64::from(plan.len) * item);
        parts.index = add(&buffers.index, u64::from(plan.index_words) * 4);
    }
    Ok(parts)
}

/// Takes what was read of a channel. Returns whether more must be read, because the
/// channel has to be finalised on the CPU after all.
fn take_parts(
    resource: &GpuMessageResource,
    job: &mut GpuJob<'_>,
    parts: &Parts,
    bytes: &[&[u8]],
) -> ECSResult<bool> {
    let Some(control) = parts.control else {
        return Ok(false);
    };
    let part = |part: Option<usize>| part.map_or(&[][..], |i| bytes[i]);
    let control: Vec<u32> = bytemuck::pod_collect_to_vec(bytes[control]);
    resource.check_emission(&control)?;
    let reads_slots = parts.raw.is_some();
    if reads_slots {
        let (messages, flags) = (part(parts.raw), part(parts.flags));
        let appended = control[APPEND_COUNTER];
        append_slots(resource, job.job.raw, messages, flags, appended);
    }
    let Route::Gpu { is_verified, .. } = &job.route else {
        job.route = Route::Cpu { is_complete: true };
        return Ok(false);
    };
    if control[NEEDS_CPU] != 0 || control[FIRST_INVALID] != NONE_INVALID {
        // The CPU delivers to recipients that the kernels cannot represent, and
        // reports the first invalid bucket.
        let is_complete = reads_slots || !job.profile.gpu_producer;
        job.route = Route::Cpu { is_complete };
        return Ok(!is_complete);
    }
    let count = control[FINAL_COUNT] as usize;
    check_count(job.job.desc, count)?;
    let messages = part(parts.messages);
    let index: Vec<u32> = bytemuck::pod_collect_to_vec(part(parts.index));
    let messages = &messages[..messages.len().min(count * resource.item_size)];
    let index = &index[..index.len().min(control[INDEX_WORDS] as usize)];
    if *is_verified {
        compare_with_cpu(job, messages, index)?;
    } else if job.profile.cpu_consumer {
        job.job.buffer.set_finalised(messages, index);
    }
    job.route = Route::Done;
    Ok(false)
}

/// Finalises a channel on the CPU and compares the result with the device's.
fn compare_with_cpu(job: &mut GpuJob<'_>, messages: &[u8], index: &[u32]) -> ECSResult<()> {
    job.job.finalise_raw()?;
    let buffer = &job.job.buffer;
    if bytes_of(buffer.data()) == messages && *buffer.index_words() == *index {
        return Ok(());
    }
    Err(MessagingError::FinaliseInvariant {
        specialisation: job.job.desc.specialisation.name(),
        reason: "the CPU and the GPU finalised the messages differently",
    }
    .into())
}

/// Finalises the channels whose route is the CPU.
fn finalise_on_cpu(jobs: &mut [GpuJob<'_>]) -> ECSResult<()> {
    let run = |(position, job): (usize, &mut GpuJob<'_>)| {
        let result = match job.route {
            Route::Cpu { .. } => {
                check_count(job.job.desc, job.job.raw.len()).and_then(|()| job.job.finalise_raw())
            }
            _ => Ok(()),
        };
        Some((position, result.err()?))
    };
    let failure = match jobs {
        [job] => run((0, job)),
        jobs => jobs
            .par_iter_mut()
            .enumerate()
            .filter_map(run)
            .min_by_key(|&(position, _)| position),
    };
    failure.map_or(Ok(()), |(_, error)| Err(error))
}

/// Writes a channel finalised on the CPU to the device.
fn publish(
    resource: &mut GpuMessageResource,
    runtime: &DeviceRuntime,
    job: &CpuJob<'_>,
) -> ECSResult<()> {
    let data = bytes_of(job.buffer.data());
    resource.publish(runtime, data, &job.buffer.index_words())
}

/// Bytes of messages of a [`GpuMessage`](super::GpuMessage) type.
fn bytes_of(messages: &AlignedBuffer) -> &[u8] {
    // SAFETY: the jobs are of `GpuMessage` types, which are `Pod` and so have no
    // padding.
    unsafe { messages.as_bytes() }
}

/// Appends the messages in the slots to `raw`, in the order of delivery.
fn append_slots(
    resource: &GpuMessageResource,
    raw: &mut AlignedBuffer,
    messages: &[u8],
    flags: &[u8],
    appended: u32,
) {
    let flag = |slot: u32| flags[slot as usize * 4..][..4] != [0; 4];
    let is_filled = |&slot: &u32| match resource.is_append() {
        true => slot < appended,
        false => flag(slot),
    };
    let mut filled: Vec<u32> = Vec::new();
    for range in resource.ranges() {
        filled.par_extend(
            (range.base..range.base + range.len)
                .into_par_iter()
                .with_min_len(1 << 14)
                .filter(is_filled),
        );
    }
    raw.extend_gathered(messages, &filled);
}
