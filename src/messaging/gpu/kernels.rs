//! Finalising a channel with compute shaders.
//!
//! 1. Every message and slot gets its key: the bucket, the cell, or the recipient
//!    without bits that are always zero. A slot without a message gets the key
//!    after the last one.
//! 2. A stable radix sort of `(key, number of the message)`. Each pass counts the
//!    digits of tiles of 256 keys, sums the counts over `(digit, tile)`, and moves
//!    the pairs; inside a tile, bit masks give the order.
//! 3. The messages are copied once, in the sorted order.
//! 4. The index is the sum of the counts per key, or is made of the places where
//!    the sorted recipients change.
//!
//! Everything is integer arithmetic, and the order by `(key, number)` is unique,
//! so the result is that of the stable sort on the CPU.

use std::collections::HashMap;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::engine::entity::KeyBounds;
use crate::engine::error::ECSResult;
use crate::engine::types::INDEX_BITS;
use crate::gpu::{
    create_storage, grow_storage, DeviceRuntime, GPUBindingDesc, GPUBindingKind, KernelPipeline,
};
use crate::messaging::registry::Specialisation;

use super::layout::WGSL_MESSAGE_CONTROL;
use super::resource::{Buffers, GpuMessageResource};

/// Keys per tile of the sort and per block of the sums.
const TILE: u32 = 256;
/// Largest sum: three levels of blocks.
const MAX_SUM: u64 = 256 * 256 * 256;
/// Number of bits up to which keys are sorted by 4 bits at a time.
const FEW_KEY_BITS: u32 = 4;
/// Words of the parameters of one dispatch.
const PARAM_WORDS: usize = 16;
const PARAM_BYTES: u64 = (PARAM_WORDS * 4) as u64;
/// Upper bound on the dispatches of one channel, apart from those per segment.
const MAX_DISPATCHES: usize = 64;

macro_rules! kernel {
    ($file:literal) => {
        include_str!(concat!("kernels/", $file, ".wgsl"))
    };
    ($bits:literal, $file:literal) => {
        concat!(
            "const RADIX: u32 = 1u << ",
            $bits,
            "u;\n",
            include_str!(concat!("kernels/", $file, ".wgsl"))
        )
    };
}

/// A compute shader of this module and its bindings after the parameters: `r` for
/// read-only, `w` for read_write.
struct Kernel {
    source: &'static str,
    bindings: &'static str,
}

const SCAN_UP: Kernel = Kernel {
    source: kernel!("scan_up"),
    bindings: "rw",
};
const SCAN_DOWN: Kernel = Kernel {
    source: kernel!("scan_down"),
    bindings: "rw",
};
const GATHER: Kernel = Kernel {
    source: kernel!("gather"),
    bindings: "rrrrw",
};
const MARK_RECIPIENTS: Kernel = Kernel {
    source: kernel!("mark_recipients"),
    bindings: "rw",
};

const KEYS_BINDINGS: &str = "rrrwwww";
const HISTOGRAM_BINDINGS: &str = "rw";
const SCATTER_BINDINGS: &str = "rrrww";

/// Shaders that contain numbers of the crate.
struct Sources {
    keys: [&'static str; 4],
    write_recipients: &'static str,
}

fn sources() -> &'static Sources {
    static SOURCES: std::sync::OnceLock<Sources> = std::sync::OnceLock::new();
    SOURCES.get_or_init(|| {
        let constants = format!("{WGSL_MESSAGE_CONTROL}const INDEX_BITS: u32 = {INDEX_BITS}u;\n");
        let leak = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        let keys = |key: &str| leak(format!("{constants}{}{key}", kernel!("keys")));
        Sources {
            keys: [
                keys(kernel!("key_brute_force")),
                keys(kernel!("key_bucket")),
                keys(kernel!("key_spatial")),
                keys(kernel!("key_targeted")),
            ],
            write_recipients: leak(format!("{constants}{}", kernel!("write_recipients"))),
        }
    })
}

/// Kernels of one digit width.
struct DigitKernels {
    bits: u32,
    histogram: Kernel,
    scatter: Kernel,
}

macro_rules! digit_kernels {
    ($bits:literal) => {
        DigitKernels {
            bits: $bits,
            histogram: Kernel {
                source: kernel!($bits, "histogram"),
                bindings: HISTOGRAM_BINDINGS,
            },
            scatter: Kernel {
                source: kernel!($bits, "scatter"),
                bindings: SCATTER_BINDINGS,
            },
        }
    };
}

const DIGITS_1: DigitKernels = digit_kernels!(1);
const DIGITS_4: DigitKernels = digit_kernels!(4);
const DIGITS_8: DigitKernels = digit_kernels!(8);

/// Digit width for keys of `bits` bits.
fn digits(bits: u32) -> &'static DigitKernels {
    match bits {
        0..=1 => &DIGITS_1,
        2..=FEW_KEY_BITS => &DIGITS_4,
        _ => &DIGITS_8,
    }
}

/// Consecutive messages or slots.
#[derive(Clone, Copy, Debug)]
pub(super) struct Segment {
    /// First slot, or 0 for the CPU messages.
    base: u32,
    len: u32,
    flag_mode: u32,
}

/// What a channel consists of and how its keys are sorted.
pub(super) struct ChannelPlan {
    pub(super) cpu_count: u32,
    segments: SmallVec<[Segment; 4]>,
    /// Number of messages and slots.
    pub(super) len: u32,
    /// Number of keys, which is also the key of an empty slot.
    key_count: u32,
    key: KeyParams,
    /// Number of words of the index.
    pub(super) index_words: u32,
}

/// Parameters by which the kernels find a key.
#[derive(Clone, Copy, Default)]
struct KeyParams {
    words: [u32; 2],
    columns: u32,
    rows: u32,
    index_bits: u32,
    shard_bits: u32,
    bounds: KeyBounds,
}

/// Number of bits of the numbers below `count`.
fn bits_below(count: u32) -> u32 {
    u32::BITS - count.saturating_sub(1).leading_zeros()
}

impl ChannelPlan {
    /// Plans the finalisation of `cpu_count` CPU messages and the reserved slots.
    /// `None` if the kernels cannot do it.
    pub(super) fn new(
        resource: &GpuMessageResource,
        cpu_count: usize,
        bounds: KeyBounds,
    ) -> Option<Self> {
        let mut key = KeyParams {
            words: resource.key_words?,
            bounds,
            ..KeyParams::default()
        };
        let cpu_count = u32::try_from(cpu_count).ok()?;
        let mut segments: SmallVec<[Segment; 4]> = SmallVec::new();
        if cpu_count > 0 {
            segments.push(Segment {
                base: 0,
                len: cpu_count,
                flag_mode: 0,
            });
        }
        let flag_mode = if resource.is_append() { 2 } else { 1 };
        let ranges = resource.ranges();
        segments.extend(ranges.iter().filter(|r| r.len > 0).map(|range| Segment {
            base: range.base,
            len: range.len,
            flag_mode,
        }));
        let len = segments
            .iter()
            .try_fold(0u32, |sum, segment| sum.checked_add(segment.len))?;
        let key_count = match resource.specialisation {
            Specialisation::BruteForce => 1,
            Specialisation::Bucket { max_buckets } => max_buckets,
            Specialisation::Spatial(config) => {
                (key.columns, key.rows) = (config.cols(), config.rows());
                u32::try_from(config.total_cells()).ok()?
            }
            Specialisation::Targeted => {
                key.index_bits = bits_below(bounds.index_count);
                key.shard_bits = bits_below(bounds.shard_count);
                let version_bits = u32::BITS - bounds.max_version.leading_zeros();
                let bits = key.index_bits + key.shard_bits + version_bits;
                // One more key is needed for empty slots.
                (bits < u32::BITS).then(|| 1 << bits)?
            }
        };
        let index_words = match resource.specialisation {
            Specialisation::BruteForce => 2,
            Specialisation::Bucket { .. } | Specialisation::Spatial(_) => {
                key_count.checked_add(1)?
            }
            Specialisation::Targeted => len.checked_mul(4)?,
        };
        Some(Self {
            cpu_count,
            segments,
            len,
            key_count,
            key,
            index_words,
        })
    }

    fn key_bits(&self) -> u32 {
        u32::BITS - self.key_count.leading_zeros()
    }

    fn tiles(&self) -> u32 {
        self.len.div_ceil(TILE)
    }

    /// Number of counters of one pass of the sort.
    fn counters(&self) -> u64 {
        u64::from(self.tiles()) << digits(self.key_bits()).bits
    }

    /// Whether the device can run the kernels and bind their buffers.
    pub(super) fn fits(&self, runtime: &DeviceRuntime, resource: &GpuMessageResource) -> bool {
        let limits = &runtime.limits;
        let max_groups = u64::from(limits.max_compute_workgroups_per_dimension);
        let max_sum = MAX_SUM.min(max_groups * u64::from(TILE));
        let max_bytes = runtime.max_storage_size();
        let bytes = u64::from(self.len) * resource.item_size as u64;
        limits.max_storage_buffers_per_shader_stage >= 8
            && u64::from(self.tiles()) <= max_groups
            && self.counters() <= max_sum
            && (!has_counts(resource.specialisation) || u64::from(self.index_words) <= max_sum)
            && bytes
                .max(self.counters() * 4)
                .max(u64::from(self.index_words) * 4)
                <= max_bytes
    }
}

/// Whether the index of a kind of message is made of counts per key.
fn has_counts(specialisation: Specialisation) -> bool {
    matches!(
        specialisation,
        Specialisation::Bucket { .. } | Specialisation::Spatial(_)
    )
}

/// Buffers that the channels of a world use one after another.
struct Scratch {
    keys: [wgpu::Buffer; 2],
    vals: [wgpu::Buffer; 2],
    counters: wgpu::Buffer,
    /// Upper levels of sums.
    sums: [wgpu::Buffer; 2],
    params: wgpu::Buffer,
}

/// Address of the pipeline, and the buffers.
type GroupKey = (usize, SmallVec<[wgpu::Buffer; 8]>);

/// Buffers and bind groups of the kernels of a world.
#[derive(Default)]
pub(super) struct Kernels {
    scratch: Option<Scratch>,
    /// Bind groups by pipeline and buffers. The pipeline cache keeps the pipelines
    /// alive, so their addresses are unique.
    groups: HashMap<GroupKey, wgpu::BindGroup>,
}

impl Kernels {
    /// Drops the bind groups, because buffers of a channel were replaced.
    pub(super) fn forget_groups(&mut self) {
        self.groups.clear();
    }

    /// Makes room for channels of the given plans.
    pub(super) fn reserve(
        &mut self,
        runtime: &DeviceRuntime,
        plans: &[&ChannelPlan],
    ) -> ECSResult<()> {
        let max = |f: fn(&ChannelPlan) -> u64| plans.iter().map(|plan| f(plan)).max().unwrap_or(0);
        let len = max(|plan| u64::from(plan.len)).max(1);
        let counters = max(ChannelPlan::counters).max(1);
        let sums = counters
            .max(len)
            .max(max(|plan| u64::from(plan.index_words)));
        let level = u64::from(TILE);
        let dispatches: usize = plans
            .iter()
            .map(|plan| MAX_DISPATCHES + plan.segments.len())
            .sum();
        let params = u64::from(param_stride(runtime)) * dispatches as u64;

        let scratch = match &mut self.scratch {
            Some(scratch) => scratch,
            empty => {
                let buffer = || create_storage(runtime, "syren_scratch", 4);
                empty.insert(Scratch {
                    keys: [buffer()?, buffer()?],
                    vals: [buffer()?, buffer()?],
                    counters: buffer()?,
                    sums: [buffer()?, buffer()?],
                    params: create_params(runtime, params)?,
                })
            }
        };
        let Scratch {
            keys,
            vals,
            counters: counter_buffer,
            sums: [low, high],
            params: param_buffer,
        } = scratch;
        let mut grew = false;
        for buffer in keys.iter_mut().chain(vals) {
            grew |= grow_storage(runtime, buffer, len * 4, 0)?;
        }
        grew |= grow_storage(runtime, counter_buffer, counters * 4, 0)?;
        grew |= grow_storage(runtime, low, sums.div_ceil(level) * 4, 0)?;
        grew |= grow_storage(runtime, high, sums.div_ceil(level * level) * 4, 0)?;
        if param_buffer.size() < params {
            *param_buffer = create_params(runtime, params)?;
            grew = true;
        }
        if grew {
            self.groups.clear();
        }
        Ok(())
    }

    /// Records the finalisation of `channels`. The resources' buffers must be large
    /// enough, and their control words ready.
    pub(super) fn encode(
        &mut self,
        runtime: &DeviceRuntime,
        encoder: &mut wgpu::CommandEncoder,
        channels: &[(&GpuMessageResource, &ChannelPlan)],
    ) -> ECSResult<()> {
        let Some(scratch) = &self.scratch else {
            return Ok(());
        };
        let mut recorder = Recorder {
            runtime,
            scratch,
            groups: &mut self.groups,
            params: Vec::new(),
            dispatches: Vec::new(),
        };
        for &(resource, plan) in channels {
            let buffers = resource.buffers()?;
            if has_counts(resource.specialisation) {
                let bytes = u64::from(plan.index_words) * 4;
                encoder.clear_buffer(&buffers.index, 0, Some(bytes));
            }
            recorder.channel(resource, buffers, plan)?;
        }
        recorder.finish(encoder);
        for &(resource, _) in channels {
            if resource.specialisation == Specialisation::BruteForce {
                let buffers = resource.buffers()?;
                let count = super::layout::FINAL_COUNT as u64 * 4;
                encoder.copy_buffer_to_buffer(&buffers.control, count, &buffers.index, 4, 4);
            }
        }
        Ok(())
    }
}

fn param_stride(runtime: &DeviceRuntime) -> u32 {
    (PARAM_BYTES as u32).next_multiple_of(runtime.limits.min_uniform_buffer_offset_alignment)
}

fn create_params(runtime: &DeviceRuntime, size: u64) -> ECSResult<wgpu::Buffer> {
    runtime.scope("creating a parameter buffer", || {
        runtime
            .context
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("syren_kernel_params"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
    })
}

struct RecordedDispatch {
    pipeline: Arc<KernelPipeline>,
    group: wgpu::BindGroup,
    workgroups: u32,
}

/// Collects the dispatches of one boundary.
struct Recorder<'a> {
    runtime: &'a DeviceRuntime,
    scratch: &'a Scratch,
    groups: &'a mut HashMap<GroupKey, wgpu::BindGroup>,
    params: Vec<[u32; PARAM_WORDS]>,
    dispatches: Vec<RecordedDispatch>,
}

impl Recorder<'_> {
    fn channel(
        &mut self,
        resource: &GpuMessageResource,
        buffers: &Buffers,
        plan: &ChannelPlan,
    ) -> ECSResult<()> {
        if plan.len == 0 {
            return Ok(());
        }
        self.keys(resource, buffers, plan)?;
        let sorted = self.sort(plan)?;
        let (keys, vals) = (&self.scratch.keys[sorted], &self.scratch.vals[sorted]);
        let item_words = resource.item_size as u32 / 4;
        self.dispatch(
            &GATHER,
            &[plan.len, plan.cpu_count, item_words, plan.key_count],
            &[&buffers.upload, &buffers.raw, keys, vals, &buffers.messages],
            plan.tiles(),
        )?;
        match resource.specialisation {
            Specialisation::BruteForce => Ok(()),
            Specialisation::Bucket { .. } | Specialisation::Spatial(_) => {
                self.sum(&buffers.index, plan.index_words)
            }
            Specialisation::Targeted => self.recipients(buffers, plan, sorted),
        }
    }

    /// Computes the keys of every segment.
    fn keys(
        &mut self,
        resource: &GpuMessageResource,
        buffers: &Buffers,
        plan: &ChannelPlan,
    ) -> ECSResult<()> {
        let source = sources().keys[match resource.specialisation {
            Specialisation::BruteForce => 0,
            Specialisation::Bucket { .. } => 1,
            Specialisation::Spatial(_) => 2,
            Specialisation::Targeted => 3,
        }];
        let kernel = Kernel {
            source,
            bindings: KEYS_BINDINGS,
        };
        let scratch = self.scratch;
        let counts = if has_counts(resource.specialisation) {
            &buffers.index
        } else {
            &scratch.counters
        };
        let key = plan.key;
        let mut first = 0;
        for segment in &plan.segments {
            let (messages, value_base) = match segment.flag_mode {
                0 => (&buffers.upload, 0),
                _ => (&buffers.raw, plan.cpu_count),
            };
            let params = [
                first,
                segment.len,
                segment.base,
                value_base,
                segment.flag_mode,
                resource.item_size as u32 / 4,
                plan.key_count,
                key.words[0],
                key.words[1],
                key.columns,
                key.rows,
                key.index_bits,
                key.shard_bits,
                key.bounds.index_count,
                key.bounds.shard_count,
                key.bounds.max_version,
            ];
            self.dispatch(
                &kernel,
                &params,
                &[
                    messages,
                    &buffers.flags,
                    &buffers.edges,
                    &scratch.keys[0],
                    &scratch.vals[0],
                    counts,
                    &buffers.control,
                ],
                segment.len.div_ceil(TILE),
            )?;
            first += segment.len;
        }
        Ok(())
    }

    /// Sorts the pairs and returns which of the scratch buffers hold them.
    fn sort(&mut self, plan: &ChannelPlan) -> ECSResult<usize> {
        let scratch = self.scratch;
        let digits = digits(plan.key_bits());
        let (tiles, mut from) = (plan.tiles(), 0);
        let mut shift = 0;
        while shift < plan.key_bits() {
            let params = [plan.len, tiles, shift];
            let (keys, vals) = (&scratch.keys[from], &scratch.vals[from]);
            let to = 1 - from;
            self.dispatch(
                &digits.histogram,
                &params,
                &[keys, &scratch.counters],
                tiles,
            )?;
            self.sum(&scratch.counters, tiles << digits.bits)?;
            self.dispatch(
                &digits.scatter,
                &params,
                &[
                    keys,
                    vals,
                    &scratch.counters,
                    &scratch.keys[to],
                    &scratch.vals[to],
                ],
                tiles,
            )?;
            from = to;
            shift += digits.bits;
        }
        Ok(from)
    }

    /// Replaces each of `len` numbers by the sum of those before it.
    fn sum(&mut self, numbers: &wgpu::Buffer, len: u32) -> ECSResult<()> {
        let [low, high] = &self.scratch.sums;
        let blocks = len.div_ceil(TILE);
        let upper = blocks.div_ceil(TILE);
        if blocks > 1 {
            self.dispatch(&SCAN_UP, &[len], &[numbers, low], blocks)?;
            if upper > 1 {
                self.dispatch(&SCAN_UP, &[blocks], &[low, high], upper)?;
                self.dispatch(&SCAN_DOWN, &[upper, 1], &[numbers, high], 1)?;
            }
            let only = u32::from(upper == 1);
            self.dispatch(&SCAN_DOWN, &[blocks, only], &[high, low], upper)?;
        }
        let only = u32::from(blocks == 1);
        self.dispatch(&SCAN_DOWN, &[len, only], &[low, numbers], blocks)
    }

    /// Writes the index of targeted messages.
    fn recipients(
        &mut self,
        buffers: &Buffers,
        plan: &ChannelPlan,
        sorted: usize,
    ) -> ECSResult<()> {
        let scratch = self.scratch;
        // The values of the other buffer are not needed any more.
        let (keys, rows) = (&scratch.keys[sorted], &scratch.vals[1 - sorted]);
        let params = [plan.len, plan.key_count];
        self.dispatch(&MARK_RECIPIENTS, &params, &[keys, rows], plan.tiles())?;
        self.sum(rows, plan.len)?;
        let write = Kernel {
            source: sources().write_recipients,
            bindings: "rrww",
        };
        self.dispatch(
            &write,
            &[
                plan.len,
                plan.key_count,
                plan.key.index_bits,
                plan.key.shard_bits,
            ],
            &[keys, rows, &buffers.index, &buffers.control],
            plan.tiles(),
        )
    }

    fn dispatch(
        &mut self,
        kernel: &Kernel,
        params: &[u32],
        buffers: &[&wgpu::Buffer],
        workgroups: u32,
    ) -> ECSResult<()> {
        let bindings: SmallVec<[GPUBindingDesc; 8]> = std::iter::once('u')
            .chain(kernel.bindings.chars())
            .map(|kind| GPUBindingDesc {
                kind: match kind {
                    'u' => GPUBindingKind::Uniform,
                    'r' => GPUBindingKind::StorageRead,
                    _ => GPUBindingKind::StorageReadWrite,
                },
            })
            .collect();
        let pipeline =
            self.runtime
                .pipelines
                .lock()
                .kernel(self.runtime, kernel.source, "main", &bindings)?;
        let key = (
            Arc::as_ptr(&pipeline) as usize,
            buffers.iter().map(|&b| b.clone()).collect(),
        );
        let (runtime, params_buffer) = (self.runtime, &self.scratch.params);
        let group = self
            .groups
            .entry(key)
            .or_insert_with(|| create_group(runtime, &pipeline, params_buffer, buffers))
            .clone();
        let mut words = [0; PARAM_WORDS];
        words[..params.len()].copy_from_slice(params);
        self.params.push(words);
        self.dispatches.push(RecordedDispatch {
            pipeline,
            group,
            workgroups,
        });
        Ok(())
    }

    /// Writes the parameters and records the dispatches.
    fn finish(self, encoder: &mut wgpu::CommandEncoder) {
        let stride = param_stride(self.runtime);
        let mut bytes = vec![0u8; self.params.len() * stride as usize];
        for (slot, words) in bytes.chunks_exact_mut(stride as usize).zip(&self.params) {
            slot[..PARAM_BYTES as usize].copy_from_slice(bytemuck::cast_slice(words));
        }
        self.runtime
            .context
            .queue
            .write_buffer(&self.scratch.params, 0, &bytes);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (i, dispatch) in self.dispatches.iter().enumerate() {
            pass.set_pipeline(&dispatch.pipeline.pipeline);
            pass.set_bind_group(0, &dispatch.group, &[i as u32 * stride]);
            pass.dispatch_workgroups(dispatch.workgroups, 1, 1);
        }
    }
}

fn create_group(
    runtime: &DeviceRuntime,
    pipeline: &KernelPipeline,
    params: &wgpu::Buffer,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let params = wgpu::BufferBinding {
        buffer: params,
        offset: 0,
        size: wgpu::BufferSize::new(PARAM_BYTES),
    };
    let resources = std::iter::once(wgpu::BindingResource::Buffer(params))
        .chain(buffers.iter().map(|buffer| buffer.as_entire_binding()));
    let entries: SmallVec<[wgpu::BindGroupEntry; 9]> = resources
        .zip(0..)
        .map(|(resource, binding)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    runtime
        .context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("syren_kernel"),
            layout: &pipeline.bindings,
            entries: &entries,
        })
}
