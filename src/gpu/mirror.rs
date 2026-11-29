//! Copies of component columns in device buffers.
//!
//! A column is uploaded before a system that uses it is dispatched, as far as
//! the CPU changed it. A column that a system wrote is newer on the device until
//! [`Mirror::sync`] copies it back; meanwhile the CPU neither reads nor writes it
//! and its rows do not move.

use std::collections::BTreeMap;

use rayon::prelude::*;
use smallvec::SmallVec;

use crate::engine::archetype::Archetype;
use crate::engine::component::{ComponentRegistry, Signature};
use crate::engine::dirty::{DirtyChunks, DirtyUpload};
use crate::engine::error::{ECSError, ECSResult, ExecutionError};
use crate::engine::types::{ArchetypeID, ChunkID, ComponentID, CHUNK_CAP};

use crate::gpu::readback::{Readback, Source};
use crate::gpu::runtime::DeviceRuntime;

/// Size of the units in which device memory is copied.
const COPY_UNIT: u64 = wgpu::COPY_BUFFER_ALIGNMENT;

/// Number of bytes from which a copy is worth waking other threads for.
const PARALLEL_COPY_BYTES: usize = 1 << 20;

fn copy_size(rows: usize, row_size: usize) -> u64 {
    ((rows * row_size) as u64).next_multiple_of(COPY_UNIT)
}

/// A column on the device.
struct DeviceColumn {
    buffer: wgpu::Buffer,
    row_size: usize,
    /// Number of rows, if the column is newer on the device.
    device_rows: Option<usize>,
}

/// The columns of one world that are on the device.
#[derive(Default)]
pub(crate) struct Mirror {
    columns: BTreeMap<(ArchetypeID, ComponentID), DeviceColumn>,
    /// Whether some column is newer on the device.
    is_pending: bool,
    /// Changes when a buffer is replaced.
    generation: u64,
    readback: Readback,
}

impl Mirror {
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Uploads what the CPU changed in `components` of the archetypes `matched`.
    pub(crate) fn upload(
        &mut self,
        runtime: &DeviceRuntime,
        archetypes: &[Archetype],
        matched: &[ArchetypeID],
        components: &[ComponentID],
        dirty: &mut DirtyChunks,
        registry: &ComponentRegistry,
    ) -> ECSResult<()> {
        let mut upload = dirty.begin_upload();
        let row_sizes = components
            .iter()
            .map(|&id| gpu_row_size(registry, id))
            .collect::<ECSResult<SmallVec<[usize; 8]>>>()?;
        runtime.scope("uploading columns", || {
            for &id in matched {
                let archetype = &archetypes[id as usize];
                for (&component, &row_size) in components.iter().zip(&row_sizes) {
                    self.upload_column(runtime, archetype, component, row_size, &mut upload)?;
                }
            }
            ECSResult::Ok(())
        })??;
        upload.commit();
        Ok(())
    }

    fn upload_column(
        &mut self,
        runtime: &DeviceRuntime,
        archetype: &Archetype,
        component: ComponentID,
        row_size: usize,
        upload: &mut DirtyUpload<'_>,
    ) -> ECSResult<()> {
        let id = archetype.archetype_id();
        let rows = archetype.length()?;
        let buffer = self.reserve(runtime, (id, component), rows, row_size)?;
        let chunks = upload.take(id, component, rows.div_ceil(CHUNK_CAP));
        if chunks.is_empty() {
            return Ok(());
        }
        let column = archetype
            .component_locked(component)
            .ok_or(ExecutionError::MissingComponent {
                component_id: component,
            })?
            .read()
            .map_err(|_| poisoned())?;
        for &chunk in chunks {
            let valid = archetype.chunk_valid_length(chunk)?;
            let (pointer, size) = column
                .chunk_bytes(chunk as ChunkID, valid)
                .ok_or(ExecutionError::InternalExecutionError)?;
            // SAFETY: the column's read lock is held, and `chunk_bytes` covers
            // initialised rows; GPU components have no padding.
            let bytes = unsafe { std::slice::from_raw_parts(pointer, size) };
            write_padded(runtime, buffer, chunk * CHUNK_CAP * row_size, bytes);
        }
        Ok(())
    }

    /// Returns the buffer of a column, replacing it by a larger one with the same
    /// contents if it cannot hold `rows` rows.
    fn reserve(
        &mut self,
        runtime: &DeviceRuntime,
        key: (ArchetypeID, ComponentID),
        rows: usize,
        row_size: usize,
    ) -> ECSResult<&wgpu::Buffer> {
        let needed = copy_size(rows, row_size);
        let old = self.columns.get(&key);
        if old.is_none_or(|column| column.buffer.size() < needed) {
            runtime.check_storage_size(needed)?;
            let size = match old {
                Some(column) => grown_size(column.buffer.size(), needed, runtime),
                None => needed,
            };
            let device = &runtime.context.device;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("syren_column"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut device_rows = None;
            if let Some(column) = old {
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&column.buffer, 0, &buffer, 0, column.buffer.size());
                // Submitted now, so that it precedes the writes of new rows.
                runtime.context.queue.submit(Some(encoder.finish()));
                device_rows = column.device_rows;
            }
            self.generation += 1;
            self.columns.insert(
                key,
                DeviceColumn {
                    buffer,
                    row_size,
                    device_rows,
                },
            );
        }
        Ok(&self.columns[&key].buffer)
    }

    /// Size of one row of a column, if it is on the device.
    pub(crate) fn row_size(&self, archetype: ArchetypeID, component: ComponentID) -> Option<u64> {
        let column = self.columns.get(&(archetype, component))?;
        Some(column.row_size as u64)
    }

    /// Binding of a column, limited to `(first row, rows)` if given.
    pub(crate) fn binding(
        &self,
        archetype: ArchetypeID,
        component: ComponentID,
        rows: Option<(u32, u32)>,
    ) -> Option<wgpu::BufferBinding<'_>> {
        let column = self.columns.get(&(archetype, component))?;
        let (first, count) = match rows {
            Some((first, count)) => (first as usize, Some(count as usize)),
            None => (0, None),
        };
        Some(wgpu::BufferBinding {
            buffer: &column.buffer,
            offset: (first * column.row_size) as u64,
            size: count.and_then(|count| wgpu::BufferSize::new(copy_size(count, column.row_size))),
        })
    }

    /// Records that a dispatch wrote a column of `rows` rows.
    pub(crate) fn set_written(
        &mut self,
        archetype: ArchetypeID,
        component: ComponentID,
        rows: usize,
    ) {
        if let Some(column) = self.columns.get_mut(&(archetype, component)) {
            column.device_rows = Some(rows);
            self.is_pending = true;
        }
    }

    /// Whether some column is newer on the device.
    pub(crate) fn is_pending(&self) -> bool {
        self.is_pending
    }

    /// Whether a column is newer on the device.
    pub(crate) fn is_column_pending(&self, archetype: ArchetypeID, component: ComponentID) -> bool {
        let column = self.columns.get(&(archetype, component));
        column.is_some_and(|column| column.device_rows.is_some())
    }

    /// Copies the columns that are newer on the device back to the CPU: those of
    /// the components in `components`, or all of them.
    ///
    /// On an error nothing is copied, and the columns stay newer on the device.
    pub(crate) fn sync(
        &mut self,
        runtime: &DeviceRuntime,
        archetypes: &[Archetype],
        components: Option<&Signature>,
    ) -> ECSResult<()> {
        let selected = |component| components.is_none_or(|signature| signature.has(component));
        let mut columns: Vec<HostColumn<'_>> = Vec::new();
        let mut sources = Vec::new();
        for (&(archetype, component), column) in &self.columns {
            let Some(rows) = column.device_rows.filter(|_| selected(component)) else {
                continue;
            };
            columns.push(HostColumn::lock(
                &archetypes[archetype as usize],
                component,
                rows,
            )?);
            sources.push(Source {
                buffer: &column.buffer,
                offset: 0,
                size: copy_size(rows, column.row_size),
            });
        }
        if sources.is_empty() {
            return Ok(());
        }
        let encoder = runtime
            .context
            .device
            .create_command_encoder(&Default::default());
        self.readback.read(runtime, encoder, &sources, |bytes| {
            copy_rows(&mut columns, bytes)
        })?;

        for (&(_, component), column) in &mut self.columns {
            if selected(component) {
                column.device_rows = None;
            }
        }
        self.is_pending = self
            .columns
            .values()
            .any(|column| column.device_rows.is_some());
        Ok(())
    }

    /// Gives up the columns that are newer on the device: the CPU's values count
    /// and are uploaded again.
    pub(crate) fn discard_pending(&mut self, dirty: &DirtyChunks) {
        for (&(archetype, component), column) in &mut self.columns {
            if column.device_rows.take().is_some() {
                dirty.mark_column(archetype, component);
            }
        }
        self.is_pending = false;
    }
}

/// Size of the buffer that replaces one of `old` bytes to hold `needed` bytes:
/// half as large again, as far as the device can bind it.
fn grown_size(old: u64, needed: u64, runtime: &DeviceRuntime) -> u64 {
    let max = runtime.max_storage_size() / COPY_UNIT * COPY_UNIT;
    needed.max((old + old / 2).next_multiple_of(COPY_UNIT).min(max))
}

/// Writes `bytes` followed by zeros up to a multiple of the copy unit.
fn write_padded(runtime: &DeviceRuntime, buffer: &wgpu::Buffer, offset: usize, bytes: &[u8]) {
    let queue = &runtime.context.queue;
    let whole = bytes.len() - bytes.len() % COPY_UNIT as usize;
    queue.write_buffer(buffer, offset as u64, &bytes[..whole]);
    let rest = &bytes[whole..];
    if !rest.is_empty() {
        let mut last = [0; COPY_UNIT as usize];
        last[..rest.len()].copy_from_slice(rest);
        queue.write_buffer(buffer, (offset + whole) as u64, &last);
    }
}

/// Row size of a component that may be used on the GPU.
fn gpu_row_size(registry: &ComponentRegistry, component_id: ComponentID) -> ECSResult<usize> {
    let description = registry
        .description_by_component_id(component_id)
        .ok_or(ExecutionError::MissingComponent { component_id })?;
    if !description.gpu_usage {
        return Err(ECSError::from(ExecutionError::GpuUnsupportedComponent {
            component_id,
            name: description.name,
        }));
    }
    Ok(description.size)
}

fn poisoned() -> ExecutionError {
    ExecutionError::LockPoisoned {
        what: "component column (GPU)",
    }
}

/// A column of the CPU, locked for writing.
struct HostColumn<'a> {
    guard: parking_lot::RwLockWriteGuard<'a, Box<dyn crate::engine::storage::TypeErasedAttribute>>,
    rows: usize,
}

impl<'a> HostColumn<'a> {
    /// # Errors
    /// [`ExecutionError::SchedulerInvariantViolation`] if the archetype does not
    /// have `rows` rows.
    fn lock(archetype: &'a Archetype, component: ComponentID, rows: usize) -> ECSResult<Self> {
        if archetype.length()? != rows {
            return Err(ExecutionError::SchedulerInvariantViolation.into());
        }
        let guard = archetype
            .component_locked(component)
            .ok_or(ExecutionError::MissingComponent {
                component_id: component,
            })?
            .write()
            .map_err(|_| poisoned())?;
        Ok(Self { guard, rows })
    }

    /// Appends the bytes of each chunk, together with those that replace them.
    fn append_chunks<'b>(
        &'b mut self,
        mut source: &'b [u8],
        out: &mut Vec<(&'b mut [u8], &'b [u8])>,
    ) -> ECSResult<()> {
        for chunk in 0..self.rows.div_ceil(CHUNK_CAP) {
            let valid = (self.rows - chunk * CHUNK_CAP).min(CHUNK_CAP);
            let (pointer, size) = self
                .guard
                .chunk_bytes_mut(chunk as ChunkID, valid)
                .ok_or(ExecutionError::InternalExecutionError)?;
            // SAFETY: the column is locked for writing and borrowed for `'b`, the
            // bytes are the initialised rows of one chunk, and no other slice
            // covers this chunk. Any bytes are valid values of a GPU component.
            let target = unsafe { std::slice::from_raw_parts_mut(pointer, size) };
            let (bytes, rest) = source
                .split_at_checked(size)
                .ok_or(ExecutionError::InternalExecutionError)?;
            out.push((target, bytes));
            source = rest;
        }
        Ok(())
    }
}

/// Copies the bytes of each column, in parallel over chunks if there are many.
fn copy_rows(columns: &mut [HostColumn<'_>], bytes: &[&[u8]]) -> ECSResult<()> {
    let mut chunks = Vec::new();
    let total: usize = bytes.iter().map(|source| source.len()).sum();
    for (column, &source) in columns.iter_mut().zip(bytes) {
        column.append_chunks(source, &mut chunks)?;
    }
    if total < PARALLEL_COPY_BYTES {
        chunks
            .into_iter()
            .for_each(|(target, source)| target.copy_from_slice(source));
    } else {
        chunks
            .into_par_iter()
            .for_each(|(target, source)| target.copy_from_slice(source));
    }
    Ok(())
}
