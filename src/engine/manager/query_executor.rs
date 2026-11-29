//! Query execution: column locking, block planning, and the parallel driver.
//!
//! # Plan
//!
//! A query's rows are cut into **blocks** that depend only on the data: the
//! matched archetypes are taken in ascending id order, each archetype's chunks
//! in storage order (or the activation order), and each chunk is split into
//! runs of [`REDUCTION_BLOCK_ROWS`] rows. Every block has a global ordinal in
//! that order. The thread count only decides how consecutive blocks are
//! grouped into tasks, so:
//!
//! - reductions keep one partial per block and combine them in ordinal order,
//!   making results bit-identical at any thread count;
//! - fallible iteration reports the error of the lowest failing ordinal;
//! - deferred commands and messages are ordered by the ordinal of the block
//!   that produced them.
//!
//! All matched archetypes are locked up front, in `(archetype id, component
//! id)` order, and their blocks run in one parallel scope, so many small
//! archetypes parallelise as well as one large one.
//!
//! # Column validation
//!
//! Before any slice is built, every locked column is checked against the
//! query's recorded element type and size. A descriptor that does not
//! describe the real column (forged, or from another world's registry) is
//! rejected with [`ExecutionError::QueryTypeMismatch`]; slices are always
//! sized from the column itself.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLockReadGuard};

use parking_lot::RwLockWriteGuard;

use smallvec::SmallVec;

use super::phase::BlockPhase;
use crate::engine::activation::{
    with_position, ActivationContext, ActivationOrder, ThreadPosition,
};
use crate::engine::archetype::Archetype;
use crate::engine::entity::Entity;
use crate::engine::error::{AccessKind, ECSError, ExecutionError};
use crate::engine::query::{BuiltQuery, QueryComponent};
use crate::engine::random::splitmix64;
use crate::engine::storage::TypeErasedAttribute;
use crate::engine::types::{ArchetypeID, ChunkID, ComponentID, CHUNK_CAP};

#[cfg(feature = "gpu")]
use crate::engine::dirty::{DirtyChunks, Entry};
#[cfg(feature = "gpu")]
use std::sync::Arc;

/// Rows per block of the execution plan.
///
/// This constant is part of the numerical contract: a reduction combines one
/// partial per block in block order, so changing it changes the low bits of
/// floating-point reductions. It does not depend on the thread count.
pub(crate) const REDUCTION_BLOCK_ROWS: usize = 2048;

/// Smallest number of rows a parallel task is given. A tuning knob only:
/// it changes how blocks are grouped into tasks, never results.
pub(crate) const MIN_ROWS_PER_RANGE: usize = 2048;

const _: () = assert!(CHUNK_CAP.is_multiple_of(REDUCTION_BLOCK_ROWS));

/// Execution context of one query call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QueryContext {
    pub(crate) activation: ActivationContext,
    /// Position the query was issued at.
    pub(crate) position: ThreadPosition,
    /// Address of the world, identifying whose read phase the blocks run in.
    pub(crate) world: usize,
}

impl QueryContext {
    /// Whether the query runs on the calling thread alone. A query nested two
    /// levels deep shares its block's position, so its program order is the
    /// only order its commands have.
    fn is_inline(&self) -> bool {
        self.position.key.in_nested_block()
    }

    /// Position of the block with `ordinal`.
    #[inline]
    fn block_position(&self, ordinal: usize) -> ThreadPosition {
        if self.is_inline() {
            return self.position;
        }
        ThreadPosition {
            key: self.position.key.block(ordinal),
            ..self.position
        }
    }
}

type ReadGuard<'a> = parking_lot::RwLockReadGuard<'a, Box<dyn TypeErasedAttribute>>;
type WriteGuard<'a> = RwLockWriteGuard<'a, Box<dyn TypeErasedAttribute>>;
type MetaGuard<'a> = RwLockReadGuard<'a, crate::engine::archetype::ArchetypeMeta>;

/// Column guards of every matched archetype; dropped after the scope ends.
#[derive(Default)]
struct Guards<'a> {
    _reads: Vec<ReadGuard<'a>>,
    _writes: Vec<WriteGuard<'a>>,
    _meta: Vec<MetaGuard<'a>>,
}

/// Raw pointers to one locked archetype's columns.
struct View {
    archetype_id: ArchetypeID,
    chunk_lens: SmallVec<[usize; 8]>,
    /// `reads[chunk * n_reads + i]` = base of read column `i` in `chunk`.
    reads: Vec<*const u8>,
    writes: Vec<*mut u8>,
    /// Entity positions of each chunk (entity-aware queries only).
    entities: Vec<*const Entity>,
    /// Row visit order of each chunk under `ShuffleFull`.
    permutations: Vec<Vec<u32>>,
    #[cfg(feature = "gpu")]
    dirty: Vec<Arc<Entry>>,
}

/// One block of the plan: rows `lo..hi` of `chunk` in `view` (positions in
/// the chunk's permutation under `ShuffleFull`).
#[derive(Clone, Copy)]
struct Block {
    view: u32,
    chunk: u32,
    lo: u32,
    hi: u32,
}

/// A locked, planned query ready to run.
pub(crate) struct Plan<'a> {
    _guards: Guards<'a>,
    views: Vec<View>,
    blocks: Vec<Block>,
    n_reads: usize,
    n_writes: usize,
    read_sizes: SmallVec<[usize; 8]>,
    write_sizes: SmallVec<[usize; 8]>,
    shuffled_rows: bool,
    ctx: QueryContext,
}

// SAFETY: the raw pointers address column storage kept alive and locked by
// `_guards` for the plan's lifetime. Parallel tasks receive disjoint blocks,
// and within a chunk blocks cover disjoint rows, so no two tasks ever build
// overlapping mutable views.
unsafe impl Send for Plan<'_> {}
unsafe impl Sync for Plan<'_> {}

/// The rows of one block, as handed to a visitor.
pub(crate) enum BlockRows<'s, 'd> {
    /// A contiguous row range, as slices of exactly that range.
    Contiguous {
        reads: &'s [&'d [u8]],
        writes: &'s mut [&'d mut [u8]],
        entities: &'d [Entity],
    },
    /// Rows of one chunk visited in permutation order. Pointers are chunk
    /// bases; `rows` are row indices into the chunk.
    Permuted {
        rows: &'s [u32],
        reads: &'s [*const u8],
        writes: &'s [*mut u8],
        read_sizes: &'s [usize],
        write_sizes: &'s [usize],
        entities: &'d [Entity],
    },
}

impl BlockRows<'_, '_> {
    /// Calls `f` once per row with one-row slices.
    pub(crate) fn for_each_row(
        self,
        mut f: impl FnMut(&[Entity], &[&[u8]], &mut [&mut [u8]]) -> Result<(), ECSError>,
    ) -> Result<(), ECSError> {
        match self {
            BlockRows::Contiguous {
                reads,
                writes,
                entities,
            } => f(entities, reads, writes),
            BlockRows::Permuted {
                rows,
                reads,
                writes,
                read_sizes,
                write_sizes,
                entities,
            } => {
                let mut r: SmallVec<[&[u8]; 8]> = SmallVec::new();
                let mut w: SmallVec<[&mut [u8]; 8]> = SmallVec::new();
                for &row in rows {
                    let row = row as usize;
                    r.clear();
                    w.clear();
                    // SAFETY: `row` is an initialised row of the locked chunk;
                    // each row belongs to exactly one block of one task.
                    unsafe {
                        for (&p, &size) in reads.iter().zip(read_sizes) {
                            r.push(std::slice::from_raw_parts(p.add(row * size), size));
                        }
                        for (&p, &size) in writes.iter().zip(write_sizes) {
                            w.push(std::slice::from_raw_parts_mut(p.add(row * size), size));
                        }
                    }
                    let entity = entities.get(row).map(std::slice::from_ref).unwrap_or(&[]);
                    f(entity, &r, &mut w)?;
                }
                Ok(())
            }
        }
    }
}

fn mismatch(
    component: &QueryComponent,
    access: AccessKind,
    index: usize,
    column: &dyn TypeErasedAttribute,
) -> ExecutionError {
    ExecutionError::from(crate::engine::error::QueryTypeMismatchError {
        method: "query column",
        access,
        index,
        component_id: component.component_id(),
        expected: component.type_name(),
        actual: column.element_type_name(),
    })
}

/// Locks and plans a query over `matches` (ascending archetype ids).
pub(crate) fn plan<'a>(
    archetypes: &'a [Archetype],
    matches: &[ArchetypeID],
    query: &BuiltQuery,
    ctx: QueryContext,
    with_entities: bool,
    #[cfg(feature = "gpu")] dirty_chunks: Option<&DirtyChunks>,
) -> Result<Plan<'a>, ExecutionError> {
    let n_reads = query.reads().len();
    let n_writes = query.writes().len();
    let lock_order = query.access_order();

    let mut guards = Guards::default();
    let mut views = Vec::new();
    // Every column is checked against these sizes below.
    let read_sizes: SmallVec<[usize; 8]> = query.reads().iter().map(QueryComponent::size).collect();
    let write_sizes: SmallVec<[usize; 8]> =
        query.writes().iter().map(QueryComponent::size).collect();
    let poisoned = |what| ExecutionError::LockPoisoned { what };

    for &archetype_id in matches {
        let archetype = &archetypes[archetype_id as usize];
        let chunk_lens = archetype
            .chunk_lens()
            .map_err(|_| ExecutionError::InternalExecutionError)?;
        if chunk_lens.is_empty() {
            continue;
        }

        let mut read_locked: SmallVec<[(ComponentID, ReadGuard<'a>); 8]> = SmallVec::new();
        let mut write_locked: SmallVec<[(ComponentID, WriteGuard<'a>); 8]> = SmallVec::new();
        for &(cid, is_write) in lock_order {
            let locked = archetype
                .component_locked(cid)
                .ok_or(ExecutionError::MissingComponent { component_id: cid })?;
            if is_write {
                let guard = locked
                    .write()
                    .map_err(|_| poisoned("component column (write)"))?;
                write_locked.push((cid, guard));
            } else {
                let guard = locked
                    .read()
                    .map_err(|_| poisoned("component column (read)"))?;
                read_locked.push((cid, guard));
            }
        }

        // Resolve declaration order and validate every column against the
        // query's recorded element type and size.
        let mut read_cols: SmallVec<[usize; 8]> = SmallVec::new();
        for (i, component) in query.reads().iter().enumerate() {
            let k = read_locked
                .iter()
                .position(|(cid, _)| *cid == component.component_id())
                .ok_or(ExecutionError::InternalExecutionError)?;
            let column: &dyn TypeErasedAttribute = read_locked[k].1.as_ref();
            if column.element_type_id() != component.type_id()
                || column.element_size() != component.size()
            {
                return Err(mismatch(component, AccessKind::Read, i, column));
            }
            read_cols.push(k);
        }
        let mut write_cols: SmallVec<[usize; 8]> = SmallVec::new();
        for (i, component) in query.writes().iter().enumerate() {
            let k = write_locked
                .iter()
                .position(|(cid, _)| *cid == component.component_id())
                .ok_or(ExecutionError::InternalExecutionError)?;
            let column: &dyn TypeErasedAttribute = write_locked[k].1.as_ref();
            if column.element_type_id() != component.type_id()
                || column.element_size() != component.size()
            {
                return Err(mismatch(component, AccessKind::Write, i, column));
            }
            write_cols.push(k);
        }

        let chunks = chunk_lens.len();
        let mut read_ptrs = Vec::with_capacity(chunks * n_reads);
        let mut write_ptrs = Vec::with_capacity(chunks * n_writes);
        for (chunk, &len) in chunk_lens.iter().enumerate() {
            for &k in &read_cols {
                let column = &read_locked[k].1;
                let (ptr, bytes) = column
                    .chunk_bytes(chunk as ChunkID, len)
                    .ok_or(ExecutionError::InternalExecutionError)?;
                if bytes != len * column.element_size() {
                    return Err(ExecutionError::InternalExecutionError);
                }
                read_ptrs.push(ptr);
            }
            for &k in &write_cols {
                let column = &mut write_locked[k].1;
                let size = column.element_size();
                let (ptr, bytes) = column
                    .chunk_bytes_mut(chunk as ChunkID, len)
                    .ok_or(ExecutionError::InternalExecutionError)?;
                if bytes != len * size {
                    return Err(ExecutionError::InternalExecutionError);
                }
                write_ptrs.push(ptr);
            }
        }

        let mut entity_ptrs = Vec::new();
        if with_entities {
            let meta = archetype
                .meta_view()
                .map_err(|_| ExecutionError::InternalExecutionError)?;
            for (chunk, &len) in chunk_lens.iter().enumerate() {
                let positions = meta
                    .entity_positions
                    .get(chunk)
                    .filter(|p| p.len() >= len)
                    .ok_or(ExecutionError::InternalExecutionError)?;
                debug_assert!(positions[..len].iter().all(|e| *e != Entity::PLACEHOLDER));
                entity_ptrs.push(positions.as_ptr());
            }
            guards._meta.push(meta);
        }

        #[cfg(feature = "gpu")]
        let dirty = dirty_chunks
            .map(|dirty_chunks| {
                query
                    .write_ids()
                    .iter()
                    .map(|&cid| dirty_chunks.resolve_entry(archetype_id, cid, chunks))
                    .collect()
            })
            .unwrap_or_default();

        guards
            ._reads
            .extend(read_locked.into_iter().map(|(_, g)| g));
        guards
            ._writes
            .extend(write_locked.into_iter().map(|(_, g)| g));
        views.push(View {
            archetype_id,
            chunk_lens,
            reads: read_ptrs,
            writes: write_ptrs,
            entities: entity_ptrs,
            permutations: Vec::new(),
            #[cfg(feature = "gpu")]
            dirty,
        });
    }

    let shuffled_rows = ctx.activation.order == ActivationOrder::ShuffleFull;
    if shuffled_rows {
        build_permutations(&mut views, ctx.activation);
    }
    let blocks = plan_blocks(&views, ctx.activation);
    Ok(Plan {
        _guards: guards,
        views,
        blocks,
        n_reads,
        n_writes,
        read_sizes,
        write_sizes,
        shuffled_rows,
        ctx,
    })
}

/// Builds each chunk's row permutation once, in parallel across chunks.
fn build_permutations(views: &mut [View], activation: ActivationContext) {
    use rayon::prelude::*;
    for view in views.iter_mut() {
        let archetype_id = view.archetype_id;
        view.permutations = view
            .chunk_lens
            .par_iter()
            .enumerate()
            .map(|(chunk, &len)| {
                let mut rows: Vec<u32> = (0..len as u32).collect();
                shuffle(
                    &mut rows,
                    activation_seed(activation, archetype_id, chunk as u64),
                );
                rows
            })
            .collect();
    }
}

/// Cuts every chunk into blocks of [`REDUCTION_BLOCK_ROWS`] rows, in plan
/// order. Depends only on the data and the activation context.
fn plan_blocks(views: &[View], activation: ActivationContext) -> Vec<Block> {
    let mut blocks = Vec::new();
    for (v, view) in views.iter().enumerate() {
        let mut chunks: SmallVec<[u32; 8]> = (0..view.chunk_lens.len() as u32).collect();
        if activation.order == ActivationOrder::ShuffleChunks {
            shuffle(
                &mut chunks,
                activation_seed(activation, view.archetype_id, u64::MAX),
            );
        }
        for chunk in chunks {
            let len = view.chunk_lens[chunk as usize];
            let mut lo = 0;
            while lo < len {
                let hi = (lo + REDUCTION_BLOCK_ROWS).min(len);
                blocks.push(Block {
                    view: v as u32,
                    chunk,
                    lo: lo as u32,
                    hi: hi as u32,
                });
                lo = hi;
            }
        }
    }
    blocks
}

/// Groups consecutive blocks into about `2 * threads` tasks of at least
/// [`MIN_ROWS_PER_RANGE`] rows.
fn pack(blocks: &[Block], threads: usize) -> SmallVec<[std::ops::Range<usize>; 64]> {
    let total: usize = blocks.iter().map(|b| (b.hi - b.lo) as usize).sum();
    let target = (total / threads.saturating_mul(2).max(1)).max(MIN_ROWS_PER_RANGE);
    let mut tasks = SmallVec::new();
    let mut start = 0;
    let mut rows = 0;
    for (i, block) in blocks.iter().enumerate() {
        rows += (block.hi - block.lo) as usize;
        if rows >= target {
            tasks.push(start..i + 1);
            start = i + 1;
            rows = 0;
        }
    }
    if start < blocks.len() {
        tasks.push(start..blocks.len());
    }
    tasks
}

/// Shuffle seed for one (archetype, chunk) under `activation`, mixing every
/// input through its own splitmix round so no two inputs share bits.
fn activation_seed(activation: ActivationContext, archetype_id: ArchetypeID, salt: u64) -> u64 {
    let mut s = splitmix64(activation.seed);
    s = splitmix64(s ^ activation.tick);
    s = splitmix64(s ^ activation.system_id as u64);
    s = splitmix64(s ^ archetype_id as u64);
    splitmix64(s ^ salt)
}

/// Fisher-Yates shuffle driven by a splitmix64 stream.
fn shuffle<T>(values: &mut [T], seed: u64) {
    let mut state = seed;
    for i in (1..values.len()).rev() {
        state = splitmix64(state);
        let j = ((state as u128 * (i as u128 + 1)) >> 64) as usize;
        values.swap(i, j);
    }
}

impl Plan<'_> {
    /// Groups the blocks into tasks for the current pool.
    fn tasks(&self) -> SmallVec<[std::ops::Range<usize>; 64]> {
        if self.ctx.is_inline() {
            return std::iter::once(0..self.blocks.len()).collect();
        }
        pack(&self.blocks, rayon::current_num_threads().max(1))
    }

    /// Runs `visit` over block `index`, with that block's position installed.
    #[inline]
    fn run_block<R>(&self, index: usize, visit: impl FnOnce(usize, BlockRows<'_, '_>) -> R) -> R {
        let block = self.blocks[index];
        let view = &self.views[block.view as usize];
        let chunk = block.chunk as usize;
        let (lo, hi) = (block.lo as usize, block.hi as usize);
        #[cfg(feature = "gpu")]
        for entry in &view.dirty {
            entry.mark_dirty(chunk);
        }
        let chunk_entities: &[Entity] = match view.entities.get(chunk) {
            // SAFETY: the metadata read guard in `_guards` keeps the
            // positions alive; the chunk holds `chunk_lens[chunk]` entities.
            Some(&p) => unsafe { std::slice::from_raw_parts(p, view.chunk_lens[chunk]) },
            None => &[],
        };
        let read_base = &view.reads[chunk * self.n_reads..(chunk + 1) * self.n_reads];
        let write_base = &view.writes[chunk * self.n_writes..(chunk + 1) * self.n_writes];
        let _phase = BlockPhase::enter(self.ctx.world);
        with_position(self.ctx.block_position(index), || {
            if self.shuffled_rows {
                return visit(
                    index,
                    BlockRows::Permuted {
                        rows: &view.permutations[chunk][lo..hi],
                        reads: read_base,
                        writes: write_base,
                        read_sizes: &self.read_sizes,
                        write_sizes: &self.write_sizes,
                        entities: chunk_entities,
                    },
                );
            }
            let mut reads: SmallVec<[&[u8]; 8]> = SmallVec::new();
            let mut writes: SmallVec<[&mut [u8]; 8]> = SmallVec::new();
            // SAFETY: rows `lo..hi` are initialised rows of the locked chunk
            // and belong to this block only.
            unsafe {
                for (&p, &size) in read_base.iter().zip(&self.read_sizes) {
                    reads.push(std::slice::from_raw_parts(
                        p.add(lo * size),
                        (hi - lo) * size,
                    ));
                }
                for (&p, &size) in write_base.iter().zip(&self.write_sizes) {
                    writes.push(std::slice::from_raw_parts_mut(
                        p.add(lo * size),
                        (hi - lo) * size,
                    ));
                }
            }
            let entities = chunk_entities.get(lo..hi).unwrap_or(&[]);
            visit(
                index,
                BlockRows::Contiguous {
                    reads: &reads,
                    writes: &mut writes,
                    entities,
                },
            )
        })
    }

    /// Runs `visit` over every block. On failure returns the error of the
    /// lowest failing ordinal; blocks after it may or may not have run, and
    /// blocks that ran keep their writes.
    pub(crate) fn drive(
        &self,
        visit: impl Fn(usize, BlockRows<'_, '_>) -> Result<(), ECSError> + Sync,
    ) -> Result<(), ECSError> {
        let tasks = self.tasks();
        let lowest_failure = AtomicUsize::new(usize::MAX);
        let latched: Mutex<Option<(usize, ECSError)>> = Mutex::new(None);
        let run_task = |range: std::ops::Range<usize>| {
            for index in range {
                if lowest_failure.load(Ordering::Acquire) < index {
                    return;
                }
                if let Err(error) = self.run_block(index, &visit) {
                    lowest_failure.fetch_min(index, Ordering::AcqRel);
                    let mut slot = latched.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.as_ref().is_none_or(|(at, _)| index < *at) {
                        *slot = Some((index, error));
                    }
                    return;
                }
            }
        };
        if tasks.len() <= 1 {
            if let Some(range) = tasks.into_iter().next() {
                run_task(range);
            }
        } else {
            rayon::scope(|scope| {
                for range in tasks {
                    let run_task = &run_task;
                    scope.spawn(move |_| run_task(range));
                }
            });
        }
        match latched.into_inner().unwrap_or_else(|p| p.into_inner()) {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }

    /// Folds every block into its own partial, in parallel, and combines the
    /// partials in block order.
    pub(crate) fn reduce<R: Send>(
        &self,
        init: impl Fn() -> R + Sync,
        fold: impl Fn(&mut R, &[&[u8]], usize) + Sync,
        combine: impl Fn(&mut R, R),
    ) -> R {
        let tasks = self.tasks();
        let mut partials: Vec<Option<R>> = (0..self.blocks.len()).map(|_| None).collect();
        let fold_block = |index: usize, slot: &mut Option<R>| {
            let mut acc = init();
            self.run_block(index, |_, rows| {
                if let BlockRows::Contiguous { reads, .. } = rows {
                    let len = self.blocks[index].hi - self.blocks[index].lo;
                    fold(&mut acc, reads, len as usize);
                }
            });
            *slot = Some(acc);
        };
        if tasks.len() <= 1 {
            for (index, slot) in partials.iter_mut().enumerate() {
                fold_block(index, slot);
            }
        } else {
            let mut rest: &mut [Option<R>] = &mut partials;
            let mut pieces = Vec::with_capacity(tasks.len());
            for range in tasks {
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(range.len());
                pieces.push((range.start, head));
                rest = tail;
            }
            rayon::scope(|scope| {
                for (start, piece) in pieces {
                    let fold_block = &fold_block;
                    scope.spawn(move |_| {
                        for (offset, slot) in piece.iter_mut().enumerate() {
                            fold_block(start + offset, slot);
                        }
                    });
                }
            });
        }
        let mut out = init();
        for partial in partials.into_iter().flatten() {
            combine(&mut out, partial);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(lens: &[usize]) -> View {
        View {
            archetype_id: 0,
            chunk_lens: lens.iter().copied().collect(),
            reads: Vec::new(),
            writes: Vec::new(),
            entities: Vec::new(),
            permutations: Vec::new(),
            #[cfg(feature = "gpu")]
            dirty: Vec::new(),
        }
    }

    #[test]
    fn blocks_depend_only_on_the_data() {
        let views = [view(&[CHUNK_CAP, 5000]), view(&[10])];
        let blocks = plan_blocks(&views, ActivationContext::default());
        assert_eq!(blocks.len(), CHUNK_CAP / REDUCTION_BLOCK_ROWS + 3 + 1);
        let rows: usize = blocks.iter().map(|b| (b.hi - b.lo) as usize).sum();
        assert_eq!(rows, CHUNK_CAP + 5010);
        for threads in [1, 2, 3, 8, 64] {
            let tasks = pack(&blocks, threads);
            let covered: Vec<usize> = tasks.iter().flat_map(|r| r.clone()).collect();
            assert_eq!(covered, (0..blocks.len()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn seeds_do_not_collide_across_archetype_and_chunk() {
        let activation = ActivationContext::default();
        assert_ne!(
            activation_seed(activation, 1, 0),
            activation_seed(activation, 0, 65_536)
        );
        let later = ActivationContext {
            tick: 1,
            ..activation
        };
        assert_ne!(
            activation_seed(activation, 0, 0),
            activation_seed(later, 0, 0)
        );
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let mut values: Vec<u32> = (0..1000).collect();
        shuffle(&mut values, 42);
        let mut sorted = values.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..1000).collect::<Vec<_>>());
        assert_ne!(values, sorted);
    }
}
