//! Continuous 2-D agent space backed by a uniform cell grid.

use std::any::Any;
use std::cmp::Ordering;

use crate::engine::boundary::{BoundaryContext, BoundaryResource};
use crate::engine::entity::Entity;
use crate::engine::error::ECSResult;
use crate::engine::types::ChannelID;
use crate::engine::worker_stage::WorkerStage;

use super::geometry::GridGeometry;
use super::index::{CellIndex, CellItem};

/// One indexed agent: entity plus its normalised position.
type Item = (Entity, f32, f32);

impl CellItem for Item {
    const EMPTY: Self = (Entity::PLACEHOLDER, 0.0, 0.0);

    fn key(&self) -> (u64, u64) {
        let position = u64::from(self.1.to_bits()) << 32 | u64::from(self.2.to_bits());
        (self.0.to_raw(), position)
    }
}

/// Per-tick spatial index over agents at continuous 2-D positions.
///
/// Register it on a model with `ModelBuilder::register_continuous_space`, or on
/// a world with
/// [`ECSManager::register_boundary`](crate::ECSManager::register_boundary), and
/// stage positions from a system with [`stage`](Self::stage).
///
/// Queries observe the snapshot built at the boundary after the staging system;
/// see the [module docs](super) for the data flow and
/// [`GridGeometry`] for positions outside the space. An agent staged twice is
/// in the snapshot twice, and every query counts both entries.
pub struct ContinuousSpace2D {
    geometry: GridGeometry,
    channels: [ChannelID; 1],
    stage: WorkerStage<Item>,
    index: CellIndex<Item>,
}

impl ContinuousSpace2D {
    /// Creates a space that is built when `channel` is finalised.
    pub fn new(geometry: GridGeometry, channel: ChannelID) -> Self {
        Self {
            geometry,
            channels: [channel],
            stage: WorkerStage::new(),
            index: CellIndex::new(),
        }
    }

    /// Has no effect: the index always has the same order at any thread count.
    #[must_use]
    #[deprecated(since = "0.7.0", note = "the index is always deterministic")]
    pub fn with_determinism(self, _deterministic: bool) -> Self {
        self
    }

    /// The channel whose finalisation builds the index. Systems that stage
    /// positions produce it; systems that query the space consume it.
    #[inline]
    pub fn channel(&self) -> ChannelID {
        self.channels[0]
    }

    /// The space's geometry.
    #[inline]
    pub fn geometry(&self) -> &GridGeometry {
        &self.geometry
    }

    /// Stages one agent's position for the next index build. A NaN coordinate
    /// is a defect of the model: it is indexed as 0, and is an assertion failure
    /// in debug builds.
    #[inline]
    pub fn stage(&self, entity: Entity, x: f32, y: f32) {
        debug_assert!(!x.is_nan() && !y.is_nan(), "{entity:?} is at ({x}, {y})");
        self.stage.push((entity, x, y));
    }

    /// Number of entries in the current snapshot.
    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// `true` if the current snapshot is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Agents in one cell of the current snapshot, by entity id.
    pub fn cell_items(&self, col: u32, row: u32) -> &[Item] {
        match self.geometry.find_cell(col, row) {
            Some((col, row)) => self.index.cell(self.geometry.cell_index(col, row)),
            None => &[],
        }
    }

    /// Iterates agents within `radius` of `(x, y)` (exact distance, the shortest
    /// way around on a torus), yielding `(entity, (x, y))` cell by cell and by
    /// entity id within a cell. Empty for a negative or NaN radius.
    pub fn neighbors_within(
        &self,
        x: f32,
        y: f32,
        radius: f32,
    ) -> impl Iterator<Item = (Entity, (f32, f32))> + '_ {
        let (qx, qy) = self.geometry.query_point(x, y);
        let radius2 = radius * radius;
        self.geometry
            .candidate_rects(qx, qy, radius)
            .into_iter()
            .flat_map(move |(col_lo, col_hi, row_lo, row_hi)| {
                (row_lo..=row_hi).flat_map(move |row| (col_lo..=col_hi).map(move |col| (col, row)))
            })
            .flat_map(move |(col, row)| self.index.cell(self.geometry.cell_index(col, row)))
            .filter(move |&&(_, ax, ay)| self.geometry.distance2(qx, qy, ax, ay) <= radius2)
            .map(|&(entity, ax, ay)| (entity, (ax, ay)))
    }

    /// Collects the `k` nearest entries to `(x, y)` into `out` as
    /// `(entity, squared_distance)`, nearest first (ties by entity id). `out` is
    /// cleared first; a reused buffer makes repeated queries allocation-free.
    ///
    /// Cells are visited in rings around the query's cell, each cell once, until
    /// `k` entries are held and the next ring cannot hold a nearer one.
    pub fn nearest_k(&self, x: f32, y: f32, k: usize, out: &mut Vec<(Entity, f32)>) {
        out.clear();
        let wanted = k.min(self.len());
        if wanted == 0 {
            return;
        }
        let (qx, qy) = self.geometry.query_point(x, y);
        let (col, row) = self.geometry.cell_of(qx, qy);
        let (cols, rows) = self.geometry.around(col, row);
        let last_ring = cols.max_distance().max(rows.max_distance());

        for ring in 0..=last_ring {
            if out.len() == wanted {
                let reach = self.geometry.ring_distance(ring);
                if reach * reach > out[wanted - 1].1 {
                    break;
                }
            }
            let mut visit = |dc: i64, dr: i64| {
                let cell = self.geometry.cell_index(cols.cell(dc), rows.cell(dr));
                let items = self.index.cell(cell).iter();
                out.extend(
                    items
                        .map(|&(entity, ax, ay)| (entity, self.geometry.distance2(qx, qy, ax, ay))),
                );
            };
            // The rows of the ring, and then its columns without the corners.
            for dr in rows.at(ring) {
                cols.within(ring).for_each(|dc| visit(dc, dr));
            }
            for dc in cols.at(ring) {
                rows.within(ring - 1).for_each(|dr| visit(dc, dr));
            }
            if out.len() > wanted {
                out.select_nth_unstable_by(wanted - 1, nearer);
                out.truncate(wanted);
            } else if out.len() == wanted {
                // The farthest entry is expected at the end.
                out.sort_unstable_by(nearer);
            }
        }
        out.sort_unstable_by(nearer);
    }
}

/// Order of `nearest_k`: by distance, then by entity id.
fn nearer(a: &(Entity, f32), b: &(Entity, f32)) -> Ordering {
    a.1.total_cmp(&b.1)
        .then_with(|| a.0.to_raw().cmp(&b.0.to_raw()))
}

impl BoundaryResource for ContinuousSpace2D {
    fn name(&self) -> &str {
        "ContinuousSpace2D"
    }

    fn channels(&self) -> &[ChannelID] {
        &self.channels
    }

    fn begin_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        // Positions staged by a tick that failed before its boundary are
        // dropped. The snapshot stays until the next build.
        self.stage.clear();
        Ok(())
    }

    fn finalise(
        &mut self,
        _ctx: &mut BoundaryContext<'_>,
        channels: &[ChannelID],
    ) -> ECSResult<()> {
        if channels.contains(&self.channels[0]) {
            let geometry = self.geometry;
            self.index
                .rebuild(geometry.total_cells(), &mut self.stage, |(entity, x, y)| {
                    let (x, y) = geometry.normalise(x, y);
                    let (col, row) = geometry.cell_of(x, y);
                    (geometry.cell_index(col, row), (entity, x, y))
                });
        }
        Ok(())
    }

    fn end_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
