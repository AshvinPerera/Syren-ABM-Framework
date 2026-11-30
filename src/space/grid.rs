//! Discrete cell-grid agent space with occupancy queries and deterministic
//! parallel movement claims.

use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::engine::boundary::{BoundaryContext, BoundaryResource};
use crate::engine::entity::Entity;
use crate::engine::error::ECSResult;
use crate::engine::types::ChannelID;
use crate::engine::worker_stage::WorkerStage;

use super::geometry::GridGeometry;
use super::index::{CellIndex, CellItem};

impl CellItem for Entity {
    const EMPTY: Self = Entity::PLACEHOLDER;

    fn key(&self) -> (u64, u64) {
        (self.to_raw(), 0)
    }
}

/// Per-tick occupancy index over agents on discrete grid cells.
///
/// Register it with `ModelBuilder::register_grid_space`, or on a world with
/// [`ECSManager::register_boundary`](crate::ECSManager::register_boundary).
/// Snapshots work as for [`ContinuousSpace2D`](super::ContinuousSpace2D): queries
/// observe the occupancy as of the staging system. See [`GridGeometry`] for
/// cells outside the grid. An agent staged twice occupies a cell twice.
///
/// The embedded [`GridClaims`] support parallel movement: agents bid for cells,
/// and the lowest entity id wins each cell.
pub struct GridSpace2D {
    geometry: GridGeometry,
    /// The index and the claims.
    channels: [ChannelID; 2],
    stage: WorkerStage<(Entity, u32, u32)>,
    index: CellIndex<Entity>,
    claims: GridClaims,
}

impl GridSpace2D {
    /// Creates a grid space that is built when `channel` is finalised.
    /// `claims_channel` orders bidding systems before resolving systems; see
    /// [`GridClaims`].
    pub fn new(geometry: GridGeometry, channel: ChannelID, claims_channel: ChannelID) -> Self {
        Self {
            geometry,
            channels: [channel, claims_channel],
            stage: WorkerStage::new(),
            index: CellIndex::new(),
            claims: GridClaims::new(geometry),
        }
    }

    /// Has no effect: the index always has the same order at any thread count.
    #[must_use]
    #[deprecated(since = "0.7.0", note = "the index is always deterministic")]
    pub fn with_determinism(self, _deterministic: bool) -> Self {
        self
    }

    /// The channel whose finalisation builds the index. Systems that stage
    /// cells produce it; systems that query the space consume it.
    #[inline]
    pub fn channel(&self) -> ChannelID {
        self.channels[0]
    }

    /// The channel that systems produce to bid and consume to read the winners.
    #[inline]
    pub fn claims_channel(&self) -> ChannelID {
        self.channels[1]
    }

    /// The space's geometry.
    #[inline]
    pub fn geometry(&self) -> &GridGeometry {
        &self.geometry
    }

    /// Stages one agent's cell for the next index build.
    #[inline]
    pub fn stage(&self, entity: Entity, col: u32, row: u32) {
        self.stage.push((entity, col, row));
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

    /// Agents in a cell, by entity id.
    pub fn occupants(&self, col: u32, row: u32) -> &[Entity] {
        match self.geometry.find_cell(col, row) {
            Some((col, row)) => self.index.cell(self.geometry.cell_index(col, row)),
            None => &[],
        }
    }

    /// Number of agents in a cell.
    #[inline]
    pub fn count(&self, col: u32, row: u32) -> usize {
        self.occupants(col, row).len()
    }

    /// `true` if no agent is in the cell.
    #[inline]
    pub fn is_cell_empty(&self, col: u32, row: u32) -> bool {
        self.count(col, row) == 0
    }

    /// Iterates the cells at a Chebyshev distance of at most `radius` from
    /// `(col, row)`, without the centre, each cell once. Empty for a centre
    /// outside a plane.
    pub fn moore_neighborhood(
        &self,
        col: u32,
        row: u32,
        radius: u32,
    ) -> impl Iterator<Item = (u32, u32)> + '_ {
        neighbourhood(self.geometry, col, row, radius, |_, _| true)
    }

    /// Iterates the cells at a Manhattan distance of at most `radius` from
    /// `(col, row)`, without the centre, each cell once. Empty for a centre
    /// outside a plane.
    pub fn von_neumann_neighborhood(
        &self,
        col: u32,
        row: u32,
        radius: u32,
    ) -> impl Iterator<Item = (u32, u32)> + '_ {
        neighbourhood(self.geometry, col, row, radius, move |dc, dr| {
            dc.abs() + dr.abs() <= i64::from(radius)
        })
    }

    /// The claims of the current tick.
    #[inline]
    pub fn claims(&self) -> &GridClaims {
        &self.claims
    }
}

/// Cells within `radius` on both axes whose offset satisfies `inside`.
fn neighbourhood(
    geometry: GridGeometry,
    col: u32,
    row: u32,
    radius: u32,
    inside: impl Fn(i64, i64) -> bool + Copy,
) -> impl Iterator<Item = (u32, u32)> {
    let radius = i64::from(radius);
    let centre = geometry.find_cell(col, row);
    centre.into_iter().flat_map(move |(col, row)| {
        let (cols, rows) = geometry.around(col, row);
        rows.within(radius).flat_map(move |dr| {
            cols.within(radius)
                .filter(move |&dc| (dc, dr) != (0, 0) && inside(dc, dr))
                .map(move |dc| (cols.cell(dc), rows.cell(dr)))
        })
    })
}

impl BoundaryResource for GridSpace2D {
    fn name(&self) -> &str {
        "GridSpace2D"
    }

    fn channels(&self) -> &[ChannelID] {
        &self.channels
    }

    fn begin_tick(&mut self, _ctx: &mut BoundaryContext<'_>) -> ECSResult<()> {
        self.stage.clear();
        self.claims.clear();
        Ok(())
    }

    fn finalise(
        &mut self,
        _ctx: &mut BoundaryContext<'_>,
        channels: &[ChannelID],
    ) -> ECSResult<()> {
        if channels.contains(&self.channels[0]) {
            let geometry = self.geometry;
            self.index.rebuild(
                geometry.total_cells(),
                &mut self.stage,
                |(entity, col, row)| {
                    let (col, row) = geometry.staged_cell(col, row);
                    (geometry.cell_index(col, row), entity)
                },
            );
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

/// Deterministic resolution of movement conflicts: agents bid for cells, and
/// the lowest entity id wins each cell.
///
/// - A bidding system declares `produces` on the claims channel and calls
///   [`bid`](Self::bid), also from a parallel query.
/// - A resolving system declares `consumes` on the claims channel and calls
///   [`won`](Self::won) or [`winner`](Self::winner). The scheduler runs it in a
///   later stage than every bidding system.
///
/// The winner does not depend on the order of the bids. Claims embedded in a
/// [`GridSpace2D`] are cleared at the start of every tick.
pub struct GridClaims {
    geometry: GridGeometry,
    /// One slot per cell with the lowest bidding entity's raw id, or the
    /// all-ones placeholder.
    cells: Vec<AtomicU64>,
    /// Cells that received a bid.
    claimed: WorkerStage<u32>,
    /// Reused by [`clear`](Self::clear).
    cleared: Vec<u32>,
}

impl GridClaims {
    /// Creates claims on the cells of `geometry`.
    pub fn new(geometry: GridGeometry) -> Self {
        let unclaimed = || AtomicU64::new(Entity::PLACEHOLDER.to_raw());
        Self {
            geometry,
            cells: std::iter::repeat_with(unclaimed)
                .take(geometry.total_cells())
                .collect(),
            claimed: WorkerStage::new(),
            cleared: Vec::new(),
        }
    }

    #[inline]
    fn index(&self, col: u32, row: u32) -> Option<u32> {
        let (col, row) = self.geometry.find_cell(col, row)?;
        Some(self.geometry.cell_index(col, row))
    }

    /// Bids for a cell on behalf of `entity`. Bids for cells outside a plane
    /// are ignored.
    #[inline]
    pub fn bid(&self, col: u32, row: u32, entity: Entity) {
        if let Some(index) = self.index(col, row) {
            let previous = self.cells[index as usize].fetch_min(entity.to_raw(), Ordering::Relaxed);
            if previous == Entity::PLACEHOLDER.to_raw() {
                self.claimed.push(index);
            }
        }
    }

    /// The winning bidder of a cell, if any.
    #[inline]
    pub fn winner(&self, col: u32, row: u32) -> Option<Entity> {
        let index = self.index(col, row)?;
        let raw = self.cells[index as usize].load(Ordering::Relaxed);
        (raw != Entity::PLACEHOLDER.to_raw()).then(|| Entity::from_raw(raw))
    }

    /// `true` if `entity` holds the winning bid for the cell.
    #[inline]
    pub fn won(&self, col: u32, row: u32, entity: Entity) -> bool {
        self.winner(col, row) == Some(entity)
    }

    /// Removes every bid. The cost depends on the number of cells that
    /// received one.
    pub fn clear(&mut self) {
        self.cleared.clear();
        self.claimed.drain_into(&mut self.cleared);
        for &index in &self.cleared {
            *self.cells[index as usize].get_mut() = Entity::PLACEHOLDER.to_raw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn the_lowest_bidder_wins_and_clearing_removes_every_bid() {
        let mut claims = GridClaims::new(GridGeometry::cells(16, 16, false).unwrap());
        for _ in 0..2 {
            (0..10_000u64).into_par_iter().for_each(|raw| {
                claims.bid(raw as u32 % 16, 3, Entity::from_raw(raw));
            });
            for col in 0..16 {
                let winner = Entity::from_raw(u64::from(col));
                assert_eq!(claims.winner(col, 3), Some(winner));
                assert!(claims.won(col, 3, winner));
                assert_eq!(claims.winner(col, 4), None);
            }
            claims.clear();
            assert_eq!(claims.cleared.len(), 16);
            assert!((0..16).all(|col| claims.winner(col, 3).is_none()));
        }
    }
}
