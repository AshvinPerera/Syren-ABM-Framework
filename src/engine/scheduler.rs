//! ECS system scheduling and execution.
//!
//! The scheduler compiles declared system access into an execution plan. The
//! plan is built from a dependency graph:
//!
//! - a producer of a channel runs before its consumers, with a command
//!   boundary in between (the channel is finalised there);
//! - an explicit [`Scheduler::add_ordering`] edge runs the dependency first,
//!   also with a boundary in between;
//! - two systems whose access to components, environment keys or GPU resources
//!   conflicts run in system-id order, in different stages but without a forced
//!   boundary, unless an explicit ordering already orders them the other way.
//!
//! Stages are packed greedily; among the systems that are ready, those on
//! the longest remaining dependency chain are considered first (ties by
//! system id). Plans are a pure function of the registered systems and
//! orderings.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

use rayon::prelude::*;

use crate::engine::activation::{
    with_activation_context, with_position, with_run_context, ActivationContext, ActivationOrder,
    RunContext, SystemContext,
};
use crate::engine::boundary::BoundaryChannelProfile;
use crate::engine::commands::CommandEvents;
use crate::engine::component::or_signature_in_place;
use crate::engine::error::{ECSError, ECSResult, ExecutionError};
use crate::engine::manager::ECSReference;
use crate::engine::reachability::Predecessors;
use crate::engine::systems::{AccessSets, System, SystemBackend};
use crate::engine::types::{ChannelID, SystemID, FIRST_RESERVED_SYSTEM_ID};

#[cfg(feature = "gpu")]
use crate::engine::types::GPUResourceID;

#[cfg(feature = "gpu")]
use crate::gpu;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum StageType {
    Boundary,
    #[default]
    Cpu,
    Gpu,
}

/// What the stages of one run have in common.
#[derive(Clone, Copy)]
struct Run<'a> {
    ecs: ECSReference<'a>,
    simulation_seed: u64,
    tick: u64,
    #[cfg(feature = "gpu")]
    has_gpu_stages: bool,
}

/// The columns that are newer on the device while a schedule runs. None is once
/// the run has ended: if it panics, they are given up.
#[cfg(feature = "gpu")]
struct DeviceColumns<'a>(ECSReference<'a>);

#[cfg(feature = "gpu")]
impl DeviceColumns<'_> {
    /// Copies the columns back at the end of a run with the given result.
    fn settle(self, result: ECSResult<()>) -> ECSResult<()> {
        // If copying fails, `drop` gives the columns up.
        result.and(self.0.sync_columns(None))
    }
}

#[cfg(feature = "gpu")]
impl Drop for DeviceColumns<'_> {
    fn drop(&mut self) {
        self.0.discard_pending_columns();
    }
}

/// Whether the order of two systems matters for the GPU resources they use.
#[cfg(feature = "gpu")]
fn resource_conflict(a: &dyn System, b: &dyn System) -> bool {
    match (a.gpu(), b.gpu()) {
        (Some(a), Some(b)) => gpu::uses_conflict(a.uses_resources(), b.uses_resources()),
        _ => false,
    }
}

#[cfg(not(feature = "gpu"))]
fn resource_conflict(_: &dyn System, _: &dyn System) -> bool {
    false
}

/// A logical execution stage used by [`Scheduler`] during planning.
///
/// Stores indices into the scheduler's system list. Boundary stages carry
/// channels that should be finalised at that synchronization point.
#[derive(Clone, Debug, Default)]
pub struct Stage {
    stage_type: StageType,
    /// Indices of systems that execute in this stage.
    pub(crate) system_indices: Vec<usize>,
    /// Aggregate access of all systems in this stage.
    aggregate_access: AccessSets,

    #[cfg(feature = "gpu")]
    gpu_write_resources: Vec<GPUResourceID>,

    /// Channels finalised at this boundary.
    pub(crate) finalised_channels: Vec<ChannelID>,
    /// Backend profile for each finalised channel.
    pub(crate) finalised_channel_profiles: Vec<BoundaryChannelProfile>,
}

impl Stage {
    fn boundary() -> Self {
        Self {
            stage_type: StageType::Boundary,
            system_indices: Vec::new(),
            aggregate_access: AccessSets::default(),
            #[cfg(feature = "gpu")]
            gpu_write_resources: Vec::new(),
            finalised_channels: Vec::new(),
            finalised_channel_profiles: Vec::new(),
        }
    }

    fn cpu() -> Self {
        Self {
            stage_type: StageType::Cpu,
            system_indices: Vec::new(),
            aggregate_access: AccessSets::default(),
            #[cfg(feature = "gpu")]
            gpu_write_resources: Vec::new(),
            finalised_channels: Vec::new(),
            finalised_channel_profiles: Vec::new(),
        }
    }

    fn gpu() -> Self {
        Self {
            stage_type: StageType::Gpu,
            system_indices: Vec::new(),
            aggregate_access: AccessSets::default(),
            #[cfg(feature = "gpu")]
            gpu_write_resources: Vec::new(),
            finalised_channels: Vec::new(),
            finalised_channel_profiles: Vec::new(),
        }
    }

    /// Returns true if `access` does not conflict with this CPU stage.
    #[inline]
    pub fn can_accept(&self, access: &AccessSets) -> bool {
        debug_assert_eq!(self.stage_type, StageType::Cpu);
        !access.conflicts_with(&self.aggregate_access)
    }

    /// Adds a system index to this CPU stage and merges its access.
    #[inline]
    pub fn push_cpu(&mut self, index: usize, access: &AccessSets) {
        debug_assert_eq!(self.stage_type, StageType::Cpu);
        self.system_indices.push(index);
        self.merge_access(access);
    }

    /// Adds a system index to this GPU stage.
    #[inline]
    pub fn push_gpu(&mut self, index: usize, access: &AccessSets) {
        debug_assert_eq!(self.stage_type, StageType::Gpu);
        self.system_indices.push(index);
        self.merge_access(access);
    }

    #[inline]
    fn merge_access(&mut self, access: &AccessSets) {
        or_signature_in_place(&mut self.aggregate_access.read, &access.read);
        or_signature_in_place(&mut self.aggregate_access.write, &access.write);
        self.aggregate_access.produces.or_in_place(&access.produces);
        self.aggregate_access.consumes.or_in_place(&access.consumes);
        self.aggregate_access.env_read.or_in_place(&access.env_read);
        self.aggregate_access
            .env_write
            .or_in_place(&access.env_write);
    }

    /// Returns true if this stage is a boundary marker.
    #[inline]
    pub fn is_boundary(&self) -> bool {
        self.stage_type == StageType::Boundary
    }

    /// Returns member system indices.
    #[inline]
    pub fn system_indices(&self) -> &[usize] {
        &self.system_indices
    }

    /// Returns channels finalised at this boundary.
    #[inline]
    pub fn finalised_channels(&self) -> &[ChannelID] {
        &self.finalised_channels
    }
}

/// An explicit stage-ordering constraint between two systems.
#[derive(Clone, Copy, Debug)]
struct OrderingEdge {
    dependency: SystemID,
    dependent: SystemID,
}

#[derive(Clone, Copy, Debug)]
struct DependencyEdge {
    to: usize,
}

struct DependencyGraph {
    sorted_indices: Vec<usize>,
    edges: Vec<Vec<DependencyEdge>>,
    in_degree: Vec<usize>,
    boundary_predecessors: Vec<Vec<usize>>,
    /// Number of systems on the longest dependency chain starting at each
    /// position (the system itself included).
    critical_path: Vec<usize>,
}

/// Stores systems, compiles them into conflict-free execution stages, and
/// executes stages with Rayon parallelism.
pub struct Scheduler {
    systems: Vec<Box<dyn System>>,
    /// Compiled stage plan. Rebuilt lazily when `dirty`.
    plan: Vec<Stage>,
    /// Whether `plan` needs rebuilding.
    dirty: bool,
    /// Compile error set by `rebuild` if a cycle is detected.
    cycle_error: Option<ECSError>,
    /// Registration-time validation error surfaced by `run`.
    validation_error: Option<ECSError>,
    /// Per-system activation orders.
    activation_orders: Vec<(SystemID, ActivationOrder)>,
    /// Activation order of `systems[i]`, resolved by `rebuild`.
    resolved_orders: Vec<ActivationOrder>,
    /// Global RNG seed for shuffle activation orders.
    seed: u64,
    /// Explicit ordering edges.
    ordering_edges: Vec<OrderingEdge>,
    /// Tick passed to systems by the next [`run`](Scheduler::run).
    next_tick: u64,
    /// When set, systems may access components outside their declaration.
    allow_undeclared_access: bool,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    /// Creates an empty scheduler.
    #[inline]
    pub fn new() -> Self {
        Self {
            systems: Vec::new(),
            plan: Vec::new(),
            dirty: true,
            cycle_error: None,
            validation_error: None,
            activation_orders: Vec::new(),
            resolved_orders: Vec::new(),
            seed: 0,
            ordering_edges: Vec::new(),
            next_tick: 0,
            allow_undeclared_access: false,
        }
    }

    /// Returns the number of registered systems.
    #[inline]
    pub fn len(&self) -> usize {
        self.systems.len()
    }

    /// Returns `true` if no systems are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.systems.is_empty()
    }

    /// Removes all systems and stages.
    #[inline]
    pub fn clear(&mut self) {
        self.systems.clear();
        self.plan.clear();
        self.dirty = true;
        self.cycle_error = None;
        self.validation_error = None;
        self.activation_orders.clear();
        self.ordering_edges.clear();
    }

    /// Registers a boxed system.
    ///
    /// The ids [`FIRST_RESERVED_SYSTEM_ID`] and above are reserved; a system
    /// with one of them makes the schedule fail with
    /// [`ExecutionError::ReservedSystemId`].
    #[inline]
    pub fn add_boxed(&mut self, system: Box<dyn System>) {
        if self.validation_error.is_none() {
            let system_id = system.id();
            if self
                .systems
                .iter()
                .any(|existing| existing.id() == system_id)
            {
                self.validation_error = Some(ECSError::from(ExecutionError::DuplicateSystemId {
                    system_id,
                }));
            } else if system_id >= FIRST_RESERVED_SYSTEM_ID {
                self.validation_error = Some(ECSError::from(ExecutionError::ReservedSystemId {
                    system_id,
                }));
            } else if let Err(e) = system.access().validate() {
                self.validation_error = Some(e);
            }
        }
        self.systems.push(system);
        self.dirty = true;
    }

    /// Registers a concrete system.
    #[inline]
    pub fn add_system<S: System + 'static>(&mut self, system: S) {
        self.add_boxed(Box::new(system));
    }

    /// Sets the activation order for a specific system.
    pub fn set_activation_order(&mut self, system_id: SystemID, order: ActivationOrder) {
        self.dirty = true;
        if let Some(entry) = self
            .activation_orders
            .iter_mut()
            .find(|(id, _)| *id == system_id)
        {
            entry.1 = order;
        } else {
            self.activation_orders.push((system_id, order));
        }
    }

    /// Returns the activation order for a system.
    pub fn activation_order(&self, system_id: SystemID) -> ActivationOrder {
        self.activation_orders
            .iter()
            .find(|(id, _)| *id == system_id)
            .map(|(_, o)| *o)
            .unwrap_or_default()
    }

    /// Sets the global RNG seed used by shuffle activation orders.
    pub fn set_seed(&mut self, global_seed: u64) {
        self.seed = global_seed;
    }

    /// Sets the global RNG seed used by shuffle activation orders.
    #[deprecated(since = "0.7.0", note = "renamed to `set_seed`")]
    pub fn seed(&mut self, global_seed: u64) {
        self.set_seed(global_seed);
    }

    /// Lets systems access components and environment values outside their
    /// declared [`AccessSets`] (`false` by default).
    ///
    /// By default every query a system issues, every
    /// `read_entity_component`, and every access to an environment value must
    /// stay within the system's declaration; otherwise it returns
    /// [`ExecutionError::UndeclaredAccess`](crate::ExecutionError::UndeclaredAccess)
    /// or `EnvironmentError::UndeclaredAccess`.
    /// The scheduler relies on declarations to keep conflicting systems out
    /// of one stage, so enabling this can turn the error into blocking or
    /// `BorrowConflict`s between concurrently running systems. Intended as a
    /// migration aid while declarations are corrected.
    pub fn allow_undeclared_access(&mut self, allow: bool) {
        self.allow_undeclared_access = allow;
    }

    /// Adds an explicit ordering constraint: `dependent` runs in a later
    /// stage than `dependency`.
    ///
    /// Every ordering edge places a command boundary between the two
    /// systems, so `dependent` also observes `dependency`'s deferred
    /// commands.
    pub fn add_ordering(&mut self, dependent: SystemID, dependency: SystemID) {
        self.ordering_edges.push(OrderingEdge {
            dependency,
            dependent,
        });
        self.dirty = true;
    }

    /// Ensures the execution plan is up to date.
    pub fn rebuild(&mut self) {
        if !self.dirty {
            return;
        }

        self.cycle_error = None;
        self.plan.clear();

        if self.validation_error.is_some() {
            self.dirty = false;
            return;
        }

        self.resolved_orders = self
            .systems
            .iter()
            .map(|system| self.activation_order(system.id()))
            .collect();

        let mut indices: Vec<usize> = (0..self.systems.len()).collect();
        indices.sort_by_key(|&i| self.systems[i].id());

        if let Err(e) = self.validate_unique_system_ids(&indices) {
            self.validation_error = Some(e);
            self.dirty = false;
            return;
        }

        match self.build_dependency_graph(indices) {
            Ok(graph) => {
                if let Err(e) = self.pack_graph(graph) {
                    self.cycle_error = Some(e);
                }
            }
            Err(e) => {
                self.validation_error = Some(e);
            }
        }

        self.dirty = false;
    }

    /// Rebuilds the execution plan and returns any validation or graph error.
    pub fn try_rebuild(&mut self) -> ECSResult<()> {
        self.rebuild();
        if let Some(ref e) = self.validation_error {
            return Err(e.clone());
        }
        if let Some(ref e) = self.cycle_error {
            return Err(e.clone());
        }
        Ok(())
    }

    fn validate_unique_system_ids(&self, indices: &[usize]) -> ECSResult<()> {
        let mut last: Option<SystemID> = None;
        for &idx in indices {
            let id = self.systems[idx].id();
            if last == Some(id) {
                return Err(ECSError::from(ExecutionError::DuplicateSystemId {
                    system_id: id,
                }));
            }
            last = Some(id);
        }
        Ok(())
    }

    fn build_dependency_graph(&self, sorted_indices: Vec<usize>) -> ECSResult<DependencyGraph> {
        let n = sorted_indices.len();
        let mut edges = vec![Vec::new(); n];
        let mut in_degree = vec![0usize; n];
        let mut boundary_predecessors = vec![Vec::new(); n];

        let id_to_pos: HashMap<SystemID, usize> = sorted_indices
            .iter()
            .enumerate()
            .map(|(pos, &idx)| (self.systems[idx].id(), pos))
            .collect();
        let access: Vec<&AccessSets> = sorted_indices
            .iter()
            .map(|&idx| self.systems[idx].access())
            .collect();

        for a in 0..n {
            for b in (a + 1)..n {
                if access[a].produces.intersects(&access[b].consumes) {
                    Self::add_edge(&mut edges, &mut in_degree, &mut boundary_predecessors, a, b);
                }
                if access[b].produces.intersects(&access[a].consumes) {
                    Self::add_edge(&mut edges, &mut in_degree, &mut boundary_predecessors, b, a);
                }
            }
        }

        for edge in &self.ordering_edges {
            if edge.dependency == edge.dependent {
                return Err(ECSError::from(ExecutionError::SelfSystemOrdering {
                    system_id: edge.dependency,
                }));
            }

            let dependency = id_to_pos.get(&edge.dependency).copied().ok_or_else(|| {
                ECSError::from(ExecutionError::UnknownSystemId {
                    system_id: edge.dependency,
                })
            })?;
            let dependent = id_to_pos.get(&edge.dependent).copied().ok_or_else(|| {
                ECSError::from(ExecutionError::UnknownSystemId {
                    system_id: edge.dependent,
                })
            })?;

            Self::add_edge(
                &mut edges,
                &mut in_degree,
                &mut boundary_predecessors,
                dependency,
                dependent,
            );
        }

        // Conflicting systems run in system-id order, without a boundary,
        // unless an explicit path already orders them the other way.
        let mut predecessors = Predecessors::new(n);
        for (from, list) in edges.iter().enumerate() {
            for edge in list {
                predecessors.add_edge(from, edge.to);
            }
        }
        for a in 0..n {
            // Holds for the whole row: the edges it adds leave `a`, so they
            // give no node a path to `a` that it did not have.
            let before_a = predecessors.ancestors(a);
            let system_a = &self.systems[sorted_indices[a]];
            for b in (a + 1)..n {
                let conflict = access[a].component_conflict(access[b])
                    || access[a].env_conflict(access[b])
                    || resource_conflict(
                        system_a.as_ref(),
                        self.systems[sorted_indices[b]].as_ref(),
                    );
                if !conflict || predecessors.has_edge(a, b) || before_a.contains(b) {
                    continue;
                }
                edges[a].push(DependencyEdge { to: b });
                in_degree[b] += 1;
                predecessors.add_edge(a, b);
            }
        }

        let critical_path = Self::critical_paths(&edges)?;
        Ok(DependencyGraph {
            sorted_indices,
            edges,
            in_degree,
            boundary_predecessors,
            critical_path,
        })
    }

    /// Longest chain length from every node, or `SchedulerCycle`.
    fn critical_paths(edges: &[Vec<DependencyEdge>]) -> ECSResult<Vec<usize>> {
        let n = edges.len();
        let mut in_degree = vec![0usize; n];
        for list in edges {
            for e in list {
                in_degree[e.to] += 1;
            }
        }
        let mut order = Vec::with_capacity(n);
        let mut ready: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
        while let Some(node) = ready.pop() {
            order.push(node);
            for e in &edges[node] {
                in_degree[e.to] -= 1;
                if in_degree[e.to] == 0 {
                    ready.push(e.to);
                }
            }
        }
        if order.len() != n {
            return Err(ECSError::from(ExecutionError::SchedulerCycle));
        }
        let mut path = vec![1usize; n];
        for &node in order.iter().rev() {
            for e in &edges[node] {
                path[node] = path[node].max(path[e.to] + 1);
            }
        }
        Ok(path)
    }

    fn add_edge(
        edges: &mut [Vec<DependencyEdge>],
        in_degree: &mut [usize],
        boundary_predecessors: &mut [Vec<usize>],
        from: usize,
        to: usize,
    ) {
        if from == to {
            return;
        }

        if edges[from].iter().any(|edge| edge.to == to) {
            return;
        }

        edges[from].push(DependencyEdge { to });
        in_degree[to] += 1;
        boundary_predecessors[to].push(from);
    }

    fn pack_graph(&mut self, graph: DependencyGraph) -> ECSResult<()> {
        let n = graph.sorted_indices.len();
        let mut in_degree = graph.in_degree.clone();
        let mut scheduled = vec![false; n];
        let mut scheduled_stage: Vec<Option<usize>> = vec![None; n];
        let mut scheduled_count = 0usize;
        let mut last_boundary: Option<usize> = None;

        while scheduled_count < n {
            let mut ready: Vec<usize> = (0..n)
                .filter(|&pos| !scheduled[pos] && in_degree[pos] == 0)
                .collect();
            // Longest remaining chain first; positions are in system-id order.
            ready.sort_by_key(|&pos| (std::cmp::Reverse(graph.critical_path[pos]), pos));

            if ready.is_empty() {
                return Err(ECSError::from(ExecutionError::SchedulerCycle));
            }

            let eligible: Vec<usize> = ready
                .iter()
                .copied()
                .filter(|&pos| {
                    Self::boundary_predecessors_satisfied(
                        pos,
                        &graph.boundary_predecessors,
                        &scheduled_stage,
                        last_boundary,
                    )
                })
                .collect();

            if eligible.is_empty() {
                if matches!(self.plan.last(), Some(stage) if stage.is_boundary()) {
                    return Err(ECSError::from(ExecutionError::SchedulerInvariantViolation));
                }
                self.plan.push(Stage::boundary());
                last_boundary = Some(self.plan.len() - 1);
                continue;
            }

            let selected = self.select_ready_stage(&eligible, &graph.sorted_indices);
            if selected.is_empty() {
                return Err(ECSError::from(ExecutionError::SchedulerInvariantViolation));
            }

            let backend = self.systems[graph.sorted_indices[selected[0]]].backend();
            match backend {
                SystemBackend::CPU => {
                    let mut stage = Stage::cpu();
                    for &pos in &selected {
                        let idx = graph.sorted_indices[pos];
                        stage.push_cpu(idx, self.systems[idx].access());
                    }
                    self.plan.push(stage);
                    let stage_idx = self.plan.len() - 1;
                    Self::mark_selected_scheduled(
                        &selected,
                        stage_idx,
                        &graph,
                        &mut in_degree,
                        &mut scheduled,
                        &mut scheduled_stage,
                        &mut scheduled_count,
                    );
                }
                SystemBackend::GPU => {
                    if !matches!(self.plan.last(), Some(stage) if stage.is_boundary()) {
                        self.plan.push(Stage::boundary());
                    }

                    let mut stage = Stage::gpu();
                    for &pos in &selected {
                        let idx = graph.sorted_indices[pos];
                        stage.push_gpu(idx, self.systems[idx].access());
                    }
                    self.plan.push(stage);
                    let stage_idx = self.plan.len() - 1;
                    Self::mark_selected_scheduled(
                        &selected,
                        stage_idx,
                        &graph,
                        &mut in_degree,
                        &mut scheduled,
                        &mut scheduled_stage,
                        &mut scheduled_count,
                    );

                    let boundary = self.boundary_after_gpu_stage(stage_idx);
                    self.plan.push(boundary);
                    last_boundary = Some(self.plan.len() - 1);
                }
            }
        }

        if !matches!(self.plan.last(), Some(stage) if stage.is_boundary()) {
            self.plan.push(Stage::boundary());
        }

        self.compute_finalised_channels()
    }

    fn boundary_predecessors_satisfied(
        pos: usize,
        boundary_predecessors: &[Vec<usize>],
        scheduled_stage: &[Option<usize>],
        last_boundary: Option<usize>,
    ) -> bool {
        let mut max_predecessor_stage: Option<usize> = None;
        for &pred in &boundary_predecessors[pos] {
            let Some(stage_idx) = scheduled_stage[pred] else {
                return false;
            };
            max_predecessor_stage =
                Some(max_predecessor_stage.map_or(stage_idx, |current| current.max(stage_idx)));
        }

        match max_predecessor_stage {
            None => true,
            Some(max_stage) => last_boundary.is_some_and(|boundary| boundary > max_stage),
        }
    }

    fn select_ready_stage(&self, ready: &[usize], sorted_indices: &[usize]) -> Vec<usize> {
        let first_idx = sorted_indices[ready[0]];
        match self.systems[first_idx].backend() {
            SystemBackend::CPU => {
                let mut selected = Vec::new();
                let mut stage = Stage::cpu();
                for &pos in ready {
                    let idx = sorted_indices[pos];
                    if self.systems[idx].backend() != SystemBackend::CPU {
                        continue;
                    }
                    let access = self.systems[idx].access();
                    if stage.can_accept(access) {
                        stage.push_cpu(idx, access);
                        selected.push(pos);
                    }
                }
                selected
            }
            SystemBackend::GPU => {
                let is_gpu = |&pos: &usize| {
                    self.systems[sorted_indices[pos]].backend() == SystemBackend::GPU
                };
                // The systems of a stage run one after another, by id.
                let mut selected: Vec<usize> = ready.iter().copied().filter(is_gpu).collect();
                selected.sort_unstable();
                selected
            }
        }
    }

    fn mark_selected_scheduled(
        selected: &[usize],
        stage_idx: usize,
        graph: &DependencyGraph,
        in_degree: &mut [usize],
        scheduled: &mut [bool],
        scheduled_stage: &mut [Option<usize>],
        scheduled_count: &mut usize,
    ) {
        for &pos in selected {
            scheduled[pos] = true;
            scheduled_stage[pos] = Some(stage_idx);
            *scheduled_count += 1;

            for edge in &graph.edges[pos] {
                in_degree[edge.to] -= 1;
            }
        }
    }

    /// Assigns every produced channel to the boundary after its last producer.
    ///
    /// # Errors
    /// [`ExecutionError::SchedulerInvariantViolation`] if a consumer would run
    /// before that boundary; the packer never produces such a plan, so this
    /// guards the invariant rather than any user input.
    fn compute_finalised_channels(&mut self) -> ECSResult<()> {
        for stage in &mut self.plan {
            stage.finalised_channels.clear();
            stage.finalised_channel_profiles.clear();
        }

        let produced_channels: BTreeSet<ChannelID> = self
            .systems
            .iter()
            .flat_map(|system| system.access().produces.iter())
            .collect();

        for channel in produced_channels {
            let mut last_producer_stage: Option<usize> = None;
            let mut first_consumer_stage: Option<usize> = None;

            for (stage_idx, stage) in self.plan.iter().enumerate() {
                if stage.is_boundary() {
                    continue;
                }

                if self.stage_produces(stage, channel) {
                    last_producer_stage = Some(stage_idx);
                }
                if first_consumer_stage.is_none() && self.stage_consumes(stage, channel) {
                    first_consumer_stage = Some(stage_idx);
                }
            }

            let Some(producer_stage) = last_producer_stage else {
                continue;
            };
            let violation = || ECSError::from(ExecutionError::SchedulerInvariantViolation);
            let boundary_idx = match first_consumer_stage {
                Some(consumer_stage) => {
                    let boundary_idx = self
                        .next_boundary_after(producer_stage)
                        .ok_or_else(violation)?;
                    if boundary_idx >= consumer_stage {
                        return Err(violation());
                    }
                    boundary_idx
                }
                None => self.trailing_boundary().ok_or_else(violation)?,
            };

            let channels = &mut self.plan[boundary_idx].finalised_channels;
            if !channels.contains(&channel) {
                channels.push(channel);
            }
        }

        for stage_idx in 0..self.plan.len() {
            if self.plan[stage_idx].finalised_channels.is_empty() {
                continue;
            }
            let profiles: Vec<_> = self.plan[stage_idx]
                .finalised_channels
                .iter()
                .copied()
                .map(|channel| self.channel_backend_profile(channel))
                .collect();
            self.plan[stage_idx].finalised_channel_profiles = profiles;
        }
        Ok(())
    }

    /// Channels that some system consumes but no system produces.
    ///
    /// Their consumers always read an empty channel from the scheduler's
    /// point of view; this is expected for values written outside systems
    /// (for example environment keys set during setup) and a declaration
    /// mistake otherwise.
    pub fn unproduced_consumed_channels(&self) -> Vec<ChannelID> {
        let produced = self.aggregate_produces();
        let consumed: BTreeSet<ChannelID> = self.aggregate_consumes().iter().collect();
        consumed
            .into_iter()
            .filter(|&c| !produced.contains(c))
            .collect()
    }

    fn channel_backend_profile(&self, channel_id: ChannelID) -> BoundaryChannelProfile {
        let mut profile = BoundaryChannelProfile {
            channel_id,
            ..BoundaryChannelProfile::default()
        };

        for system in &self.systems {
            let access = system.access();
            if access.produces.contains(channel_id) {
                match system.backend() {
                    SystemBackend::CPU => profile.cpu_producer = true,
                    SystemBackend::GPU => profile.gpu_producer = true,
                }
            }
            if access.consumes.contains(channel_id) {
                match system.backend() {
                    SystemBackend::CPU => profile.cpu_consumer = true,
                    SystemBackend::GPU => profile.gpu_consumer = true,
                }
            }
        }

        profile
    }

    fn stage_produces(&self, stage: &Stage, channel: ChannelID) -> bool {
        stage
            .system_indices
            .iter()
            .any(|&idx| self.systems[idx].access().produces.contains(channel))
    }

    fn stage_consumes(&self, stage: &Stage, channel: ChannelID) -> bool {
        stage
            .system_indices
            .iter()
            .any(|&idx| self.systems[idx].access().consumes.contains(channel))
    }

    fn next_boundary_after(&self, stage_idx: usize) -> Option<usize> {
        self.plan
            .iter()
            .enumerate()
            .skip(stage_idx + 1)
            .find_map(|(idx, stage)| stage.is_boundary().then_some(idx))
    }

    fn trailing_boundary(&self) -> Option<usize> {
        self.plan
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, stage)| stage.is_boundary().then_some(idx))
    }

    #[cfg(feature = "gpu")]
    fn boundary_after_gpu_stage(&self, stage_idx: usize) -> Stage {
        let mut boundary = Stage::boundary();
        boundary.gpu_write_resources = self.collect_gpu_write_resources(stage_idx);
        boundary
    }

    #[cfg(not(feature = "gpu"))]
    fn boundary_after_gpu_stage(&self, _stage_idx: usize) -> Stage {
        Stage::boundary()
    }

    #[cfg(feature = "gpu")]
    fn collect_gpu_write_resources(&self, stage_idx: usize) -> Vec<GPUResourceID> {
        let Some(stage) = self.plan.get(stage_idx) else {
            return Vec::new();
        };
        let mut resources = Vec::new();
        for &idx in &stage.system_indices {
            if let Some(gpu_cap) = self.systems[idx].gpu() {
                for used in gpu_cap.uses_resources().iter().filter(|used| used.write) {
                    if !resources.contains(&used.id) {
                        resources.push(used.id);
                    }
                }
            }
        }
        resources
    }

    /// Runs the schedule once.
    ///
    /// Systems observe the scheduler's seed and an internal tick counter
    /// that starts at `0` and advances by one per run (also after
    /// [`run_with_context`](Self::run_with_context), which sets it to the
    /// tick after the one it was given).
    pub fn run(&mut self, ecs: ECSReference<'_>) -> ECSResult<()> {
        self.run_with_lifecycle_events(ecs, |events| {
            ecs.keep_undelivered(events);
            Ok(())
        })
    }

    /// Runs the schedule once with deterministic execution context.
    pub fn run_with_context(
        &mut self,
        ecs: ECSReference<'_>,
        simulation_seed: u64,
        tick: u64,
    ) -> ECSResult<()> {
        self.run_with_context_and_lifecycle_events(ecs, simulation_seed, tick, |events| {
            ecs.keep_undelivered(events);
            Ok(())
        })
    }

    /// Runs the schedule once and reports lifecycle events after each command drain.
    pub fn run_with_lifecycle_events(
        &mut self,
        ecs: ECSReference<'_>,
        on_lifecycle_events: impl FnMut(&CommandEvents) -> ECSResult<()>,
    ) -> ECSResult<()> {
        let tick = self.next_tick;
        self.run_with_context_and_lifecycle_events(ecs, self.seed, tick, on_lifecycle_events)
    }

    /// Runs the schedule once with deterministic execution context and reports
    /// lifecycle events after each command drain.
    ///
    /// Systems of one stage run concurrently. If any of them fails, the error
    /// of the system with the lowest id is returned, every command the stage's
    /// systems deferred is discarded, and later stages do not run. Earlier
    /// stages' effects remain applied.
    ///
    /// # Panics
    /// If a system panics, the panic propagates once the other systems of its
    /// stage have finished, and the stage's commands are discarded in the same
    /// way.
    pub fn run_with_context_and_lifecycle_events(
        &mut self,
        ecs: ECSReference<'_>,
        simulation_seed: u64,
        tick: u64,
        mut on_lifecycle_events: impl FnMut(&CommandEvents) -> ECSResult<()>,
    ) -> ECSResult<()> {
        let _run = crate::span!("Scheduler::run", tick = tick);

        self.next_tick = tick.wrapping_add(1);
        self.rebuild();

        if let Some(ref e) = self.validation_error {
            return Err(e.clone());
        }
        if let Some(ref e) = self.cycle_error {
            return Err(e.clone());
        }

        let run = Run {
            ecs,
            simulation_seed,
            tick,
            #[cfg(feature = "gpu")]
            has_gpu_stages: self.plan.iter().any(|s| s.stage_type == StageType::Gpu),
        };
        #[cfg(feature = "gpu")]
        if run.has_gpu_stages {
            let columns = DeviceColumns(ecs);
            let result = self.run_stages(run, &mut on_lifecycle_events);
            return columns.settle(result);
        }
        self.run_stages(run, &mut on_lifecycle_events)
    }

    fn run_stages(
        &self,
        run: Run<'_>,
        on_lifecycle_events: &mut dyn FnMut(&CommandEvents) -> ECSResult<()>,
    ) -> ECSResult<()> {
        for stage in &self.plan {
            match stage.stage_type {
                StageType::Boundary => self.run_boundary(stage, run, on_lifecycle_events)?,
                StageType::Cpu => self.run_cpu_stage(stage, run)?,
                StageType::Gpu => self.run_gpu_stage(stage, run)?,
            }
        }
        Ok(())
    }

    fn run_boundary(
        &self,
        stage: &Stage,
        run: Run<'_>,
        on_lifecycle_events: &mut dyn FnMut(&CommandEvents) -> ECSResult<()>,
    ) -> ECSResult<()> {
        let _stage = crate::span!("Stage::Boundary");
        let ecs = run.ecs;

        #[cfg(feature = "gpu")]
        if !stage.gpu_write_resources.is_empty() {
            ecs.with_exclusive_unsynced(|data| data.sync_resources(&stage.gpu_write_resources))?;
        }

        match ecs.apply_deferred_commands_with_events() {
            Ok(events) => on_lifecycle_events(&events)?,
            Err(failure) => {
                on_lifecycle_events(&failure.events)?;
                return Err(failure.error);
            }
        }

        if !stage.finalised_channels.is_empty() {
            ecs.finalise_boundaries_with_profiles(
                &stage.finalised_channels,
                &stage.finalised_channel_profiles,
            )?;
        }
        Ok(())
    }

    fn run_cpu_stage(&self, stage: &Stage, run: Run<'_>) -> ECSResult<()> {
        let _stage = crate::span!("Stage::Cpu", systems = stage.system_indices.len());
        let ecs = run.ecs;

        #[cfg(feature = "gpu")]
        if run.has_gpu_stages {
            let mut declared = stage.aggregate_access.read;
            or_signature_in_place(&mut declared, &stage.aggregate_access.write);
            ecs.sync_columns((!self.allow_undeclared_access).then_some(&declared))?;
        }

        let stage_run = ecs.begin_stage_run(stage.system_indices.len());
        let run_one = |member: usize, i: usize| -> ECSResult<()> {
            let sys = &self.systems[i];
            let id = sys.id();
            let _system = crate::span!(
                format!("System::{}", sys.name()),
                system_id = id,
                backend = "CPU"
            );
            let activation = ActivationContext {
                order: self.resolved_orders[i],
                seed: self.seed,
                tick: run.tick,
                system_id: id,
            };
            let run_context = RunContext {
                simulation_seed: run.simulation_seed,
                tick: run.tick,
                system_id: id,
            };
            let declared = (!self.allow_undeclared_access).then(|| sys.access());
            let context = SystemContext::new(
                activation,
                run_context,
                declared,
                stage_run.owner(member),
                ecs.world_id(),
            );
            with_run_context(run_context, || {
                with_activation_context(activation, || {
                    with_position(context.body_position(), || {
                        sys.run(ecs.with_context(&context))
                    })
                })
            })
        };

        let run_stage = || match stage.system_indices.as_slice() {
            [only] => run_one(0, *only),
            indices => indices
                .par_iter()
                .enumerate()
                .map(|(member, &i)| run_one(member, i))
                .map(|result| result.err())
                .enumerate()
                .filter_map(|(member, error)| Some((member, error?)))
                .min_by_key(|&(member, _)| self.systems[indices[member]].id())
                .map_or(Ok(()), |(_, error)| Err(error)),
        };
        // Rayon waits for the other systems of the stage before
        // it propagates a panic, so nothing is still deferring
        // when the commands are discarded. No state of the caught
        // run is used: the panic always continues.
        let outcome = catch_unwind(AssertUnwindSafe(run_stage));
        let failed = !matches!(outcome, Ok(Ok(())));
        ecs.end_stage_run(&stage_run, failed);
        outcome.unwrap_or_else(|panic| resume_unwind(panic))
    }

    #[cfg(not(feature = "gpu"))]
    fn run_gpu_stage(&self, _stage: &Stage, _run: Run<'_>) -> ECSResult<()> {
        Err(ECSError::from(ExecutionError::GpuNotEnabled))
    }

    #[cfg(feature = "gpu")]
    fn run_gpu_stage(&self, stage: &Stage, run: Run<'_>) -> ECSResult<()> {
        let _stage = crate::span!("Stage::Gpu", systems = stage.system_indices.len());
        for &idx in &stage.system_indices {
            let system = &self.systems[idx];
            let _system = crate::span!(
                format!("System::{}", system.name()),
                system_id = system.id(),
                backend = "GPU"
            );
            let gpu_system = system
                .gpu()
                .ok_or_else(|| ECSError::from(ExecutionError::SchedulerInvariantViolation))?;
            let run_context = RunContext {
                simulation_seed: run.simulation_seed,
                tick: run.tick,
                system_id: system.id(),
            };
            let _execute = crate::span!("GPU::execute_gpu_system");
            with_run_context(run_context, || {
                gpu::execute_gpu_system(run.ecs, system.as_ref(), gpu_system, run_context)
            })?;
        }
        Ok(())
    }

    /// Returns the global seed used by this scheduler.
    #[inline]
    pub fn global_seed(&self) -> u64 {
        self.seed
    }

    /// Formats the compiled execution plan as a human-readable text table.
    pub fn fmt_plan(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, stage) in self.plan.iter().enumerate() {
            match stage.stage_type {
                StageType::Boundary => {
                    write!(f, "Stage {i} [Boundary]")?;
                    if !stage.finalised_channels.is_empty() {
                        let chs: Vec<String> = stage
                            .finalised_channels
                            .iter()
                            .map(|c| format!("ch:{c}"))
                            .collect();
                        write!(f, "    finalises: [{}]", chs.join(", "))?;
                    }
                    writeln!(f)?;
                }
                StageType::Cpu => {
                    writeln!(f, "Stage {i} [CPU]")?;
                    for &si in &stage.system_indices {
                        let sys = &self.systems[si];
                        let access = sys.access();
                        write!(f, "  system {:4}  {:?}", sys.id(), sys.name())?;
                        if !access.produces.is_empty() {
                            let ps: Vec<String> =
                                access.produces.iter().map(|c| format!("ch:{c}")).collect();
                            write!(f, "  produces: [{}]", ps.join(", "))?;
                        }
                        if !access.consumes.is_empty() {
                            let cs: Vec<String> =
                                access.consumes.iter().map(|c| format!("ch:{c}")).collect();
                            write!(f, "  consumes: [{}]", cs.join(", "))?;
                        }
                        writeln!(f)?;
                    }
                }
                StageType::Gpu => {
                    writeln!(f, "Stage {i} [GPU]")?;
                    for &si in &stage.system_indices {
                        writeln!(
                            f,
                            "  system {:4}  {:?}",
                            self.systems[si].id(),
                            self.systems[si].name()
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Formats the compiled execution plan as a Graphviz DOT graph.
    pub fn fmt_dot(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "digraph execution_plan {{")?;
        writeln!(f, "  rankdir=TB;")?;
        writeln!(f, "  node [fontname=\"monospace\"];")?;

        let mut prev_node: Option<String> = None;

        for (i, stage) in self.plan.iter().enumerate() {
            let node_name = format!("stage_{i}");

            match stage.stage_type {
                StageType::Boundary => {
                    let label = if stage.finalised_channels.is_empty() {
                        format!("Boundary {i}")
                    } else {
                        let chs: Vec<String> = stage
                            .finalised_channels
                            .iter()
                            .map(|c| format!("ch:{c}"))
                            .collect();
                        format!("Boundary {i}\\nfinalises: {}", chs.join(", "))
                    };
                    writeln!(
                        f,
                        "  {node_name} [shape=diamond, label=\"{}\"];",
                        dot_escape(&label)
                    )?;
                }
                StageType::Cpu | StageType::Gpu => {
                    let kind = if stage.stage_type == StageType::Cpu {
                        "CPU"
                    } else {
                        "GPU"
                    };
                    writeln!(f, "  subgraph cluster_{i} {{")?;
                    writeln!(
                        f,
                        "    label=\"{}\";",
                        dot_escape(&format!("Stage {i} [{kind}]"))
                    )?;
                    writeln!(f, "    style=filled; fillcolor=lightgrey;")?;
                    for &si in &stage.system_indices {
                        let sys = &self.systems[si];
                        writeln!(
                            f,
                            "    {}_{} [label=\"{}\", shape=box];",
                            node_name,
                            si,
                            dot_escape(&format!("id:{} {}", sys.id(), sys.name()))
                        )?;
                    }
                    writeln!(f, "  }}")?;
                    writeln!(f, "  {node_name} [shape=point, style=invis];")?;
                }
            }

            if let Some(prev) = &prev_node {
                writeln!(f, "  {prev} -> {node_name};")?;
            }
            prev_node = Some(node_name);
        }

        writeln!(f, "}}")
    }

    /// Returns a reference to the compiled execution plan stages.
    pub fn plan(&self) -> &[Stage] {
        &self.plan
    }

    /// Iterates registered systems in insertion order.
    pub fn systems_iter(&self) -> impl Iterator<Item = &dyn System> {
        self.systems.iter().map(|s| s.as_ref())
    }

    /// Returns the union of all produced channels declared by registered systems.
    pub fn aggregate_produces(&self) -> crate::engine::systems::ChannelSet {
        let mut out = crate::engine::systems::ChannelSet::new();
        for system in &self.systems {
            out.or_in_place(&system.access().produces);
        }
        out
    }

    /// Returns the union of all consumed channels declared by registered systems.
    pub fn aggregate_consumes(&self) -> crate::engine::systems::ChannelSet {
        let mut out = crate::engine::systems::ChannelSet::new();
        for system in &self.systems {
            out.or_in_place(&system.access().consumes);
        }
        out
    }

    /// Returns true if any registered system uses the GPU backend.
    pub fn has_gpu_systems(&self) -> bool {
        self.systems
            .iter()
            .any(|system| system.backend() == SystemBackend::GPU)
    }
}

fn dot_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}
