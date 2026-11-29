//! Runtime model owner.
//!
//! A [`Model`] owns the root ECS world plus model-level resources such as the
//! environment, agent registry, root scheduler, optional shared sub-schedulers,
//! and isolated nested child models.
//!
//! Tick order is explicit:
//!
//! 1. Begin all boundary resources on the root ECS world.
//! 2. Run shared sub-schedulers against the root ECS world, flushing agent
//!    lifecycle hooks after each deferred-command drain.
//! 3. Tick each isolated nested child model and run its bridge into the parent.
//! 4. Run the root scheduler.
//! 5. Drain tail deferred commands, flush agent hooks, then end root
//!    boundaries.

use std::any::Any;
use std::fmt::Write;
use std::sync::Arc;

use rayon::prelude::*;

use crate::agents::AgentRegistry;
use crate::engine::activation::with_outside_context;
use crate::engine::commands::Command;
use crate::engine::commands::CommandEvents;
use crate::engine::dot_export::DotExport;
use crate::engine::error::{ECSError, ExecutionError};
use crate::engine::manager::ECSManager;
use crate::engine::plan_display::PlanDisplay;
use crate::engine::scheduler::Scheduler;
use crate::engine::types::BoundaryID;
use crate::environment::Environment;
use crate::ECSResult;
use crate::Entity;

use super::lifecycle;
use super::nested::NestedModel;
use super::sub_scheduler::SubScheduler;

/// Top-level simulation model.
pub struct Model {
    pub(crate) ecs: ECSManager,
    pub(crate) environment: Arc<Environment>,
    pub(crate) agents: AgentRegistry,
    pub(crate) scheduler: Scheduler,
    /// Global RNG seed configured through [`ModelBuilder::with_seed`].
    ///
    /// [`ModelBuilder::with_seed`]: crate::model::ModelBuilder::with_seed
    pub(crate) seed: u64,
    pub(crate) sub_schedulers: Vec<SubScheduler>,
    pub(crate) has_explicit_seed: bool,
    pub(crate) nested_models: Vec<NestedModel>,
    pub(crate) parallel_nested_models: bool,
    /// Set while `tick` runs.
    pub(crate) in_tick: bool,
    pub(crate) environment_boundary_id: BoundaryID,
    #[cfg(feature = "messaging")]
    pub(crate) message_boundary_id: BoundaryID,
    #[cfg(feature = "messaging")]
    pub(crate) message_registry: Arc<crate::messaging::MessageRegistry>,
    pub(crate) tick_count: u64,
}

impl Model {
    /// Returns the global RNG seed configured through
    /// [`ModelBuilder::with_seed`](crate::model::ModelBuilder::with_seed).
    ///
    /// This is the value delivered to systems as `RunContext::simulation_seed`
    /// on the root scheduler and every shared sub-scheduler. Nested models are
    /// isolated worlds and report the seed configured by their own builders.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Whether the seed was set on the builder.
    pub(crate) fn has_explicit_seed(&self) -> bool {
        self.has_explicit_seed
    }

    /// Runs one simulation tick.
    ///
    /// Nested models are isolated worlds. Each nested child completes its own
    /// `tick`, then its bridge writes any parent-facing effects, and only then
    /// does the root scheduler run (see
    /// [`with_parallel_nested_models`](crate::model::ModelBuilder::with_parallel_nested_models)
    /// for ticking children in parallel).
    ///
    /// # Errors
    /// The first error of a system, child or bridge. A failed tick keeps the
    /// effects of the stages that ran before the failure, does not advance
    /// [`tick_count`](Self::tick_count), and can leave children at different
    /// tick counts. Calling `tick` again runs the same tick number again, with
    /// the same random numbers, on the state the failed tick left.
    ///
    /// [`ExecutionError::ReentrantTick`] if called from a bridge of this model
    /// during its tick.
    pub fn tick(&mut self) -> ECSResult<()> {
        let _span = crate::span!("Model::tick", tick = self.tick_count);
        if self.in_tick {
            return Err(ECSError::from(ExecutionError::ReentrantTick));
        }
        let tick = TickInProgress::start(self);
        with_outside_context(|| tick.model.run_tick())
    }

    fn run_tick(&mut self) -> ECSResult<()> {
        self.ecs.begin_tick()?;
        let result = self.run_scopes();
        let end_result = self.ecs.end_tick();
        result.and(end_result)?;
        self.tick_count += 1;
        Ok(())
    }

    /// Sub-schedulers, nested models and the root scheduler, in this order.
    fn run_scopes(&mut self) -> ECSResult<()> {
        let tick = self.tick_count;
        let ecs = self.ecs.world_ref();
        let agents = &mut self.agents;
        let mut deliver =
            |events: &CommandEvents| lifecycle::deliver(agents, &self.ecs, self.seed, tick, events);
        for sub in &mut self.sub_schedulers {
            sub.scheduler_mut().run_with_context_and_lifecycle_events(
                ecs,
                self.seed,
                tick,
                &mut deliver,
            )?;
        }

        self.tick_nested_models()?;

        let ecs = self.ecs.world_ref();
        let agents = &mut self.agents;
        self.scheduler
            .run_with_context_and_lifecycle_events(ecs, self.seed, tick, |events| {
                lifecycle::deliver(agents, &self.ecs, self.seed, tick, events)
            })?;
        self.drain_and_deliver()?;
        Ok(())
    }

    /// Applies the queued commands and delivers their events to the agent
    /// registry and the hooks.
    fn drain_and_deliver(&mut self) -> ECSResult<CommandEvents> {
        match self.ecs.apply_deferred_commands_with_events() {
            Ok(events) => {
                self.deliver(&events)?;
                Ok(events)
            }
            Err(failure) => {
                self.deliver(&failure.events)?;
                Err(failure.error)
            }
        }
    }

    fn deliver(&mut self, events: &CommandEvents) -> ECSResult<()> {
        lifecycle::deliver(
            &mut self.agents,
            &self.ecs,
            self.seed,
            self.tick_count,
            events,
        )
    }

    /// Applies the commands deferred so far, registers spawned and removed
    /// agents, and calls their hooks.
    ///
    /// Ticks do this at every boundary. Call it between ticks to make commands
    /// deferred through [`ecs`](Self::ecs) take effect at once.
    ///
    /// # Errors
    /// The error of the first command that fails. The events of the commands
    /// before it are delivered, and those after it stay queued.
    pub fn apply_deferred_commands(&mut self) -> ECSResult<CommandEvents> {
        with_outside_context(|| self.drain_and_deliver())
    }

    /// Applies one command at once, after the commands queued before it, and
    /// delivers its events. A command that fails is not queued.
    fn apply_now(&mut self, command: Command) -> ECSResult<CommandEvents> {
        with_outside_context(|| {
            self.drain_and_deliver()?;
            match self.ecs.apply_now(command) {
                Ok(events) => {
                    self.deliver(&events)?;
                    Ok(events)
                }
                Err(failure) => {
                    self.deliver(&failure.events)?;
                    Err(failure.error)
                }
            }
        })
    }

    fn tick_nested_models(&mut self) -> ECSResult<()> {
        if self.nested_models.is_empty() {
            return Ok(());
        }
        let parallel = self.parallel_nested_models;
        let mut taken = TakenNestedModels::take(self);
        let TakenNestedModels { parent, models } = &mut taken;
        if parallel {
            let results: Vec<ECSResult<()>> =
                models.par_iter_mut().map(NestedModel::tick).collect();
            for (nested, result) in models.iter_mut().zip(results) {
                result?;
                nested.run_bridge(parent)?;
            }
        } else {
            for nested in models {
                nested.tick()?;
                nested.run_bridge(parent)?;
            }
        }
        Ok(())
    }

    /// Runs `n` ticks, stopping on the first error.
    pub fn run(&mut self, n: u64) -> ECSResult<()> {
        for _ in 0..n {
            self.tick()?;
        }
        Ok(())
    }

    /// Returns the ECS manager.
    ///
    /// [`ECSManager::apply_deferred_commands`] on it does not call agent hooks
    /// at once: the model delivers the events at its next drain. Use
    /// [`Model::apply_deferred_commands`] instead.
    pub fn ecs(&self) -> &ECSManager {
        &self.ecs
    }

    /// Returns the shared environment.
    pub fn environment(&self) -> &Arc<Environment> {
        &self.environment
    }

    /// Returns the agent registry.
    pub fn agents(&self) -> &AgentRegistry {
        &self.agents
    }

    /// Spawns a single-column batch of agents at once and returns the created
    /// entities.
    ///
    /// Commands queued before the call are applied first.
    ///
    /// The column is carried as one `Vec<T>` end to end - no per-value boxing
    /// - and applied through the columnar bulk-spawn path.
    ///
    /// # Errors
    /// An error means that no agent of the batch was spawned; it is returned
    /// for the batch itself and for commands queued before it.
    pub fn spawn_agent_batch<T>(
        &mut self,
        template_name: &str,
        component_id: crate::ComponentID,
        values: Vec<T>,
    ) -> Result<Vec<Entity>, super::error::ModelError>
    where
        T: Any + Send + 'static,
    {
        let len = values.len();
        self.spawn_agent_batch_erased(template_name, vec![(component_id, Box::new(values))], len)
    }

    /// Spawns one batch of agents, setting every supplied component column on
    /// the same entities.
    ///
    /// Taking the columns together is what allows an agent to be modelled as
    /// several small components rather than one wide struct: a query then names
    /// only the columns it reads, instead of dragging every field of a combined
    /// struct through cache. Spawning one batch per column would create one set
    /// of entities per column instead.
    pub(crate) fn spawn_agent_batch_erased(
        &mut self,
        template_name: &str,
        columns: Vec<(crate::ComponentID, Box<dyn Any + Send>)>,
        len: usize,
    ) -> Result<Vec<Entity>, super::error::ModelError> {
        let template_id = self.agents.id(template_name)?;
        let mut builder = self.agents.get(template_name)?.batch(len)?;
        for (component_id, values) in columns {
            builder = builder.set_erased_column(component_id, values, len)?;
        }
        let batch = builder.into_spawn_batch();
        let mut events = self.apply_now(Command::SpawnBatchTagged { batch, template_id })?;
        // Exactly one batch command was applied.
        let batch = events.spawned_batches.pop();
        Ok(batch.map(|batch| batch.entities).unwrap_or_default())
    }

    /// Despawns a batch of agents at once.
    ///
    /// Commands queued before the call are applied first. Agents of any
    /// template are removed and their hooks called; entities that are already
    /// dead are skipped.
    ///
    /// # Errors
    /// An error means that no entity of the batch was despawned.
    pub fn despawn_agent_batch(
        &mut self,
        template_name: &str,
        entities: Vec<Entity>,
    ) -> Result<(), super::error::ModelError> {
        self.agents.id(template_name)?;
        self.apply_now(Command::DespawnBatch { entities })?;
        Ok(())
    }

    /// Returns isolated nested child models.
    pub fn nested_models(&self) -> &[NestedModel] {
        &self.nested_models
    }

    /// Returns successful tick count.
    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    /// Returns the environment boundary ID.
    pub fn environment_boundary_id(&self) -> BoundaryID {
        self.environment_boundary_id
    }

    /// Returns the messaging boundary ID.
    #[cfg(feature = "messaging")]
    pub fn message_boundary_id(&self) -> BoundaryID {
        self.message_boundary_id
    }

    /// Returns the message registry.
    #[cfg(feature = "messaging")]
    pub fn message_registry(&self) -> &Arc<crate::messaging::MessageRegistry> {
        &self.message_registry
    }

    /// Returns true when any root or sub-scheduler system uses the GPU backend.
    pub fn has_gpu_systems(&self) -> bool {
        self.scheduler.has_gpu_systems()
            || self
                .sub_schedulers
                .iter()
                .any(|sub| sub.scheduler().has_gpu_systems())
            || self
                .nested_models
                .iter()
                .any(|nested| nested.model().has_gpu_systems())
    }

    /// Renders root and sub-scheduler plans as human-readable text.
    pub fn execution_plan_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(&mut out, "[root]");
        let _ = writeln!(&mut out, "{}", PlanDisplay(&self.scheduler));
        for sub in &self.sub_schedulers {
            let _ = writeln!(&mut out, "[{}]", sub.name());
            let _ = writeln!(&mut out, "{}", PlanDisplay(sub.scheduler()));
        }
        out
    }

    /// Renders root and sub-scheduler plans as DOT text.
    pub fn execution_plan_dot(&self) -> String {
        let mut out = String::from("digraph model_execution_plan {\n");
        let _ = writeln!(&mut out, "  subgraph cluster_root {{");
        let root = DotExport(&self.scheduler).to_string();
        for line in root
            .lines()
            .filter(|line| !line.starts_with("digraph") && *line != "}")
        {
            let _ = writeln!(&mut out, "  {line}");
        }
        let _ = writeln!(&mut out, "  }}");
        for (idx, sub) in self.sub_schedulers.iter().enumerate() {
            let _ = writeln!(&mut out, "  subgraph cluster_sub_{idx} {{");
            let _ = writeln!(&mut out, "    label=\"{}\";", dot_escape(sub.name()));
            let dot = DotExport(sub.scheduler()).to_string();
            for line in dot
                .lines()
                .filter(|line| !line.starts_with("digraph") && *line != "}")
            {
                let _ = writeln!(&mut out, "  {line}");
            }
            let _ = writeln!(&mut out, "  }}");
        }
        out.push_str("}\n");
        out
    }
}

/// Marks a model as ticking; the mark is removed on drop, also on unwind.
struct TickInProgress<'a> {
    model: &'a mut Model,
}

impl<'a> TickInProgress<'a> {
    fn start(model: &'a mut Model) -> Self {
        model.in_tick = true;
        Self { model }
    }
}

impl Drop for TickInProgress<'_> {
    fn drop(&mut self) {
        self.model.in_tick = false;
    }
}

/// The nested models of a parent, moved out so that bridges can borrow the
/// parent; they are put back on drop, also on unwind.
struct TakenNestedModels<'a> {
    parent: &'a mut Model,
    models: Vec<NestedModel>,
}

impl<'a> TakenNestedModels<'a> {
    fn take(parent: &'a mut Model) -> Self {
        let models = std::mem::take(&mut parent.nested_models);
        Self { parent, models }
    }
}

impl Drop for TakenNestedModels<'_> {
    fn drop(&mut self) {
        self.parent.nested_models = std::mem::take(&mut self.models);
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
