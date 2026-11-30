//! Fluent builder for [`Model`].

use std::collections::HashSet;
use std::sync::{Arc, RwLock};

use crate::agents::{AgentRegistry, AgentTemplate, AgentTemplateHandle};
use crate::engine::activation::ActivationOrder;
use crate::engine::boundary::{BoundaryHandleId, BoundaryResource};
use crate::engine::channel_allocator::ChannelAllocator;
use crate::engine::component::ComponentRegistry;
use crate::engine::entity::EntityShards;
use crate::engine::manager::ECSManager;
use crate::engine::scheduler::Scheduler;
use crate::engine::systems::System;
use crate::engine::types::{BoundaryID, ChannelID, SystemID};
use crate::environment::{EnvKey, EnvValue, EnvironmentBoundary, EnvironmentBuilder};
use crate::space::{
    ContinuousSpace2D, ContinuousSpaceHandle, GridGeometry, GridSpace2D, GridSpaceHandle,
};
use crate::ECSResult;

#[cfg(feature = "messaging")]
use crate::messaging::{MessageBufferSet, MessageRegistry};

use super::error::ModelError;
use super::model::Model;
use super::nested::NestedModel;
use super::sub_scheduler::SubScheduler;

#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "messaging")]
mod messages;
mod populations;
#[cfg(test)]
mod tests;
mod validate;

#[cfg(feature = "gpu")]
use gpu::PendingGpuResource;
use populations::PendingAgentPopulation;

/// Fluent builder for top-level models.
///
/// Model-owned boundary resources are registered in a private deterministic
/// order. Public pre-build helpers such as
/// [`environment_boundary_id`](Self::environment_boundary_id) and
/// [`message_boundary_id`](Self::message_boundary_id) are derived from that
/// registry, and `build` asserts that the IDs returned by `ECSManager` match
/// the planned order.
pub struct ModelBuilder {
    channel_allocator: ChannelAllocator,
    model_boundaries: ModelBoundaryRegistry,
    component_registry: Option<Arc<RwLock<ComponentRegistry>>>,
    shards: Option<EntityShards>,
    scheduler: Scheduler,
    /// Global RNG seed applied to the root scheduler and every shared
    /// sub-scheduler at build time. Nested models keep their own seed.
    seed: Option<u64>,
    sub_schedulers: Vec<SubScheduler>,
    nested_models: Vec<NestedModel>,
    parallel_nested_models: bool,
    environment_builder: EnvironmentBuilder,
    agents: AgentRegistry,
    pending_agent_populations: Vec<PendingAgentPopulation>,
    boundary_resources: Vec<RegisterBoundary>,
    #[cfg(feature = "messaging")]
    message_registry: MessageRegistry,
    /// GPU resources; their ids are their positions.
    #[cfg(feature = "gpu")]
    gpu_resources: Vec<PendingGpuResource>,
}

/// Registers a boundary resource on the world of a model.
type RegisterBoundary = Box<dyn FnOnce(&ECSManager) -> ECSResult<BoundaryID> + Send>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelBoundaryKind {
    Environment,
    #[cfg(feature = "messaging")]
    Messages,
}

#[derive(Clone, Debug)]
struct ModelBoundaryRegistry {
    order: Vec<ModelBoundaryKind>,
}

impl ModelBoundaryRegistry {
    fn new() -> Self {
        #[cfg(feature = "messaging")]
        let order = vec![ModelBoundaryKind::Environment, ModelBoundaryKind::Messages];
        #[cfg(not(feature = "messaging"))]
        let order = vec![ModelBoundaryKind::Environment];
        Self { order }
    }

    fn len(&self) -> usize {
        self.order.len()
    }

    fn id_of(&self, kind: ModelBoundaryKind) -> BoundaryID {
        self.order
            .iter()
            .position(|candidate| *candidate == kind)
            .expect("model boundary kind must be registered") as BoundaryID
    }
}

impl ModelBuilder {
    /// Creates a builder with empty defaults.
    pub fn new() -> Self {
        Self {
            channel_allocator: ChannelAllocator::new(),
            model_boundaries: ModelBoundaryRegistry::new(),
            component_registry: None,
            shards: None,
            scheduler: Scheduler::new(),
            seed: None,
            sub_schedulers: Vec::new(),
            nested_models: Vec::new(),
            parallel_nested_models: false,
            environment_builder: EnvironmentBuilder::new(),
            agents: AgentRegistry::new(),
            pending_agent_populations: Vec::new(),
            boundary_resources: Vec::new(),
            #[cfg(feature = "messaging")]
            message_registry: MessageRegistry::new(),
            #[cfg(feature = "gpu")]
            gpu_resources: Vec::new(),
        }
    }

    /// Overrides the component registry.
    pub fn with_component_registry(mut self, registry: Arc<RwLock<ComponentRegistry>>) -> Self {
        self.component_registry = Some(registry);
        self
    }

    /// Overrides entity shards.
    pub fn with_shards(mut self, shards: EntityShards) -> Self {
        self.shards = Some(shards);
        self
    }

    /// Adds the keys of an environment builder to the model's environment.
    /// The defaults of `environment` replace those of keys that are already
    /// registered.
    ///
    /// # Errors
    /// [`ModelError::Environment`] if a key is registered with another type.
    pub fn with_environment(mut self, environment: EnvironmentBuilder) -> Result<Self, ModelError> {
        self.environment_builder.merge(environment)?;
        Ok(self)
    }

    /// Sets the global RNG seed for the model.
    ///
    /// The seed is applied to the root scheduler and every shared sub-scheduler
    /// during [`build`](Self::build), where it reaches systems as
    /// `RunContext::simulation_seed`. Combined with `DetRng::from_context`, this
    /// makes model draws reproducible for a given seed independently of the
    /// thread count. Nested models are isolated worlds and keep the seed
    /// configured by their own builders.
    ///
    /// A model without a seed uses `0`. It cannot be nested in another model:
    /// see [`with_nested_model`](Self::with_nested_model).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Boundary ID that will hold the model environment after build.
    pub fn environment_boundary_id(&self) -> BoundaryID {
        self.model_boundaries.id_of(ModelBoundaryKind::Environment)
    }

    /// Registers an environment key and returns its typed handle.
    ///
    /// Registering a key again with the same type returns the same handle and
    /// replaces the default value.
    ///
    /// # Errors
    /// [`ModelError::Environment`] if the key is empty or registered with
    /// another type; the registered keys stay as they are.
    pub fn register_environment<T>(
        &mut self,
        key: &'static str,
        default: T,
    ) -> Result<EnvKey<T>, ModelError>
    where
        T: EnvValue,
    {
        self.environment_builder
            .register_key(key, default, &mut self.channel_allocator)
            .map_err(ModelError::from)
    }

    /// Registers a boundary resource and returns its typed id.
    ///
    /// `create` receives the model's channel allocator, so that the resource
    /// can own channels no other part of the model uses. Resources are
    /// registered on the model's world by [`build`](Self::build).
    ///
    /// # Errors
    /// The error of `create`.
    pub fn register_boundary_resource<R, F>(
        &mut self,
        create: F,
    ) -> Result<BoundaryHandleId<R>, ModelError>
    where
        R: BoundaryResource + 'static,
        F: FnOnce(&mut ChannelAllocator) -> Result<R, ModelError>,
    {
        let resource = create(&mut self.channel_allocator)?;
        let id = self.model_boundaries.len() + self.boundary_resources.len();
        self.boundary_resources
            .push(Box::new(move |ecs| ecs.register_boundary(resource)));
        Ok(BoundaryHandleId::new(id as BoundaryID))
    }

    /// Registers a [`ContinuousSpace2D`] and returns its handle.
    ///
    /// # Errors
    /// [`ModelError::Ecs`] if no channel is left.
    pub fn register_continuous_space(
        &mut self,
        geometry: GridGeometry,
    ) -> Result<ContinuousSpaceHandle, ModelError> {
        let channel = self.channel_allocator.alloc()?;
        let boundary =
            self.register_boundary_resource(|_| Ok(ContinuousSpace2D::new(geometry, channel)))?;
        Ok(ContinuousSpaceHandle::new(boundary, channel))
    }

    /// Registers a [`GridSpace2D`] and returns its handle.
    ///
    /// # Errors
    /// [`ModelError::Ecs`] if no channel is left.
    pub fn register_grid_space(
        &mut self,
        geometry: GridGeometry,
    ) -> Result<GridSpaceHandle, ModelError> {
        let channel = self.channel_allocator.alloc()?;
        let claims = self.channel_allocator.alloc()?;
        let boundary =
            self.register_boundary_resource(|_| Ok(GridSpace2D::new(geometry, channel, claims)))?;
        Ok(GridSpaceHandle::new(boundary, channel, claims))
    }

    /// Adds a root scheduler system.
    pub fn with_system<S: System + 'static>(mut self, system: S) -> Self {
        self.scheduler.add_system(system);
        self
    }

    /// Makes the root system `dependent` run in a later stage than the root
    /// system `dependency`; see [`Scheduler::add_ordering`].
    pub fn with_ordering(mut self, dependent: SystemID, dependency: SystemID) -> Self {
        self.scheduler.add_ordering(dependent, dependency);
        self
    }

    /// Sets the activation order of a root system; see
    /// [`Scheduler::set_activation_order`].
    pub fn with_activation_order(mut self, system: SystemID, order: ActivationOrder) -> Self {
        self.scheduler.set_activation_order(system, order);
        self
    }

    /// Lets root systems access components and environment values they did not
    /// declare; see [`Scheduler::allow_undeclared_access`].
    pub fn allow_undeclared_access(mut self, allow: bool) -> Self {
        self.scheduler.allow_undeclared_access(allow);
        self
    }

    /// Adds an already-built sub-scheduler.
    pub fn with_sub_scheduler(mut self, sub_scheduler: SubScheduler) -> Self {
        self.sub_schedulers.push(sub_scheduler);
        self
    }

    /// Adds an isolated nested child model.
    ///
    /// The child must have been built with [`with_seed`](Self::with_seed):
    /// `build` returns [`ModelError::NestedSeedNotSet`] otherwise. Children
    /// with equal seeds draw equal random numbers; replicas that should differ
    /// need different seeds.
    pub fn with_nested_model(mut self, nested_model: NestedModel) -> Self {
        self.nested_models.push(nested_model);
        self
    }

    /// Ticks nested models in parallel (`false` by default).
    ///
    /// By default each child ticks and then runs its bridge before the next
    /// child ticks. In parallel, all children tick first and their bridges run
    /// afterwards, in registration order. The results are the same unless
    ///
    /// - a child or its bridge fails: the children after it have ticked;
    /// - children share state outside their models (for example a captured
    ///   `Arc`), or a bridge changes such state: no order between the children
    ///   is defined.
    pub fn with_parallel_nested_models(mut self, parallel: bool) -> Self {
        self.parallel_nested_models = parallel;
        self
    }

    /// Registers an agent template and returns its handle, through which
    /// systems spawn and despawn agents.
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # use std::sync::{Arc, RwLock};
    /// use syren::agents::AgentTemplate;
    /// use syren::model::ModelBuilder;
    /// use syren::{AccessSets, ComponentRegistry, FnSystem};
    ///
    /// let mut registry = ComponentRegistry::new();
    /// let age = registry.register::<u32>()?;
    /// let mut builder =
    ///     ModelBuilder::new().with_component_registry(Arc::new(RwLock::new(registry)));
    /// let person = builder.register_agent_template(
    ///     AgentTemplate::builder("person").with_component::<u32>(age)?.build(),
    /// )?;
    /// let id = person.id();
    /// let mut model = builder
    ///     .with_system(FnSystem::new(1, "births", AccessSets::default(), move |ecs| {
    ///         person.batch(100)?.set_column(age, vec![0u32; 100])?.spawn(ecs)
    ///     }))
    ///     .build()?;
    /// model.run(2)?;
    /// assert_eq!(model.agents().entities(id).len(), 200);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// [`ModelError::Agent`] if the name is taken. The components of the
    /// template are checked by [`build`](Self::build).
    pub fn register_agent_template(
        &mut self,
        template: AgentTemplate,
    ) -> Result<AgentTemplateHandle, ModelError> {
        Ok(self.agents.register(template)?)
    }

    /// Registers an agent template; see
    /// [`register_agent_template`](Self::register_agent_template).
    ///
    /// # Errors
    /// [`ModelError::Agent`] if the name is taken.
    pub fn with_agent_template(mut self, template: AgentTemplate) -> Result<Self, ModelError> {
        self.register_agent_template(template)?;
        Ok(self)
    }

    /// Builds the model and validates all schedulers.
    pub fn build(mut self) -> Result<Model, ModelError> {
        let registry = self
            .component_registry
            .unwrap_or_else(|| Arc::new(RwLock::new(ComponentRegistry::new())));
        registry
            .write()
            .map_err(|_| ModelError::LockPoisoned("component registry"))?
            .freeze();
        validate::validate_templates(&self.agents, &registry)?;

        let shards = match self.shards {
            Some(shards) => shards,
            None => EntityShards::new(crate::engine::entity::DEFAULT_SHARDS)?,
        };

        let environment = self
            .environment_builder
            .build_with_allocator(&mut self.channel_allocator)?;
        let environment_channels: HashSet<ChannelID> =
            environment.all_channel_ids().into_iter().collect();

        #[cfg(feature = "messaging")]
        let message_channels: HashSet<ChannelID> = self
            .message_registry
            .descriptors()
            .iter()
            .map(|d| d.channel_id)
            .collect();
        #[cfg(not(feature = "messaging"))]
        let message_channels: HashSet<ChannelID> = HashSet::new();

        validate::validate_unique_sub_scheduler_names(&self.sub_schedulers)?;
        validate::validate_unique_system_ids(&self.scheduler, &self.sub_schedulers)?;
        validate::validate_nested_seeds(&self.nested_models)?;

        self.scheduler.try_rebuild()?;
        let seed = self.seed.unwrap_or(0);
        self.scheduler.set_seed(seed);
        for sub in &mut self.sub_schedulers {
            sub.scheduler_mut().try_rebuild()?;
            sub.scheduler_mut().set_seed(seed);
        }

        validate::validate_channel_scope(
            &self.scheduler,
            &self.sub_schedulers,
            &environment_channels,
            &message_channels,
        )?;

        #[cfg(feature = "gpu")]
        {
            gpu::validate_uniforms(&self.scheduler, &self.gpu_resources)?;
            for sub in &self.sub_schedulers {
                gpu::validate_uniforms(sub.scheduler(), &self.gpu_resources)?;
            }
        }

        let ecs = ECSManager::with_registry(shards, registry);
        ecs.attach_environment(Arc::clone(&environment))?;
        ecs.collect_undelivered_events();
        ecs.world_ref().with_exclusive(|data| {
            let capacity = |(_, template): (_, &AgentTemplateHandle)| template.capacity();
            data.set_expected_rows(
                self.agents
                    .iter()
                    .map(|t| capacity(t).unwrap_or(0))
                    .collect(),
            );
            Ok(())
        })?;

        #[cfg(feature = "gpu")]
        gpu::register_resources(&ecs, &environment, self.gpu_resources)?;

        let environment_boundary_id =
            ecs.register_boundary(EnvironmentBoundary::new(Arc::clone(&environment)))?;
        debug_assert_eq!(
            environment_boundary_id,
            self.model_boundaries.id_of(ModelBoundaryKind::Environment)
        );

        #[cfg(feature = "messaging")]
        let (message_boundary_id, message_registry) = {
            self.message_registry.freeze();
            let message_registry = Arc::new(self.message_registry);
            let message_boundary_id =
                ecs.register_boundary(MessageBufferSet::new(Arc::clone(&message_registry))?)?;
            debug_assert_eq!(
                message_boundary_id,
                self.model_boundaries.id_of(ModelBoundaryKind::Messages)
            );
            (message_boundary_id, message_registry)
        };

        for (i, register) in self.boundary_resources.into_iter().enumerate() {
            let id = register(&ecs)?;
            debug_assert_eq!(id as usize, self.model_boundaries.len() + i);
        }

        self.agents.seal();

        let mut model = Model {
            ecs,
            environment,
            agents: self.agents,
            scheduler: self.scheduler,
            seed,
            has_explicit_seed: self.seed.is_some(),
            sub_schedulers: self.sub_schedulers,
            nested_models: self.nested_models,
            parallel_nested_models: self.parallel_nested_models,
            in_tick: false,
            environment_boundary_id,
            #[cfg(feature = "messaging")]
            message_boundary_id,
            #[cfg(feature = "messaging")]
            message_registry,
            tick_count: 0,
        };

        populations::spawn(&mut model, self.pending_agent_populations)?;
        Ok(model)
    }
}

impl Default for ModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}
