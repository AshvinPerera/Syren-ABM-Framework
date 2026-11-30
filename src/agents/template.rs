//! Named, typed agent-class definitions.
//!
//! ## Design
//!
//! [`AgentTemplate`] is the central descriptor for a class of agents. It records:
//!
//! * a human-readable name,
//! * the [`Signature`] of components every agent of this class carries,
//! * a default-value factory for every component in the signature,
//! * optional lifecycle [`SpawnHook`] and [`DespawnHook`] callbacks.
//!
//! Templates are constructed with [`AgentTemplateBuilder`] (via
//! [`AgentTemplate::builder`]) and registered in an [`crate::agents::AgentRegistry`] before
//! simulation start, which returns a shared [`AgentTemplateHandle`].
//!
//! ## No new storage
//!
//! `AgentTemplate` adds no ECS storage of its own. Every agent it describes
//! is a plain ECS entity living in the archetype determined by the template's
//! [`Signature`].

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::Arc;

use crate::engine::commands::Command;
use crate::engine::component::{ComponentRegistry, Signature};
use crate::engine::error::ECSResult;
use crate::engine::manager::ECSReference;
use crate::engine::types::{AgentTemplateId, ComponentID};
use crate::Entity;

use super::error::{AgentError, AgentResult};
use super::hooks::{DespawnBatchHook, DespawnHook, SpawnBatchHook, SpawnHook};

/// Factory closure that produces a heap-allocated default component value.
///
/// Stored per-[`ComponentID`] inside [`AgentTemplate`]. Invoked during spawn
/// to fill in component slots that the caller did not explicitly override.
///
/// The returned [`Box<dyn Any + Send>`] must contain the concrete component
/// type registered for the corresponding [`ComponentID`].
pub type DefaultFactory = Box<dyn Fn() -> Box<dyn Any + Send> + Send + Sync>;

/// Factory closure that produces a whole default **column** for batch spawns.
///
/// Given a row count `n`, returns a `Box<dyn Any + Send>` containing a
/// `Vec<T>` of `n` default values, where `T` is the component type
/// registered for the corresponding [`ComponentID`]. Batch spawning uses
/// this instead of invoking the per-value [`DefaultFactory`] `n` times and
/// boxing each result individually.
pub type ColumnFactory = Box<dyn Fn(usize) -> Box<dyn Any + Send> + Send + Sync>;

/// Default values of one component of a template.
pub(crate) struct ComponentDefault {
    pub(crate) type_id: TypeId,
    pub(crate) type_name: &'static str,
    /// Produces one value, for single spawns.
    pub(crate) value: DefaultFactory,
    /// Produces a whole column, for batch spawns.
    pub(crate) column: ColumnFactory,
}

/// Named, typed descriptor for a class of agents.
///
/// Registered once, through `ModelBuilder::register_agent_template` or [`AgentRegistry::register`](super::registry::AgentRegistry::register),
/// which return an [`AgentTemplateHandle`]. A template that is not registered
/// can neither spawn nor despawn agents.
///
/// # Invariants
///
/// * Every [`ComponentID`] set in `signature` has a corresponding entry in
///   `defaults`.
/// * `name` is unique within an [`crate::agents::AgentRegistry`] (enforced by the registry).
pub struct AgentTemplate {
    pub(crate) id: Option<AgentTemplateId>,
    pub(crate) name: String,
    pub(crate) signature: Signature,
    /// Defaults of every component in `signature`.
    pub(crate) defaults: HashMap<ComponentID, ComponentDefault>,
    pub(crate) on_spawn: Option<SpawnHook>,
    pub(crate) on_despawn: Option<DespawnHook>,
    pub(crate) on_spawn_batch: Option<SpawnBatchHook>,
    pub(crate) on_despawn_batch: Option<DespawnBatchHook>,
    pub(crate) capacity: Option<usize>,
}

impl AgentTemplate {
    /// Returns a builder for a new template with the given name.
    ///
    /// Call [`AgentTemplateBuilder::build`] to finalise.
    pub fn builder(name: impl Into<String>) -> AgentTemplateBuilder {
        AgentTemplateBuilder {
            name: name.into(),
            signature: Signature::default(),
            defaults: HashMap::new(),
            on_spawn: None,
            on_despawn: None,
            on_spawn_batch: None,
            on_despawn_batch: None,
            capacity: None,
        }
    }

    /// Returns an [`AgentSpawner`](super::spawner::AgentSpawner) seeded with
    /// this template's defaults.
    ///
    /// The spawner accepts per-instance overrides before issuing a deferred
    /// `Command::Spawn`.
    pub fn spawner(&self) -> super::spawner::AgentSpawner<'_> {
        super::spawner::AgentSpawner::new(self)
    }

    /// Returns an [`AgentBatch`](super::batch::AgentBatch) seeded with this template.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::UnregisteredTemplate`] if this template has not
    /// been registered and therefore has no stable template id for lifecycle
    /// hook routing.
    pub fn batch(&self, count: usize) -> AgentResult<super::batch::AgentBatch<'_>> {
        let id = self.registered_id()?;
        Ok(super::batch::AgentBatch::new(self, id, count))
    }

    /// Enqueues the despawn of an agent.
    ///
    /// The entity is removed when deferred commands are drained; the model then
    /// calls the `on_despawn` hook of the template the agent was spawned from.
    ///
    /// # Errors
    /// [`AgentError::UnregisteredTemplate`] if this template has not been
    /// registered.
    pub fn despawn(&self, ecs: ECSReference<'_>, entity: Entity) -> ECSResult<()> {
        self.registered_id()?;
        ecs.defer(Command::Despawn { entity })
    }

    /// Checks that the template has components, and that each is registered
    /// with the template's type.
    ///
    /// # Errors
    /// [`AgentError::EmptyTemplate`], [`AgentError::UnregisteredComponent`] or
    /// [`AgentError::ComponentTypeMismatch`].
    pub fn check_components(&self, components: &ComponentRegistry) -> AgentResult<()> {
        if self.defaults.is_empty() {
            return Err(AgentError::EmptyTemplate(self.name.clone()));
        }
        for component_id in self.signature.iterate_over_components() {
            let found = &self.defaults[&component_id];
            let Some(registered) = components.description_by_component_id(component_id) else {
                return Err(AgentError::UnregisteredComponent {
                    template: self.name.clone(),
                    component_id,
                });
            };
            if registered.type_id != found.type_id {
                return Err(AgentError::ComponentTypeMismatch {
                    template: self.name.clone(),
                    component_id,
                    registered: registered.name,
                    found: found.type_name,
                });
            }
        }
        Ok(())
    }

    /// The id assigned by the registry.
    pub(crate) fn registered_id(&self) -> AgentResult<AgentTemplateId> {
        self.id
            .ok_or_else(|| AgentError::UnregisteredTemplate(self.name.clone()))
    }

    /// Returns the template's human-readable name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the [`Signature`] describing every component an agent of this
    /// class carries.
    #[inline]
    pub fn signature(&self) -> &Signature {
        &self.signature
    }

    /// Returns `true` if `component_id` is part of this template's signature.
    #[inline]
    pub fn has_component(&self, component_id: ComponentID) -> AgentResult<bool> {
        self.signature
            .try_has(component_id)
            .map_err(|_| AgentError::invalid_component_id(component_id))
    }

    /// Returns the spawn hook, if one was registered.
    #[inline]
    pub fn on_spawn(&self) -> Option<&SpawnHook> {
        self.on_spawn.as_ref()
    }

    /// Returns the despawn hook, if one was registered.
    #[inline]
    pub fn on_despawn(&self) -> Option<&DespawnHook> {
        self.on_despawn.as_ref()
    }

    /// Returns the batch spawn hook, if one was registered.
    #[inline]
    pub fn on_spawn_batch(&self) -> Option<&SpawnBatchHook> {
        self.on_spawn_batch.as_ref()
    }

    /// Returns the batch despawn hook, if one was registered.
    #[inline]
    pub fn on_despawn_batch(&self) -> Option<&DespawnBatchHook> {
        self.on_despawn_batch.as_ref()
    }

    /// Returns the registry-assigned template id, if registered.
    #[inline]
    pub fn id(&self) -> Option<AgentTemplateId> {
        self.id
    }

    /// Returns the optional expected population capacity.
    #[inline]
    pub fn capacity(&self) -> Option<usize> {
        self.capacity
    }
}

/// Shared handle of a registered [`AgentTemplate`].
///
/// Cheap to clone and usable in systems, for example to spawn batches of
/// agents during a tick. Dereferences to the template.
#[derive(Clone, Debug)]
pub struct AgentTemplateHandle {
    template: Arc<AgentTemplate>,
    id: AgentTemplateId,
}

impl AgentTemplateHandle {
    pub(crate) fn new(template: AgentTemplate, id: AgentTemplateId) -> Self {
        Self {
            template: Arc::new(template),
            id,
        }
    }

    /// Returns the id assigned by the registry.
    #[inline]
    pub fn id(&self) -> AgentTemplateId {
        self.id
    }
}

impl std::ops::Deref for AgentTemplateHandle {
    type Target = AgentTemplate;

    fn deref(&self) -> &AgentTemplate {
        &self.template
    }
}

// Manual Debug - DefaultFactory is not Debug.
impl std::fmt::Debug for AgentTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentTemplate")
            .field("name", &self.name)
            .field("component_count", &self.defaults.len())
            .finish_non_exhaustive()
    }
}

// -- Builder ------------------------------------------------------------------

/// Fluent constructor for [`AgentTemplate`].
///
/// Obtain via [`AgentTemplate::builder`].
pub struct AgentTemplateBuilder {
    name: String,
    signature: Signature,
    defaults: HashMap<ComponentID, ComponentDefault>,
    on_spawn: Option<SpawnHook>,
    on_despawn: Option<DespawnHook>,
    on_spawn_batch: Option<SpawnBatchHook>,
    on_despawn_batch: Option<DespawnBatchHook>,
    capacity: Option<usize>,
}

impl AgentTemplateBuilder {
    /// Registers a component in the template's signature using the type's
    /// [`Default`] implementation as the factory.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::DuplicateComponent`] if `id` is already in the
    /// signature.
    pub fn with_component<T>(self, id: ComponentID) -> AgentResult<Self>
    where
        T: Any + Default + Send + 'static,
    {
        self.with_component_factory(id, T::default)
    }

    /// Registers a component with an explicit typed factory closure.
    ///
    /// Use this when the component's meaningful default differs from its
    /// [`Default`] implementation, or when [`Default`] is not implemented.
    ///
    /// The factory is typed (returns `T`, not a box) so the template can
    /// derive both the per-value default used by single spawns and the
    /// columnar default (`Vec<T>`) used by batch spawns. It is called only for
    /// components whose value the caller did not supply.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::DuplicateComponent`] if `id` is already in the
    /// signature.
    pub fn with_component_factory<T, F>(mut self, id: ComponentID, factory: F) -> AgentResult<Self>
    where
        T: Any + Send + 'static,
        F: Fn() -> T + Send + Sync + 'static,
    {
        if self
            .signature
            .try_has(id)
            .map_err(|_| AgentError::invalid_component_id(id))?
        {
            return Err(AgentError::DuplicateComponent(id));
        }
        self.signature
            .try_set(id)
            .map_err(|_| AgentError::invalid_component_id(id))?;
        let factory = Arc::new(factory);
        let per_value = Arc::clone(&factory);
        let default = ComponentDefault {
            type_id: TypeId::of::<T>(),
            type_name: std::any::type_name::<T>(),
            value: Box::new(move || Box::new(per_value())),
            column: Box::new(move |count| {
                Box::new((0..count).map(|_| factory()).collect::<Vec<T>>())
            }),
        };
        self.defaults.insert(id, default);
        Ok(self)
    }

    /// Attaches a [`SpawnHook`] invoked after each agent of this class is
    /// resolved from a `Command::Spawn`.
    pub fn on_spawn(mut self, hook: SpawnHook) -> Self {
        self.on_spawn = Some(hook);
        self
    }

    /// Attaches a [`DespawnHook`] invoked after each agent of this class was
    /// despawned, by whatever command.
    pub fn on_despawn(mut self, hook: DespawnHook) -> Self {
        self.on_despawn = Some(hook);
        self
    }

    /// Attaches a hook invoked once per batch spawn of this template.
    pub fn on_spawn_batch(mut self, hook: SpawnBatchHook) -> Self {
        self.on_spawn_batch = Some(hook);
        self
    }

    /// Attaches a hook invoked once per batch despawn command, with the agents
    /// of this template that it removed.
    pub fn on_despawn_batch(mut self, hook: DespawnBatchHook) -> Self {
        self.on_despawn_batch = Some(hook);
        self
    }

    /// Sets the expected population size. Storage for it is reserved when the
    /// first agent is spawned from the template.
    pub fn with_capacity(mut self, expected_count: usize) -> Self {
        self.capacity = Some(expected_count);
        self
    }

    /// Consumes the builder and returns the completed [`AgentTemplate`].
    pub fn build(self) -> AgentTemplate {
        AgentTemplate {
            id: None,
            name: self.name,
            signature: self.signature,
            defaults: self.defaults,
            on_spawn: self.on_spawn,
            on_despawn: self.on_despawn,
            on_spawn_batch: self.on_spawn_batch,
            on_despawn_batch: self.on_despawn_batch,
            capacity: self.capacity,
        }
    }
}

impl std::fmt::Debug for AgentTemplateBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentTemplateBuilder")
            .field("name", &self.name)
            .field("component_count", &self.defaults.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default, Clone)]
    struct Health(f32);

    #[derive(Default, Clone)]
    struct Wealth {
        _value: f32,
    }

    #[test]
    fn builder_registers_components() {
        let tmpl = AgentTemplate::builder("Sheep")
            .with_component::<Health>(0)
            .unwrap()
            .with_component::<Wealth>(1)
            .unwrap()
            .build();

        assert_eq!(tmpl.name(), "Sheep");
        assert!(tmpl.has_component(0).unwrap());
        assert!(tmpl.has_component(1).unwrap());
        assert!(!tmpl.has_component(2).unwrap());
        assert_eq!(tmpl.defaults.len(), 2);
    }

    #[test]
    fn duplicate_component_is_rejected() {
        let res = AgentTemplate::builder("X")
            .with_component::<Health>(0)
            .unwrap()
            .with_component::<Health>(0);
        assert_eq!(res.unwrap_err(), AgentError::DuplicateComponent(0));
    }

    #[test]
    fn default_factory_produces_value_of_correct_type() {
        let tmpl = AgentTemplate::builder("A")
            .with_component::<Health>(0)
            .unwrap()
            .build();
        let boxed = (tmpl.defaults[&0].value)();
        // Must downcast back to Health.
        assert!(boxed.downcast::<Health>().is_ok());
    }

    #[test]
    fn explicit_factory_is_stored() {
        let tmpl = AgentTemplate::builder("B")
            .with_component_factory(7, || Health(42.0))
            .unwrap()
            .build();
        assert!(tmpl.has_component(7).unwrap());
        let boxed = (tmpl.defaults[&7].value)();
        let h = boxed.downcast::<Health>().unwrap();
        assert!((h.0 - 42.0).abs() < f32::EPSILON);
    }

    #[test]
    fn spawner_is_created_from_template() {
        let tmpl = AgentTemplate::builder("C")
            .with_component::<Health>(0)
            .unwrap()
            .build();
        // Just check it constructs without panicking.
        let _ = tmpl.spawner();
    }

    #[test]
    fn batch_requires_registered_template_id() {
        let tmpl = AgentTemplate::builder("Fox").build();
        match tmpl.batch(4) {
            Err(err) => assert_eq!(err, AgentError::UnregisteredTemplate("Fox".into())),
            Ok(_) => panic!("expected unregistered template error"),
        }
    }

    #[test]
    fn invalid_component_id_returns_error() {
        let invalid = crate::engine::types::COMPONENT_CAP as ComponentID;
        let err = AgentTemplate::builder("Fox")
            .with_component::<u32>(invalid)
            .unwrap_err();
        assert_eq!(err, AgentError::invalid_component_id(invalid));

        let tmpl = AgentTemplate::builder("Fox").build();
        assert_eq!(
            tmpl.has_component(invalid).unwrap_err(),
            AgentError::invalid_component_id(invalid)
        );
    }
}
