//! Builder for spawning agents from a template with per-field overrides.
//!
//! ## Design
//!
//! [`AgentSpawner`] is a short-lived builder scoped to one spawn operation.
//! It starts from the defaults defined in an [`AgentTemplate`], lets the
//! caller override individual component values via [`AgentSpawner::set`], and
//! then emits a single tagged deferred spawn command via
//! [`AgentSpawner::spawn`].
//!
//! ## Bundle construction
//!
//! [`DefaultFactory`] produces `Box<dyn Any + Send>` containing the concrete
//! component value. These pre-boxed values are inserted into a [`Bundle`] via
//! [`Bundle::insert_boxed`], which stores them flat. This avoids the
//! double-boxing that would occur if we passed them through
//! [`Bundle::insert<T>`] (which would produce `Box<Box<dyn Any + Send>>`,
//! causing `push_dyn`'s `downcast::<T>()` to fail at runtime).
//!
//! ## Hook timing
//!
//! If the template has an `on_spawn` hook, it is **not** called inside
//! [`AgentSpawner::spawn`]. It must be invoked by the model layer (e.g.
//! `AgentRegistry::flush_spawn_hooks`) after `apply_deferred_commands` resolves
//! the entity handle and returns it to the caller.
//!
//! [`DefaultFactory`]: super::template::DefaultFactory
//! [`Bundle::insert_boxed`]: crate::engine::component::Bundle::insert_boxed

use std::any::Any;

use crate::engine::commands::Command;
use crate::engine::component::Bundle;
use crate::engine::error::ECSResult;
use crate::engine::manager::ECSReference;
use crate::engine::types::ComponentID;

use super::error::{AgentError, AgentResult};
use super::template::AgentTemplate;

// -- AgentSpawner -------------------------------------------------------------

/// Builder for spawning one agent from a template with per-field overrides.
///
/// Created via [`AgentTemplate::spawner`]. Override specific component values
/// with [`AgentSpawner::set`], then call [`AgentSpawner::spawn`] to enqueue a
/// deferred tagged spawn.
pub struct AgentSpawner<'t> {
    template: &'t AgentTemplate,
    overrides: Vec<(ComponentID, Box<dyn Any + Send>)>,
}

impl<'t> AgentSpawner<'t> {
    /// Creates a spawner seeded with `template`'s defaults.
    pub fn new(template: &'t AgentTemplate) -> Self {
        Self {
            template,
            overrides: Vec::new(),
        }
    }

    /// Overrides the value for component `id` in this spawn instance.
    ///
    /// If `set` is called multiple times with the same `id`, the last value
    /// wins.
    pub fn set<T: Any + Send + 'static>(mut self, id: ComponentID, value: T) -> AgentResult<Self> {
        if !self
            .template
            .signature
            .try_has(id)
            .map_err(|_| AgentError::invalid_component_id(id))?
        {
            return Err(AgentError::MissingComponent(id));
        }
        self.overrides.retain(|(cid, _)| *cid != id);
        self.overrides.push((id, Box::new(value)));
        Ok(self)
    }

    /// Enqueues the spawn of the agent.
    ///
    /// Components without an override receive the template's default. The
    /// entity exists after the next drain of deferred commands; the model then
    /// registers it and calls the template's `on_spawn` hook.
    ///
    /// # Errors
    /// [`AgentError::UnregisteredTemplate`] if the template has not been
    /// registered.
    pub fn spawn(self, ecs: ECSReference<'_>) -> ECSResult<()> {
        let template_id = self.template.registered_id()?;
        let mut bundle = Bundle::new();
        for (component_id, value) in self.overrides {
            bundle.insert_boxed(component_id, value);
        }
        for component_id in self.template.signature.iterate_over_components() {
            if bundle.value_type(component_id).is_none() {
                let default = &self.template.defaults[&component_id];
                bundle.insert_boxed(component_id, (default.value)());
            }
        }
        ecs.defer(Command::SpawnTagged {
            bundle,
            template_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::agents::error::AgentError;
    use crate::agents::template::AgentTemplate;
    use crate::engine::types::ComponentID;

    #[derive(Default, Clone)]
    struct Wealth {
        _value: f64,
    }

    #[test]
    fn spawner_set_overrides_are_stored() {
        let tmpl = AgentTemplate::builder("A")
            .with_component::<Wealth>(0)
            .unwrap()
            .build();
        let spawner = tmpl
            .spawner()
            .set::<Wealth>(0, Wealth { _value: 99.0 })
            .unwrap();
        assert_eq!(spawner.overrides.len(), 1);
        let (cid, _) = &spawner.overrides[0];
        assert_eq!(*cid, 0);
    }

    #[test]
    fn spawner_duplicate_set_last_wins() {
        let tmpl = AgentTemplate::builder("B")
            .with_component::<Wealth>(0)
            .unwrap()
            .build();
        let spawner = tmpl
            .spawner()
            .set::<Wealth>(0, Wealth { _value: 1.0 })
            .unwrap()
            .set::<Wealth>(0, Wealth { _value: 2.0 })
            .unwrap();
        assert_eq!(spawner.overrides.len(), 1);
    }

    #[test]
    fn spawner_rejects_unknown_component() {
        let tmpl = AgentTemplate::builder("C")
            .with_component::<Wealth>(0)
            .unwrap()
            .build();
        let result = tmpl.spawner().set::<Wealth>(99, Wealth { _value: 1.0 });
        assert!(matches!(result, Err(AgentError::MissingComponent(99))));
    }

    #[test]
    fn spawner_rejects_invalid_component_id() {
        let tmpl = AgentTemplate::builder("C")
            .with_component::<Wealth>(0)
            .unwrap()
            .build();
        let invalid = crate::engine::types::COMPONENT_CAP as ComponentID;
        let result = tmpl
            .spawner()
            .set::<Wealth>(invalid, Wealth { _value: 1.0 });
        match result {
            Err(err) => assert_eq!(err, AgentError::invalid_component_id(invalid)),
            Ok(_) => panic!("expected invalid component id error"),
        }
    }
}
