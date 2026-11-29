//! Checks that `ModelBuilder::build` performs on the schedulers of a model.

use std::collections::{HashMap, HashSet};
use std::sync::RwLock;

use crate::agents::{AgentError, AgentRegistry};
use crate::engine::component::ComponentRegistry;
use crate::engine::scheduler::Scheduler;
use crate::engine::types::{ChannelID, SystemID};

use super::super::error::ModelError;
use super::super::nested::NestedModel;
use super::super::sub_scheduler::SubScheduler;

/// Display name of the root scheduler's scope.
const ROOT: &str = "root";

/// A system id may be used once per model: `DetRng::from_context` derives the
/// random numbers of a system from its id, so two systems with one id would
/// draw the same numbers.
pub(super) fn validate_unique_system_ids(
    root: &Scheduler,
    subs: &[SubScheduler],
) -> Result<(), ModelError> {
    let scopes = subs
        .iter()
        .map(|sub| (sub.name(), sub.scheduler()))
        .chain(std::iter::once((ROOT, root)));
    let mut first_scope: HashMap<SystemID, &str> = HashMap::new();
    for (scope, scheduler) in scopes {
        for system in scheduler.systems_iter() {
            let system_id = system.id();
            if let Some(first) = first_scope.insert(system_id, scope) {
                return Err(ModelError::DuplicateSystemId {
                    system_id,
                    first_scope: first.to_owned(),
                    second_scope: scope.to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Every component of every template is registered with the template's type.
pub(super) fn validate_templates(
    agents: &AgentRegistry,
    components: &RwLock<ComponentRegistry>,
) -> Result<(), ModelError> {
    let components = components
        .read()
        .map_err(|_| ModelError::LockPoisoned("component registry"))?;
    for (name, template) in agents.iter() {
        if template.defaults.is_empty() {
            return Err(AgentError::EmptyTemplate(name.to_owned()).into());
        }
        for component_id in template.signature().iterate_over_components() {
            let found = &template.defaults[&component_id];
            let Some(registered) = components.description_by_component_id(component_id) else {
                return Err(AgentError::UnregisteredComponent {
                    template: name.to_owned(),
                    component_id,
                }
                .into());
            };
            if registered.type_id != found.type_id {
                return Err(AgentError::ComponentTypeMismatch {
                    template: name.to_owned(),
                    component_id,
                    registered: registered.name,
                    found: found.type_name,
                }
                .into());
            }
        }
    }
    Ok(())
}

/// Every nested model needs a seed of its own: two models with the same seed
/// draw the same random numbers.
pub(super) fn validate_nested_seeds(nested: &[NestedModel]) -> Result<(), ModelError> {
    match nested.iter().find(|n| !n.model().has_explicit_seed()) {
        Some(nested) => Err(ModelError::NestedSeedNotSet {
            name: nested.name().to_owned(),
        }),
        None => Ok(()),
    }
}

pub(super) fn validate_unique_sub_scheduler_names(subs: &[SubScheduler]) -> Result<(), ModelError> {
    let mut seen = HashSet::new();
    for sub in subs {
        let name = sub.name();
        if !seen.insert(name.to_owned()) {
            return Err(ModelError::DuplicateSubSchedulerName {
                name: name.to_owned(),
            });
        }
    }
    Ok(())
}

pub(super) fn validate_channel_scope(
    root: &Scheduler,
    subs: &[SubScheduler],
    environment_channels: &HashSet<ChannelID>,
    message_channels: &HashSet<ChannelID>,
) -> Result<(), ModelError> {
    struct Scope<'a> {
        name: String,
        order: usize,
        scheduler: &'a Scheduler,
    }

    let mut scopes = Vec::new();
    for (idx, sub) in subs.iter().enumerate() {
        scopes.push(Scope {
            name: sub.name().to_owned(),
            order: idx,
            scheduler: sub.scheduler(),
        });
    }
    scopes.push(Scope {
        name: ROOT.to_owned(),
        order: subs.len(),
        scheduler: root,
    });

    for producer in &scopes {
        let produces = producer.scheduler.aggregate_produces();
        for consumer in &scopes {
            if producer.order == consumer.order {
                continue;
            }
            let consumes = consumer.scheduler.aggregate_consumes();

            for channel_id in produces.iter() {
                if !consumes.contains(channel_id) {
                    continue;
                }

                if message_channels.contains(&channel_id) {
                    return Err(ModelError::CrossSchedulerMessageChannel {
                        channel_id,
                        producer_scope: producer.name.clone(),
                        consumer_scope: consumer.name.clone(),
                    });
                }

                if environment_channels.contains(&channel_id) && producer.order > consumer.order {
                    return Err(ModelError::BackwardEnvironmentChannel {
                        channel_id,
                        producer_scope: producer.name.clone(),
                        consumer_scope: consumer.name.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}
