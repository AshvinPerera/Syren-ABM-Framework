//! Initial agent populations.

use std::any::Any;

use crate::agents::AgentError;

use super::super::error::ModelError;
use super::super::model::Model;
use super::ModelBuilder;

/// One column of an initial population.
pub(super) struct PendingAgentPopulation {
    template_name: String,
    component_id: crate::ComponentID,
    /// The whole column as one type-erased `Vec<T>`.
    values: Box<dyn Any + Send>,
    /// Element count recorded at registration.
    len: usize,
}

/// The columns of one template's population.
struct Population {
    template: String,
    len: usize,
    columns: Vec<(crate::ComponentID, Box<dyn Any + Send>)>,
}

impl ModelBuilder {
    /// Adds one column of the initial population of a template. The columns of
    /// a template describe the same agents; components without a column receive
    /// their defaults. The agents are spawned by `build`.
    ///
    /// # Errors
    /// [`ModelError::Agent`] if the template is unknown or the column was
    /// already given.
    pub fn with_agent_population<T>(
        mut self,
        template_name: impl Into<String>,
        component_id: crate::ComponentID,
        values: Vec<T>,
    ) -> Result<Self, ModelError>
    where
        T: Any + Send + 'static,
    {
        let template_name = template_name.into();
        self.agents.get(&template_name)?;
        let repeated = self
            .pending_agent_populations
            .iter()
            .any(|p| p.template_name == template_name && p.component_id == component_id);
        if repeated {
            return Err(AgentError::DuplicateComponent(component_id).into());
        }
        let len = values.len();
        self.pending_agent_populations.push(PendingAgentPopulation {
            template_name,
            component_id,
            values: Box::new(values),
            len,
        });
        Ok(self)
    }
}

/// Spawns the pending populations, one batch per template, in the order in
/// which the templates first appear.
pub(super) fn spawn(
    model: &mut Model,
    pending: Vec<PendingAgentPopulation>,
) -> Result<(), ModelError> {
    for population in group_by_template(pending)? {
        model.spawn_agent_batch_erased(&population.template, population.columns, population.len)?;
    }
    Ok(())
}

fn group_by_template(pending: Vec<PendingAgentPopulation>) -> Result<Vec<Population>, ModelError> {
    let mut grouped: Vec<Population> = Vec::new();
    for column in pending {
        let found = grouped
            .iter_mut()
            .find(|population| population.template == column.template_name);
        let entry = (column.component_id, column.values);
        match found {
            Some(population) if population.len != column.len => {
                return Err(ModelError::AgentPopulationLengthMismatch {
                    template: column.template_name,
                    expected: population.len,
                    found: column.len,
                });
            }
            Some(population) => population.columns.push(entry),
            None => grouped.push(Population {
                template: column.template_name,
                len: column.len,
                columns: vec![entry],
            }),
        }
    }
    Ok(grouped)
}
