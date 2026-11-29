//! Delivery of lifecycle events to agents.

use crate::agents::AgentRegistry;
use crate::engine::commands::CommandEvents;
use crate::engine::manager::ECSManager;
use crate::ECSResult;

/// Records the events of a drain, preceded by those of drains the model did not
/// observe, and runs the queued hook calls.
///
/// # Errors
/// The first error of recording, after all hooks have run.
pub(super) fn deliver(
    agents: &mut AgentRegistry,
    ecs: &ECSManager,
    seed: u64,
    tick: u64,
    events: &CommandEvents,
) -> ECSResult<()> {
    let mut result = Ok(());
    let undelivered = ecs.take_undelivered_events();
    // A drain with events has copied everything back for the hooks.
    #[cfg(feature = "gpu")]
    if !undelivered.is_empty() {
        ecs.world_ref().sync_columns(None)?;
    }
    for earlier in undelivered {
        result = result.and(agents.record(&earlier));
    }
    result = result.and(agents.record(events));
    let _span = crate::span!("Agents::hooks");
    agents.run_hooks(ecs.world_ref(), seed, tick);
    Ok(result?)
}
