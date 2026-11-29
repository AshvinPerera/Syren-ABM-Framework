//! Delivery of lifecycle events to agents.

use crate::agents::AgentRegistry;
use crate::engine::activation::{with_outside_context, with_run_context, RunContext};
use crate::engine::commands::CommandEvents;
use crate::engine::manager::ECSManager;
use crate::engine::types::{DESPAWN_HOOK_SYSTEM_ID, SPAWN_HOOK_SYSTEM_ID};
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
    for earlier in ecs.take_undelivered_events() {
        result = result.and(agents.record(&earlier));
    }
    result = result.and(agents.record(events));
    run_hooks(agents, ecs, seed, tick);
    Ok(result?)
}

fn run_hooks(agents: &mut AgentRegistry, ecs: &ECSManager, seed: u64, tick: u64) {
    let _span = crate::span!("Agents::hooks");
    while let Some(call) = agents.next_hook_call() {
        let system_id = if call.kind.is_spawn() {
            SPAWN_HOOK_SYSTEM_ID
        } else {
            DESPAWN_HOOK_SYSTEM_ID
        };
        let context = RunContext {
            simulation_seed: seed,
            tick,
            system_id,
        };
        with_outside_context(|| with_run_context(context, || call.run(ecs.world_ref())));
    }
}
