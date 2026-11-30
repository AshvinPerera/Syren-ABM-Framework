//! Agent templates of a model and the agents spawned from them.
//!
//! The registry is owned by the model. After every drain of deferred commands
//! the model passes the drain's events to [`AgentRegistry::record`], which
//! updates the populations and queues the calls of lifecycle hooks, and then
//! runs the queued calls with [`AgentRegistry::run_hooks`].
//!
//! # Populations
//!
//! Agents are found through a slot table indexed by entity shard and index, so
//! recording an event costs constant time. A slot holds the template of its
//! agent and the agent's position in the population of that template. The
//! population holds the entities, with their versions, in the order in which
//! they were recorded.
//!
//! A removed agent leaves a placeholder in its population, so that the positions
//! of the other agents stay valid while a drain is recorded. A population with
//! more placeholders than agents is compacted at the end of
//! [`AgentRegistry::record`]; compaction keeps the order.

use std::collections::{HashMap, VecDeque};

use rayon::prelude::*;

use crate::engine::activation::{with_outside_context, with_run_context, RunContext};
use crate::engine::commands::CommandEvents;
use crate::engine::manager::ECSReference;
use crate::engine::types::{DESPAWN_HOOK_SYSTEM_ID, SPAWN_HOOK_SYSTEM_ID};
use crate::{AgentTemplateId, Entity};

use super::error::{AgentError, AgentResult};
use super::template::{AgentTemplate, AgentTemplateHandle};

/// Populations shorter than this are not compacted.
const MIN_COMPACTED_LEN: usize = 64;

/// Template of a slot that holds no agent.
const VACANT: u32 = u32::MAX;

/// The agent in one entity slot.
#[derive(Clone, Copy)]
struct AgentSlot {
    template: u32,
    /// Index of the agent in the template's population.
    position: u32,
}

impl AgentSlot {
    const EMPTY: Self = Self {
        template: VACANT,
        position: 0,
    };
}

/// Agents of one template.
#[derive(Default)]
struct Population {
    /// Agents in recording order; removed ones are [`Entity::PLACEHOLDER`].
    entities: Vec<Entity>,
    live: usize,
}

impl Population {
    /// Whether most entries are placeholders, so that it is compacted.
    fn is_sparse(&self) -> bool {
        let len = self.entities.len();
        len >= MIN_COMPACTED_LEN && self.live < len / 2
    }
}

/// Lifecycle hook of a template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum HookKind {
    SpawnBatch,
    Spawn,
    DespawnBatch,
    Despawn,
}

impl HookKind {
    /// Whether the hook is called once for all entities.
    fn is_batch(self) -> bool {
        matches!(self, Self::SpawnBatch | Self::DespawnBatch)
    }

    /// Whether the hook reports new agents.
    fn is_spawn(self) -> bool {
        matches!(self, Self::SpawnBatch | Self::Spawn)
    }
}

/// Queued calls of one hook.
struct HookCalls {
    kind: HookKind,
    template: AgentTemplateId,
    entities: Vec<Entity>,
    /// Number of entities whose call was taken from the queue.
    taken: usize,
}

/// One hook call taken from the queue.
struct HookCall {
    kind: HookKind,
    template: AgentTemplateHandle,
    entities: Vec<Entity>,
}

impl HookCall {
    /// Calls the hook.
    fn run(&self, ecs: ECSReference<'_>) {
        let each = |hook: Option<&super::hooks::SpawnHook>| {
            if let Some(hook) = hook {
                self.entities.iter().for_each(|&entity| hook(ecs, entity));
            }
        };
        let all = |hook: Option<&super::hooks::SpawnBatchHook>| {
            if let Some(hook) = hook {
                hook(ecs, &self.entities);
            }
        };
        match self.kind {
            HookKind::SpawnBatch => all(self.template.on_spawn_batch()),
            HookKind::Spawn => each(self.template.on_spawn()),
            HookKind::DespawnBatch => all(self.template.on_despawn_batch()),
            HookKind::Despawn => each(self.template.on_despawn()),
        }
    }
}

/// Agent templates of a model, and the agents spawned from them.
///
/// Templates are registered while the model is built; afterwards the registry
/// is sealed.
pub struct AgentRegistry {
    /// By template id.
    templates: Vec<AgentTemplateHandle>,
    ids: HashMap<String, AgentTemplateId>,
    /// By shard and index of the entity.
    slots: Vec<Vec<AgentSlot>>,
    /// By template id.
    populations: Vec<Population>,
    pending_hooks: VecDeque<HookCalls>,
    sealed: bool,
}

impl AgentRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self {
            templates: Vec::new(),
            ids: HashMap::new(),
            slots: Vec::new(),
            populations: Vec::new(),
            pending_hooks: VecDeque::new(),
            sealed: false,
        }
    }

    /// Registers a template and returns its handle.
    ///
    /// # Errors
    /// - [`AgentError::RegistrySealed`] after [`seal`](Self::seal).
    /// - [`AgentError::DuplicateTemplate`] if the name is taken.
    pub fn register(&mut self, mut template: AgentTemplate) -> AgentResult<AgentTemplateHandle> {
        if self.sealed {
            return Err(AgentError::RegistrySealed);
        }
        if self.ids.contains_key(&template.name) {
            return Err(AgentError::DuplicateTemplate(template.name));
        }
        let id = AgentTemplateId(self.templates.len() as u32);
        template.id = Some(id);
        self.ids.insert(template.name.clone(), id);
        let handle = AgentTemplateHandle::new(template, id);
        self.templates.push(handle.clone());
        self.populations.push(Population::default());
        Ok(handle)
    }

    /// Returns the template with the given name.
    ///
    /// # Errors
    /// [`AgentError::TemplateNotFound`] if there is none.
    pub fn get(&self, name: &str) -> AgentResult<&AgentTemplateHandle> {
        self.get_by_id(self.id(name)?)
    }

    /// Returns the id of the template with the given name.
    ///
    /// # Errors
    /// [`AgentError::TemplateNotFound`] if there is none.
    pub fn id(&self, name: &str) -> AgentResult<AgentTemplateId> {
        self.ids
            .get(name)
            .copied()
            .ok_or_else(|| AgentError::TemplateNotFound(name.to_owned()))
    }

    /// Returns the template with the given id.
    ///
    /// # Errors
    /// [`AgentError::TemplateNotFound`] if there is none.
    pub fn get_by_id(&self, id: AgentTemplateId) -> AgentResult<&AgentTemplateHandle> {
        self.templates
            .get(id.0 as usize)
            .ok_or_else(|| AgentError::TemplateNotFound(format!("#{}", id.0)))
    }

    /// Returns the live agents of a template, in the order in which they were
    /// spawned.
    pub fn entities(&self, id: AgentTemplateId) -> AgentEntities<'_> {
        match self.populations.get(id.0 as usize) {
            Some(population) => AgentEntities {
                entities: population.entities.iter(),
                left: population.live,
            },
            None => AgentEntities {
                entities: [].iter(),
                left: 0,
            },
        }
    }

    /// Returns the template of a live agent.
    pub fn entity_template(&self, entity: Entity) -> Option<AgentTemplateId> {
        self.slot(entity).map(|slot| AgentTemplateId(slot.template))
    }

    /// Prevents further registrations.
    pub fn seal(&mut self) {
        self.sealed = true;
    }

    /// Returns `true` after [`seal`](Self::seal).
    #[inline]
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// Returns the number of templates.
    #[inline]
    pub fn len(&self) -> usize {
        self.templates.len()
    }

    /// Returns `true` if there are no templates.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }

    /// Iterates the templates with their names, in registration order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &AgentTemplateHandle)> {
        self.templates.iter().map(|t| (t.name(), t))
    }

    /// Updates the populations from the events of one drain and queues the
    /// calls of hooks: batch spawns, spawns, batch despawns, despawns.
    ///
    /// Events of unknown templates are skipped.
    ///
    /// # Errors
    /// [`AgentError::TemplateNotFound`] for the first unknown template, after
    /// every other event has been recorded.
    pub fn record(&mut self, events: &CommandEvents) -> AgentResult<()> {
        let mut displaced = HashMap::new();
        let mut result = Ok(());

        for batch in &events.spawned_batches {
            let recorded = self.record_spawns(batch.template_id, &batch.entities, &mut displaced);
            result = result.and(recorded);
        }
        for event in &events.spawned {
            if let Some(template) = event.template_id {
                let recorded = self.record_spawns(template, &[event.entity], &mut displaced);
                result = result.and(recorded);
            }
        }
        self.queue_spawn_hooks(events);

        let batches: Vec<Vec<HookCalls>> = events
            .despawned_batches
            .iter()
            .map(|entities| self.remove_agents(entities.iter().copied(), &mut displaced))
            .collect();
        let entities = events.despawned.iter().map(|event| event.entity);
        let singles = self.remove_agents(entities, &mut displaced);
        self.queue_despawn_hooks(batches, singles);

        for population in &mut self.populations {
            if population.is_sparse() {
                compact(population, &mut self.slots);
            }
        }
        result
    }

    /// Adds agents to the population of `template`. Their positions, and those
    /// of all other agents, stay the same until the whole drain is recorded.
    ///
    /// Entity slots are reused within one drain. An agent whose slot holds an
    /// older agent replaces it; the older one died in the same drain, and its
    /// template is kept in `displaced` for its despawn event. An agent whose
    /// slot already holds a newer agent has died as well and goes to
    /// `displaced` directly.
    fn record_spawns(
        &mut self,
        template: AgentTemplateId,
        entities: &[Entity],
        displaced: &mut HashMap<Entity, AgentTemplateId>,
    ) -> AgentResult<()> {
        self.get_by_id(template)?;
        let population = &mut self.populations[template.0 as usize];
        let first = population.entities.len();
        if entities.len() < PARALLEL_BATCH {
            population.entities.extend_from_slice(entities);
        } else {
            population.entities.par_extend(entities);
        }
        population.live += entities.len();

        for index in write_slots(&mut self.slots, template, first, entities) {
            self.record_reused_slot(template, first + index, entities[index], displaced);
        }
        Ok(())
    }

    /// Completes the recording of an agent whose slot holds another agent.
    fn record_reused_slot(
        &mut self,
        template: AgentTemplateId,
        position: usize,
        entity: Entity,
        displaced: &mut HashMap<Entity, AgentTemplateId>,
    ) {
        let (shard, index, version) = entity.parts();
        let slot = &mut self.slots[shard as usize][index as usize];
        let previous = *slot;
        let old = self.populations[previous.template as usize].entities[previous.position as usize];
        let recorded = AgentSlot {
            template: template.0,
            position: position as u32,
        };
        let is_newer = (version.wrapping_sub(old.version()) as i32) > 0;
        if is_newer {
            *slot = recorded;
            displaced.insert(old, AgentTemplateId(previous.template));
            self.remove_from_population(previous);
        } else {
            displaced.insert(entity, template);
            self.remove_from_population(recorded);
        }
    }

    /// Removes despawned agents and returns the calls of despawn hooks, grouped
    /// by template in order of first appearance. Entities that are not agents
    /// are skipped.
    fn remove_agents(
        &mut self,
        entities: impl Iterator<Item = Entity>,
        displaced: &mut HashMap<Entity, AgentTemplateId>,
    ) -> Vec<HookCalls> {
        let mut calls: Vec<HookCalls> = Vec::new();
        for entity in entities {
            let removed = match self.slot(entity) {
                Some(slot) => {
                    self.vacate(entity, slot);
                    Some(AgentTemplateId(slot.template))
                }
                None => displaced.remove(&entity),
            };
            let Some(template) = removed else {
                continue;
            };
            match calls.iter_mut().find(|call| call.template == template) {
                Some(call) => call.entities.push(entity),
                None => calls.push(HookCalls {
                    kind: HookKind::Despawn,
                    template,
                    entities: vec![entity],
                    taken: 0,
                }),
            }
        }
        calls
    }

    /// Slot of a live agent.
    fn slot(&self, entity: Entity) -> Option<AgentSlot> {
        let slot = *self
            .slots
            .get(entity.shard() as usize)?
            .get(entity.index() as usize)?;
        let population = self.populations.get(slot.template as usize)?;
        (population.entities[slot.position as usize] == entity).then_some(slot)
    }

    fn vacate(&mut self, entity: Entity, slot: AgentSlot) {
        let (shard, index, _) = entity.parts();
        self.slots[shard as usize][index as usize] = AgentSlot::EMPTY;
        self.remove_from_population(slot);
    }

    /// Replaces the agent of `slot` by a placeholder in its population.
    fn remove_from_population(&mut self, slot: AgentSlot) {
        let population = &mut self.populations[slot.template as usize];
        population.entities[slot.position as usize] = Entity::PLACEHOLDER;
        population.live -= 1;
    }

    fn queue_spawn_hooks(&mut self, events: &CommandEvents) {
        for batch in &events.spawned_batches {
            self.queue(
                HookKind::SpawnBatch,
                batch.template_id,
                &batch.entities,
                |template| template.on_spawn_batch().is_some(),
            );
        }
        for batch in &events.spawned_batches {
            self.queue(
                HookKind::Spawn,
                batch.template_id,
                &batch.entities,
                |template| template.on_spawn().is_some(),
            );
        }
        for event in &events.spawned {
            if let Some(id) = event.template_id {
                self.queue(HookKind::Spawn, id, &[event.entity], |template| {
                    template.on_spawn().is_some()
                });
            }
        }
    }

    fn queue(
        &mut self,
        kind: HookKind,
        template: AgentTemplateId,
        entities: &[Entity],
        has_hook: impl Fn(&AgentTemplate) -> bool,
    ) {
        let known = self.templates.get(template.0 as usize);
        if entities.is_empty() || !known.is_some_and(|t| has_hook(t)) {
            return;
        }
        self.pending_hooks.push_back(HookCalls {
            kind,
            template,
            entities: entities.to_vec(),
            taken: 0,
        });
    }

    fn queue_despawn_hooks(&mut self, batches: Vec<Vec<HookCalls>>, singles: Vec<HookCalls>) {
        for calls in batches.iter().flatten() {
            self.queue(
                HookKind::DespawnBatch,
                calls.template,
                &calls.entities,
                |template| template.on_despawn_batch().is_some(),
            );
        }
        for calls in batches.into_iter().flatten().chain(singles) {
            let template = &self.templates[calls.template.0 as usize];
            if template.on_despawn().is_some() {
                self.pending_hooks.push_back(calls);
            }
        }
    }

    /// Runs the queued hook calls, as code outside every system and with a run
    /// context that holds `seed`, `tick` and the id reserved for the kind of
    /// hook.
    pub fn run_hooks(&mut self, ecs: ECSReference<'_>, seed: u64, tick: u64) {
        while let Some(call) = self.next_hook_call() {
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
            with_outside_context(|| with_run_context(context, || call.run(ecs)));
        }
    }

    /// Takes the next hook call from the queue.
    fn next_hook_call(&mut self) -> Option<HookCall> {
        let calls = self.pending_hooks.front_mut()?;
        let (kind, template) = (calls.kind, calls.template);
        let entities = if kind.is_batch() {
            calls.taken = calls.entities.len();
            std::mem::take(&mut calls.entities)
        } else {
            let entity = calls.entities[calls.taken];
            calls.taken += 1;
            vec![entity]
        };
        if calls.taken >= calls.entities.len() {
            self.pending_hooks.pop_front();
        }
        Some(HookCall {
            kind,
            template: self.templates[template.0 as usize].clone(),
            entities,
        })
    }
}

impl Default for AgentRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Batches of at least this many agents are recorded in parallel.
const PARALLEL_BATCH: usize = 65_536;

/// Writes the slots of new agents, whose positions start at `first`, except
/// where the slot holds an agent. Returns the indices of those, in ascending
/// order.
fn write_slots(
    slots: &mut Vec<Vec<AgentSlot>>,
    template: AgentTemplateId,
    first: usize,
    entities: &[Entity],
) -> Vec<usize> {
    if let Some(max) = entities.iter().map(|entity| entity.shard()).max() {
        if slots.len() <= max as usize {
            slots.resize_with(max as usize + 1, Vec::new);
        }
    }
    // A batch consists of one run of entities per shard.
    let mut offset = 0;
    let runs = entities.chunk_by(|a, b| a.shard() == b.shard()).map(|run| {
        let start = offset;
        offset += run.len();
        (run, start)
    });
    if entities.len() < PARALLEL_BATCH {
        return runs
            .flat_map(|(run, start)| {
                let shard = &mut slots[run[0].shard() as usize];
                write_run(shard, template, first, run, start)
            })
            .collect();
    }
    let mut by_shard: Vec<Vec<(&[Entity], usize)>> = vec![Vec::new(); slots.len()];
    for (run, start) in runs {
        by_shard[run[0].shard() as usize].push((run, start));
    }
    let mut reused: Vec<usize> = slots
        .par_iter_mut()
        .zip(by_shard)
        .flat_map_iter(|(shard, runs)| {
            runs.into_iter()
                .flat_map(|(run, start)| write_run(shard, template, first, run, start))
        })
        .collect();
    reused.sort_unstable();
    reused
}

/// Writes the slots of one shard's `run`, which starts at index `start` of the
/// batch; see [`write_slots`].
fn write_run(
    shard: &mut Vec<AgentSlot>,
    template: AgentTemplateId,
    first: usize,
    run: &[Entity],
    start: usize,
) -> Vec<usize> {
    let new_slot = |i: usize| AgentSlot {
        template: template.0,
        position: (first + start + i) as u32,
    };
    // New entities of a batch usually take the next unused indices.
    let next = shard.len();
    let is_appended = run
        .iter()
        .enumerate()
        .all(|(i, entity)| entity.index() as usize == next + i);
    if is_appended {
        shard.extend((0..run.len()).map(new_slot));
        return Vec::new();
    }

    let max = run.iter().map(|entity| entity.index()).max();
    let len = max.map_or(0, |max| max as usize + 1);
    if shard.len() < len {
        shard.resize(len, AgentSlot::EMPTY);
    }
    let mut reused = Vec::new();
    for (i, entity) in run.iter().enumerate() {
        let slot = &mut shard[entity.index() as usize];
        if slot.template == VACANT {
            *slot = new_slot(i);
        } else {
            reused.push(start + i);
        }
    }
    reused
}

/// Removes the placeholders of a population, keeping the order of its agents.
fn compact(population: &mut Population, slots: &mut [Vec<AgentSlot>]) {
    population
        .entities
        .retain(|&entity| entity != Entity::PLACEHOLDER);
    for (position, entity) in population.entities.iter().enumerate() {
        let (shard, index, _) = entity.parts();
        slots[shard as usize][index as usize].position = position as u32;
    }
}

/// Iterator over the live agents of a template; see
/// [`AgentRegistry::entities`].
#[derive(Clone)]
pub struct AgentEntities<'a> {
    entities: std::slice::Iter<'a, Entity>,
    left: usize,
}

impl Iterator for AgentEntities<'_> {
    type Item = Entity;

    fn next(&mut self) -> Option<Entity> {
        let entity = self.entities.find(|&&e| e != Entity::PLACEHOLDER).copied();
        self.left -= usize::from(entity.is_some());
        entity
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for AgentEntities<'_> {}

impl std::iter::FusedIterator for AgentEntities<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::commands::{DespawnEvent, SpawnEvent, TemplateLifecycleBatch};
    use crate::engine::types::INDEX_BITS;
    use crate::DetRng;

    fn registry_with(names: &[&str]) -> AgentRegistry {
        let mut registry = AgentRegistry::new();
        for name in names {
            let template = AgentTemplate::builder(*name)
                .on_spawn(Box::new(|_, _| ()))
                .on_despawn(Box::new(|_, _| ()))
                .build();
            registry.register(template).unwrap();
        }
        registry
    }

    /// Entity with the given index and version in shard 0.
    fn entity(index: u64, version: u64) -> Entity {
        Entity::from_raw(version << 32 | index)
    }

    fn spawns(template: u32, entities: &[Entity]) -> CommandEvents {
        CommandEvents {
            spawned: entities
                .iter()
                .map(|&entity| SpawnEvent {
                    entity,
                    template_id: Some(AgentTemplateId(template)),
                })
                .collect(),
            ..CommandEvents::default()
        }
    }

    fn despawns(entities: &[Entity]) -> CommandEvents {
        CommandEvents {
            despawned: entities
                .iter()
                .map(|&entity| DespawnEvent { entity })
                .collect(),
            ..CommandEvents::default()
        }
    }

    fn population(registry: &AgentRegistry, template: u32) -> Vec<Entity> {
        registry.entities(AgentTemplateId(template)).collect()
    }

    fn queued(registry: &mut AgentRegistry) -> Vec<(HookKind, Vec<Entity>)> {
        std::iter::from_fn(|| registry.next_hook_call())
            .map(|call| (call.kind, call.entities))
            .collect()
    }

    #[test]
    fn templates_are_found_by_name_and_id() {
        let mut registry = registry_with(&["wolf", "sheep"]);
        let id = registry.id("sheep").unwrap();
        assert_eq!(registry.get("sheep").unwrap().id(), id);
        assert_eq!(registry.get_by_id(id).unwrap().name(), "sheep");
        let names: Vec<&str> = registry.iter().map(|(name, _)| name).collect();
        assert_eq!(names, ["wolf", "sheep"]);
        assert_eq!((registry.len(), registry.is_empty()), (2, false));

        let unknown = AgentError::TemplateNotFound("fox".into());
        assert_eq!(registry.get("fox").unwrap_err(), unknown);
        let duplicate = AgentTemplate::builder("wolf").build();
        assert_eq!(
            registry.register(duplicate).unwrap_err(),
            AgentError::DuplicateTemplate("wolf".into())
        );
        registry.seal();
        assert!(registry.is_sealed());
        let late = AgentTemplate::builder("fox").build();
        assert_eq!(
            registry.register(late).unwrap_err(),
            AgentError::RegistrySealed
        );
    }

    #[test]
    fn populations_keep_spawn_order_through_removals_and_compaction() {
        let mut registry = registry_with(&["sheep"]);
        let all: Vec<Entity> = (0..1_000).map(|i| entity(i, 0)).collect();
        registry.record(&spawns(0, &all)).unwrap();
        let mut expected = all.clone();
        for step in [7, 3, 2, 5] {
            let dead: Vec<Entity> = expected.iter().copied().step_by(step).collect();
            expected.retain(|e| !dead.contains(e));
            registry.record(&despawns(&dead)).unwrap();
            assert_eq!(population(&registry, 0), expected);
            assert_eq!(registry.entities(AgentTemplateId(0)).len(), expected.len());
            assert!(dead.iter().all(|&e| registry.entity_template(e).is_none()));
        }
        // A second death of the same entity changes nothing.
        registry.record(&despawns(&all[..1])).unwrap();
        assert_eq!(population(&registry, 0), expected);
        assert!(registry.populations[0].entities.len() <= 2 * expected.len() + 1);
    }

    #[test]
    fn hooks_are_queued_by_kind_for_templates_that_have_them() {
        let mut registry = registry_with(&["a"]);
        registry
            .register(AgentTemplate::builder("silent").build())
            .unwrap();
        let batch = |template, entities: &[Entity]| TemplateLifecycleBatch {
            template_id: AgentTemplateId(template),
            entities: entities.to_vec(),
        };
        let mut events = spawns(0, &[entity(1, 0)]);
        events.spawned_batches = vec![
            batch(0, &[entity(2, 0), entity(3, 0)]),
            batch(1, &[entity(4, 0)]),
        ];
        events.despawned_batches = vec![vec![entity(4, 0), entity(2, 0)]];
        events.despawned = vec![DespawnEvent {
            entity: entity(1, 0),
        }];
        registry.record(&events).unwrap();
        assert_eq!(
            queued(&mut registry),
            [
                (HookKind::Spawn, vec![entity(2, 0)]),
                (HookKind::Spawn, vec![entity(3, 0)]),
                (HookKind::Spawn, vec![entity(1, 0)]),
                (HookKind::Despawn, vec![entity(2, 0)]),
                (HookKind::Despawn, vec![entity(1, 0)]),
            ]
        );
        assert_eq!(population(&registry, 0), [entity(3, 0)]);
        assert!(population(&registry, 1).is_empty());
    }

    /// One slot passes through several agents within one drain, spawned by
    /// commands of different kinds.
    #[test]
    fn a_slot_reused_within_one_drain_ends_with_its_newest_agent() {
        let mut registry = registry_with(&["old", "new"]);
        registry.record(&spawns(0, &[entity(5, 0)])).unwrap();
        queued(&mut registry);

        let mut events = spawns(1, &[entity(5, 1)]);
        events.spawned_batches = vec![TemplateLifecycleBatch {
            template_id: AgentTemplateId(1),
            entities: vec![entity(5, 2)],
        }];
        events.despawned = vec![
            DespawnEvent {
                entity: entity(5, 0),
            },
            DespawnEvent {
                entity: entity(5, 1),
            },
        ];
        registry.record(&events).unwrap();
        assert!(population(&registry, 0).is_empty());
        assert_eq!(population(&registry, 1), [entity(5, 2)]);
        assert_eq!(registry.entity_template(entity(5, 1)), None);
        let despawned: Vec<Entity> = queued(&mut registry)
            .into_iter()
            .filter(|(kind, _)| *kind == HookKind::Despawn)
            .flat_map(|(_, entities)| entities)
            .collect();
        assert_eq!(despawned, [entity(5, 0), entity(5, 1)]);
    }

    #[test]
    fn unknown_templates_are_reported_after_the_other_events() {
        let mut registry = registry_with(&["sheep"]);
        let mut events = spawns(9, &[entity(1, 0)]);
        events.spawned.extend(spawns(0, &[entity(2, 0)]).spawned);
        assert_eq!(
            registry.record(&events).unwrap_err(),
            AgentError::TemplateNotFound("#9".into())
        );
        assert_eq!(population(&registry, 0), [entity(2, 0)]);
        assert_eq!(registry.entity_template(entity(1, 0)), None);
        assert_eq!(registry.entities(AgentTemplateId(9)).len(), 0);
    }

    /// A registry next to plain lists of what its populations must be.
    /// Freed slots are reused, the one freed last before the others.
    struct Checked {
        registry: AgentRegistry,
        rng: DetRng,
        /// Dead entities whose slots are free.
        free: Vec<Entity>,
        /// Number of slots used in each shard.
        used: [u64; 3],
        populations: [Vec<Entity>; 3],
        /// Living entities with their templates; an entity that is not an
        /// agent has none.
        live: HashMap<Entity, Option<usize>>,
        /// Keys of `live`, to choose from.
        entities: Vec<Entity>,
        /// Entities of the expected hook calls.
        hooks: HashMap<(HookKind, usize), Vec<Entity>>,
    }

    /// Commands of one drain.
    #[derive(Default)]
    struct Drain {
        events: CommandEvents,
        born_in_batches: [Vec<Entity>; 3],
        born_singly: [Vec<Entity>; 3],
        dead: Vec<Entity>,
        has_unknown_template: bool,
    }

    impl Checked {
        fn new(seed: u64) -> Self {
            let mut registry = AgentRegistry::new();
            for name in ["ant", "bee", "cat"] {
                let template = AgentTemplate::builder(name)
                    .on_spawn(Box::new(|_, _| ()))
                    .on_spawn_batch(Box::new(|_, _| ()))
                    .on_despawn(Box::new(|_, _| ()))
                    .on_despawn_batch(Box::new(|_, _| ()));
                registry.register(template.build()).unwrap();
            }
            Self {
                registry,
                rng: DetRng::from_seed(seed),
                free: Vec::new(),
                used: [0; 3],
                populations: Default::default(),
                live: HashMap::new(),
                entities: Vec::new(),
                hooks: HashMap::new(),
            }
        }

        /// New entities, grouped by shard.
        fn allocate(&mut self, template: Option<usize>, count: usize) -> Vec<Entity> {
            let mut new = Vec::with_capacity(count);
            for _ in 0..count {
                new.push(match self.free.pop() {
                    Some(old) => Entity::from_raw(old.to_raw() + (1 << 32)),
                    None => {
                        let shard = self.rng.next_index(3);
                        self.used[shard] += 1;
                        Entity::from_raw((shard as u64) << INDEX_BITS | (self.used[shard] - 1))
                    }
                });
            }
            new.sort_by_key(|entity| entity.shard());
            self.live
                .extend(new.iter().map(|&entity| (entity, template)));
            self.entities.extend(&new);
            new
        }

        fn spawn(&mut self, drain: &mut Drain, template: usize, count: usize, as_batch: bool) {
            let new = self.allocate(Some(template), count);
            if as_batch {
                drain.born_in_batches[template].extend(&new);
                drain.events.spawned_batches.push(TemplateLifecycleBatch {
                    template_id: AgentTemplateId(template as u32),
                    entities: new,
                });
            } else {
                let spawned = spawns(template as u32, &new).spawned;
                drain.events.spawned.extend(spawned);
                drain.born_singly[template].extend(new);
            }
        }

        /// Spawns entities without a template or with an unknown one.
        fn spawn_others(&mut self, drain: &mut Drain, count: usize) {
            let template_id = [None, Some(AgentTemplateId(9))][self.rng.next_index(2)];
            drain.has_unknown_template |= template_id.is_some() && count > 0;
            for entity in self.allocate(None, count) {
                drain.events.spawned.push(SpawnEvent {
                    entity,
                    template_id,
                });
            }
        }

        /// Kills random entities, including those born in the same drain.
        fn kill(&mut self, drain: &mut Drain, count: usize, as_batch: bool) {
            let mut dead = Vec::new();
            for _ in 0..count.min(self.entities.len()) {
                let victim = self.rng.next_index(self.entities.len());
                dead.push(self.entities.swap_remove(victim));
            }
            self.free.extend(&dead);
            drain.dead.extend(&dead);
            if as_batch {
                drain.events.despawned_batches.push(dead);
            } else {
                drain.events.despawned.extend(despawns(&dead).despawned);
            }
        }

        fn expect_calls(&mut self, kind: HookKind, entities: impl IntoIterator<Item = Entity>) {
            for entity in entities {
                if let Some(template) = self.live[&entity] {
                    self.hooks.entry((kind, template)).or_default().push(entity);
                }
            }
        }

        fn record(&mut self, drain: Drain) {
            let recorded = self.registry.record(&drain.events);
            assert_eq!(recorded.is_err(), drain.has_unknown_template);

            for template in 0..3 {
                let in_batches = &drain.born_in_batches[template];
                let singly = &drain.born_singly[template];
                self.populations[template].extend(in_batches.iter().chain(singly));
                self.expect_calls(HookKind::SpawnBatch, in_batches.iter().copied());
                self.expect_calls(HookKind::Spawn, in_batches.iter().chain(singly).copied());
            }
            let in_batches = drain.events.despawned_batches.iter().flatten().copied();
            let singly = drain.events.despawned.iter().map(|event| event.entity);
            self.expect_calls(HookKind::DespawnBatch, in_batches.clone());
            self.expect_calls(HookKind::Despawn, in_batches.chain(singly));

            for entity in &drain.dead {
                self.live.remove(entity);
                assert_eq!(self.registry.entity_template(*entity), None);
            }
            for population in &mut self.populations {
                population.retain(|entity| self.live.contains_key(entity));
            }
        }

        fn check(&mut self) {
            for (template, expected) in self.populations.iter().enumerate() {
                let found = population(&self.registry, template as u32);
                assert!(found == *expected, "population {template}");
            }
            for (&entity, template) in &self.live {
                let found = self.registry.entity_template(entity);
                assert_eq!(found.map(|id| id.0 as usize), *template);
            }
            let mut calls: HashMap<(HookKind, usize), Vec<Entity>> = HashMap::new();
            while let Some(call) = self.registry.next_hook_call() {
                let template = call.template.id().0 as usize;
                let entities = calls.entry((call.kind, template)).or_default();
                entities.extend(call.entities);
            }
            assert!(calls == std::mem::take(&mut self.hooks), "hook calls");
        }
    }

    /// Slots pass through several agents, also of several templates, within
    /// one drain.
    #[test]
    fn random_drains_give_the_expected_populations() {
        let (seeds, steps) = if cfg!(miri) { (2, 5) } else { (100, 30) };
        for seed in 0..seeds {
            let mut checked = Checked::new(seed);
            for _ in 0..steps {
                for _ in 0..1 + checked.rng.next_index(3) {
                    let mut drain = Drain::default();
                    for _ in 0..1 + checked.rng.next_index(8) {
                        let template = checked.rng.next_index(3);
                        let count = checked.rng.next_index(200);
                        let as_batch = checked.rng.next_index(2) == 0;
                        match checked.rng.next_index(5) {
                            0 | 1 => checked.spawn(&mut drain, template, count, as_batch),
                            2 => checked.spawn_others(&mut drain, count / 10),
                            _ => checked.kill(&mut drain, count, as_batch),
                        }
                    }
                    checked.record(drain);
                }
                checked.check();
            }
        }
    }

    /// Batches that are recorded in parallel reuse slots of the same drain.
    #[test]
    #[cfg_attr(miri, ignore = "too slow: 65,536 agents or more per batch")]
    fn parallel_batches_reuse_slots_of_their_drain() {
        let mut checked = Checked::new(3);
        for step in 0..6 {
            let mut drain = Drain::default();
            let deaths = checked.entities.len();
            checked.kill(&mut drain, deaths - deaths / 16, step % 2 == 0);
            checked.spawn(&mut drain, 0, PARALLEL_BATCH + 5_000, true);
            checked.kill(&mut drain, 1_000, step % 3 == 0);
            checked.spawn(&mut drain, 1, 5_000, true);
            checked.spawn(&mut drain, step % 3, 100, false);
            checked.record(drain);
            checked.check();
        }
    }
}
