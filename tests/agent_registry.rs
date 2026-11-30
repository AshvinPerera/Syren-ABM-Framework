//! Populations of `AgentRegistry` while agents die and are born.

#![cfg(feature = "model")]

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use syren::agents::AgentTemplate;
use syren::model::{Model, ModelBuilder};
use syren::{Command, ComponentID, ComponentRegistry, DetRng, Entity};

/// Number of an agent; numbers are given in the order of the spawn commands.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Number(u32);

const NAMES: [&str; 3] = ["ant", "bee", "cat"];

/// Whether agents are spawned or despawned by one batch command or by one
/// command per agent.
#[derive(Clone, Copy, Debug)]
enum By {
    Batch,
    Agent,
}

/// Numbers of hook calls of one template.
#[derive(Default)]
struct Calls {
    spawn: AtomicUsize,
    spawn_batch: AtomicUsize,
    despawn: AtomicUsize,
    despawn_batch: AtomicUsize,
}

/// Agents that one drain adds to a population: first those of batches, then
/// the others, both in command order.
#[derive(Default)]
struct Births {
    in_batches: Vec<u32>,
    single: Vec<u32>,
}

/// A model next to plain lists of what its populations must be.
struct Checked {
    model: Model,
    number: ComponentID,
    calls: [Arc<Calls>; 3],
    next_number: u32,
    /// Living agents in spawn order, by template. Agents born since the last
    /// tick have no entity yet.
    populations: [Vec<(Option<Entity>, u32)>; 3],
    births: [Births; 3],
    /// Agents killed since the last tick.
    killed: HashMap<Entity, usize>,
    /// Numbers of calls: spawn, spawn batch, despawn, despawn batch.
    expected_calls: [[usize; 4]; 3],
}

impl Checked {
    fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let number = registry.register::<Number>().unwrap();
        let registry = Arc::new(RwLock::new(registry));
        let mut builder = ModelBuilder::new().with_component_registry(registry);
        let calls: [Arc<Calls>; 3] = Default::default();
        for (name, calls) in NAMES.into_iter().zip(&calls) {
            let count = |counter: fn(&Calls) -> &AtomicUsize| {
                let calls = Arc::clone(calls);
                move || {
                    counter(&calls).fetch_add(1, Ordering::Relaxed);
                }
            };
            let spawn = count(|c| &c.spawn);
            let spawn_batch = count(|c| &c.spawn_batch);
            let despawn = count(|c| &c.despawn);
            let despawn_batch = count(|c| &c.despawn_batch);
            let template = AgentTemplate::builder(name)
                .with_component::<Number>(number)
                .unwrap()
                .on_spawn(Box::new(move |_, _| spawn()))
                .on_spawn_batch(Box::new(move |_, _| spawn_batch()))
                .on_despawn(Box::new(move |_, _| despawn()))
                .on_despawn_batch(Box::new(move |_, _| despawn_batch()))
                .build();
            builder = builder.with_agent_template(template).unwrap();
        }
        Self {
            model: builder.build().unwrap(),
            number,
            calls,
            next_number: 0,
            populations: Default::default(),
            births: Default::default(),
            killed: HashMap::new(),
            expected_calls: Default::default(),
        }
    }

    /// Defers the spawn of `count` agents.
    fn spawn(&mut self, template: usize, count: usize, by: By) {
        if count == 0 {
            return;
        }
        let numbers: Vec<u32> = (self.next_number..).take(count).collect();
        self.next_number += count as u32;
        let ecs = self.model.ecs().world_ref();
        let handle = self.model.agents().get(NAMES[template]).unwrap();
        self.expected_calls[template][0] += count;
        match by {
            By::Batch => {
                let values: Vec<Number> = numbers.iter().copied().map(Number).collect();
                let batch = handle.batch(count).unwrap();
                let batch = batch.set_column(self.number, values).unwrap();
                batch.spawn(ecs).unwrap();
                self.births[template].in_batches.extend(numbers);
                self.expected_calls[template][1] += 1;
            }
            By::Agent => {
                for &number in &numbers {
                    let spawner = handle.spawner().set(self.number, Number(number));
                    spawner.unwrap().spawn(ecs).unwrap();
                }
                self.births[template].single.extend(numbers);
            }
        }
    }

    /// Defers the death of the agents of a template at the given positions.
    /// Positions of agents that were killed since the last tick are ignored.
    fn kill(&mut self, template: usize, positions: &[usize], by: By) {
        let mut victims = Vec::new();
        for &position in positions {
            let entity = self.populations[template][position].0;
            let entity = entity.expect("agent of an earlier tick");
            if self.killed.insert(entity, template).is_none() {
                victims.push(entity);
            }
        }
        let calls = &mut self.expected_calls[template];
        calls[2] += victims.len();
        calls[3] += usize::from(!victims.is_empty() && matches!(by, By::Batch));
        let ecs = self.model.ecs().world_ref();
        match by {
            By::Batch => {
                let command = Command::DespawnBatch { entities: victims };
                ecs.defer(command).unwrap();
            }
            By::Agent => {
                for entity in victims {
                    ecs.defer(Command::Despawn { entity }).unwrap();
                }
            }
        }
    }

    /// Positions of `count` different agents of a template.
    fn choose(&self, rng: &mut DetRng, template: usize, count: usize) -> Vec<usize> {
        let mut positions: Vec<usize> = (0..self.populations[template].len()).collect();
        let count = count.min(positions.len());
        for i in 0..count {
            let other = i + rng.next_index(positions.len() - i);
            positions.swap(i, other);
        }
        positions.truncate(count);
        positions
    }

    /// Applies the deferred commands; the next tick delivers their events.
    fn drain_without_delivery(&mut self) {
        self.model.ecs().apply_deferred_commands().unwrap();
        self.end_drain();
    }

    /// Applies one drain to the expected populations.
    fn end_drain(&mut self) {
        let killed = &self.killed;
        for (population, births) in self.populations.iter_mut().zip(&mut self.births) {
            population.retain(|(entity, _)| !entity.is_some_and(|e| killed.contains_key(&e)));
            let births = std::mem::take(births);
            let new = births.in_batches.into_iter().chain(births.single);
            population.extend(new.map(|number| (None, number)));
        }
    }

    /// Ticks the model and compares it with the expected state.
    fn tick(&mut self) {
        self.model.tick().unwrap();
        self.end_drain();
        let (ecs, agents) = (self.model.ecs().world_ref(), self.model.agents());
        for (template, name) in NAMES.into_iter().enumerate() {
            let id = agents.id(name).unwrap();
            let found: Vec<Entity> = agents.entities(id).collect();
            let expected = &mut self.populations[template];
            assert_eq!(found.len(), expected.len());
            for (entity, (known, number)) in found.into_iter().zip(expected) {
                let value: Number = ecs.read_entity_component(entity, self.number).unwrap();
                assert_eq!(value, Number(*number));
                assert_eq!(*known.get_or_insert(entity), entity);
                assert_eq!(agents.entity_template(entity), Some(id));
            }
        }
        for (entity, _) in self.killed.drain() {
            assert_eq!(agents.entity_template(entity), None);
        }
        for (calls, expected) in self.calls.iter().zip(&self.expected_calls) {
            let counters = [
                &calls.spawn,
                &calls.spawn_batch,
                &calls.despawn,
                &calls.despawn_batch,
            ];
            assert_eq!(counters.map(|c| c.load(Ordering::Relaxed)), *expected);
        }
    }
}

/// Every drain has as many births as deaths, for enough ticks that the
/// populations are compacted several times.
fn keeps_a_constant_population(agents: usize, turnover: usize, ticks: usize) {
    let mut failed = Vec::new();
    for births in [By::Batch, By::Agent] {
        for deaths in [By::Batch, By::Agent] {
            let mut checked = Checked::new();
            checked.spawn(0, agents, By::Batch);
            checked.tick();
            for tick in 0..ticks {
                let victims: Vec<usize> = (0..turnover)
                    .map(|i| (i * 37 + tick * 11) % agents)
                    .collect();
                checked.kill(0, &victims, deaths);
                let died = checked.killed.len();
                checked.spawn(0, died, births);
                let run = std::panic::AssertUnwindSafe(|| checked.tick());
                if std::panic::catch_unwind(run).is_err() {
                    failed.push((births, deaths, tick));
                    break;
                }
            }
        }
    }
    assert!(failed.is_empty(), "births, deaths, tick: {failed:?}");
}

#[test]
fn a_population_that_replaces_a_quarter_per_tick_stays_constant() {
    keeps_a_constant_population(200, 50, 60);
}

#[test]
fn a_population_that_replaces_1_of_100_per_tick_stays_constant() {
    keeps_a_constant_population(1_000, 10, 1_100);
}

#[test]
fn a_large_population_that_replaces_1_of_100_per_tick_stays_constant() {
    keeps_a_constant_population(10_000, 100, 220);
}

fn random_churn(seed: u64) {
    const TICKS: usize = 30;
    const MAX: usize = 150;
    let mut rng = DetRng::from_seed(seed);
    let mut checked = Checked::new();
    for template in 0..3 {
        checked.spawn(template, MAX, By::Batch);
    }
    checked.tick();
    for _ in 0..TICKS {
        for drain in 0..1 + rng.next_index(2) {
            if drain > 0 {
                checked.drain_without_delivery();
            }
            for _ in 0..1 + rng.next_index(6) {
                let (template, count) = (rng.next_index(3), rng.next_index(MAX));
                let by = [By::Batch, By::Agent][rng.next_index(2)];
                // The entities of agents born in the first drain are known
                // only after the tick, so only the first drain kills.
                if drain == 0 && rng.next_index(2) == 0 {
                    let living = checked.populations[template].len();
                    let deaths = rng.next_index(living * 3 / 4 + 1);
                    let victims = checked.choose(&mut rng, template, deaths);
                    checked.kill(template, &victims, by);
                } else {
                    checked.spawn(template, count, by);
                }
            }
        }
        checked.tick();
    }
}

/// Random deaths and births of three templates, in one or two drains per tick.
#[test]
fn random_deaths_and_births_give_the_expected_populations() {
    let failed: Vec<u64> = (0..60)
        .filter(|&seed| std::panic::catch_unwind(|| random_churn(seed)).is_err())
        .collect();
    assert!(failed.is_empty(), "seeds {failed:?}");
}

/// Batches large enough to be recorded in parallel, into reused slots.
#[test]
fn parallel_batches_into_reused_slots_give_the_expected_populations() {
    for deaths in [By::Batch, By::Agent] {
        let mut rng = DetRng::from_seed(7);
        let mut checked = Checked::new();
        checked.spawn(0, 80_000, By::Batch);
        checked.spawn(1, 1_000, By::Batch);
        checked.tick();
        for _ in 0..4 {
            let victims = checked.choose(&mut rng, 0, 70_000);
            checked.kill(0, &victims, deaths);
            let victims = checked.choose(&mut rng, 1, 500);
            checked.kill(1, &victims, By::Agent);
            checked.spawn(0, 70_000, By::Batch);
            checked.spawn(1, 500, By::Batch);
            checked.tick();
        }
    }
}
