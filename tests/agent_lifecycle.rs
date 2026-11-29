//! Agent registry, lifecycle hooks and batch methods of `Model`.

#![cfg(feature = "model")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use syren::agents::{AgentTemplate, AgentTemplateBuilder};
use syren::model::{Model, ModelBuilder};
use syren::{
    AccessSets, AgentTemplateId, BatchColumn, Bundle, Command, ComponentID, ComponentRegistry,
    Count, DetRng, Entity, FnSystem, Signature, SpawnBatch, SystemID, FIRST_RESERVED_SYSTEM_ID,
    SPAWN_HOOK_SYSTEM_ID,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct A(u32);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct B(u64);

struct Components {
    registry: Arc<RwLock<ComponentRegistry>>,
    a: ComponentID,
    b: ComponentID,
}

impl Components {
    fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let a = registry.register::<A>().unwrap();
        let b = registry.register::<B>().unwrap();
        Self {
            registry: Arc::new(RwLock::new(registry)),
            a,
            b,
        }
    }

    fn template(&self, name: &str) -> AgentTemplateBuilder {
        AgentTemplate::builder(name)
            .with_component::<A>(self.a)
            .unwrap()
    }

    fn builder(&self) -> ModelBuilder {
        ModelBuilder::new().with_component_registry(Arc::clone(&self.registry))
    }

    /// Model with the given templates.
    fn model(&self, templates: impl IntoIterator<Item = AgentTemplate>) -> Model {
        let mut builder = self.builder();
        for template in templates {
            builder = builder.with_agent_template(template).unwrap();
        }
        builder.build().unwrap()
    }
}

/// Shared log of hook calls.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<String>>>);

impl Log {
    fn push(&self, entry: String) {
        self.0.lock().unwrap().push(entry);
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.0.lock().unwrap())
    }

    /// Adds spawn and despawn hooks that log `name+` and `name-`.
    fn hook(&self, name: &'static str, template: AgentTemplateBuilder) -> AgentTemplateBuilder {
        let (spawned, despawned) = (self.clone(), self.clone());
        template
            .on_spawn(Box::new(move |_, _| spawned.push(format!("{name}+"))))
            .on_despawn(Box::new(move |_, _| despawned.push(format!("{name}-"))))
    }
}

fn population(model: &Model, template: &str) -> Vec<Entity> {
    let id = model.agents().id(template).unwrap();
    model.agents().entities(id).collect()
}

fn live_agents(model: &Model) -> usize {
    let ecs = model.ecs().world_ref();
    let query = ecs.query().unwrap().read::<A>().unwrap().build().unwrap();
    ecs.reduce_read::<A, Count>(query, Count::default, |c, _| c.0 += 1, |c, o| c.0 += o.0)
        .unwrap()
        .0 as usize
}

fn noop(id: SystemID) -> FnSystem<impl Fn(syren::ECSReference<'_>) -> syren::ECSResult<()>> {
    FnSystem::new(id, "noop", AccessSets::default(), |_| Ok(()))
}

/// Command that always fails when it is applied: the value has a type other
/// than the registered one.
fn failing_command(components: &Components) -> Command {
    let mut bundle = Bundle::new();
    bundle.insert(components.b, 5u8);
    Command::Spawn { bundle }
}

#[test]
fn spawn_hooks_observe_the_seed_and_tick_of_their_model() {
    let components = Components::new();
    let contexts = |seed: u64| {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_by_hook = Arc::clone(&seen);
        let template = components
            .template("x")
            .on_spawn(Box::new(move |ecs, entity| {
                let context = ecs.run_context();
                let draw = DetRng::from_context(context, entity.to_raw()).next_u64();
                seen_by_hook.lock().unwrap().push((
                    context.simulation_seed,
                    context.tick,
                    context.system_id,
                    draw,
                ));
            }))
            .build();
        let mut model = components
            .builder()
            .with_seed(seed)
            .with_agent_template(template)
            .unwrap()
            .with_agent_population("x", components.a, vec![A(1)])
            .unwrap()
            .with_system(noop(7))
            .build()
            .unwrap();
        for _ in 0..3 {
            model
                .agents()
                .get("x")
                .unwrap()
                .spawner()
                .spawn(model.ecs().world_ref())
                .unwrap();
            model.tick().unwrap();
        }
        let seen = seen.lock().unwrap().clone();
        seen
    };
    let first = contexts(42);
    let ticks: Vec<u64> = first.iter().map(|c| c.1).collect();
    assert_eq!(ticks, [0, 0, 1, 2]);
    assert!(first.iter().all(|c| c.0 == 42 && c.2 == first[0].2));
    assert!(
        first.iter().all(|c| c.2 != 7),
        "no system has the hooks' id"
    );
    let second = contexts(43);
    assert!(first.iter().zip(&second).all(|(a, b)| a.3 != b.3));
}

#[test]
fn a_second_population_of_the_same_column_is_rejected() {
    let components = Components::new();
    let builder = components
        .builder()
        .with_agent_template(components.template("x").build())
        .unwrap()
        .with_agent_population("x", components.a, vec![A(1), A(2)])
        .unwrap();
    assert!(builder
        .with_agent_population("x", components.a, vec![A(3), A(4)])
        .is_err());
}

#[test]
fn a_batch_spawn_that_returns_an_error_spawned_nothing_of_its_batch() {
    let components = Components::new();
    let log = Log::default();
    let mut model = components.model([log.hook("x", components.template("x")).build()]);
    let ecs = model.ecs().world_ref();
    model
        .agents()
        .get("x")
        .unwrap()
        .spawner()
        .spawn(ecs)
        .unwrap();
    ecs.defer(failing_command(&components)).unwrap();

    let result = model.spawn_agent_batch("x", components.a, vec![A(1), A(2), A(3)]);
    assert!(result.is_err());
    // The spawn queued before the failing command was applied and delivered.
    assert_eq!(log.take(), ["x+"]);
    assert_eq!(population(&model, "x").len(), 1);

    model.tick().unwrap();
    assert_eq!(live_agents(&model), 1);
    assert_eq!(population(&model, "x").len(), 1);
    assert!(log.take().is_empty());
}

#[test]
fn every_way_of_despawning_updates_the_registry_and_calls_the_hook_once() {
    let components = Components::new();
    let log = Log::default();
    let mut model = components.model([
        log.hook("x", components.template("x")).build(),
        log.hook("y", components.template("y")).build(),
    ]);
    let agents = model
        .spawn_agent_batch("x", components.a, vec![A(0); 6])
        .unwrap();
    log.take();

    let ecs = model.ecs().world_ref();
    ecs.defer(Command::Despawn { entity: agents[0] }).unwrap();
    ecs.defer(Command::Remove {
        entity: agents[1],
        component_id: components.a,
    })
    .unwrap();
    ecs.defer(Command::RemoveComponentBatch {
        entities: vec![agents[2]],
        component_id: components.a,
    })
    .unwrap();
    model
        .agents()
        .get("x")
        .unwrap()
        .despawn(ecs, agents[3])
        .unwrap();
    model.tick().unwrap();
    // The registry knows that the entity was spawned from template `x`.
    model.despawn_agent_batch("y", vec![agents[4]]).unwrap();

    assert_eq!(log.take(), ["x-"; 5]);
    assert_eq!(population(&model, "x"), [agents[5]]);
    assert!(population(&model, "y").is_empty());
    for entity in &agents[..5] {
        assert_eq!(model.agents().entity_template(*entity), None);
    }
    assert!(model.agents().entity_template(agents[5]).is_some());
}

/// Slots are reused last-freed-first, also inside one drain.
#[test]
fn an_agent_spawned_into_a_slot_freed_by_the_same_drain_replaces_the_old_agent() {
    let components = Components::new();
    let log = Log::default();
    let mut model = components.model([
        log.hook("x", components.template("x")).build(),
        log.hook("y", components.template("y")).build(),
    ]);
    let old = model
        .spawn_agent_batch("x", components.a, vec![A(0); 64])
        .unwrap();
    log.take();

    let ecs = model.ecs().world_ref();
    let x = model.agents().get("x").unwrap();
    for &entity in &old {
        x.despawn(ecs, entity).unwrap();
    }
    let y = model.agents().get("y").unwrap();
    for _ in 0..64 {
        y.spawner().spawn(ecs).unwrap();
    }
    model.tick().unwrap();

    let new = population(&model, "y");
    assert_eq!(new.len(), 64);
    assert!(
        new.iter()
            .any(|n| old.iter().any(|o| o.to_raw() as u32 == n.to_raw() as u32)),
        "a slot was reused"
    );
    assert!(population(&model, "x").is_empty());
    let calls = log.take();
    assert_eq!(calls.iter().filter(|c| *c == "x-").count(), 64);
    assert_eq!(calls.iter().filter(|c| *c == "y+").count(), 64);
    for entity in old {
        assert_eq!(model.agents().entity_template(entity), None);
    }
}

#[test]
fn batches_that_reuse_the_slots_of_one_drain_leave_only_the_new_agents() {
    let components = Components::new();
    let log = Log::default();
    let mut model = components.model([log.hook("x", components.template("x")).build()]);
    let old = model
        .spawn_agent_batch("x", components.a, vec![A(0); 256])
        .unwrap();
    log.take();

    let ecs = model.ecs().world_ref();
    let template = model.agents().get("x").unwrap();
    ecs.defer(Command::DespawnBatch {
        entities: old.clone(),
    })
    .unwrap();
    template.batch(256).unwrap().spawn(ecs).unwrap();
    model.tick().unwrap();

    let new = population(&model, "x");
    assert_eq!(new.len(), 256);
    assert!(new.iter().all(|entity| !old.contains(entity)));
    let calls = log.take();
    assert_eq!(calls.iter().filter(|c| *c == "x-").count(), 256);
    assert_eq!(calls.iter().filter(|c| *c == "x+").count(), 256);
}

#[test]
fn an_agent_spawned_and_despawned_in_one_drain_leaves_the_registry_empty() {
    let components = Components::new();
    let log = Log::default();
    let mut model = components.model([log.hook("x", components.template("x")).build()]);
    // The next entity of an empty world is the first slot of the first shard;
    // learn its id from a throw-away model of the same shape.
    let predicted = {
        let mut probe = components.model([components.template("x").build()]);
        let ecs = probe.ecs().world_ref();
        let template = probe.agents().get("x").unwrap();
        template.spawner().spawn(ecs).unwrap();
        probe.tick().unwrap();
        population(&probe, "x")[0]
    };
    let ecs = model.ecs().world_ref();
    let template = model.agents().get("x").unwrap();
    template.spawner().spawn(ecs).unwrap();
    template.despawn(ecs, predicted).unwrap();
    model.tick().unwrap();
    assert_eq!(live_agents(&model), 0);
    assert!(population(&model, "x").is_empty());
    assert_eq!(log.take(), ["x+", "x-"]);
}

#[test]
fn a_batch_spawn_returns_only_the_entities_of_its_batch() {
    let components = Components::new();
    let mut model = components.model([components.template("x").build()]);
    let template = model.agents().get("x").unwrap();
    template
        .batch(5)
        .unwrap()
        .spawn(model.ecs().world_ref())
        .unwrap();
    let spawned = model
        .spawn_agent_batch("x", components.a, vec![A(1), A(2)])
        .unwrap();
    assert_eq!(spawned.len(), 2);
    assert_eq!(population(&model, "x").len(), 7);
}

#[test]
fn templates_are_checked_against_the_component_registry() {
    let components = Components::new();
    let wrong_type = AgentTemplate::builder("x")
        .with_component::<u8>(components.a)
        .unwrap()
        .build();
    let unregistered = AgentTemplate::builder("x")
        .with_component::<u8>(200)
        .unwrap()
        .build();
    let empty = AgentTemplate::builder("x").build();
    for template in [wrong_type, unregistered, empty] {
        let result = components
            .builder()
            .with_agent_template(template)
            .and_then(ModelBuilder::build);
        assert!(result.is_err());
    }
}

#[test]
fn a_drain_through_the_manager_delays_the_hooks_to_the_next_delivery() {
    let components = Components::new();
    let log = Log::default();
    let mut model = components.model([log.hook("x", components.template("x")).build()]);
    model
        .agents()
        .get("x")
        .unwrap()
        .spawner()
        .spawn(model.ecs().world_ref())
        .unwrap();
    model.ecs().apply_deferred_commands().unwrap();
    model.tick().unwrap();
    assert_eq!(log.take(), ["x+"]);
    assert_eq!(population(&model, "x").len(), 1);
}

/// Commands that a hook defers are applied by the next drain.
#[test]
fn commands_deferred_by_hooks_are_applied_by_the_next_drain() {
    let components = Components::new();
    let calls = AtomicUsize::new(0);
    let component = components.a;
    let template = components
        .template("x")
        .on_spawn(Box::new(move |ecs, _| {
            if calls.fetch_add(1, Ordering::SeqCst) < 5 {
                let mut bundle = Bundle::new();
                bundle.insert(component, A(9));
                ecs.defer(Command::Spawn { bundle }).unwrap();
            }
        }))
        .build();
    let mut model = components
        .builder()
        .with_agent_template(template)
        .unwrap()
        .with_agent_population("x", components.a, vec![A(0)])
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(live_agents(&model), 1);
    model.tick().unwrap();
    assert_eq!(live_agents(&model), 2);
}

#[test]
fn a_panicking_hook_leaves_the_other_hook_calls_queued() {
    let components = Components::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_by_hook = Arc::clone(&calls);
    let template = components
        .template("x")
        .on_spawn(Box::new(move |_, _| {
            if calls_by_hook.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("first call");
            }
        }))
        .build();
    let mut model = components.model([template]);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        model
            .spawn_agent_batch("x", components.a, vec![A(0); 4])
            .map(drop)
    }));
    assert!(outcome.is_err());
    assert_eq!(population(&model, "x").len(), 4);
    model.tick().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 4);
}

#[test]
fn an_unknown_template_id_does_not_discard_the_other_events() {
    let components = Components::new();
    let log = Log::default();
    let mut model = components.model([log.hook("x", components.template("x")).build()]);
    let mut signature = Signature::default();
    signature.set(components.a);
    let ecs = model.ecs().world_ref();
    ecs.defer(Command::SpawnBatchTagged {
        batch: SpawnBatch {
            count: 1,
            signature,
            columns: vec![BatchColumn {
                component_id: components.a,
                values: Box::new(vec![A(1)]),
                len: 1,
            }],
        },
        template_id: AgentTemplateId(9),
    })
    .unwrap();
    model
        .agents()
        .get("x")
        .unwrap()
        .spawner()
        .spawn(ecs)
        .unwrap();
    assert!(model.tick().is_err());
    assert_eq!(log.take(), ["x+"]);
    assert_eq!(population(&model, "x").len(), 1);
}

#[test]
fn agent_registries_are_sync_and_models_are_send() {
    fn send<T: Send>() {}
    fn sync<T: Sync>() {}
    send::<Model>();
    sync::<syren::agents::AgentRegistry>();
}

/// Default factories are called only for components without an override.
#[test]
fn overridden_components_do_not_call_their_default_factory() {
    let components = Components::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_by_factory = Arc::clone(&calls);
    let mut builder = components.builder();
    let template = builder
        .register_agent_template(
            AgentTemplate::builder("x")
                .with_component_factory(components.a, move || {
                    calls_by_factory.fetch_add(1, Ordering::SeqCst);
                    A(1)
                })
                .unwrap()
                .with_component::<B>(components.b)
                .unwrap()
                .build(),
        )
        .unwrap();
    let mut model = builder.build().unwrap();
    let ecs = model.ecs().world_ref();
    let spawner = template.spawner().set(components.a, A(7)).unwrap();
    spawner.spawn(ecs).unwrap();
    let batch = template.batch(3).unwrap();
    let batch = batch.set_column(components.a, vec![A(7); 3]).unwrap();
    batch.spawn(ecs).unwrap();
    model.apply_deferred_commands().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    template.spawner().spawn(model.ecs().world_ref()).unwrap();
    model.apply_deferred_commands().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn unregistered_templates_neither_spawn_nor_despawn() {
    let components = Components::new();
    let copy = components.template("x").build();
    let mut model = components.model([components.template("x").build()]);
    let agent = model
        .spawn_agent_batch("x", components.a, vec![A(1)])
        .unwrap()[0];
    let ecs = model.ecs().world_ref();
    assert!(copy.spawner().spawn(ecs).is_err());
    assert!(copy.batch(1).is_err());
    assert!(copy.despawn(ecs, agent).is_err());
    model.tick().unwrap();
    assert_eq!(population(&model, "x"), [agent]);
}

#[test]
fn the_ids_of_hooks_are_reserved() {
    for id in [FIRST_RESERVED_SYSTEM_ID, SystemID::MAX] {
        assert!(ModelBuilder::new().with_system(noop(id)).build().is_err());
    }
    let last = FIRST_RESERVED_SYSTEM_ID - 1;
    assert!(ModelBuilder::new().with_system(noop(last)).build().is_ok());
}

/// Hooks of a model that is ticked inside a system of another model observe
/// their own model's context, and the commands they defer belong to it.
#[test]
fn hooks_of_a_model_ticked_inside_a_system_observe_their_own_model() {
    let components = Components::new();
    let contexts = Arc::new(Mutex::new(Vec::new()));
    let contexts_by_hook = Arc::clone(&contexts);
    let component = components.a;
    let template = components
        .template("x")
        .on_spawn(Box::new(move |ecs, _| {
            let context = ecs.run_context();
            contexts_by_hook.lock().unwrap().push((
                context.simulation_seed,
                context.tick,
                context.system_id,
            ));
            let mut bundle = Bundle::new();
            bundle.insert(component, A(5));
            ecs.defer(Command::Spawn { bundle }).unwrap();
        }))
        .build();
    let mut builder = components.builder().with_seed(11);
    let template = builder.register_agent_template(template).unwrap();
    let inner = builder
        .with_system(FnSystem::new(
            3,
            "births",
            AccessSets::default(),
            move |ecs| template.spawner().spawn(ecs),
        ))
        .build()
        .unwrap();
    let inner = Arc::new(Mutex::new(inner));
    let inner_in_system = Arc::clone(&inner);
    let mut outer = ModelBuilder::new()
        .with_seed(99)
        .with_system(FnSystem::new(
            9,
            "outer",
            AccessSets::default(),
            move |_| inner_in_system.lock().unwrap().tick(),
        ))
        .build()
        .unwrap();
    outer.run(3).unwrap();
    assert_eq!(
        *contexts.lock().unwrap(),
        [0, 1, 2].map(|tick| (11, tick, SPAWN_HOOK_SYSTEM_ID))
    );
    // Three agents, and the entities deferred by the hooks of the first two
    // ticks and, at the last drain of the third tick, of the third.
    let inner = inner.lock().unwrap();
    assert_eq!(population(&inner, "x").len(), 3);
    assert!(live_agents(&inner) >= 5);
}
