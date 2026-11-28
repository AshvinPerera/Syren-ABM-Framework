//! Semantics of deferred structural commands: lifecycle events, atomicity,
//! commands on dead entities, and entity locations after swap-removes.

use std::sync::{Arc, RwLock};

use syren::{
    advanced::EntityShards, Bundle, Command, ComponentID, ComponentRegistry, ECSManager, Entity,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Position(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Velocity(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tag(u32);

struct World {
    ecs: ECSManager,
    position: ComponentID,
    velocity: ComponentID,
    tag: ComponentID,
}

fn world() -> World {
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let (position, velocity, tag) = {
        let mut r = registry.write().unwrap();
        let ids = (
            r.register::<Position>().unwrap(),
            r.register::<Velocity>().unwrap(),
            r.register::<Tag>().unwrap(),
        );
        r.freeze();
        ids
    };
    World {
        ecs: ECSManager::with_registry(EntityShards::new(3).unwrap(), registry),
        position,
        velocity,
        tag,
    }
}

impl World {
    fn spawn(&self, position: Option<u32>, velocity: Option<u32>) -> Entity {
        let mut bundle = Bundle::new();
        if let Some(p) = position {
            bundle.insert(self.position, Position(p));
        }
        if let Some(v) = velocity {
            bundle.insert(self.velocity, Velocity(v));
        }
        self.ecs
            .world_ref()
            .defer(Command::Spawn { bundle })
            .unwrap();
        self.ecs.apply_deferred_commands().unwrap().spawned[0].entity
    }

    fn position_of(&self, entity: Entity) -> Option<u32> {
        self.ecs
            .world_ref()
            .read_entity_component::<Position>(entity, self.position)
            .ok()
            .map(|p| p.0)
    }

    fn velocity_of(&self, entity: Entity) -> Option<u32> {
        self.ecs
            .world_ref()
            .read_entity_component::<Velocity>(entity, self.velocity)
            .ok()
            .map(|v| v.0)
    }

    fn defer(&self, command: Command) {
        self.ecs.world_ref().defer(command).unwrap();
    }
}

#[test]
fn removing_the_last_component_despawns_with_an_event() {
    let w = world();
    let e = w.spawn(Some(1), None);
    w.defer(Command::Remove {
        entity: e,
        component_id: w.position,
    });
    let events = w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(events.despawned.len(), 1);
    assert_eq!(events.despawned[0].entity, e);
    assert_eq!(w.position_of(e), None);
}

#[test]
fn batch_removal_of_the_last_component_despawns_with_events() {
    let w = world();
    let a = w.spawn(Some(1), None);
    let b = w.spawn(Some(2), Some(2));
    w.defer(Command::RemoveComponentBatch {
        entities: vec![a, b],
        component_id: w.position,
    });
    let events = w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(
        events
            .despawned
            .iter()
            .map(|e| e.entity)
            .collect::<Vec<_>>(),
        vec![a]
    );
    assert_eq!(w.position_of(b), None);
    assert_eq!(w.velocity_of(b), Some(2));
}

#[test]
fn failed_batch_removal_leaves_every_entity_unchanged() {
    let w = world();
    let e1 = w.spawn(Some(1), Some(10));
    let e2 = w.spawn(None, Some(20));
    // The duplicate handle of e2 fails the batch after e1's archetype group
    // has been checked; nothing may be applied.
    w.defer(Command::RemoveComponentBatch {
        entities: vec![e1, e2, e2],
        component_id: w.velocity,
    });
    assert!(w.ecs.apply_deferred_commands().is_err());
    assert_eq!(w.velocity_of(e1), Some(10));
    assert_eq!(w.position_of(e1), Some(1));
    assert_eq!(w.velocity_of(e2), Some(20));
}

#[test]
fn despawning_a_dead_entity_is_a_counted_no_op() {
    let w = world();
    let e1 = w.spawn(Some(1), None);
    let e2 = w.spawn(Some(2), None);
    w.defer(Command::Despawn { entity: e1 });
    w.defer(Command::Despawn { entity: e1 });
    w.defer(Command::Despawn { entity: e2 });
    let events = w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(events.despawned.len(), 2);
    assert_eq!(events.stale.despawns, 1);
    assert_eq!(w.position_of(e2), None);
}

#[test]
fn commands_on_entities_killed_earlier_in_the_drain_are_counted_no_ops() {
    let w = world();
    let e = w.spawn(Some(1), None);
    let survivor = w.spawn(Some(5), None);
    w.defer(Command::Despawn { entity: e });
    w.defer(Command::Add {
        entity: e,
        component_id: w.velocity,
        value: Box::new(Velocity(1)),
    });
    w.defer(Command::Remove {
        entity: e,
        component_id: w.position,
    });
    w.defer(Command::Set {
        entity: e,
        component_id: w.position,
        value: Box::new(Position(9)),
    });
    w.defer(Command::Set {
        entity: survivor,
        component_id: w.position,
        value: Box::new(Position(6)),
    });
    let events = w.ecs.apply_deferred_commands().unwrap();
    assert_eq!(events.stale.adds, 1);
    assert_eq!(events.stale.removes, 1);
    assert_eq!(events.stale.sets, 1);
    assert_eq!(w.position_of(survivor), Some(6));
}

#[test]
fn strict_mode_rejects_commands_on_dead_entities() {
    let w = world();
    let e = w.spawn(Some(1), None);
    w.ecs
        .world_ref()
        .with_exclusive(|data| {
            data.set_strict_commands(true);
            Ok(())
        })
        .unwrap();
    w.defer(Command::Despawn { entity: e });
    w.defer(Command::Despawn { entity: e });
    assert!(w.ecs.apply_deferred_commands().is_err());
}

#[test]
fn a_stale_handle_never_aliases_the_reused_slot() {
    let w = world();
    let old = w.spawn(Some(1), None);
    w.defer(Command::Despawn { entity: old });
    w.ecs.apply_deferred_commands().unwrap();
    // Spawn enough entities that the freed slot is reused.
    let mut fresh = Vec::new();
    for i in 0..64 {
        fresh.push(w.spawn(Some(100 + i), None));
    }
    assert!(fresh.iter().all(|&e| e != old));
    assert_eq!(w.position_of(old), None);
    w.defer(Command::Set {
        entity: old,
        component_id: w.position,
        value: Box::new(Position(7)),
    });
    w.ecs.apply_deferred_commands().unwrap();
    for (i, &e) in fresh.iter().enumerate() {
        assert_eq!(w.position_of(e), Some(100 + i as u32));
    }
}

/// Every live entity must still resolve to the value it was given.
fn assert_locations(w: &World, expected: &[(Entity, u32)]) {
    for &(entity, value) in expected {
        assert_eq!(w.position_of(entity), Some(value), "{entity:?}");
    }
}

#[test]
fn swapped_in_entities_keep_their_locations_through_migrations_and_despawns() {
    let w = world();
    let mut live: Vec<(Entity, u32)> = (0..200).map(|i| (w.spawn(Some(i), None), i)).collect();

    // Per-entity migration from the middle of the archetype.
    w.defer(Command::Add {
        entity: live[10].0,
        component_id: w.tag,
        value: Box::new(Tag(1)),
    });
    w.ecs.apply_deferred_commands().unwrap();
    assert_locations(&w, &live);

    // Batch migration of scattered rows.
    let batch: Vec<Entity> = live.iter().step_by(7).map(|&(e, _)| e).collect();
    let len = batch.len();
    w.defer(Command::AddComponentBatch {
        entities: batch,
        component_id: w.velocity,
        values: Box::new(vec![Velocity(3); len]),
        len,
    });
    w.ecs.apply_deferred_commands().unwrap();
    assert_locations(&w, &live);

    // Batch despawn with chained swaps (the last rows are also targets).
    let doomed: Vec<Entity> = live
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 5 == 0 || *i >= 190)
        .map(|(_, &(e, _))| e)
        .collect();
    w.defer(Command::DespawnBatchTagged {
        entities: doomed.clone(),
        template_id: syren::AgentTemplateId(1),
    });
    w.ecs.apply_deferred_commands().unwrap();
    live.retain(|(e, _)| !doomed.contains(e));
    assert_locations(&w, &live);

    // Per-entity despawns interleaved with removals.
    for &(e, _) in live.iter().take(20) {
        w.defer(Command::Despawn { entity: e });
    }
    w.ecs.apply_deferred_commands().unwrap();
    live.drain(..20);
    assert_locations(&w, &live);
    for &e in &doomed {
        assert_eq!(w.position_of(e), None);
    }
}
