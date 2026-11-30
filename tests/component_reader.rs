//! Reading a component of arbitrary entities.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use syren::advanced::EntityShards;
use syren::{
    AccessSets, Bundle, Command, ComponentID, ComponentReader, ComponentRegistry, ECSError,
    ECSManager, Entity, ExecutionError, FnSystem, Scheduler,
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Wealth(u64);
#[derive(Clone, Copy)]
struct Friend(Entity);

struct World {
    manager: ECSManager,
    wealth: ComponentID,
    friend: ComponentID,
}

impl World {
    fn new() -> Self {
        let mut registry = ComponentRegistry::new();
        let wealth = registry.register::<Wealth>().unwrap();
        let friend = registry.register::<Friend>().unwrap();
        registry.freeze();
        let registry = Arc::new(RwLock::new(registry));
        Self {
            manager: ECSManager::with_registry(EntityShards::new(3).unwrap(), registry),
            wealth,
            friend,
        }
    }

    fn defer(&self, command: Command) {
        self.manager.world_ref().defer(command).unwrap();
    }

    fn spawn(&self, wealth: Option<u64>, friend: Option<Entity>) -> Entity {
        let mut bundle = Bundle::new();
        if let Some(value) = wealth {
            bundle.insert(self.wealth, Wealth(value));
        }
        if let Some(entity) = friend {
            bundle.insert(self.friend, Friend(entity));
        }
        self.defer(Command::Spawn { bundle });
        self.manager.apply_deferred_commands().unwrap().spawned[0].entity
    }
}

fn execution(error: ECSError) -> ExecutionError {
    match error {
        ECSError::Execute(error) => error,
        other => panic!("{other}"),
    }
}

#[test]
fn a_reader_finds_the_component_of_live_entities_only() {
    let world = World::new();
    let rich = world.spawn(Some(10), None);
    let poor = world.spawn(Some(1), Some(rich));
    let without = world.spawn(None, Some(rich));
    let dead = world.spawn(Some(99), None);
    world.defer(Command::Despawn { entity: dead });
    world.manager.apply_deferred_commands().unwrap();
    // The slot of the dead entity is used again.
    let reused = world.spawn(Some(5), None);
    let ecs = world.manager.world_ref();
    ecs.with_component_reader::<Wealth, _>(world.wealth, |reader| {
        assert_eq!(reader.get(rich), Some(&Wealth(10)));
        assert_eq!(reader.get(poor), Some(&Wealth(1)));
        assert_eq!(reader.get(reused), Some(&Wealth(5)));
        assert_eq!(reader.get(without), None);
        assert_eq!(reader.get(dead), None);
        assert_eq!(reader.get(Entity::from_raw(u64::MAX - 1)), None);
        Ok(())
    })
    .unwrap();

    let wrong = ecs.with_component_reader::<u32, _>(world.wealth, |_| Ok(()));
    assert!(matches!(
        execution(wrong.unwrap_err()),
        ExecutionError::QueryTypeMismatch { .. }
    ));
}

/// Shared by the threads of a query, and opened inside its blocks.
#[test]
fn a_reader_serves_the_blocks_of_a_query() {
    let world = World::new();
    let n = if cfg!(miri) { 20 } else { 5_000 };
    let friends: Vec<Entity> = (0..n).map(|i| world.spawn(Some(i), None)).collect();
    for i in 0..n {
        let _ = world.spawn(None, Some(friends[(i * 7 % n) as usize]));
    }
    let ecs = world.manager.world_ref();
    let query = || {
        ecs.query()
            .unwrap()
            .read::<Friend>()
            .unwrap()
            .build()
            .unwrap()
    };
    let expected = n * (n - 1) / 2;

    let total = AtomicU64::new(0);
    ecs.with_component_reader::<Wealth, _>(world.wealth, |reader: &ComponentReader<'_, Wealth>| {
        ecs.for_each_r1::<Friend>(query(), |friend| {
            let wealth = reader.get(friend.0).unwrap().0;
            total.fetch_add(wealth, Ordering::Relaxed);
        })
    })
    .unwrap();
    assert_eq!(total.load(Ordering::Relaxed), expected);

    let nested = AtomicU64::new(0);
    ecs.for_each_r1::<Friend>(query(), |friend| {
        let wealth = ecs.with_component_reader::<Wealth, _>(world.wealth, |reader| {
            Ok(reader.get(friend.0).unwrap().0)
        });
        nested.fetch_add(wealth.unwrap(), Ordering::Relaxed);
    })
    .unwrap();
    assert_eq!(nested.load(Ordering::Relaxed), expected);
}

#[test]
fn writes_and_structural_changes_fail_while_a_reader_lives() {
    let world = World::new();
    let entity = world.spawn(Some(1), None);
    let ecs = world.manager.world_ref();
    let write = || {
        ecs.query()
            .unwrap()
            .write::<Wealth>()
            .unwrap()
            .build()
            .unwrap()
    };
    ecs.with_component_reader::<Wealth, _>(world.wealth, |reader| {
        let error = ecs.for_each_w1::<Wealth>(write(), |w| w.0 = 2).unwrap_err();
        assert!(matches!(
            execution(error),
            ExecutionError::BorrowConflict { .. }
        ));
        world.defer(Command::Despawn { entity });
        assert!(world.manager.apply_deferred_commands().is_err());
        assert!(ecs.with_exclusive(|_| Ok(())).is_err());
        assert_eq!(reader.get(entity), Some(&Wealth(1)));
        Ok(())
    })
    .unwrap();
    // The other way round, the reader fails.
    ecs.for_each_w1::<Wealth>(write(), |w| {
        let error = ecs
            .with_component_reader::<Wealth, _>(world.wealth, |_| Ok(()))
            .unwrap_err();
        assert!(matches!(
            execution(error),
            ExecutionError::BorrowConflict { .. }
        ));
        w.0 += 1;
    })
    .unwrap();
    world.manager.apply_deferred_commands().unwrap();
}

#[test]
fn a_system_must_declare_what_it_reads() {
    let world = World::new();
    let wealth = world.wealth;
    for declares in [false, true] {
        let mut access = AccessSets::default();
        if declares {
            access.read.set(wealth);
        }
        let mut scheduler = Scheduler::new();
        scheduler.add_system(FnSystem::new(1, "read", access, move |ecs| {
            ecs.with_component_reader::<Wealth, _>(wealth, |_| Ok(()))
        }));
        match world.manager.run(&mut scheduler) {
            Ok(()) => assert!(declares),
            Err(error) => assert!(
                !declares && matches!(execution(error), ExecutionError::UndeclaredAccess { .. })
            ),
        }
    }
}
