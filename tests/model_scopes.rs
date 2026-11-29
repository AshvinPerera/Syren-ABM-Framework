//! Root schedulers, sub-schedulers and nested models of one `Model`.

#![cfg(feature = "model")]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use syren::agents::AgentTemplate;
use syren::model::{Model, ModelBuilder, NestedModel, SubScheduler};
use syren::{
    AccessSets, ComponentRegistry, DetRng, ECSError, ECSReference, ECSResult, ExecutionError,
    FnSystem, System, SystemID,
};

fn system(
    id: SystemID,
    f: impl Fn(ECSReference<'_>) -> ECSResult<()> + Send + Sync + 'static,
) -> impl System + 'static {
    FnSystem::new(id, "system", AccessSets::default(), f)
}

fn failure() -> ECSError {
    ECSError::from(ExecutionError::SchedulerInvariantViolation)
}

/// Model whose only system fails on its first run when `fail` is set.
fn failing_once(fail: bool) -> Model {
    let fail = AtomicBool::new(fail);
    ModelBuilder::new()
        .with_seed(1)
        .with_system(system(0, move |_| {
            if fail.swap(false, Ordering::SeqCst) {
                Err(failure())
            } else {
                Ok(())
            }
        }))
        .build()
        .unwrap()
}

#[test]
#[ignore = "two systems of one model with one id draw identical random numbers"]
fn a_system_id_may_be_used_in_one_scope_of_a_model_only() {
    let with_ids = |sub_id, root_id| {
        let mut sub = SubScheduler::new("sub");
        sub.scheduler_mut().add_system(system(sub_id, |_| Ok(())));
        ModelBuilder::new()
            .with_sub_scheduler(sub)
            .with_system(system(root_id, |_| Ok(())))
            .build()
    };
    assert!(with_ids(0, 0).is_err());
    assert!(with_ids(0, 1).is_ok());
}

#[test]
#[ignore = "nested models without a seed all use seed 0"]
fn nested_models_need_a_seed_of_their_own() {
    let parent = |child: Model| {
        ModelBuilder::new()
            .with_nested_model(NestedModel::new("child", child))
            .build()
    };
    let seeded = || ModelBuilder::new().with_seed(0).build().unwrap();
    let unseeded = || ModelBuilder::new().build().unwrap();
    assert!(parent(unseeded()).is_err());
    assert!(parent(seeded()).is_ok());
    // A model between the root and the unseeded model does not hide it.
    let middle = ModelBuilder::new()
        .with_seed(3)
        .with_nested_model(NestedModel::new("inner", unseeded()))
        .build();
    assert!(middle.is_err());
}

#[test]
#[ignore = "a panic in a child removes every nested model from its parent"]
fn a_panicking_child_stays_in_its_parent() {
    let fail = AtomicBool::new(true);
    let child = ModelBuilder::new()
        .with_seed(1)
        .with_system(system(0, move |_| {
            if fail.swap(false, Ordering::SeqCst) {
                panic!("child");
            }
            Ok(())
        }))
        .build()
        .unwrap();
    let mut model = ModelBuilder::new()
        .with_nested_model(NestedModel::new("child", child))
        .build()
        .unwrap();
    assert!(catch_unwind(AssertUnwindSafe(|| model.tick())).is_err());
    assert_eq!(model.nested_models().len(), 1);
    model.tick().unwrap();
    assert_eq!(model.nested_models()[0].model().tick_count(), 1);
}

/// A tick that fails in one child leaves the children at different tick
/// counts; the next tick runs all of them again.
#[test]
fn a_failed_child_tick_can_be_retried() {
    let mut model = ModelBuilder::new()
        .with_nested_model(NestedModel::new("first", failing_once(false)))
        .with_nested_model(NestedModel::new("second", failing_once(true)))
        .build()
        .unwrap();
    assert!(model.tick().is_err());
    model.tick().unwrap();
    assert_eq!(model.tick_count(), 1);
    assert_eq!(model.nested_models()[0].model().tick_count(), 2);
    assert_eq!(model.nested_models()[1].model().tick_count(), 1);
}

#[test]
#[ignore = "a bridge that ticks its parent runs the parent's systems twice"]
fn a_bridge_cannot_tick_its_parent() {
    let runs = Arc::new(AtomicUsize::new(0));
    let runs_in_system = Arc::clone(&runs);
    let child = ModelBuilder::new().with_seed(1).build().unwrap();
    let nested = NestedModel::new("child", child).with_bridge(|parent, _| parent.tick());
    let mut model = ModelBuilder::new()
        .with_nested_model(nested)
        .with_system(system(0, move |_| {
            runs_in_system.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }))
        .build()
        .unwrap();
    assert!(model.tick().is_err());
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    assert_eq!(model.tick_count(), 0);
}

/// Earlier stages of a failed tick keep their effects, and a retry repeats the
/// same tick number.
#[test]
fn a_failed_tick_keeps_the_effects_of_earlier_stages() {
    #[derive(Clone, Copy, Default)]
    struct Value(u32);

    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let value = registry.write().unwrap().register::<Value>().unwrap();
    let ticks = Arc::new(Mutex::new(Vec::new()));
    let ticks_in_system = Arc::clone(&ticks);
    let mut writes = AccessSets::default();
    writes.write.set(value);
    let mut model = ModelBuilder::new()
        .with_component_registry(registry)
        .with_agent_template(
            AgentTemplate::builder("x")
                .with_component::<Value>(value)
                .unwrap()
                .build(),
        )
        .unwrap()
        .with_agent_population("x", value, vec![Value(0)])
        .unwrap()
        .with_system(FnSystem::new(0, "increment", writes.clone(), |ecs| {
            let query = ecs.query()?.write::<Value>()?.build()?;
            ecs.for_each_w1::<Value>(query, |v| v.0 += 1)
        }))
        .with_system(FnSystem::new(1, "fail", writes, move |ecs| {
            ticks_in_system.lock().unwrap().push(ecs.run_context().tick);
            Err(failure())
        }))
        .build()
        .unwrap();
    assert!(model.tick().is_err());
    assert!(model.tick().is_err());
    let ecs = model.ecs().world_ref();
    let query = ecs.query().unwrap().read::<Value>().unwrap().build();
    let sum = ecs
        .reduce_read::<Value, u32>(query.unwrap(), || 0, |s, v| *s += v.0, |s, o| *s += o)
        .unwrap();
    assert_eq!(sum, 2);
    assert_eq!(*ticks.lock().unwrap(), [0, 0]);
    assert_eq!(model.tick_count(), 0);
}

/// Systems with the same id in nested models draw from their own model's seed.
#[test]
fn nested_models_with_different_seeds_draw_different_numbers() {
    let draws = Arc::new(Mutex::new(Vec::new()));
    let child = |seed| {
        let draws = Arc::clone(&draws);
        ModelBuilder::new()
            .with_seed(seed)
            .with_system(system(0, move |ecs| {
                let draw = DetRng::from_context(ecs.run_context(), 1).next_u64();
                draws.lock().unwrap().push(draw);
                Ok(())
            }))
            .build()
            .unwrap()
    };
    let mut model = ModelBuilder::new()
        .with_nested_model(NestedModel::new("1", child(1)))
        .with_nested_model(NestedModel::new("2", child(2)))
        .build()
        .unwrap();
    model.tick().unwrap();
    let draws = draws.lock().unwrap();
    assert_ne!(draws[0], draws[1]);
}
