//! Selection of the GPU adapter. The test changes process-wide state, so it is
//! the only one of its target.

#![cfg(feature = "gpu")]

mod gpu_support;

use gpu_support::{increment, Shader, World};
use syren::gpu::{self, GpuOptions};
use syren::{ECSError, ExecutionError};

#[test]
fn a_failed_selection_is_not_remembered() {
    let missing = GpuOptions {
        adapter_name: Some("no adapter has this name".into()),
        ..GpuOptions::default()
    };
    gpu::configure(missing).unwrap();
    let world = World::new();
    let agents = world.spawn_a([1]);
    let run = || world.run(Shader::new(1, &[], &[world.a], increment(1)));
    for _ in 0..2 {
        assert!(matches!(
            run().unwrap_err(),
            ECSError::Execute(ExecutionError::GpuInitFailed { .. })
        ));
        assert!(gpu::adapter_info().is_err());
    }

    gpu::configure(GpuOptions::default()).unwrap();
    let Ok(info) = gpu::adapter_info() else {
        eprintln!("skipping: no adapter");
        return;
    };
    assert!(!info.name.is_empty());
    run().unwrap();
    assert_eq!(world.read_a(&agents), [2]);

    // An existing device cannot be reconfigured. Released, it stays with the
    // worlds that use it, and other worlds receive a new one.
    assert!(gpu::configure(GpuOptions::default()).is_err());
    gpu::release();
    let named = GpuOptions {
        adapter_name: Some(info.name.to_uppercase()),
        ..GpuOptions::default()
    };
    gpu::configure(named).unwrap();
    run().unwrap();
    assert_eq!(world.read_a(&agents), [3]);
    let other = World::new();
    let agents = other.spawn_a([7]);
    other
        .run(Shader::new(1, &[], &[other.a], increment(1)))
        .unwrap();
    assert_eq!(other.read_a(&agents), [8]);
    assert_eq!(gpu::adapter_info().unwrap().name, info.name);
}
