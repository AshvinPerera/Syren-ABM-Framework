//! GPU systems and GPU messages. Skipped without an adapter; see `gpu_support`.

#![cfg(feature = "gpu")]

mod gpu_support;

use gpu_support::*;
use syren::{ExecutionError, GpuLimit};

/// Number of rows that needs more workgroups of one invocation than a device
/// dispatches at once.
const MANY_ROWS: u32 = 70_000;

#[test]
fn rows_beyond_the_workgroup_limit_are_dispatched_in_parts() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a(0..MANY_ROWS);
    for tick in 1..=2 {
        world
            .run(Shader::new(1, &[], &[world.a], increment(1)).own_row_only())
            .unwrap();
        let expected: Vec<u32> = (0..MANY_ROWS).map(|v| v + tick).collect();
        assert!(world.read_a(&agents) == expected);
    }

    // `archetype_base` counts the rows before the part.
    let source = r#"
struct Params { entity_len: u32, archetype_base: u32 };
@group(0) @binding(0) var<storage, read_write> column: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < params.entity_len) { column[id.x] = params.archetype_base + id.x; }
}
"#;
    world
        .run(Shader::new(1, &[], &[world.a], source).own_row_only())
        .unwrap();
    let mut values = world.read_a(&agents);
    values.sort_unstable();
    assert!(values == (0..MANY_ROWS).collect::<Vec<_>>());
}

/// A shader that may read other rows is never split.
#[test]
fn rows_beyond_the_workgroup_limit_are_an_error_by_default() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a(0..MANY_ROWS);
    let error = world
        .run(Shader::new(1, &[], &[world.a], increment(1)))
        .unwrap_err();
    let ExecutionError::GpuLimitExceeded { limit } = execution_error(error) else {
        panic!("not a limit error");
    };
    let GpuLimit {
        needed,
        limit,
        remedy,
        ..
    } = *limit;
    assert!(needed == u64::from(MANY_ROWS) && limit < needed);
    let remedy = remedy.unwrap();
    assert!(remedy.contains("workgroup size of at least 2"), "{remedy}");
    assert!(world.read_a(&agents) == (0..MANY_ROWS).collect::<Vec<_>>());

    world
        .run(Shader::new(1, &[], &[world.a], increment(2)))
        .unwrap();
    assert!(world.read_a(&agents) == (1..=MANY_ROWS).collect::<Vec<_>>());
}

#[test]
fn the_workgroup_size_is_the_shaders() {
    if !gpu_available() {
        return;
    }
    for size in [1, 7, 64, 256] {
        let world = World::new();
        let agents = world.spawn_a(std::iter::repeat_n(0, 1_000));
        world
            .run(Shader::new(1, &[], &[world.a], increment(size)))
            .unwrap();
        assert!(world.read_a(&agents).iter().all(|&v| v == 1), "{size}");
    }
}

#[test]
fn invalid_shaders_are_errors_and_other_worlds_keep_working() {
    if !gpu_available() {
        return;
    }
    let world = World::new();
    let agents = world.spawn_a([1, 2]);
    // Syntax, a missing entry point, and a binding the system does not have.
    let wrong_binding = r#"
@group(0) @binding(5) var<storage, read_write> column: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { column[id.x] = 1u; }
"#;
    for (source, is_mismatch) in [
        ("not wgsl", true),
        ("fn other() {}", true),
        (wrong_binding, false),
    ] {
        let error = world
            .run(Shader::new(1, &[], &[world.a], source))
            .unwrap_err();
        match execution_error(error) {
            ExecutionError::GpuShaderMismatch { .. } => assert!(is_mismatch),
            ExecutionError::GpuDispatchFailed { .. } => assert!(!is_mismatch),
            other => panic!("{other}"),
        }
    }
    assert_eq!(world.read_a(&agents), [1, 2]);

    for world in [world, World::new()] {
        let agents = world.spawn_a([10]);
        world
            .run(Shader::new(1, &[], &[world.a], increment(64)))
            .unwrap();
        assert_eq!(world.read_a(&agents), [11]);
    }
}
