//! What the engine reads from a system's shader.

use wgpu::naga::{self, AddressSpace, ShaderStage, StorageAccess};

use crate::engine::error::{ECSError, ECSResult, ExecutionError};

/// Facts about one compute entry point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShaderInfo {
    /// Workgroup size in the three dimensions.
    pub(crate) workgroup_size: [u32; 3],
    /// Bindings of group 1 that are declared `read_write`, in ascending order.
    pub(crate) writable_resources: Vec<u32>,
}

impl ShaderInfo {
    /// Parses `source` and describes its compute entry point `entry_point`.
    ///
    /// # Errors
    /// [`ExecutionError::GpuShaderMismatch`] if the source is not valid WGSL,
    /// has no such entry point, or sets its workgroup size by an override.
    pub(crate) fn parse(source: &str, entry_point: &str) -> ECSResult<Self> {
        let module = naga::front::wgsl::parse_str(source)
            .map_err(|error| mismatch(error.emit_to_string(source)))?;
        let entry = module
            .entry_points
            .iter()
            .find(|entry| entry.stage == ShaderStage::Compute && entry.name == entry_point)
            .ok_or_else(|| mismatch(format!("no compute entry point {entry_point:?}")))?;
        if entry.workgroup_size_overrides.is_some() {
            return Err(mismatch(format!(
                "the workgroup size of {entry_point:?} depends on an override"
            )));
        }
        let mut writable_resources: Vec<u32> = module
            .global_variables
            .iter()
            .filter_map(|(_, variable)| {
                let binding = variable.binding.as_ref().filter(|b| b.group == 1)?;
                match variable.space {
                    AddressSpace::Storage { access } if access.contains(StorageAccess::STORE) => {
                        Some(binding.binding)
                    }
                    _ => None,
                }
            })
            .collect();
        writable_resources.sort_unstable();
        Ok(Self {
            workgroup_size: entry.workgroup_size,
            writable_resources,
        })
    }
}

/// Error about a shader that does not fit its declaration.
pub(crate) fn mismatch(message: impl Into<Box<str>>) -> ECSError {
    ECSError::from(ExecutionError::GpuShaderMismatch {
        message: message.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHADER: &str = "
        @group(0) @binding(0) var<storage, read_write> column: array<u32>;
        @group(1) @binding(0) var<storage, read> input: array<u32>;
        @group(1) @binding(2) var<storage, read_write> output: array<u32>;
        @group(1) @binding(1) var<storage, read_write> counter: array<atomic<u32>>;
        @compute @workgroup_size(4, 2)
        fn update(@builtin(global_invocation_id) id: vec3<u32>) {
            column[id.x] = input[id.x];
            output[id.x] = atomicAdd(&counter[0], 1u);
        }
        override size: u32 = 4u;
        @compute @workgroup_size(size)
        fn overridden() {}
    ";

    #[test]
    fn workgroup_size_and_writable_bindings_come_from_the_source() {
        let info = ShaderInfo::parse(SHADER, "update").unwrap();
        assert_eq!(info.workgroup_size, [4, 2, 1]);
        assert_eq!(info.writable_resources, [1, 2]);
    }

    #[test]
    fn unusable_shaders_are_rejected() {
        for (source, entry) in [
            ("not wgsl", "main"),
            (SHADER, "main"),
            (SHADER, "overridden"),
        ] {
            let error = ShaderInfo::parse(source, entry).unwrap_err();
            assert!(matches!(
                error,
                ECSError::Execute(ExecutionError::GpuShaderMismatch { .. })
            ));
        }
    }
}
