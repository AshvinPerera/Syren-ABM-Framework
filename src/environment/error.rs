//! Error types for the `environment` module.
//!
//! ## Design
//!
//! The `environment` module uses its own error enum. All public environment
//! APIs return `Result<T, EnvironmentError>`.
//!
//! At scheduler / system boundaries the
//! [`From<EnvironmentError> for ECSError`] implementation (defined in
//! `src/engine/error/mod.rs` behind `#[cfg(feature = "environment")]`)
//! converts the error into `ECSError::Environment`, preserving full
//! diagnostic context.

use crate::engine::error::AccessKind;
use crate::engine::types::{ChannelID, SystemID};

/// Errors that can arise when reading or writing the simulation environment.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EnvironmentError {
    /// A key was requested that was never registered.
    #[error("key not found: {0}")]
    KeyNotFound(String),

    /// The registered type for a key does not match the type requested by the
    /// caller.
    #[error("type mismatch for key '{key}': expected {expected}, got {actual}")]
    TypeMismatch {
        /// The key whose type mismatched.
        key: String,
        /// The name of the type that was registered.
        expected: &'static str,
        /// The name of the type that was requested.
        actual: &'static str,
    },

    /// An environment key was declared with an empty name.
    #[error("environment key must not be empty")]
    EmptyKey,

    /// A handle of another environment was used.
    #[error("key '{key}' belongs to another environment")]
    ForeignKey {
        /// Name of the key.
        key: &'static str,
    },

    /// A system accessed a key that its `AccessSets` do not declare.
    #[error(
        "system {system_id} performed an undeclared {kind:?} of environment key '{key}' (channel {channel_id})"
    )]
    UndeclaredAccess {
        /// The running system.
        system_id: SystemID,
        /// Name of the key.
        key: &'static str,
        /// Channel of the key.
        channel_id: ChannelID,
        /// Kind of access.
        kind: AccessKind,
    },

    /// A value was written from a query closure, or from a task on another
    /// thread than the system's.
    #[error("environment key '{key}' was written outside the body of the system")]
    WriteOutsideSystemBody {
        /// Name of the key.
        key: &'static str,
    },

    /// A value was accessed by name inside a system of the world the
    /// environment is attached to.
    #[error("environment key '{key}' was accessed by name inside a system; use `ecs.env()?`")]
    UseEnvView {
        /// Name of the key.
        key: String,
    },

    /// The world has no environment.
    #[error("no environment is attached to the world")]
    NotAttached,

    /// The world has another environment, or the environment belongs to
    /// another world.
    #[error("the world or the environment is already attached")]
    AlreadyAttached,

    /// A uniform buffer has no fields.
    #[error("an environment uniform needs at least one field")]
    EmptyUniform,

    /// A GPU uniform buffer's packed byte size did not match the expected WGSL layout.
    #[error("uniform layout mismatch: packed {actual} bytes but expected {expected}")]
    UniformLayoutMismatch {
        /// Expected packed byte size.
        expected: usize,
        /// Actual packed byte size.
        actual: usize,
    },
}

/// Convenience alias for environment-domain results.
pub type EnvironmentResult<T> = Result<T, EnvironmentError>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::error::ECSError;

    #[test]
    fn display_key_not_found() {
        let e = EnvironmentError::KeyNotFound("interest_rate".into());
        assert!(e.to_string().contains("interest_rate"));
    }

    #[test]
    fn display_type_mismatch() {
        let e = EnvironmentError::TypeMismatch {
            key: "tax_rate".into(),
            expected: "f32",
            actual: "f64",
        };
        let s = e.to_string();
        assert!(s.contains("tax_rate"));
        assert!(s.contains("f32"));
        assert!(s.contains("f64"));
    }

    #[test]
    fn into_ecs_error_preserves_variant() {
        let e = EnvironmentError::KeyNotFound("x".into());
        let ecs: ECSError = e.into();
        assert!(matches!(
            ecs,
            ECSError::Environment(ref inner) if matches!(**inner, EnvironmentError::KeyNotFound(_))
        ));
    }

    #[test]
    fn into_ecs_error_preserves_type_mismatch() {
        let e = EnvironmentError::TypeMismatch {
            key: "rate".into(),
            expected: "f32",
            actual: "f64",
        };
        let ecs: ECSError = e.into();
        assert!(matches!(
            ecs,
            ECSError::Environment(ref inner) if matches!(**inner, EnvironmentError::TypeMismatch { .. })
        ));
        // Verify the Display output retains the original message.
        assert!(ecs.to_string().contains("rate"));
        assert!(ecs.to_string().contains("f32"));
    }

    #[test]
    fn display_uniform_layout_mismatch() {
        let e = EnvironmentError::UniformLayoutMismatch {
            expected: 16,
            actual: 8,
        };
        let s = e.to_string();
        assert!(s.contains("16"));
        assert!(s.contains("8"));
    }
}
