//! Runtime errors for ECS execution and query iteration.
//!
//! This module defines [`ExecutionError`], the single error type returned by all
//! fallible ECS operations, along with the supporting enums [`AccessKind`] and
//! [`InvalidAccessReason`] that appear in its variants.
//!
//! ## Error categories
//!
//! | Variant | Cause |
//! |---|---|
//! | [`StructuralMutationDuringIteration`] | Spawn/despawn or component add/remove called while a query iterator is live |
//! | [`BorrowConflict`] | Conflicting read/write access between parallel systems or within a single query |
//! | [`InvalidQueryAccess`] | Contradictory access declarations (e.g. read + write on the same component) |
//! | [`MissingComponent`] | Query tried to fetch a component absent from the matched archetype |
//! | [`DuplicateSystemId`] | Scheduler was given multiple systems with the same ID |
//! | [`UnknownSystemId`] | Scheduler ordering referenced an unregistered system ID |
//! | [`SelfSystemOrdering`] | Scheduler ordering made a system depend on itself |
//! | [`ReservedSystemId`] | A system uses an id reserved for the engine |
//! | [`ReentrantTick`] | A bridge ticked the model that was running it |
//! | [`SchedulerInvariantViolation`] | Scheduler broke its own declared access guarantees |
//! | [`SchedulerCycle`] | Channel or explicit-ordering edges form a dependency cycle |
//! | [`LockPoisoned`] | A thread panicked while holding a synchronisation primitive |
//! | `Gpu*` *(feature = "gpu")* | GPU unavailable, component not GPU-safe, or dispatch failure |
//! | [`InternalExecutionError`] | Unsafe execution path invoked incorrectly |
//!
//! [`StructuralMutationDuringIteration`]: ExecutionError::StructuralMutationDuringIteration
//! [`BorrowConflict`]: ExecutionError::BorrowConflict
//! [`InvalidQueryAccess`]: ExecutionError::InvalidQueryAccess
//! [`MissingComponent`]: ExecutionError::MissingComponent
//! [`DuplicateSystemId`]: ExecutionError::DuplicateSystemId
//! [`UnknownSystemId`]: ExecutionError::UnknownSystemId
//! [`SelfSystemOrdering`]: ExecutionError::SelfSystemOrdering
//! [`ReservedSystemId`]: ExecutionError::ReservedSystemId
//! [`ReentrantTick`]: ExecutionError::ReentrantTick
//! [`SchedulerInvariantViolation`]: ExecutionError::SchedulerInvariantViolation
//! [`SchedulerCycle`]: ExecutionError::SchedulerCycle
//! [`LockPoisoned`]: ExecutionError::LockPoisoned
//! [`InternalExecutionError`]: ExecutionError::InternalExecutionError

use std::fmt;

use crate::engine::types::ComponentID;

#[cfg(feature = "gpu")]
use crate::engine::types::ArchetypeID;

#[cfg(feature = "gpu")]
use crate::engine::types::GPUAccessMode;

/// Kind of component access requested or held during ECS execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessKind {
    /// Shared, read-only access to a component.
    Read,
    /// Exclusive, mutable access to a component.
    Write,
}

/// A device limit that an operation exceeds.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuLimit {
    /// What is limited.
    pub what: &'static str,
    /// Amount the operation needs.
    pub needed: u64,
    /// Amount the device supports.
    pub limit: u64,
    /// How to stay within the limit.
    pub remedy: Option<Box<str>>,
}

#[cfg(feature = "gpu")]
impl fmt::Display for GpuLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            what,
            needed,
            limit,
            remedy,
        } = self;
        write!(
            f,
            "{what}: {needed} needed, but the device supports {limit}"
        )?;
        match remedy {
            Some(remedy) => write!(f, "; {remedy}"),
            None => Ok(()),
        }
    }
}

/// Reason why a query's declared component access was invalid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidAccessReason {
    /// The same component was declared as both read and write.
    ReadAndWrite,
    /// The same component appeared multiple times in access set.
    DuplicateAccess,
    /// A component was declared writable while also excluded (`without`).
    WriteAndWithout,
    /// A component was declared readable while also excluded (`without`).
    ReadAndWithout,
}

/// Reason a boundary-resource access failed.
///
/// Carried by [`ExecutionError::BoundaryAccessFailed`] to distinguish the
/// two user-attributable failure modes of
/// [`ECSReference::boundary`](crate::engine::manager::ECSReference::boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryAccessFailure {
    /// The supplied `BoundaryID` is outside the registered range.
    OutOfRange,
    /// The stored resource's concrete type does not match the requested `R`.
    TypeMismatch,
}

/// Details of [`ExecutionError::QueryTypeMismatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryTypeMismatchError {
    /// Name of the helper or step that detected the mismatch.
    pub method: &'static str,
    /// Whether the mismatched column was read-only or writable.
    pub access: AccessKind,
    /// Column index within the query declaration order.
    pub index: usize,
    /// Runtime component identifier for the mismatched column.
    pub component_id: ComponentID,
    /// Type name recorded when the query was built.
    pub expected: &'static str,
    /// Type name found instead (requested by the helper, or stored in the
    /// column).
    pub actual: &'static str,
}

impl From<QueryTypeMismatchError> for ExecutionError {
    fn from(error: QueryTypeMismatchError) -> Self {
        ExecutionError::QueryTypeMismatch(Box::new(error))
    }
}

/// Errors that occur during ECS execution and iteration.
///
/// These errors represent **violations of ECS runtime safety rules**
/// detected dynamically by the engine, caused by incorrect API use. The error
/// a query or stage reports is deterministic. Errors returned before any
/// work starts (validation, access checks) leave the world unchanged; a
/// fallible query or a failing stage may already have applied writes from
/// other blocks or systems.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionError {
    /// Attempted to mutate ECS structure while iteration was active.
    ///
    /// This includes spawning, despawning, adding/removing components,
    /// or calling `with_exclusive` during iteration.
    StructuralMutationDuringIteration,

    /// Component borrow rules were violated at runtime.
    BorrowConflict {
        /// Component whose borrow was violated.
        component_id: ComponentID,
        /// Existing access mode already held.
        held: AccessKind,
        /// Access mode that was requested.
        requested: AccessKind,
    },

    /// A query declared invalid or contradictory component access.
    InvalidQueryAccess {
        /// The component whose access declaration was invalid.
        component_id: ComponentID,
        /// The specific reason the access was rejected.
        reason: InvalidAccessReason,
    },

    /// A system declared the same channel in both its `produces` and
    /// `consumes` sets.
    ///
    /// This is structurally unsound: the stage packer would place the system
    /// in a stage where it both produces and consumes the channel in one
    /// pass, so the `consumes` observation would read un-finalised channel
    /// data. Always a bug in the system's `AccessSets` declaration.
    ///
    /// Surfaced by [`AccessSets::validate`](crate::engine::systems::AccessSets::validate)
    /// at system-registration time.
    SelfChannelAlias {
        /// The channel ID that appeared in both `produces` and `consumes`.
        channel_id: crate::engine::types::ChannelID,
    },

    /// An attempt to access a boundary resource via
    /// [`ECSReference::boundary`](crate::engine::manager::ECSReference::boundary)
    /// failed because the [`BoundaryID`](crate::engine::types::BoundaryID)
    /// was out of range or the stored resource's concrete type did not
    /// match the requested type.
    ///
    /// Distinct from [`ExecutionError::InternalExecutionError`] because boundary-access
    /// failures are caller-attributable: passing the wrong `BoundaryID` or
    /// the wrong type parameter `R` is a user-level bug, not an engine
    /// invariant violation.
    BoundaryAccessFailed {
        /// Which form the access failure took.
        reason: BoundaryAccessFailure,
        /// The `BoundaryID` that was passed to `ECSReference::boundary`.
        id: crate::engine::types::BoundaryID,
    },

    /// Two boundary resources both declared ownership of the same
    /// [`ChannelID`](crate::engine::types::ChannelID).
    ///
    /// Channel IDs must be unique across all boundary resources so the
    /// scheduler can route `finalise` calls deterministically. This error is
    /// raised by
    /// [`ECSManager::register_boundary`](crate::engine::manager::ECSManager::register_boundary)
    /// when the resource being registered claims a channel that is already
    /// owned by an earlier-registered resource.
    DuplicateChannelRegistration {
        /// The channel ID that appeared in two resources.
        channel_id: crate::engine::types::ChannelID,
        /// The `BoundaryID` of the resource that already owned this channel.
        existing_boundary: crate::engine::types::BoundaryID,
    },

    /// Channel ID allocation exhausted the `u32` identifier space.
    ChannelIdOverflow,

    /// A query attempted to access a component not present in a matched archetype.
    MissingComponent {
        /// The missing component identifier.
        component_id: ComponentID,
    },

    /// A typed query helper was invoked with a Rust type that does not match
    /// the component type bound into the built query.
    QueryTypeMismatch(Box<QueryTypeMismatchError>),

    /// An entity's recorded location points past its chunk's rows.
    RowOutOfRange {
        /// Chunk of the recorded location.
        chunk: crate::engine::types::ChunkID,
        /// Row of the recorded location.
        row: crate::engine::types::RowID,
    },

    /// A running system accessed a component outside its declared
    /// [`AccessSets`](crate::AccessSets).
    ///
    /// A write must be declared as a write; a read may be declared as a read
    /// or a write. The check runs on every query a scheduled system issues
    /// and on every `read_entity_component`; it can be switched off per
    /// scheduler with
    /// [`Scheduler::allow_undeclared_access`](crate::Scheduler::allow_undeclared_access).
    UndeclaredAccess {
        /// The system that issued the access.
        system_id: crate::engine::types::SystemID,
        /// The component it accessed.
        component_id: ComponentID,
        /// How it accessed the component.
        kind: AccessKind,
    },

    /// The scheduler was given more than one system with the same ID.
    ///
    /// System IDs are used as stable ordering keys in the execution graph, so
    /// duplicates would make deterministic planning ambiguous.
    DuplicateSystemId {
        /// The duplicated system identifier.
        system_id: crate::engine::types::SystemID,
    },

    /// An explicit scheduler ordering referenced a system ID that has not
    /// been registered with the scheduler.
    UnknownSystemId {
        /// The missing system identifier.
        system_id: crate::engine::types::SystemID,
    },

    /// An explicit scheduler ordering made a system depend on itself.
    SelfSystemOrdering {
        /// The self-dependent system identifier.
        system_id: crate::engine::types::SystemID,
    },

    /// A system has an id that is reserved for the engine.
    ReservedSystemId {
        /// The reserved id.
        system_id: crate::engine::types::SystemID,
    },

    /// A model was ticked by a bridge of one of its nested models, during its
    /// own tick.
    ReentrantTick,

    /// Execution was aborted because the scheduler violated its declared access guarantees.
    SchedulerInvariantViolation,

    /// The scheduler detected a dependency cycle in the combined
    /// (component-conflict + channel-ordering + explicit-ordering) partial order.
    ///
    /// Common cycle shape: system A produces channel X and consumes channel Y;
    /// system B produces channel Y and consumes channel X. Break the cycle by
    /// removing one dependency, or restructure communication through ECS
    /// components / shared `Arc<Environment>` instead.
    SchedulerCycle,

    /// A synchronization primitive was poisoned (panic while held).
    LockPoisoned {
        /// Description of the poisoned lock.
        what: &'static str,
    },

    /// GPU execution requested but crate was built without `--features gpu`.
    GpuNotEnabled,

    /// Component used by GPU system is not registered as GPU-safe.
    #[cfg(feature = "gpu")]
    GpuUnsupportedComponent {
        /// component ID of the unsupported component.
        component_id: ComponentID,
        /// text name of the unsupported component.
        name: &'static str,
    },

    /// GPU init failed.
    #[cfg(feature = "gpu")]
    GpuInitFailed {
        /// initialization failure reason.
        message: Box<str>,
    },

    /// GPU dispatch failed.
    #[cfg(feature = "gpu")]
    GpuDispatchFailed {
        /// dispatch failure reason.
        message: Box<str>,
    },

    /// The GPU device was lost, for example by a driver reset. The world cannot
    /// use the GPU any more.
    #[cfg(feature = "gpu")]
    GpuDeviceLost {
        /// Reason reported by the device.
        message: Box<str>,
    },

    /// An operation needs more of something than the device supports.
    #[cfg(feature = "gpu")]
    GpuLimitExceeded {
        /// The limit.
        limit: Box<GpuLimit>,
    },

    /// A system's shader is invalid or does not fit the system's declaration.
    #[cfg(feature = "gpu")]
    GpuShaderMismatch {
        /// Description of the mismatch.
        message: Box<str>,
    },

    /// A component was accessed whose values a GPU system of the same run
    /// wrote and that have not been copied back. The system did not declare the
    /// access, or the code does not belong to a system.
    #[cfg(feature = "gpu")]
    GpuColumnNotSynced {
        /// The component.
        component_id: ComponentID,
    },

    /// A required GPU buffer was missing during dispatch.
    #[cfg(feature = "gpu")]
    GpuMissingBuffer {
        /// Archetype for which the GPU buffer was requested.
        archetype_id: ArchetypeID,
        /// Component whose GPU buffer was missing.
        component_id: ComponentID,
        /// Intended GPU access mode for the missing buffer.
        access: GPUAccessMode,
    },

    /// Unsafe execution path was invoked incorrectly.
    InternalExecutionError,

    /// A system's runtime logic produced an error (e.g. a Python script failure).
    /// The contained string carries the formatted error message.
    SystemRuntime(Box<str>),
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutionError::StructuralMutationDuringIteration =>
                f.write_str("structural mutation attempted during ECS iteration"),

            ExecutionError::BorrowConflict { component_id, held, requested } =>
                write!(f,
                       "borrow conflict on component {}: {:?} already held, {:?} requested",
                       component_id, held, requested),

            ExecutionError::InvalidQueryAccess { component_id, reason } =>
                write!(f, "invalid query access for component {}: {:?}",
                       component_id, reason),

            ExecutionError::SelfChannelAlias { channel_id } => {
                write!(
                    f,
                    "system access sets alias channel {}: it appears in both produces and consumes",
                    channel_id
                )
            }

            ExecutionError::BoundaryAccessFailed { reason, id } => {
                match reason {
                    BoundaryAccessFailure::OutOfRange => write!(
                        f,
                        "boundary access failed: BoundaryID {} is out of range",
                        id
                    ),
                    BoundaryAccessFailure::TypeMismatch => write!(
                        f,
                        "boundary access failed: stored resource at BoundaryID {} has a different concrete type than requested",
                        id
                    ),
                }
            }

            ExecutionError::DuplicateChannelRegistration { channel_id, existing_boundary } => {
                write!(
                    f,
                    "boundary registration failed: channel {} is already owned by BoundaryID {}",
                    channel_id, existing_boundary
                )
            }

            ExecutionError::ChannelIdOverflow =>
                f.write_str("channel ID allocation overflowed"),

            ExecutionError::MissingComponent { component_id } =>
                write!(f, "query attempted to access missing component {}", component_id),

            ExecutionError::QueryTypeMismatch(e) => write!(
                f,
                "{}: {:?} column {} for component {} was built for {}, got {}",
                e.method, e.access, e.index, e.component_id, e.expected, e.actual
            ),

            ExecutionError::RowOutOfRange { chunk, row } =>
                write!(f, "entity location ({chunk}, {row}) is outside its chunk"),

            ExecutionError::UndeclaredAccess { system_id, component_id, kind } => write!(
                f,
                "system {system_id} accessed component {component_id} ({kind:?}) outside its declared access"
            ),

            ExecutionError::DuplicateSystemId { system_id } =>
                write!(f, "scheduler registration failed: duplicate system id {}", system_id),

            ExecutionError::UnknownSystemId { system_id } =>
                write!(f, "scheduler ordering references unknown system id {}", system_id),

            ExecutionError::SelfSystemOrdering { system_id } =>
                write!(f, "scheduler ordering cannot make system {} depend on itself", system_id),

            ExecutionError::ReservedSystemId { system_id } =>
                write!(f, "system id {system_id} is reserved"),

            ExecutionError::ReentrantTick =>
                f.write_str("a model was ticked by a bridge during its own tick"),

            ExecutionError::SchedulerInvariantViolation =>
                f.write_str("scheduler violated declared access invariants"),

            ExecutionError::SchedulerCycle =>
                f.write_str(
                    "scheduler detected a dependency cycle in the system graph; \
                     check AccessSets::produces/consumes and explicit ordering edges"
                ),

            ExecutionError::LockPoisoned { what } =>
                write!(f, "lock poisoned: {}", what),

            ExecutionError::GpuNotEnabled =>
                f.write_str("GPU execution requested but the `gpu` feature has not been enabled"),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuUnsupportedComponent { component_id, name } =>
                write!(f,
                       "component {} ({}) is not GPU-safe (register_gpu_component required)",
                       component_id, name),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuInitFailed { message } =>
                write!(f, "GPU initialization failed: {}", message),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuDispatchFailed { message } =>
                write!(f, "GPU dispatch failed: {}", message),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuDeviceLost { message } =>
                write!(f, "GPU device lost: {message}"),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuLimitExceeded { limit } => limit.fmt(f),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuShaderMismatch { message } =>
                write!(f, "GPU shader does not fit its system: {message}"),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuColumnNotSynced { component_id } =>
                write!(f,
                       "the values of component {component_id} are on the GPU: the access is not declared by the running system"),

            #[cfg(feature = "gpu")]
            ExecutionError::GpuMissingBuffer { archetype_id, component_id, access } =>
                write!(f,
                       "GPU dispatch failed: missing {:?} buffer for component {} in archetype {}",
                       access, component_id, archetype_id),

            ExecutionError::InternalExecutionError =>
                f.write_str("internal ECS execution error"),

            ExecutionError::SystemRuntime(msg) =>
                write!(f, "system runtime error: {}", msg),
        }
    }
}

impl std::error::Error for ExecutionError {}
