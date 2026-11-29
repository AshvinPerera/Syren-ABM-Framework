//! [`MessageRegistry`] - the compile-time (pre-freeze) catalogue of all
//! message types, their specialisations, and their per-type metadata.
//!
//! # Lifecycle
//!
//! 1. Create a [`MessageRegistry`] with [`MessageRegistry::new`].
//! 2. Register each message type with the appropriate `register_*` method,
//!    passing a `&mut ChannelAllocator` shared with the rest of the engine so
//!    that channel IDs are globally unique.
//! 3. Call [`MessageRegistry::freeze`] before handing the registry to
//!    [`MessageBufferSet`](crate::messaging::MessageBufferSet).  Further
//!    registrations after freezing return [`MessagingError::RegistryFrozen`].

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::engine::cell_grid::CellAxis;
use crate::engine::channel_allocator::ChannelAllocator;
use crate::engine::entity::Entity;
use crate::engine::types::ChannelID;

#[cfg(feature = "messaging_gpu")]
use crate::engine::types::GPUResourceID;

use super::error::MessagingError;
use super::message::{
    BruteForceMessage, BucketMessage, Message, MessageHandle, MessageTypeID, SpatialMessage,
    TargetedMessage,
};

// -----------------------------------------------------------------------------
// Spatial configuration
// -----------------------------------------------------------------------------

/// Configuration for a spatial message type: defines the 2-D grid used to
/// bucket messages by position.
#[derive(Clone, Copy, Debug)]
pub struct SpatialConfig {
    /// World width in world-space units.
    pub width: f32,
    /// World height in world-space units.
    pub height: f32,
    /// Size of each grid cell (must be > 0).
    pub cell_size: f32,
}

impl SpatialConfig {
    /// Returns the number of cells along the X axis.
    #[inline]
    pub fn cols(&self) -> u32 {
        (self.width / self.cell_size).ceil() as u32
    }

    /// Returns the number of cells along the Y axis.
    #[inline]
    pub fn rows(&self) -> u32 {
        (self.height / self.cell_size).ceil() as u32
    }

    /// Total number of cells in the grid.
    #[inline]
    pub fn total_cells(&self) -> usize {
        self.cols() as usize * self.rows() as usize
    }

    /// Checks that every dimension is finite and positive and that the grid
    /// has between one and `u32::MAX` cells.
    pub fn validate(&self) -> Result<(), MessagingError> {
        let finite_positive = |v: f32| v.is_finite() && v > 0.0;
        if !finite_positive(self.width)
            || !finite_positive(self.height)
            || !finite_positive(self.cell_size)
        {
            return Err(self.invalid());
        }
        let cols = (self.width / self.cell_size).ceil();
        let rows = (self.height / self.cell_size).ceil();
        // `f64` keeps the product of two `f32` cell counts exact.
        let cells = f64::from(cols) * f64::from(rows);
        if cols < 1.0 || rows < 1.0 || cells > f64::from(u32::MAX) {
            return Err(self.invalid());
        }
        Ok(())
    }

    pub(crate) fn invalid(&self) -> MessagingError {
        MessagingError::InvalidSpatialConfig {
            cell_size: self.cell_size,
            width: self.width,
            height: self.height,
        }
    }

    /// Cells along both axes. `None` for an invalid configuration.
    pub(crate) fn axes(&self) -> Option<(CellAxis, CellAxis)> {
        Some((
            CellAxis::bounded(self.width, self.cell_size)?,
            CellAxis::bounded(self.height, self.cell_size)?,
        ))
    }

    /// Converts a world-space `(x, y)` coordinate to a flat cell index.
    ///
    /// Coordinates outside the grid are clamped to the nearest edge cell, so
    /// edge cells also collect off-grid messages. A NaN coordinate maps to
    /// cell `(0, 0)`.
    #[inline]
    pub fn cell_id_of(&self, x: f32, y: f32) -> u32 {
        match self.axes() {
            Some((columns, rows)) => cell_id(columns, rows, x, y),
            None => 0,
        }
    }

    /// Returns the range of cells (inclusive on both ends) covered by the
    /// bounding box of a circle centred at `(cx, cy)` with radius `r`.
    ///
    /// Returns `(col_lo, col_hi, row_lo, row_hi)`.
    ///
    /// If the bounding box does not intersect the grid at all (or any input
    /// is NaN), an **inverted range** (`lo > hi`) is returned so callers can
    /// detect emptiness. All indices of a non-inverted range lie within the
    /// grid.
    #[inline]
    pub fn cell_range_for_radius(&self, cx: f32, cy: f32, r: f32) -> (u32, u32, u32, u32) {
        let cols = self.cols();
        let rows = self.rows();

        let intersects =
            cx + r >= 0.0 && cy + r >= 0.0 && cx - r < self.width && cy - r < self.height;
        if !intersects {
            return (1, 0, 1, 0);
        }

        let lo = |v: f32, n: u32| (((v / self.cell_size).floor().max(0.0)) as u32).min(n - 1);
        let hi = |v: f32, n: u32| ((v / self.cell_size).floor().min((n - 1) as f32)) as u32;
        (
            lo(cx - r, cols),
            hi(cx + r, cols),
            lo(cy - r, rows),
            hi(cy + r, rows),
        )
    }
}

/// Flat index of the cell that holds `(x, y)`.
#[inline]
pub(crate) fn cell_id(columns: CellAxis, rows: CellAxis, x: f32, y: f32) -> u32 {
    rows.cell_of(y) * columns.count() + columns.cell_of(x)
}

// -----------------------------------------------------------------------------
// Capacity
// -----------------------------------------------------------------------------

/// Per-tick message capacity.
///
/// `initial` preallocates storage. `max`, when present, enforces a hard
/// per-tick cap during boundary finalisation.
#[derive(Clone, Copy, Debug)]
pub struct Capacity {
    /// Initial allocation hint.
    pub initial: usize,
    /// Optional hard per-tick cap.
    pub max: Option<usize>,
}

impl Capacity {
    /// Creates a capacity with no hard maximum.
    pub fn unbounded(initial: usize) -> Self {
        Self { initial, max: None }
    }

    /// Creates a capacity with a hard maximum.
    pub fn bounded(initial: usize, max: usize) -> Self {
        Self {
            initial,
            max: Some(max),
        }
    }
}

// -----------------------------------------------------------------------------
// Specialisation tag
// -----------------------------------------------------------------------------

/// Which specialisation a message type was registered under.
#[derive(Clone, Copy, Debug)]
pub enum Specialisation {
    /// Linear-scan; every consumer sees every message.
    BruteForce,
    /// Counting-sort by integer key; consumers read a single bucket.
    Bucket {
        /// Maximum number of distinct bucket keys.
        max_buckets: u32,
    },
    /// Counting-sort by 2-D position; consumers do radius queries.
    Spatial(SpatialConfig),
    /// HashMap inbox keyed on full [`Entity`]; each recipient has their own
    /// contiguous slice.
    Targeted,
}

impl Specialisation {
    /// Returns the human-readable name of the variant, for error messages.
    pub fn name(&self) -> &'static str {
        match self {
            Specialisation::BruteForce => "BruteForce",
            Specialisation::Bucket { .. } => "Bucket",
            Specialisation::Spatial(_) => "Spatial",
            Specialisation::Targeted => "Targeted",
        }
    }
}

// -----------------------------------------------------------------------------
// Type-erased function pointers
// -----------------------------------------------------------------------------

type BucketKeyFn = unsafe fn(*const u8) -> u32;
type PositionFn = unsafe fn(*const u8) -> (f32, f32);
type RecipientFn = unsafe fn(*const u8) -> Entity;

/// Type-erased function pointers captured at registration time where the
/// concrete type `M` is known, used during the counting-sort scatter pass.
///
/// # Safety
///
/// Each function pointer receives a `*const u8` that must point to a valid,
/// initialised item of the type that was registered.  Callers in the buffer-set
/// module are responsible for ensuring this invariant.
pub(crate) struct ErasedFns {
    /// For `BucketMessage`: extracts the integer bucket key from a raw item.
    pub bucket_key: Option<BucketKeyFn>,
    /// For `SpatialMessage`: extracts the `(x, y)` world position.
    pub position: Option<PositionFn>,
    /// For `TargetedMessage`: extracts the recipient [`Entity`].
    pub recipient: Option<RecipientFn>,
}

// -----------------------------------------------------------------------------
// Descriptor
// -----------------------------------------------------------------------------

/// Metadata for a registered message type.
pub struct MessageDescriptor {
    /// Rust `TypeId` of the concrete message type.
    pub type_id: TypeId,
    /// Human-readable type name for diagnostics.
    pub type_name: &'static str,
    /// `size_of::<M>()`.
    pub item_size: usize,
    /// `align_of::<M>()`.
    pub item_align: usize,
    /// Which specialisation was chosen at registration.
    pub specialisation: Specialisation,
    /// Pre-tick buffer capacity hint.
    pub capacity: Capacity,
    /// Whether the message layout is GPU-safe.
    pub gpu_safe: bool,
    /// GPU resource backing this message type, when registered for GPU use.
    #[cfg(feature = "messaging_gpu")]
    pub gpu_resource_id: Option<GPUResourceID>,
    /// The [`ChannelID`] allocated for this message type's read/write
    /// channel.
    pub channel_id: ChannelID,
    /// Dense index used to address per-type slots in buffer arrays.
    pub(crate) message_type_id: MessageTypeID,
    /// Type-erased accessors captured at registration.
    pub(crate) erased_fns: ErasedFns,
}

// -----------------------------------------------------------------------------
// Registry
// -----------------------------------------------------------------------------

/// The compile-time catalogue of message types.
///
/// Once [`freeze`](MessageRegistry::freeze) is called no further registrations
/// are accepted. The registry is typically wrapped in an [`std::sync::Arc`] and shared
/// between [`MessageBufferSet`](crate::messaging::MessageBufferSet) and any
/// system that needs to look up `MessageTypeID`s.
pub struct MessageRegistry {
    registry_id: u64,
    descriptors: Vec<MessageDescriptor>,
    by_type: HashMap<TypeId, MessageTypeID>,
    frozen: bool,
}

static NEXT_REGISTRY_ID: AtomicU64 = AtomicU64::new(1);

impl MessageRegistry {
    /// Creates an empty, unfrozen registry.
    pub fn new() -> Self {
        MessageRegistry {
            registry_id: NEXT_REGISTRY_ID.fetch_add(1, Ordering::Relaxed),
            descriptors: Vec::new(),
            by_type: HashMap::new(),
            frozen: false,
        }
    }

    // -------------------------------------------------------------------------
    // Registration helpers
    // -------------------------------------------------------------------------

    /// Rejects zero-sized types and capacities that cannot be allocated.
    fn check_layout<M: Message>(capacity: Capacity) -> Result<(), MessagingError> {
        let type_name = std::any::type_name::<M>();
        if std::mem::size_of::<M>() == 0 {
            return Err(MessagingError::ZeroSizedMessage { type_name });
        }
        // Only `initial` is allocated up front; `max` is a limit, not a size.
        let fits = super::aligned_buffer::AlignedBuffer::layout_for(
            capacity.initial,
            std::mem::size_of::<M>(),
            std::mem::align_of::<M>(),
        );
        if fits.is_none() {
            return Err(MessagingError::CapacityOverflow {
                type_name,
                capacity: capacity.initial,
            });
        }
        Ok(())
    }

    fn check_not_registered<M: Message>(&self) -> Result<(), MessagingError> {
        if self.by_type.contains_key(&TypeId::of::<M>()) {
            return Err(MessagingError::AlreadyRegistered(std::any::type_name::<M>()));
        }
        if self.frozen {
            return Err(MessagingError::RegistryFrozen);
        }
        Ok(())
    }

    fn push_descriptor<M: Message>(&mut self, desc: MessageDescriptor) -> MessageHandle<M> {
        let mtid = desc.message_type_id;
        let channel_id = desc.channel_id;
        self.by_type.insert(desc.type_id, mtid);
        self.descriptors.push(desc);
        MessageHandle::new(mtid, self.registry_id, channel_id)
    }

    // -------------------------------------------------------------------------
    // Public registration API
    // -------------------------------------------------------------------------

    /// Registers a [`BruteForceMessage`] type.
    ///
    /// # Errors
    ///
    /// Returns [`MessagingError::AlreadyRegistered`] if `M` was already
    /// registered, [`MessagingError::RegistryFrozen`] if the registry is
    /// frozen, [`MessagingError::ZeroSizedMessage`] for a zero-sized `M`, or
    /// [`MessagingError::CapacityOverflow`] if `capacity` cannot be
    /// allocated. Every `register_*` method performs these checks.
    pub fn register_brute_force<M: BruteForceMessage>(
        &mut self,
        allocator: &mut ChannelAllocator,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, MessagingError> {
        self.check_not_registered::<M>()?;
        Self::check_layout::<M>(capacity)?;
        let mtid = MessageTypeID(self.descriptors.len() as u32);
        let channel_id = allocator
            .alloc()
            .map_err(|_| MessagingError::ChannelAllocationOverflow)?;
        let desc = MessageDescriptor {
            type_id: TypeId::of::<M>(),
            type_name: std::any::type_name::<M>(),
            item_size: std::mem::size_of::<M>(),
            item_align: std::mem::align_of::<M>(),
            specialisation: Specialisation::BruteForce,
            capacity,
            gpu_safe: M::GPU_SAFE,
            #[cfg(feature = "messaging_gpu")]
            gpu_resource_id: None,
            channel_id,
            message_type_id: mtid,
            erased_fns: ErasedFns {
                bucket_key: None,
                position: None,
                recipient: None,
            },
        };
        Ok(self.push_descriptor::<M>(desc))
    }

    /// Registers a [`BucketMessage`] type with `max_buckets` distinct keys.
    ///
    /// # Errors
    ///
    /// In addition to registration errors, returns
    /// [`MessagingError::BucketKeyOutOfRange`] if `max_buckets == 0`.
    pub fn register_bucket<M: BucketMessage>(
        &mut self,
        allocator: &mut ChannelAllocator,
        max_buckets: u32,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, MessagingError> {
        self.check_not_registered::<M>()?;
        Self::check_layout::<M>(capacity)?;
        if max_buckets == 0 {
            return Err(MessagingError::InvalidBucketConfig);
        }
        let mtid = MessageTypeID(self.descriptors.len() as u32);
        let channel_id = allocator
            .alloc()
            .map_err(|_| MessagingError::ChannelAllocationOverflow)?;
        let desc = MessageDescriptor {
            type_id: TypeId::of::<M>(),
            type_name: std::any::type_name::<M>(),
            item_size: std::mem::size_of::<M>(),
            item_align: std::mem::align_of::<M>(),
            specialisation: Specialisation::Bucket { max_buckets },
            capacity,
            gpu_safe: M::GPU_SAFE,
            #[cfg(feature = "messaging_gpu")]
            gpu_resource_id: None,
            channel_id,
            message_type_id: mtid,
            erased_fns: ErasedFns {
                bucket_key: Some(|ptr| {
                    // SAFETY: ptr points to a valid M; called only during
                    // scatter pass after items are fully written.
                    unsafe { (*(ptr as *const M)).bucket_key() }
                }),
                position: None,
                recipient: None,
            },
        };
        Ok(self.push_descriptor::<M>(desc))
    }

    /// Registers a [`SpatialMessage`] type.
    ///
    /// # Errors
    ///
    /// Returns [`MessagingError::InvalidSpatialConfig`] unless every dimension
    /// is finite and positive and the grid has at most `u32::MAX` cells (see
    /// [`SpatialConfig::validate`]).
    pub fn register_spatial<M: SpatialMessage>(
        &mut self,
        allocator: &mut ChannelAllocator,
        config: SpatialConfig,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, MessagingError> {
        self.check_not_registered::<M>()?;
        Self::check_layout::<M>(capacity)?;
        config.validate()?;
        let mtid = MessageTypeID(self.descriptors.len() as u32);
        let channel_id = allocator
            .alloc()
            .map_err(|_| MessagingError::ChannelAllocationOverflow)?;
        let desc = MessageDescriptor {
            type_id: TypeId::of::<M>(),
            type_name: std::any::type_name::<M>(),
            item_size: std::mem::size_of::<M>(),
            item_align: std::mem::align_of::<M>(),
            specialisation: Specialisation::Spatial(config),
            capacity,
            gpu_safe: M::GPU_SAFE,
            #[cfg(feature = "messaging_gpu")]
            gpu_resource_id: None,
            channel_id,
            message_type_id: mtid,
            erased_fns: ErasedFns {
                bucket_key: None,
                position: Some(|ptr| {
                    // SAFETY: ptr points to a valid M.
                    unsafe { (*(ptr as *const M)).position() }
                }),
                recipient: None,
            },
        };
        Ok(self.push_descriptor::<M>(desc))
    }

    /// Registers a [`TargetedMessage`] type.
    pub fn register_targeted<M: TargetedMessage>(
        &mut self,
        allocator: &mut ChannelAllocator,
        capacity: Capacity,
    ) -> Result<MessageHandle<M>, MessagingError> {
        self.check_not_registered::<M>()?;
        Self::check_layout::<M>(capacity)?;
        let mtid = MessageTypeID(self.descriptors.len() as u32);
        let channel_id = allocator
            .alloc()
            .map_err(|_| MessagingError::ChannelAllocationOverflow)?;
        let desc = MessageDescriptor {
            type_id: TypeId::of::<M>(),
            type_name: std::any::type_name::<M>(),
            item_size: std::mem::size_of::<M>(),
            item_align: std::mem::align_of::<M>(),
            specialisation: Specialisation::Targeted,
            capacity,
            gpu_safe: M::GPU_SAFE,
            #[cfg(feature = "messaging_gpu")]
            gpu_resource_id: None,
            channel_id,
            message_type_id: mtid,
            erased_fns: ErasedFns {
                bucket_key: None,
                position: None,
                recipient: Some(|ptr| {
                    // SAFETY: ptr points to a valid M.
                    unsafe { (*(ptr as *const M)).recipient() }
                }),
            },
        };
        Ok(self.push_descriptor::<M>(desc))
    }

    // -------------------------------------------------------------------------
    // Lifecycle
    // -------------------------------------------------------------------------

    /// Freezes the registry.  After this point, `register_*` calls return
    /// [`MessagingError::RegistryFrozen`].
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Marks a descriptor as GPU-backed and records its world resource ID.
    #[cfg(feature = "messaging_gpu")]
    pub(crate) fn attach_gpu_resource<M: Message>(
        &mut self,
        handle: MessageHandle<M>,
        resource_id: GPUResourceID,
    ) {
        let desc = &mut self.descriptors[handle.message_type_id.index()];
        desc.gpu_safe = true;
        desc.gpu_resource_id = Some(resource_id);
    }

    /// Returns `true` if the registry has been frozen.
    #[inline]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    // -------------------------------------------------------------------------
    // Lookup
    // -------------------------------------------------------------------------

    /// Returns all registered descriptors in registration order.
    #[inline]
    pub fn descriptors(&self) -> &[MessageDescriptor] {
        &self.descriptors
    }

    /// Returns the descriptor for message type `M`, or `None` if not
    /// registered.
    #[inline]
    pub fn descriptor_of<M: Message>(&self) -> Option<&MessageDescriptor> {
        let mtid = self.by_type.get(&TypeId::of::<M>())?;
        self.descriptors.get(mtid.index())
    }

    /// Returns the typed handle for message type `M`, or `None` if not registered.
    #[inline]
    pub fn handle_of<M: Message>(&self) -> Option<MessageHandle<M>> {
        let mtid = self.by_type.get(&TypeId::of::<M>()).copied()?;
        let desc = self.descriptors.get(mtid.index())?;
        Some(MessageHandle::new(mtid, self.registry_id, desc.channel_id))
    }

    #[inline]
    pub(crate) fn registry_id(&self) -> u64 {
        self.registry_id
    }

    /// Returns the descriptor for the given [`MessageTypeID`].
    ///
    /// # Panics
    ///
    /// Panics if `mtid` was not produced by this registry (index
    /// out of bounds).
    #[inline]
    #[cfg(feature = "messaging_gpu")]
    pub(crate) fn descriptor(&self, mtid: MessageTypeID) -> &MessageDescriptor {
        &self.descriptors[mtid.index()]
    }
}

impl Default for MessageRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    struct TestBucket(u32);
    impl Message for TestBucket {}
    impl BucketMessage for TestBucket {
        fn bucket_key(&self) -> u32 {
            self.0
        }
    }

    #[test]
    fn bucket_zero_config_is_rejected() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let err = registry
            .register_bucket::<TestBucket>(&mut alloc, 0, Capacity::unbounded(1))
            .unwrap_err();
        assert!(matches!(err, MessagingError::InvalidBucketConfig));
    }

    #[test]
    fn a_cap_is_a_limit_and_not_an_allocation() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        registry
            .register_bucket::<TestBucket>(&mut alloc, 4, Capacity::bounded(8, usize::MAX))
            .unwrap();
    }

    #[test]
    fn a_grid_without_cells_is_rejected() {
        let config = SpatialConfig {
            width: f32::MIN_POSITIVE,
            height: 1.0,
            cell_size: f32::MAX,
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn typed_handle_has_channel_id() {
        let mut alloc = ChannelAllocator::new();
        let mut registry = MessageRegistry::new();
        let handle = registry
            .register_bucket::<TestBucket>(&mut alloc, 4, Capacity::unbounded(1))
            .unwrap();
        assert_eq!(handle.channel_id(), 0);
        assert!(registry.handle_of::<TestBucket>().is_some());
    }
}
