//! Thread-safe shared ownership of a type-erased attribute column.
//!
//! This module provides [`LockedAttribute`], a thin wrapper that combines
//! `Arc` and `RwLock` to allow multiple owners to safely share a single
//! [`TypeErasedAttribute`] across threads - typically the component columns
//! stored inside an [`Archetype`].
//!
//! # Design
//!
//! [`LockedAttribute`] wraps a `Box<dyn TypeErasedAttribute>` in an
//! `Arc<RwLock<...>>`. Cloning a [`LockedAttribute`] is cheap: it increments
//! the reference count rather than copying the underlying storage. Multiple
//! clones all refer to the same data, guarded by the same lock.
//!
//! Read access is obtained via [`LockedAttribute::read`] and write access via
//! [`LockedAttribute::write`]. The lock is a `parking_lot` lock, which does
//! not poison: a closure that panics while a query holds a column does not
//! make the column unusable afterwards. Storage operations never leave a
//! column inconsistent when a value's `Drop` panics, so continuing after such
//! a panic is sound.
//!
//! # Ownership and unwrapping
//!
//! When a [`LockedAttribute`] is the sole remaining owner of its data (i.e.
//! the internal `Arc` reference count is 1), [`LockedAttribute::into_inner`]
//! can recover the underlying `Box<dyn TypeErasedAttribute>`. If other clones
//! still exist the call fails with [`AttributeError::InternalInvariant`].
//!
//! [`LockedAttribute::arc`] exposes the raw `Arc` for callers that need to
//! store or pass the lock handle directly.
//!
use std::sync::Arc;

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::engine::error::AttributeError;
use crate::engine::error::AttributeInvariantViolation;
use crate::engine::storage::type_erased_attribute::TypeErasedAttribute;

type AttributeReadGuard<'a> = RwLockReadGuard<'a, Box<dyn TypeErasedAttribute>>;
type AttributeWriteGuard<'a> = RwLockWriteGuard<'a, Box<dyn TypeErasedAttribute>>;

/// A thread-safe wrapper around a type-erased attribute.
#[derive(Clone)]
pub struct LockedAttribute {
    inner: Arc<RwLock<Box<dyn TypeErasedAttribute>>>,
}

impl LockedAttribute {
    /// Creates a new `LockedAttribute` wrapping the given type-erased attribute.
    pub fn new(attribute: Box<dyn TypeErasedAttribute>) -> Self {
        Self {
            inner: Arc::new(RwLock::new(attribute)),
        }
    }

    /// Returns a read guard to the inner attribute.
    ///
    /// Never fails; the `Result` is kept for API stability.
    #[inline]
    pub fn read(&self) -> Result<AttributeReadGuard<'_>, AttributeError> {
        Ok(self.inner.read())
    }

    /// Returns a write guard to the inner attribute.
    ///
    /// Never fails; the `Result` is kept for API stability.
    #[inline]
    pub fn write(&self) -> Result<AttributeWriteGuard<'_>, AttributeError> {
        Ok(self.inner.write())
    }

    /// Returns a clone of the internal `Arc<RwLock<Box<dyn TypeErasedAttribute>>>`.
    #[inline]
    pub fn arc(&self) -> Arc<RwLock<Box<dyn TypeErasedAttribute>>> {
        self.inner.clone()
    }

    /// Consumes the `LockedAttribute`, returning the inner attribute.
    pub fn into_inner(self) -> Result<Box<dyn TypeErasedAttribute>, AttributeError> {
        match Arc::try_unwrap(self.inner) {
            Ok(lock) => Ok(lock.into_inner()),
            Err(_) => Err(AttributeError::InternalInvariant(
                AttributeInvariantViolation::StillShared,
            )),
        }
    }

    /// Returns a read guard if the lock is not currently write-held.
    ///
    /// Unlike [`read`](Self::read), this method does not block. It returns
    /// `None` immediately if a writer holds the lock, preventing same-thread
    /// deadlocks when called from inside a `for_each` callback.
    #[inline]
    pub fn try_read(&self) -> Option<AttributeReadGuard<'_>> {
        self.inner.try_read()
    }
}
