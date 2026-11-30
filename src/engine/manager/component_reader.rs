//! Reading components of arbitrary entities.

use smallvec::SmallVec;

use crate::engine::borrow::BorrowGuard;
use crate::engine::entity::{Entity, EntityShards};
use crate::engine::error::{AccessKind, ECSResult};
use crate::engine::storage::Attribute;
use crate::engine::types::ComponentID;

use super::ecs_reference::ECSReference;

/// Reads one component of any entity; see
/// [`ECSReference::with_component_reader`].
///
/// A lookup takes no lock, and a reader can be shared by the threads of a query.
pub struct ComponentReader<'r, T> {
    shards: &'r EntityShards,
    /// Column of each archetype that has the component.
    columns: SmallVec<[Option<&'r Attribute<T>>; 16]>,
}

impl<T> ComponentReader<'_, T> {
    /// The component of `entity`, or `None` if the entity is dead or does not
    /// have it.
    #[inline]
    pub fn get(&self, entity: Entity) -> Option<&T> {
        let location = self.shards.get_location(entity)?;
        let column = (*self.columns.get(location.archetype as usize)?)?;
        column.get(location.chunk, location.row)
    }
}

impl<'r, T> ComponentReader<'r, T> {
    pub(super) fn new(
        shards: &'r EntityShards,
        columns: impl Iterator<Item = Option<&'r Attribute<T>>>,
    ) -> Self {
        Self {
            shards,
            columns: columns.collect(),
        }
    }
}

impl ECSReference<'_> {
    /// Calls `f` with a reader of component `component_id` of any entity.
    ///
    /// Use it where a system looks up components of many other entities, also in
    /// the closure of a query. Until `f` returns, queries that write the component
    /// fail with [`ExecutionError::BorrowConflict`], and structural changes fail.
    ///
    /// ```
    /// # use syren::{advanced::EntityShards, ComponentRegistry, ECSManager, Entity};
    /// # use std::sync::{Arc, RwLock};
    /// # #[derive(Clone, Copy)] struct Wealth(f64);
    /// # let mut registry = ComponentRegistry::new();
    /// # let wealth = registry.register::<Wealth>()?;
    /// # let registry = Arc::new(RwLock::new(registry));
    /// # let manager = ECSManager::with_registry(EntityShards::new(1)?, registry);
    /// # let (ecs, friends) = (manager.world_ref(), Vec::<Entity>::new());
    /// let total = ecs.with_component_reader::<Wealth, _>(wealth, |reader| {
    ///     Ok(friends.iter().filter_map(|&f| reader.get(f)).map(|w| w.0).sum::<f64>())
    /// })?;
    /// # assert_eq!(total, 0.0);
    /// # Ok::<(), syren::ECSError>(())
    /// ```
    ///
    /// # Errors
    /// - [`ExecutionError::UndeclaredAccess`] if the running system does not
    ///   declare the component.
    /// - [`ExecutionError::BorrowConflict`] if a query writes the component.
    /// - [`ExecutionError::QueryTypeMismatch`] if the component has another type.
    /// - The error of `f`.
    ///
    /// [`ExecutionError::BorrowConflict`]: crate::ExecutionError::BorrowConflict
    /// [`ExecutionError::UndeclaredAccess`]: crate::ExecutionError::UndeclaredAccess
    /// [`ExecutionError::QueryTypeMismatch`]: crate::ExecutionError::QueryTypeMismatch
    pub fn with_component_reader<T: 'static, R>(
        &self,
        component_id: ComponentID,
        f: impl FnOnce(&ComponentReader<'_, T>) -> ECSResult<R>,
    ) -> ECSResult<R> {
        self.check_component(component_id, AccessKind::Read)?;
        let phase = self.manager.phase_read()?;
        let _borrow = BorrowGuard::new(&self.manager.borrows, &[component_id], &[])?;
        // SAFETY: shared phase lock held.
        let data = unsafe { self.manager.data_ref_unchecked(&phase) };
        data.with_component_reader(component_id, f)
    }
}
