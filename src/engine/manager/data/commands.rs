//! The deferred-command drain: per-command application, coalesced runs, and
//! the batched commands.

use crate::engine::component::Bundle;
use crate::engine::types::{AgentTemplateId, WordSet};

/// `(source archetype, destination or `None` to despawn, targets)`.
type RemovalGroup = (
    ArchetypeID,
    Option<ArchetypeID>,
    Vec<(Entity, ChunkID, RowID)>,
);

use super::*;

impl ECSData {
    /// Applies all queued deferred commands.
    /// `Spawn`, `Despawn`, `Add`, and `Remove` variants.
    pub fn apply_deferred_commands(&mut self, commands: Vec<Command>) -> ECSResult<CommandEvents> {
        self.apply_deferred_commands_partial(commands)
            .map_err(|failure| failure.error)
    }

    /// Applies deferred commands until completion or the first error.
    ///
    /// On error, commands that were never attempted are returned so the manager
    /// can preserve their relative order in the deferred queue.
    #[allow(clippy::result_large_err)]
    pub(crate) fn apply_deferred_commands_partial(
        &mut self,
        commands: Vec<Command>,
    ) -> Result<CommandEvents, CommandDrainFailure> {
        #[cfg(feature = "gpu")]
        if !commands.is_empty() {
            if let Err(error) = self.sync_columns(None) {
                return Err(CommandDrainFailure {
                    error,
                    unapplied: commands,
                    events: CommandEvents::default(),
                });
            }
        }
        let mut events = CommandEvents::default();
        let mut iter = commands.into_iter().peekable();

        while let Some(command) = iter.next() {
            let command = match self.coalesce(command, &mut iter, &mut events) {
                Coalesced::Applied(result) => {
                    if let Err(error) = result {
                        return Err(CommandDrainFailure {
                            error,
                            unapplied: iter.collect(),
                            events,
                        });
                    }
                    continue;
                }
                Coalesced::Single(command) => command,
            };
            let result = match command {
                Command::Spawn { bundle } => self.apply_spawn(bundle, None, &mut events),

                Command::SpawnTagged {
                    bundle,
                    template_id,
                } => self.apply_spawn(bundle, Some(template_id), &mut events),

                Command::SpawnBatchTagged { batch, template_id } => {
                    self.apply_spawn_batch(batch, template_id, &mut events)
                }

                Command::Despawn { entity } => self.apply_despawn(entity, &mut events),

                Command::DespawnBatch { entities } => {
                    self.apply_despawn_batch(entities, &mut events)
                }

                Command::Add {
                    entity,
                    component_id,
                    value,
                } => match self.require_component(component_id) {
                    Err(error) => Err(error),
                    Ok(()) if !self.shards.is_alive(entity).unwrap_or(false) => {
                        let mut adds = events.stale.adds;
                        let result = self.stale_command(&mut adds);
                        events.stale.adds = adds;
                        result
                    }
                    Ok(()) => self.add_component(entity, component_id, value),
                },

                Command::Remove {
                    entity,
                    component_id,
                } => match self.require_component(component_id) {
                    Err(error) => Err(error),
                    Ok(()) if !self.shards.is_alive(entity).unwrap_or(false) => {
                        let mut removes = events.stale.removes;
                        let result = self.stale_command(&mut removes);
                        events.stale.removes = removes;
                        result
                    }
                    Ok(()) => self
                        .remove_component_outcome(entity, component_id)
                        .map(|outcome| {
                            if outcome == RemoveOutcome::Despawned {
                                events.despawned.push(DespawnEvent { entity });
                            }
                        }),
                },

                Command::AddComponentBatch {
                    entities,
                    component_id,
                    values,
                    len,
                } => {
                    self.apply_add_component_batch(entities, component_id, values, len, &mut events)
                }

                Command::RemoveComponentBatch {
                    entities,
                    component_id,
                } => self.apply_remove_component_batch(entities, component_id, &mut events),

                Command::Set {
                    entity,
                    component_id,
                    value,
                } => match self.require_component(component_id) {
                    Err(error) => Err(error),
                    Ok(()) if !self.shards.is_alive(entity).unwrap_or(false) => {
                        let mut sets = events.stale.sets;
                        let result = self.stale_command(&mut sets);
                        events.stale.sets = sets;
                        result
                    }
                    Ok(()) => self.apply_set_command(entity, component_id, value),
                },
            };

            if let Err(error) = result {
                return Err(CommandDrainFailure {
                    error,
                    unapplied: iter.collect(),
                    events,
                });
            }
        }

        Ok(events)
    }

    /// Tries to apply `first` together with the commands that follow it as
    /// one batch.
    ///
    /// A run is a maximal sequence of `Add` (or `Remove`) commands for one
    /// component on distinct live entities of one archetype, or of `Spawn` /
    /// `SpawnTagged` commands with one signature, each of which would succeed
    /// on its own. Applying the run as a batch gives exactly the world, the
    /// entity ids and the events of applying it command by command, at a
    /// fraction of the cost. Anything else is returned unchanged.
    fn coalesce(
        &mut self,
        first: Command,
        rest: &mut std::iter::Peekable<std::vec::IntoIter<Command>>,
        events: &mut CommandEvents,
    ) -> Coalesced {
        match first {
            Command::Add {
                entity,
                component_id,
                value,
            } => {
                let Some(location) = self.add_target(entity, component_id, value.as_ref()) else {
                    return Coalesced::Single(Command::Add {
                        entity,
                        component_id,
                        value,
                    });
                };
                let source = location.archetype;
                let mut targets = vec![(entity, location.chunk, location.row)];
                let mut values: Vec<Box<dyn std::any::Any + Send>> = vec![value];
                let mut seen: WordSet<Entity> = WordSet::default();
                seen.insert(entity);
                let expected_type = self.registry.read().ok().and_then(|r| {
                    r.description_by_component_id(component_id)
                        .map(|d| d.type_id)
                });
                while let Some(Command::Add {
                    entity: next,
                    component_id: next_id,
                    value: next_value,
                }) = rest.peek()
                {
                    if *next_id != component_id
                        || seen.contains(next)
                        || Some(next_value.as_ref().type_id()) != expected_type
                    {
                        break;
                    }
                    let Some(at) = self
                        .move_source(*next, component_id, true)
                        .filter(|l| l.archetype == source)
                    else {
                        break;
                    };
                    let Some(Command::Add { entity, value, .. }) = rest.next() else {
                        unreachable!("peeked an Add");
                    };
                    seen.insert(entity);
                    targets.push((entity, at.chunk, at.row));
                    values.push(value);
                }
                if targets.len() == 1 {
                    return Coalesced::Single(Command::Add {
                        entity,
                        component_id,
                        value: values.pop().expect("one value"),
                    });
                }
                Coalesced::Applied(self.apply_move_run(
                    source,
                    component_id,
                    true,
                    &targets,
                    vec![AddedValues::Boxed {
                        component_id,
                        values: values
                            .into_iter()
                            .map(|v| v as Box<dyn std::any::Any>)
                            .collect(),
                    }],
                ))
            }
            Command::Remove {
                entity,
                component_id,
            } => {
                let Some(location) = self.move_source(entity, component_id, false) else {
                    return Coalesced::Single(Command::Remove {
                        entity,
                        component_id,
                    });
                };
                let source = location.archetype;
                let mut targets = vec![(entity, location.chunk, location.row)];
                let mut seen: WordSet<Entity> = WordSet::default();
                seen.insert(entity);
                while let Some(Command::Remove {
                    entity: next,
                    component_id: next_id,
                }) = rest.peek()
                {
                    if *next_id != component_id || seen.contains(next) {
                        break;
                    }
                    let Some(at) = self
                        .move_source(*next, component_id, false)
                        .filter(|l| l.archetype == source)
                    else {
                        break;
                    };
                    let next = *next;
                    rest.next();
                    seen.insert(next);
                    targets.push((next, at.chunk, at.row));
                }
                if targets.len() == 1 {
                    return Coalesced::Single(Command::Remove {
                        entity,
                        component_id,
                    });
                }
                Coalesced::Applied(self.apply_move_run(
                    source,
                    component_id,
                    false,
                    &targets,
                    Vec::new(),
                ))
            }
            Command::Spawn { bundle } => self.coalesce_spawns(bundle, None, rest, events),
            Command::SpawnTagged {
                bundle,
                template_id,
            } => self.coalesce_spawns(bundle, Some(template_id), rest, events),
            other => Coalesced::Single(other),
        }
    }

    /// Source archetype of an `Add` that would succeed on its own.
    fn add_target(
        &self,
        entity: Entity,
        component_id: ComponentID,
        value: &dyn std::any::Any,
    ) -> Option<EntityLocation> {
        let registry = self.registry.read().ok()?;
        let desc = registry.description_by_component_id(component_id)?;
        if desc.type_id != value.type_id() {
            return None;
        }
        drop(registry);
        self.move_source(entity, component_id, true)
    }

    /// Source archetype of an `Add` (`add`) or `Remove` of `component_id`
    /// that would move, not fail or despawn, the live `entity`.
    fn move_source(
        &self,
        entity: Entity,
        component_id: ComponentID,
        add: bool,
    ) -> Option<EntityLocation> {
        let location = self.shards.get_location(entity).ok()??;
        let signature = self.archetypes[location.archetype as usize].signature();
        let has = signature.try_has(component_id).ok()?;
        if add {
            return (!has).then_some(location);
        }
        if !has {
            return None;
        }
        let mut remaining = *signature;
        remaining.try_clear(component_id).ok()?;
        (!remaining.components.iter().all(|&bits| bits == 0)).then_some(location)
    }

    /// Moves a coalesced run of entities from `source` across one edge.
    fn apply_move_run(
        &mut self,
        source: ArchetypeID,
        component_id: ComponentID,
        add: bool,
        targets: &[(Entity, ChunkID, RowID)],
        added: Vec<AddedValues>,
    ) -> ECSResult<()> {
        let destination_id = self.destination_for(source, component_id, add)?;
        self.migrate_rows(source, destination_id, targets, added)
    }

    /// Coalesces a run of spawns that share `first`'s signature.
    fn coalesce_spawns(
        &mut self,
        first: Bundle,
        first_template: Option<AgentTemplateId>,
        rest: &mut std::iter::Peekable<std::vec::IntoIter<Command>>,
        events: &mut CommandEvents,
    ) -> Coalesced {
        let signature = first.signature();
        let spawnable = |data: &Self, bundle: &Bundle| -> bool {
            if bundle.signature() != signature || signature.components.iter().all(|&w| w == 0) {
                return false;
            }
            let Ok(registry) = data.registry.read() else {
                return false;
            };
            signature.iterate_over_components().all(|cid| {
                registry
                    .description_by_component_id(cid)
                    .is_some_and(|desc| bundle.value_type(cid) == Some(desc.type_id))
            })
        };
        let next_is_run = |data: &Self, command: Option<&Command>| match command {
            Some(Command::Spawn { bundle }) | Some(Command::SpawnTagged { bundle, .. }) => {
                spawnable(data, bundle)
            }
            _ => false,
        };
        if !spawnable(self, &first) || !next_is_run(self, rest.peek()) {
            return Coalesced::Single(match first_template {
                Some(template_id) => Command::SpawnTagged {
                    bundle: first,
                    template_id,
                },
                None => Command::Spawn { bundle: first },
            });
        }
        let mut bundles = vec![first];
        let mut templates = vec![first_template];
        while next_is_run(self, rest.peek()) {
            match rest.next() {
                Some(Command::Spawn { bundle }) => {
                    bundles.push(bundle);
                    templates.push(None);
                }
                Some(Command::SpawnTagged {
                    bundle,
                    template_id,
                }) => {
                    bundles.push(bundle);
                    templates.push(Some(template_id));
                }
                _ => unreachable!("peeked a spawn"),
            }
        }
        let result = (|| {
            let archetype_id = self.get_or_create_archetype(&signature)?;
            for template in templates.iter().copied().flatten() {
                self.reserve_expected_rows(archetype_id, template)?;
            }
            let shard_ids: Vec<ShardID> = (0..bundles.len())
                .map(|_| self.pick_spawn_shard())
                .collect();
            self.mark_new_rows(archetype_id, bundles.len())?;
            let entities = self.archetypes[archetype_id as usize].spawn_bundles(
                &self.shards,
                &shard_ids,
                bundles,
            )?;
            events
                .spawned
                .extend(
                    entities
                        .into_iter()
                        .zip(templates)
                        .map(|(entity, template_id)| SpawnEvent {
                            entity,
                            template_id,
                        }),
                );
            Ok(())
        })();
        Coalesced::Applied(result)
    }

    /// Applies one spawn.
    fn apply_spawn(
        &mut self,
        bundle: Bundle,
        template_id: Option<AgentTemplateId>,
        events: &mut CommandEvents,
    ) -> ECSResult<()> {
        let archetype_id = self.get_or_create_archetype(&bundle.signature())?;
        if let Some(template) = template_id {
            self.reserve_expected_rows(archetype_id, template)?;
        }
        self.mark_new_rows(archetype_id, 1)?;
        let shard_id = self.pick_spawn_shard();
        let entity =
            self.archetypes[archetype_id as usize].spawn_on(&self.shards, shard_id, bundle)?;
        events.spawned.push(SpawnEvent {
            entity,
            template_id,
        });
        Ok(())
    }

    /// Reserves storage for the expected population of `template` the first
    /// time an agent is spawned from it.
    fn reserve_expected_rows(
        &mut self,
        archetype_id: ArchetypeID,
        template: AgentTemplateId,
    ) -> ECSResult<()> {
        let expected = self.expected_rows.get_mut(template.0 as usize);
        match expected.map(std::mem::take) {
            None | Some(0) => Ok(()),
            Some(rows) => {
                let archetype = &mut self.archetypes[archetype_id as usize];
                let missing = rows.saturating_sub(archetype.length()?);
                archetype.reserve_additional_rows(missing)
            }
        }
    }

    /// Applies one `Despawn`; a dead entity is a counted no-op.
    fn apply_despawn(&mut self, entity: Entity, events: &mut CommandEvents) -> ECSResult<()> {
        let Some(location) = self.shards.get_location(entity)? else {
            let mut despawns = events.stale.despawns;
            let result = self.stale_command(&mut despawns);
            events.stale.despawns = despawns;
            return result;
        };
        self.mark_removed_rows(location.archetype, [(location.chunk, location.row)]);
        self.archetypes[location.archetype as usize].despawn_on(&self.shards, entity)?;
        events.despawned.push(DespawnEvent { entity });
        Ok(())
    }

    /// Applies one columnar spawn batch: bulk column appends, bulk entity
    /// allocation, and a single metadata commit.
    ///
    /// ## Failure semantics
    /// The batch is atomic: on any error, appended column data is truncated
    /// back to the pre-batch length and any allocated entity handles are
    /// despawned, leaving the world as if the command had never run.
    fn apply_spawn_batch(
        &mut self,
        batch: SpawnBatch,
        template_id: AgentTemplateId,
        events: &mut CommandEvents,
    ) -> ECSResult<()> {
        let count = batch.count;
        let archetype_id = self.get_or_create_archetype(&batch.signature)?;

        if count == 0 {
            events.spawned_batches.push(TemplateLifecycleBatch {
                template_id,
                entities: Vec::new(),
            });
            return Ok(());
        }

        self.reserve_expected_rows(archetype_id, template_id)?;
        let start = self.mark_new_rows(archetype_id, count)?;
        self.archetypes[archetype_id as usize].reserve_additional_rows(count)?;

        let column_ids: Vec<ComponentID> = batch
            .columns
            .iter()
            .map(|column| column.component_id)
            .collect();
        self.archetypes[archetype_id as usize].append_batch_columns(start, count, batch.columns)?;

        // Every location below is addressable: `append_batch_columns`
        // validated `start + count - 1` against ChunkID/RowID limits.
        let entities = match self.shards.spawn_batch(count, |k| {
            let index = start + k;
            EntityLocation {
                archetype: archetype_id,
                chunk: (index / CHUNK_CAP) as ChunkID,
                row: (index % CHUNK_CAP) as RowID,
            }
        }) {
            Ok(entities) => entities,
            Err(error) => {
                self.archetypes[archetype_id as usize].truncate_columns_to(&column_ids, start);
                return Err(error.into());
            }
        };

        if let Err(error) =
            self.archetypes[archetype_id as usize].commit_batch_rows(start, &entities)
        {
            self.archetypes[archetype_id as usize].truncate_columns_to(&column_ids, start);
            for entity in entities {
                let _ = self.shards.despawn(entity);
            }
            return Err(error);
        }

        events.spawned_batches.push(TemplateLifecycleBatch {
            template_id,
            entities,
        });
        Ok(())
    }

    /// Applies one batched despawn.
    ///
    /// Dead entities, including repeats of an entity earlier in the batch,
    /// are counted no-ops (an error in strict mode); the live ones are
    /// despawned together, locking each column once per archetype.
    fn apply_despawn_batch(
        &mut self,
        entities: Vec<Entity>,
        events: &mut CommandEvents,
    ) -> ECSResult<()> {
        let mut by_archetype: std::collections::BTreeMap<
            ArchetypeID,
            Vec<(Entity, ChunkID, RowID)>,
        > = std::collections::BTreeMap::new();
        let mut live: Vec<Entity> = Vec::with_capacity(entities.len());
        let mut seen: std::collections::HashSet<Entity> =
            std::collections::HashSet::with_capacity(entities.len());
        let mut stale = 0usize;
        for &entity in &entities {
            match self.shards.get_location(entity)? {
                Some(location) if seen.insert(entity) => {
                    by_archetype.entry(location.archetype).or_default().push((
                        entity,
                        location.chunk,
                        location.row,
                    ));
                    live.push(entity);
                }
                _ => self.stale_command(&mut stale)?,
            }
        }
        events.stale.despawns += stale;

        for (archetype_id, mut targets) in by_archetype {
            // Descending linear index: each swap-remove's moved row (the
            // current last) can never itself be a pending target, so the
            // locations resolved above stay valid throughout the batch.
            targets.sort_by_key(|&(_, chunk, row)| {
                std::cmp::Reverse(chunk as usize * CHUNK_CAP + row as usize)
            });
            self.despawn_rows(archetype_id, &targets)?;
        }

        events.despawned_batches.push(live);
        Ok(())
    }

    /// Applies one columnar add-component batch.
    ///
    /// ## Failure semantics
    /// Dead entities, and their values, are skipped and counted (an error in
    /// strict mode). The rest is atomic: duplicate handles, archetype
    /// mismatches, already-present components, and length mismatches are all
    /// rejected in preflight; storage failures roll back via the
    /// copy-then-commit transaction in [`Archetype::migrate_rows_batch`].
    fn apply_add_component_batch(
        &mut self,
        entities: Vec<Entity>,
        component_id: ComponentID,
        values: Box<dyn std::any::Any + Send>,
        len: usize,
        events: &mut CommandEvents,
    ) -> ECSResult<()> {
        {
            let registry = self
                .registry
                .read()
                .map_err(|_| ECSError::from(RegistryError::PoisonedLock))?;
            registry.require_component_id(component_id)?;
        }
        if len != entities.len() {
            return Err(SpawnError::BatchColumnMismatch {
                component_id,
                expected: entities.len(),
                actual: len,
            }
            .into());
        }

        // Preflight: the live entities share one source archetype and none
        // already carries the component.
        let mut resolved: Vec<(usize, Entity, EntityLocation)> = Vec::with_capacity(entities.len());
        let mut source_id: Option<ArchetypeID> = None;
        let mut stale = 0usize;
        for (input_index, &entity) in entities.iter().enumerate() {
            let Some(location) = self.shards.get_location(entity)? else {
                self.stale_command(&mut stale)?;
                continue;
            };
            match source_id {
                None => source_id = Some(location.archetype),
                Some(expected) if expected != location.archetype => {
                    return Err(MoveError::BatchSpansArchetypes {
                        expected,
                        got: location.archetype,
                    }
                    .into());
                }
                Some(_) => {}
            }
            resolved.push((input_index, entity, location));
        }
        let Some(source_id) = source_id else {
            events.stale.adds += stale;
            return Ok(());
        };

        if self.archetypes[source_id as usize]
            .signature()
            .try_has(component_id)?
        {
            return Err(MoveError::ComponentAlreadyPresent { component_id }.into());
        }

        let destination_id = self.destination_for(source_id, component_id, true)?;

        // Descending linear row order; duplicates become adjacent equals.
        resolved.sort_by_key(|&(_, _, location)| {
            std::cmp::Reverse(location.chunk as usize * CHUNK_CAP + location.row as usize)
        });
        for pair in resolved.windows(2) {
            if (pair[0].2.chunk, pair[0].2.row) == (pair[1].2.chunk, pair[1].2.row) {
                return Err(SpawnError::StaleEntity(StaleEntityError).into());
            }
        }
        let order: Vec<usize> = resolved
            .iter()
            .map(|&(input_index, _, _)| input_index)
            .collect();
        let targets: Vec<(Entity, ChunkID, RowID)> = resolved
            .iter()
            .map(|&(_, entity, location)| (entity, location.chunk, location.row))
            .collect();

        self.migrate_rows(
            source_id,
            destination_id,
            &targets,
            vec![AddedValues::Column {
                component_id,
                values,
                supplied: len,
                order,
            }],
        )?;
        events.stale.adds += stale;
        Ok(())
    }

    /// Applies one columnar remove-component batch.
    ///
    /// Entities may span archetypes; those without the component are
    /// skipped, and those left with no component are despawned with a
    /// [`DespawnEvent`]. Dead entities are skipped and counted (an error in
    /// strict mode). Every group is validated, and every destination
    /// archetype created, before any entity moves, so a failure leaves the
    /// world unchanged.
    fn apply_remove_component_batch(
        &mut self,
        entities: Vec<Entity>,
        component_id: ComponentID,
        events: &mut CommandEvents,
    ) -> ECSResult<()> {
        self.require_component(component_id)?;
        if entities.is_empty() {
            return Ok(());
        }

        // ------------------------------------------------ preflight
        let mut by_archetype: std::collections::BTreeMap<
            ArchetypeID,
            Vec<(Entity, ChunkID, RowID)>,
        > = std::collections::BTreeMap::new();
        let mut stale = 0usize;
        for &entity in &entities {
            let Some(location) = self.shards.get_location(entity)? else {
                self.stale_command(&mut stale)?;
                continue;
            };
            if !self.archetypes[location.archetype as usize]
                .signature()
                .try_has(component_id)?
            {
                continue;
            }
            by_archetype.entry(location.archetype).or_default().push((
                entity,
                location.chunk,
                location.row,
            ));
        }

        // (source, destination or `None` to despawn, targets)
        let mut groups: Vec<RemovalGroup> = Vec::with_capacity(by_archetype.len());
        for (source_id, mut targets) in by_archetype {
            targets.sort_by_key(|&(_, chunk, row)| {
                std::cmp::Reverse(chunk as usize * CHUNK_CAP + row as usize)
            });
            if targets
                .windows(2)
                .any(|pair| (pair[0].1, pair[0].2) == (pair[1].1, pair[1].2))
            {
                return Err(SpawnError::StaleEntity(StaleEntityError).into());
            }
            let mut new_signature = *self.archetypes[source_id as usize].signature();
            new_signature.try_clear(component_id)?;
            let destination = if new_signature.components.iter().all(|&bits| bits == 0) {
                None
            } else {
                Some(self.destination_for(source_id, component_id, false)?)
            };
            groups.push((source_id, destination, targets));
        }

        // ------------------------------------------------ apply
        for (source_id, destination, targets) in groups {
            match destination {
                None => {
                    self.despawn_rows(source_id, &targets)?;
                    for &(entity, _, _) in &targets {
                        events.despawned.push(DespawnEvent { entity });
                    }
                }
                Some(destination_id) => {
                    self.migrate_rows(source_id, destination_id, &targets, Vec::new())?;
                }
            }
        }
        events.stale.removes += stale;
        Ok(())
    }
}
