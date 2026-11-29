//! Unit tests for `ECSData`.

mod general {
    use super::super::*;
    use crate::engine::component::Bundle;
    use crate::engine::entity::EntityShards;
    use std::sync::{Arc, RwLock};

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Marker(u32);

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Extra(u32);

    fn test_manager() -> (crate::engine::manager::ECSManager, ComponentID, ComponentID) {
        let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
        let (marker_id, extra_id) = {
            let mut registry = registry.write().unwrap();
            let marker_id = registry.register::<Marker>().unwrap();
            let extra_id = registry.register::<Extra>().unwrap();
            registry.freeze();
            (marker_id, extra_id)
        };
        (
            crate::engine::manager::ECSManager::with_registry(
                EntityShards::new(1).unwrap(),
                registry,
            ),
            marker_id,
            extra_id,
        )
    }

    fn marker_bundle(marker_id: ComponentID, value: u32) -> Bundle {
        let mut bundle = Bundle::new();
        bundle.insert(marker_id, Marker(value));
        bundle
    }

    fn spawn_marker(
        ecs: &crate::engine::manager::ECSManager,
        marker_id: ComponentID,
        value: u32,
    ) -> Entity {
        let world = ecs.world_ref();
        world
            .defer(Command::Spawn {
                bundle: marker_bundle(marker_id, value),
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap().spawned[0].entity
    }

    fn assert_all_columns_empty(data: &ECSData) {
        for archetype in &data.archetypes {
            assert_eq!(archetype.length().unwrap(), 0);
            for (_, len) in archetype.component_lengths_for_test() {
                assert_eq!(len, 0);
            }
        }
    }

    fn marker_signature(marker_id: ComponentID) -> Signature {
        let mut signature = Signature::default();
        signature.set(marker_id);
        signature
    }

    #[test]
    fn spawn_batch_column_length_mismatch_rolls_back_cleanly() {
        use crate::engine::commands::{BatchColumn, SpawnBatch};
        let (ecs, marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();

        // Declared len disagrees with the batch count.
        world
            .defer(Command::SpawnBatchTagged {
                batch: SpawnBatch {
                    count: 4,
                    signature: marker_signature(marker_id),
                    columns: vec![BatchColumn {
                        component_id: marker_id,
                        values: Box::new(vec![Marker(1), Marker(2), Marker(3)]),
                        len: 3,
                    }],
                },
                template_id: crate::AgentTemplateId(7),
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Spawn(
                crate::engine::error::SpawnError::BatchColumnMismatch { .. }
            ))
        ));

        // Declared len matches the count but the payload is short: the append
        // itself must detect the shortfall and truncate back.
        world
            .defer(Command::SpawnBatchTagged {
                batch: SpawnBatch {
                    count: 4,
                    signature: marker_signature(marker_id),
                    columns: vec![BatchColumn {
                        component_id: marker_id,
                        values: Box::new(vec![Marker(1), Marker(2)]),
                        len: 4,
                    }],
                },
                template_id: crate::AgentTemplateId(7),
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        world
            .with_exclusive(|data| {
                assert_all_columns_empty(data);
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn spawn_batch_rows_are_visible_and_row_aligned() {
        use crate::engine::commands::{BatchColumn, SpawnBatch};
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let n = 40_000u32; // spans three chunks

        let mut signature = Signature::default();
        signature.set(marker_id);
        signature.set(extra_id);
        let markers: Vec<Marker> = (0..n).map(Marker).collect();
        let extras: Vec<Extra> = (0..n).map(|i| Extra(i * 2)).collect();
        world
            .defer(Command::SpawnBatchTagged {
                batch: SpawnBatch {
                    count: n as usize,
                    signature,
                    columns: vec![
                        BatchColumn {
                            component_id: marker_id,
                            values: Box::new(markers),
                            len: n as usize,
                        },
                        BatchColumn {
                            component_id: extra_id,
                            values: Box::new(extras),
                            len: n as usize,
                        },
                    ],
                },
                template_id: crate::AgentTemplateId(1),
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.spawned.len(), n as usize);
        assert_eq!(events.spawned_batches[0].entities.len(), n as usize);

        // Row alignment: both columns of every row agree, and all rows exist.
        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .read::<Extra>()
            .unwrap()
            .build()
            .unwrap();
        let count = std::sync::atomic::AtomicUsize::new(0);
        let misaligned = std::sync::atomic::AtomicUsize::new(0);
        world
            .for_each_r2(query, |marker: &Marker, extra: &Extra| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if extra.0 != marker.0 * 2 {
                    misaligned.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .unwrap();
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), n as usize);
        assert_eq!(misaligned.load(std::sync::atomic::Ordering::Relaxed), 0);

        // Entity handles resolve to the values they were spawned with.
        for (k, &entity) in events.spawned_batches[0]
            .entities
            .iter()
            .enumerate()
            .step_by(7919)
        {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k);
        }
    }

    #[test]
    fn despawn_batch_removes_interleaved_targets_atomically() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let world = ecs.world_ref();

        let mut entities = Vec::new();
        for i in 0..100 {
            entities.push(spawn_marker(&ecs, marker_id, i));
        }

        // Every third entity, unordered rows interleaved with survivors.
        let targets: Vec<_> = entities.iter().copied().step_by(3).collect();
        let survivors: Vec<(crate::engine::entity::Entity, u32)> = entities
            .iter()
            .copied()
            .enumerate()
            .filter(|(i, _)| i % 3 != 0)
            .map(|(i, e)| (e, i as u32))
            .collect();

        world
            .defer(Command::DespawnBatchTagged {
                entities: targets.clone(),
                template_id: crate::AgentTemplateId(2),
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.despawned.len(), targets.len());
        assert_eq!(events.despawned_batches[0].entities, targets);

        // Survivors keep their values through the swap-remove churn.
        for &(entity, expected) in &survivors {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0, expected);
        }
        assert_eq!(count_markers_in(&ecs), survivors.len());

        // A repeated handle despawns once; the repeat and an already-dead
        // handle are counted as stale.
        let dup_target = survivors[0].0;
        world
            .defer(Command::DespawnBatchTagged {
                entities: vec![dup_target, dup_target, targets[0]],
                template_id: crate::AgentTemplateId(2),
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.stale.despawns, 2);
        assert_eq!(events.despawned_batches[0].entities, vec![dup_target]);
        assert_eq!(count_markers_in(&ecs), survivors.len() - 1);
    }

    fn count_markers_in(ecs: &crate::engine::manager::ECSManager) -> usize {
        let world = ecs.world_ref();
        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let count = std::sync::atomic::AtomicUsize::new(0);
        world
            .for_each_r1(query, |_: &Marker| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            })
            .unwrap();
        count.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn add_component_batch_maps_values_to_entities() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let n = 10_000u32;

        let mut entities = Vec::with_capacity(n as usize);
        for i in 0..n {
            entities.push(spawn_marker(&ecs, marker_id, i));
        }

        // Values in input order; processing order is per-archetype descending,
        // so this exercises the permutation path end to end.
        let values: Vec<Extra> = (0..n).map(|i| Extra(i * 3)).collect();
        world
            .defer(Command::AddComponentBatch {
                entities: entities.clone(),
                component_id: extra_id,
                values: Box::new(values),
                len: n as usize,
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap();

        for (k, &entity) in entities.iter().enumerate().step_by(997) {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            let extra: Extra = world.read_entity_component(entity, extra_id).unwrap();
            assert_eq!(marker.0 as usize, k, "shared column must follow its entity");
            assert_eq!(extra.0 as usize, k * 3, "added column must map input order");
        }

        world
            .with_exclusive(|data| {
                let location = data.shards.get_location(entities[0])?.unwrap();
                assert_eq!(
                    data.archetypes[location.archetype as usize]
                        .length()
                        .unwrap(),
                    n as usize
                );
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn add_component_batch_preflight_rejections() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let a = spawn_marker(&ecs, marker_id, 1);
        let b = spawn_marker(&ecs, marker_id, 2);

        // Duplicate handle.
        world
            .defer(Command::AddComponentBatch {
                entities: vec![a, a],
                component_id: extra_id,
                values: Box::new(vec![Extra(1), Extra(2)]),
                len: 2,
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        // Length mismatch.
        world
            .defer(Command::AddComponentBatch {
                entities: vec![a, b],
                component_id: extra_id,
                values: Box::new(vec![Extra(1)]),
                len: 1,
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Spawn(
                crate::engine::error::SpawnError::BatchColumnMismatch { .. }
            ))
        ));

        // Cross-archetype batch: give `b` the Extra component first.
        world
            .defer(Command::Add {
                entity: b,
                component_id: extra_id,
                value: Box::new(Extra(9)),
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap();
        world
            .defer(Command::AddComponentBatch {
                entities: vec![a, b],
                component_id: extra_id,
                values: Box::new(vec![Extra(1), Extra(2)]),
                len: 2,
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Move(MoveError::BatchSpansArchetypes { .. }))
        ));

        // Already-present component (single archetype).
        world
            .defer(Command::AddComponentBatch {
                entities: vec![b],
                component_id: extra_id,
                values: Box::new(vec![Extra(1)]),
                len: 1,
            })
            .unwrap();
        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Move(MoveError::ComponentAlreadyPresent { .. }))
        ));

        // Untouched survivor.
        let marker: Marker = world.read_entity_component(a, marker_id).unwrap();
        assert_eq!(marker.0, 1);
    }

    #[test]
    fn add_component_batch_type_mismatch_is_a_no_op() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let mut entities = Vec::new();
        for i in 0..100 {
            entities.push(spawn_marker(&ecs, marker_id, i));
        }

        // Wrong payload type: Vec<Marker> where Vec<Extra> is required.
        world
            .defer(Command::AddComponentBatch {
                entities: entities.clone(),
                component_id: extra_id,
                values: Box::new((0..100u32).map(Marker).collect::<Vec<_>>()),
                len: 100,
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        // World unchanged: values intact, no Extra column rows anywhere.
        for (k, &entity) in entities.iter().enumerate() {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k);
            assert!(world
                .read_entity_component::<Extra>(entity, extra_id)
                .is_err());
        }
        assert_eq!(count_markers_in(&ecs), 100);
    }

    #[test]
    fn remove_component_batch_migrates_and_skips_non_carriers() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();

        // 60 carriers (Marker + Extra), 40 plain markers.
        let mut carriers = Vec::new();
        for i in 0..60u32 {
            let entity = spawn_marker(&ecs, marker_id, i);
            world
                .defer(Command::Add {
                    entity,
                    component_id: extra_id,
                    value: Box::new(Extra(i + 1000)),
                })
                .unwrap();
            carriers.push(entity);
        }
        ecs.apply_deferred_commands().unwrap();
        let mut plain = Vec::new();
        for i in 60..100u32 {
            plain.push(spawn_marker(&ecs, marker_id, i));
        }

        // Remove Extra from everyone; non-carriers are skipped (no-op parity).
        let mut all = carriers.clone();
        all.extend_from_slice(&plain);
        world
            .defer(Command::RemoveComponentBatch {
                entities: all,
                component_id: extra_id,
            })
            .unwrap();
        ecs.apply_deferred_commands().unwrap();

        for (k, &entity) in carriers.iter().enumerate() {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k, "shared column must survive removal");
            assert!(world
                .read_entity_component::<Extra>(entity, extra_id)
                .is_err());
        }
        for (k, &entity) in plain.iter().enumerate() {
            let marker: Marker = world.read_entity_component(entity, marker_id).unwrap();
            assert_eq!(marker.0 as usize, k + 60);
        }
        assert_eq!(count_markers_in(&ecs), 100);

        // Removing the last component despawns the entity with an event.
        world
            .defer(Command::RemoveComponentBatch {
                entities: vec![plain[0]],
                component_id: marker_id,
            })
            .unwrap();
        let events = ecs.apply_deferred_commands().unwrap();
        assert_eq!(events.despawned.len(), 1);
        assert_eq!(events.despawned[0].entity, plain[0]);
        assert_eq!(count_markers_in(&ecs), 99);
    }

    #[test]
    fn wrong_type_spawn_rolls_back_all_written_columns() {
        let (ecs, marker_id, extra_id) = test_manager();
        let world = ecs.world_ref();
        let mut bundle = Bundle::new();
        bundle.insert(marker_id, Marker(1));
        bundle.insert(extra_id, Marker(2));

        world.defer(Command::Spawn { bundle }).unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        world
            .with_exclusive(|data| {
                assert_all_columns_empty(data);
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn failed_add_component_leaves_source_destination_and_location_unchanged() {
        let (ecs, marker_id, extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 7);
        let world = ecs.world_ref();

        let before = world
            .with_exclusive(|data| {
                let loc = data.shards.get_location(entity)?.unwrap();
                let source_len = data.archetypes[loc.archetype as usize].length()?;
                let marker_len = data.archetypes[loc.archetype as usize]
                    .component_locked(marker_id)
                    .unwrap()
                    .read()
                    .unwrap()
                    .length();
                Ok((loc, source_len, marker_len))
            })
            .unwrap();

        world
            .defer(Command::Add {
                entity,
                component_id: extra_id,
                value: Box::new(Marker(99)),
            })
            .unwrap();
        assert!(ecs.apply_deferred_commands().is_err());

        world
            .with_exclusive(|data| {
                let loc = data.shards.get_location(entity)?.unwrap();
                assert_eq!(loc.archetype, before.0.archetype);
                assert_eq!(loc.chunk, before.0.chunk);
                assert_eq!(loc.row, before.0.row);
                assert_eq!(
                    data.archetypes[loc.archetype as usize].length().unwrap(),
                    before.1
                );
                assert_eq!(
                    data.archetypes[loc.archetype as usize]
                        .component_locked(marker_id)
                        .unwrap()
                        .read()
                        .unwrap()
                        .length(),
                    before.2
                );
                for archetype in &data.archetypes {
                    if archetype.archetype_id() != loc.archetype {
                        assert_eq!(archetype.length().unwrap(), 0);
                        for (_, len) in archetype.component_lengths_for_test() {
                            assert_eq!(len, 0);
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
    }

    #[test]
    fn duplicate_add_component_returns_error_without_migration() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 7);
        let world = ecs.world_ref();

        world
            .defer(Command::Add {
                entity,
                component_id: marker_id,
                value: Box::new(Marker(8)),
            })
            .unwrap();

        assert!(matches!(
            ecs.apply_deferred_commands(),
            Err(ECSError::Move(MoveError::ComponentAlreadyPresent { .. }))
        ));
    }

    #[test]
    fn disjoint_archetype_move_replaces_source_only_with_destination_only_components() {
        let (ecs, marker_id, extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 7);
        let world = ecs.world_ref();

        let (source_id, destination_id) = world
            .with_exclusive(|data| {
                let location = data.shards.get_location(entity)?.unwrap();
                let source_id = location.archetype;

                let mut destination_signature = Signature::default();
                destination_signature.set(extra_id);
                let destination_id = data.get_or_create_archetype(&destination_signature)?;

                let shards = &data.shards;
                let (source, destination) = ECSData::get_archetype_pair_mut(
                    &mut data.archetypes,
                    source_id,
                    destination_id,
                )?;

                source.move_row_to_archetype(
                    destination,
                    shards,
                    entity,
                    (location.chunk, location.row),
                    vec![(extra_id, Box::new(Extra(9)) as Box<dyn std::any::Any>)],
                )?;

                Ok((source_id, destination_id))
            })
            .unwrap();

        world
            .with_exclusive(|data| {
                let location = data.shards.get_location(entity)?.unwrap();
                assert_eq!(location.archetype, destination_id);
                assert_eq!(data.archetypes[source_id as usize].length().unwrap(), 0);
                assert_eq!(
                    data.archetypes[source_id as usize]
                        .component_locked(marker_id)
                        .unwrap()
                        .read()
                        .unwrap()
                        .length(),
                    0
                );
                assert_eq!(
                    data.archetypes[destination_id as usize].length().unwrap(),
                    1
                );
                assert_eq!(
                    data.archetypes[destination_id as usize]
                        .component_locked(extra_id)
                        .unwrap()
                        .read()
                        .unwrap()
                        .length(),
                    1
                );
                Ok(())
            })
            .unwrap();
    }

    #[cfg(feature = "gpu")]
    fn clear_dirty_for_entity(
        data: &mut ECSData,
        entity: Entity,
        component_id: ComponentID,
    ) -> (ArchetypeID, usize) {
        let loc = data.shards.get_location(entity).unwrap().unwrap();
        let chunk_count = data.archetypes[loc.archetype as usize]
            .chunk_count()
            .unwrap();
        let _ = data
            .gpu_dirty_chunks
            .take_dirty_chunks(loc.archetype, component_id, chunk_count);
        (loc.archetype, chunk_count)
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn cpu_write_query_marks_gpu_dirty_chunks() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 1);
        let world = ecs.world_ref();
        let (archetype_id, chunk_count) = world
            .with_exclusive(|data| Ok(clear_dirty_for_entity(data, entity, marker_id)))
            .unwrap();

        let query = world
            .query()
            .unwrap()
            .write::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        world
            .for_each_w1(query, |marker: &mut Marker| marker.0 += 1)
            .unwrap();

        world
            .with_exclusive(|data| {
                let dirty =
                    data.gpu_dirty_chunks
                        .take_dirty_chunks(archetype_id, marker_id, chunk_count);
                assert_eq!(dirty, vec![0]);
                Ok(())
            })
            .unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn cpu_read_query_does_not_mark_gpu_dirty_chunks() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 1);
        let world = ecs.world_ref();
        let (archetype_id, chunk_count) = world
            .with_exclusive(|data| Ok(clear_dirty_for_entity(data, entity, marker_id)))
            .unwrap();

        let query = world
            .query()
            .unwrap()
            .read::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        world.for_each_r1(query, |_marker: &Marker| {}).unwrap();

        world
            .with_exclusive(|data| {
                let dirty =
                    data.gpu_dirty_chunks
                        .take_dirty_chunks(archetype_id, marker_id, chunk_count);
                assert!(dirty.is_empty());
                Ok(())
            })
            .unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn fallible_cpu_write_query_marks_gpu_dirty_before_error() {
        let (ecs, marker_id, _extra_id) = test_manager();
        let entity = spawn_marker(&ecs, marker_id, 1);
        let world = ecs.world_ref();
        let (archetype_id, chunk_count) = world
            .with_exclusive(|data| Ok(clear_dirty_for_entity(data, entity, marker_id)))
            .unwrap();

        let query = world
            .query()
            .unwrap()
            .write::<Marker>()
            .unwrap()
            .build()
            .unwrap();
        let result = world.for_each_w1_fallible(query, |marker: &mut Marker| {
            marker.0 += 1;
            Err(ECSError::from(ExecutionError::InternalExecutionError))
        });
        assert!(result.is_err());

        world
            .with_exclusive(|data| {
                let dirty =
                    data.gpu_dirty_chunks
                        .take_dirty_chunks(archetype_id, marker_id, chunk_count);
                assert_eq!(dirty, vec![0]);
                Ok(())
            })
            .unwrap();
    }
}

mod archetype_capacity {
    use super::super::*;
    use crate::engine::entity::EntityShards;

    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct Tag<const N: usize>(u8);

    macro_rules! register_tags {
        ($registry:expr, $($n:literal)*) => {
            vec![$($registry.register::<Tag<$n>>().unwrap()),*]
        };
    }

    #[test]
    fn the_archetype_after_the_last_id_is_rejected() {
        let mut registry = ComponentRegistry::new();
        let ids: Vec<ComponentID> = register_tags!(registry,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);
        registry.freeze();
        let mut data = ECSData::new(
            EntityShards::new(1).unwrap(),
            Arc::new(RwLock::new(registry)),
        );
        let capacity = ArchetypeID::MAX as usize + 1;
        let mut made = 0usize;
        let mut signatures = (0..64).flat_map(|a| {
            ((a + 1)..64).flat_map(move |b| {
                ((b + 1)..64).flat_map(move |c| ((c + 1)..64).map(move |d| [a, b, c, d]))
            })
        });
        for combo in signatures.by_ref().take(capacity) {
            let mut signature = Signature::default();
            for i in combo {
                signature.set(ids[i]);
            }
            data.get_or_create_archetype(&signature).unwrap();
            made += 1;
        }
        let mut signature = Signature::default();
        for i in signatures.next().unwrap() {
            signature.set(ids[i]);
        }
        let err = data.get_or_create_archetype(&signature).unwrap_err();
        assert!(matches!(
            err,
            ECSError::Spawn(SpawnError::ArchetypeCapacityExceeded { .. })
        ));
        assert_eq!(made, capacity);
        // Existing archetypes keep their own signatures.
        let first = *data.archetypes[0].signature();
        assert_eq!(data.get_or_create_archetype(&first).unwrap(), 0);
    }
}

/// Component values whose `Drop` panics while their entity is despawned.
mod panicking_drops {
    use super::super::*;
    use crate::engine::component::Bundle;
    use crate::engine::entity::EntityShards;
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, RwLock};

    struct Tracked {
        row: usize,
        drops: Arc<Vec<AtomicU32>>,
        panics: bool,
    }

    impl Drop for Tracked {
        fn drop(&mut self) {
            self.drops[self.row].fetch_add(1, Ordering::SeqCst);
            if self.panics && !std::thread::panicking() {
                resume_unwind(Box::new("drop"));
            }
        }
    }

    struct First(#[allow(dead_code)] Tracked);
    struct Second(#[allow(dead_code)] Tracked);

    struct World {
        data: ECSData,
        ids: [ComponentID; 3],
        entities: Vec<Entity>,
        first_drops: Arc<Vec<AtomicU32>>,
        second_drops: Arc<Vec<AtomicU32>>,
    }

    /// `n` entities with two droppable components and their row number. The
    /// first component of the rows in `panicking` panics when dropped.
    fn world(n: usize, panicking: &[usize]) -> World {
        let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
        let ids = {
            let mut r = registry.write().unwrap();
            let ids = [
                r.register::<First>().unwrap(),
                r.register::<u32>().unwrap(),
                r.register::<Second>().unwrap(),
            ];
            r.freeze();
            ids
        };
        let counters = || Arc::new((0..n).map(|_| AtomicU32::new(0)).collect::<Vec<_>>());
        let (first_drops, second_drops) = (counters(), counters());
        let spawns = (0..n).map(|row| {
            let value = |drops: &Arc<Vec<AtomicU32>>, panics| Tracked {
                row,
                drops: drops.clone(),
                panics,
            };
            let mut bundle = Bundle::new();
            bundle.insert(ids[0], First(value(&first_drops, panicking.contains(&row))));
            bundle.insert(ids[1], row as u32);
            bundle.insert(ids[2], Second(value(&second_drops, false)));
            Command::Spawn { bundle }
        });
        let mut data = ECSData::new(EntityShards::new(2).unwrap(), registry);
        let events = data.apply_deferred_commands(spawns.collect()).unwrap();
        World {
            entities: events.spawned.iter().map(|e| e.entity).collect(),
            data,
            ids,
            first_drops,
            second_drops,
        }
    }

    fn counts(drops: &[AtomicU32]) -> Vec<u32> {
        drops.iter().map(|d| d.load(Ordering::SeqCst)).collect()
    }

    /// Applies `command`, whose despawned rows are `dead`, and checks that the
    /// world is consistent afterwards and every value is dropped once.
    fn check(mut w: World, command: Command, dead: &[usize]) {
        let applied = catch_unwind(AssertUnwindSafe(|| {
            w.data.apply_deferred_commands(vec![command])
        }));
        assert!(applied.is_err(), "the drop panic propagates");

        let n = w.entities.len();
        for archetype in &w.data.archetypes {
            let length = archetype.length().unwrap();
            for (component_id, column) in archetype.component_lengths_for_test() {
                assert_eq!(column, length, "column {component_id}");
            }
        }
        for (row, &entity) in w.entities.iter().enumerate() {
            let value = w.data.read_component::<u32>(entity, w.ids[1]);
            if dead.contains(&row) {
                assert!(value.is_err(), "row {row} is despawned");
            } else {
                assert_eq!(value.unwrap(), row as u32);
            }
        }

        // The world keeps working: despawn one more, spawn one more.
        let next = (0..n).find(|row| !dead.contains(row)).unwrap();
        let mut bundle = Bundle::new();
        bundle.insert(w.ids[1], 77u32);
        let events = w
            .data
            .apply_deferred_commands(vec![
                Command::Despawn {
                    entity: w.entities[next],
                },
                Command::Spawn { bundle },
            ])
            .unwrap();
        let spawned = events.spawned[0].entity;
        let value = w.data.read_component::<u32>(spawned, w.ids[1]).unwrap();
        assert_eq!(value, 77);

        drop(w.data);
        assert_eq!(counts(&w.first_drops), vec![1; n]);
        assert_eq!(counts(&w.second_drops), vec![1; n]);
    }

    #[test]
    fn single_despawn_leaves_the_world_consistent() {
        for n in [2, 5] {
            for row in 0..n {
                let w = world(n, &[row]);
                let entity = w.entities[row];
                check(w, Command::Despawn { entity }, &[row]);
            }
        }
    }

    #[test]
    fn batch_despawn_leaves_the_world_consistent() {
        let w = world(6, &[4]);
        let entities = [1, 4, 5].map(|row| w.entities[row]).to_vec();
        let command = Command::DespawnBatchTagged {
            entities,
            template_id: AgentTemplateId(0),
        };
        check(w, command, &[1, 4, 5]);
    }
}
