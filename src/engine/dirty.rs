//! Chunks of component columns that differ from their copy on the GPU.
//!
//! Only columns that have been uploaded are tracked: every chunk of any other
//! column differs, as does every chunk beyond those of the last upload. A column
//! that the GPU never uses therefore costs nothing to change.
//!
//! Queries mark columns while they run concurrently; taking the marks needs
//! exclusive access.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use smallvec::SmallVec;

use crate::engine::types::{ArchetypeID, ComponentID, CHUNK_CAP};

const WORD: usize = u64::BITS as usize;

/// Marks of one uploaded column.
#[derive(Debug)]
struct Column {
    component: ComponentID,
    /// Chunks of the last upload; those beyond them are dirty.
    chunks: usize,
    /// One bit per chunk.
    words: SmallVec<[AtomicU64; 1]>,
}

impl Column {
    fn new(component: ComponentID) -> Self {
        Self {
            component,
            chunks: 0,
            words: SmallVec::new(),
        }
    }

    fn mark(&self, chunk: usize) {
        if let Some(word) = self.words.get(chunk / WORD) {
            word.fetch_or(1 << (chunk % WORD), Ordering::Relaxed);
        }
    }

    fn mark_all(&self) {
        for word in &self.words {
            word.store(u64::MAX, Ordering::Relaxed);
        }
    }

    fn mark_rows(&self, rows: &Range<usize>) {
        if rows.is_empty() {
            return;
        }
        for chunk in rows.start / CHUNK_CAP..=(rows.end - 1) / CHUNK_CAP {
            self.mark(chunk);
        }
    }

    /// Returns the dirty ones of `chunks` chunks and clears all marks.
    fn take(&mut self, chunks: usize) -> Vec<usize> {
        let tracked = self.chunks.min(chunks);
        let words = &self.words;
        let is_dirty = |&chunk: &usize| {
            chunk >= tracked
                || words[chunk / WORD].load(Ordering::Relaxed) >> (chunk % WORD) & 1 == 1
        };
        let dirty = (0..chunks).filter(is_dirty).collect();
        self.chunks = chunks;
        self.words = (0..chunks.div_ceil(WORD))
            .map(|_| AtomicU64::new(0))
            .collect();
        dirty
    }
}

/// Marks of the columns of one world.
#[derive(Debug, Default)]
pub(crate) struct DirtyChunks {
    /// Uploaded columns, by archetype.
    archetypes: Vec<Vec<Column>>,
}

impl DirtyChunks {
    fn columns(&self, archetype: ArchetypeID) -> &[Column] {
        self.archetypes
            .get(archetype as usize)
            .map_or(&[], Vec::as_slice)
    }

    fn column(&self, archetype: ArchetypeID, component: ComponentID) -> Option<&Column> {
        self.columns(archetype)
            .iter()
            .find(|column| column.component == component)
    }

    /// Marks the chunks that contain `rows` of one column.
    pub(crate) fn mark_rows(
        &self,
        archetype: ArchetypeID,
        component: ComponentID,
        rows: Range<usize>,
    ) {
        if let Some(column) = self.column(archetype, component) {
            column.mark_rows(&rows);
        }
    }

    /// Marks every chunk of one column.
    pub(crate) fn mark_column(&self, archetype: ArchetypeID, component: ComponentID) {
        if let Some(column) = self.column(archetype, component) {
            column.mark_all();
        }
    }

    /// Marks the chunks that contain `rows` in every column of an archetype.
    pub(crate) fn mark_archetype_rows(&self, archetype: ArchetypeID, rows: Range<usize>) {
        for column in self.columns(archetype) {
            column.mark_rows(&rows);
        }
    }

    /// Starts an upload.
    pub(crate) fn begin_upload(&mut self) -> DirtyUpload<'_> {
        DirtyUpload {
            dirty: self,
            taken: Vec::new(),
        }
    }
}

/// The chunks taken for one upload. Unless [`commit`](Self::commit) is called,
/// they are marked again when this is dropped.
pub(crate) struct DirtyUpload<'a> {
    dirty: &'a mut DirtyChunks,
    taken: Vec<(ArchetypeID, ComponentID, Vec<usize>)>,
}

impl DirtyUpload<'_> {
    /// Takes the dirty ones, in ascending order, of the `chunks` chunks of a
    /// column.
    pub(crate) fn take(
        &mut self,
        archetype: ArchetypeID,
        component: ComponentID,
        chunks: usize,
    ) -> &[usize] {
        let archetypes = &mut self.dirty.archetypes;
        if archetypes.len() <= archetype as usize {
            archetypes.resize_with(archetype as usize + 1, Vec::new);
        }
        let columns = &mut archetypes[archetype as usize];
        let index = columns
            .iter()
            .position(|column| column.component == component)
            .unwrap_or_else(|| {
                columns.push(Column::new(component));
                columns.len() - 1
            });
        let dirty = columns[index].take(chunks);
        self.taken.push((archetype, component, dirty));
        self.taken.last().map_or(&[], |(_, _, dirty)| dirty)
    }

    /// Keeps the taken chunks clean.
    pub(crate) fn commit(mut self) {
        self.taken.clear();
    }
}

impl Drop for DirtyUpload<'_> {
    fn drop(&mut self) {
        for (archetype, component, chunks) in &self.taken {
            if let Some(column) = self.dirty.column(*archetype, *component) {
                chunks.iter().for_each(|&chunk| column.mark(chunk));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uploads `chunks` chunks of component 3 of archetype 2.
    fn upload(dirty: &mut DirtyChunks, chunks: usize) -> Vec<usize> {
        let mut upload = dirty.begin_upload();
        let taken = upload.take(2, 3, chunks).to_vec();
        upload.commit();
        taken
    }

    #[test]
    fn only_changed_and_new_chunks_are_uploaded() {
        let mut dirty = DirtyChunks::default();
        dirty.mark_column(2, 3);
        assert_eq!(upload(&mut dirty, 2), [0, 1]);
        assert!(upload(&mut dirty, 2).is_empty());

        dirty.mark_rows(2, 3, CHUNK_CAP - 1..CHUNK_CAP + 1);
        dirty.mark_rows(2, 4, 0..1);
        dirty.mark_rows(2, 3, 5..5);
        assert_eq!(upload(&mut dirty, 2), [0, 1]);

        // Growth keeps the marks and adds the new chunks.
        dirty.mark_archetype_rows(2, 0..1);
        dirty.mark_rows(2, 3, 69 * CHUNK_CAP..69 * CHUNK_CAP + 1);
        assert_eq!(upload(&mut dirty, 70), {
            let mut expected: Vec<usize> = (2..70).collect();
            expected.insert(0, 0);
            expected
        });
        dirty.mark_rows(2, 3, 69 * CHUNK_CAP..69 * CHUNK_CAP + 1);
        assert_eq!(upload(&mut dirty, 70), [69]);

        // Chunks that went away are new when they come back.
        assert!(upload(&mut dirty, 1).is_empty());
        assert_eq!(upload(&mut dirty, 3), [1, 2]);
        dirty.mark_column(2, 3);
        assert_eq!(upload(&mut dirty, 4), [0, 1, 2, 3]);
    }

    #[test]
    fn an_upload_that_is_not_committed_marks_its_chunks_again() {
        let mut dirty = DirtyChunks::default();
        dirty.begin_upload().take(2, 3, 2);
        assert_eq!(upload(&mut dirty, 2), [0, 1]);
        dirty.mark_rows(2, 3, 0..1);
        dirty.begin_upload().take(2, 3, 2);
        assert_eq!(upload(&mut dirty, 2), [0]);
    }
}
