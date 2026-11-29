//! Staging of deferred commands until the next drain.
//!
//! Every staged command belongs to the code that issued it: a system run, or
//! code outside systems. The system runs of one scheduler stage form a
//! [`StageRun`], which can be discarded as a whole. Discarding only raises a
//! flag, so it needs no access to the per-thread buffers: a thread removes the
//! discarded commands of its own buffer when it first stages a command of
//! another stage run, and a drain removes whatever is left.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::engine::activation::{OrderKey, Owner, OwnerRange, Scope};
use crate::engine::commands::Command;

/// Apply order of a command: by the code it belongs to, unkeyed commands
/// before keyed ones, keyed ones by their key, and otherwise by position.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CommandKey {
    scope: Scope,
    user: Option<u64>,
    position: OrderKey,
}

impl CommandKey {
    /// Key of a command ordered by `position` alone.
    #[inline]
    pub(super) fn unkeyed(position: OrderKey) -> Self {
        Self {
            scope: position.scope(),
            user: None,
            position,
        }
    }

    /// Key of a command ordered by `user` among the keyed commands of `scope`.
    #[inline]
    pub(super) fn keyed(scope: Scope, user: u64, position: OrderKey) -> Self {
        Self {
            scope,
            user: Some(user),
            position,
        }
    }
}

/// One execution of a scheduler stage.
pub(crate) struct StageRun {
    owners: OwnerRange,
    discarded: AtomicBool,
}

impl StageRun {
    /// A run of a stage of `systems` systems.
    pub(super) fn new(systems: usize) -> Self {
        Self {
            owners: OwnerRange::reserve(systems),
            discarded: AtomicBool::new(false),
        }
    }

    /// Owner of the stage's `index`-th system.
    pub(crate) fn owner(&self, index: usize) -> Owner {
        self.owners.get(index)
    }

    /// Whether `owner` is one of the stage's systems.
    pub(super) fn contains(&self, owner: Owner) -> bool {
        self.owners.contains(owner)
    }

    /// Discards every command the stage's systems deferred.
    pub(super) fn discard(&self) {
        self.discarded.store(true, Ordering::Release);
    }

    fn is_discarded(&self) -> bool {
        self.discarded.load(Ordering::Acquire)
    }
}

/// Consecutive commands of one stage run, or of one owner that is in no stage
/// run of this world.
#[derive(Clone)]
struct Section {
    owners: OwnerRange,
    stage_run: Option<Arc<StageRun>>,
}

impl Section {
    fn new(owner: Owner, stage_run: Option<Arc<StageRun>>) -> Self {
        Self {
            owners: match &stage_run {
                Some(run) => run.owners,
                None => OwnerRange::single(owner),
            },
            stage_run,
        }
    }

    fn is_discarded(&self) -> bool {
        self.stage_run
            .as_ref()
            .is_some_and(|run| run.is_discarded())
    }
}

/// Consecutive commands of one section that share a key.
struct KeyRun {
    key: CommandKey,
    /// Index of the section.
    section: usize,
    /// Index of the first command.
    first: usize,
}

/// One thread's staged commands, in the order they were issued.
#[derive(Default)]
pub(super) struct CommandStage {
    commands: Vec<Command>,
    runs: Vec<KeyRun>,
    sections: Vec<Section>,
}

impl CommandStage {
    /// Appends `command`, issued by `owner`.
    ///
    /// `stage_run_of` finds the owner's stage run; it is called only when the
    /// preceding command belongs to another one. Discarded commands found on
    /// that occasion are returned, so that the caller drops them once it no
    /// longer borrows the stage.
    #[inline]
    #[must_use]
    pub(super) fn push(
        &mut self,
        owner: Owner,
        key: CommandKey,
        command: Command,
        stage_run_of: impl FnOnce(Owner) -> Option<Arc<StageRun>>,
    ) -> Vec<Command> {
        let in_last_section = self
            .sections
            .last()
            .is_some_and(|section| section.owners.contains(owner));
        if in_last_section {
            self.push_to_last_section(key, command);
            return Vec::new();
        }
        let discarded = self.open_section(owner, stage_run_of);
        self.push_to_last_section(key, command);
        discarded
    }

    /// Starts a section for `owner`, returning the discarded commands.
    #[cold]
    fn open_section(
        &mut self,
        owner: Owner,
        stage_run_of: impl FnOnce(Owner) -> Option<Arc<StageRun>>,
    ) -> Vec<Command> {
        let discarded = self.take_discarded();
        self.sections.push(Section::new(owner, stage_run_of(owner)));
        discarded
    }

    #[inline]
    fn push_to_last_section(&mut self, key: CommandKey, command: Command) {
        let section = self.sections.len() - 1;
        match self.runs.last() {
            Some(last) if last.key == key && last.section == section => {}
            _ => self.runs.push(KeyRun {
                key,
                section,
                first: self.commands.len(),
            }),
        }
        self.commands.push(command);
    }

    /// Whether nothing is staged.
    pub(super) fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Removes and returns the commands of discarded stage runs.
    #[must_use]
    pub(super) fn take_discarded(&mut self) -> Vec<Command> {
        let mut discarded = Vec::new();
        if !self.sections.iter().any(Section::is_discarded) {
            return discarded;
        }
        let staged = std::mem::take(self);
        // Decided once per section: another thread can discard a run at any
        // time.
        let keep: Vec<bool> = staged.sections.iter().map(|s| !s.is_discarded()).collect();
        let ends = staged.run_ends();
        let mut commands = staged.commands.into_iter();
        let mut last_kept = None;
        for (run, end) in staged.runs.iter().zip(ends) {
            let run_commands = commands.by_ref().take(end - run.first);
            if !keep[run.section] {
                discarded.extend(run_commands);
                continue;
            }
            if last_kept != Some(run.section) {
                last_kept = Some(run.section);
                self.sections.push(staged.sections[run.section].clone());
            }
            for command in run_commands {
                self.push_to_last_section(run.key, command);
            }
        }
        discarded
    }

    /// The commands each key covers, in the order issued.
    pub(super) fn keyed_ranges(&self) -> impl Iterator<Item = (CommandKey, Range<usize>)> + '_ {
        self.runs
            .iter()
            .zip(self.run_ends())
            .map(|(run, end)| (run.key, run.first..end))
    }

    /// One past the last command of each run.
    fn run_ends(&self) -> Vec<usize> {
        let next_firsts = self.runs.iter().skip(1).map(|run| run.first);
        next_firsts
            .chain(std::iter::once(self.commands.len()))
            .collect()
    }

    /// Removes every command in the order issued, keeping buffer capacity.
    pub(super) fn drain(&mut self) -> std::vec::Drain<'_, Command> {
        self.runs.clear();
        self.sections.clear();
        self.commands.drain(..)
    }
}
