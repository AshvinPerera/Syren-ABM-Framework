//! # Borrow Tracking Module
//!
//! This module implements a **per-component read/write borrow tracker**
//! that enforces Rust-like borrowing rules at runtime across dynamically
//! scheduled systems.
//!
//! ## Purpose
//!
//! - Multiple systems may **read** the same component type concurrently.
//! - Only one system may **write** to a component type at a time.
//! - No system may read a component type while another system writes it.
//!
//! This is achieved without OS locks by using **atomic state machines**.
//!
//! ## State Encoding
//!
//! Each component ID maps to one `AtomicUsize` with the following meaning:
//!
//! | State | Meaning |
//! |------:|--------|
//! | `0` | Unlocked |
//! | `1` | Write-locked (exclusive writer) |
//! | `>= 2` | Read-locked (`state - 1` active readers) |
//!
//! ## Synchronization Strategy
//!
//! - Uses atomic operations with acquire/release ordering.
//! - Scheduled systems only issue queries within their declared access, and
//!   the scheduler never runs conflicting systems together, so a conflicting
//!   borrow is a bug in the caller (for example two conflicting queries run
//!   concurrently inside one system). By default acquisition therefore does
//!   not wait: a conflict returns [`ExecutionError::BorrowConflict`]
//!   immediately and deterministically. A tracker built with a spin limit
//!   waits that many iterations for a writer to leave first.
//!
//! ## RAII Integration
//!
//! The [`BorrowGuard`] type provides RAII-style acquisition and release
//! of multiple component borrows for the full lifetime of a query, including
//! on early return and unwind, so no state outlives a query.
//!
//! The tracker holds one atomic per possible component (`COMPONENT_CAP` =
//! 256 slots, about 2 KB).

mod guard;
mod tracker;

#[cfg(test)]
mod tests;

pub use guard::BorrowGuard;
pub use tracker::BorrowTracker;
