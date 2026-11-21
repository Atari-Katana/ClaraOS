//! Unified Temporal Orchestrator (`clara-uto`, Stage 6).
//!
//! One authoritative scheduling model with three interwoven views:
//! 1. TODO / Task List
//! 2. Calendar Events
//! 3. Daily Routines

pub mod error;
pub mod recurrence;
pub mod store;

pub use error::{Result, UtoError};
pub use recurrence::{expand_occurrences, RecurrencePattern};
pub use store::{QuietHours, TemporalStore};
