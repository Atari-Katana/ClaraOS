//! Early Unified Temporal Orchestrator (UTO) data primitives.
//!
//! One authoritative scheduling model supporting three interwoven views:
//! 1. TODO / Task List
//! 2. Calendar Events
//! 3. Daily Routines
//!
//! Designed early in Stage 0 so the Cognitive Supervisor (Stage 1), Memory Engine
//! (Stage 3), Bureau (Stage 5), and full UTO (Stage 6) share typed primitives.

use std::fmt;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{ClaraError, Result};

/// Stable, time-ordered identifier (`UUIDv7`) for all temporal and durable records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RecordId(pub Uuid);

impl RecordId {
    /// Generate a new time-ordered `UUIDv7` record identifier.
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::now_v7())
    }
}

impl Default for RecordId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for RecordId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::str::FromStr for RecordId {
    type Err = uuid::Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Uuid::parse_str(s).map(Self)
    }
}

/// Optimistic concurrency revision counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Revision(pub u64);

impl Revision {
    /// Initial revision for newly created records.
    pub const INITIAL: Self = Self(1);

    /// Advance to the next revision.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

impl Default for Revision {
    fn default() -> Self {
        Self::INITIAL
    }
}

/// Actor performing an operation on a temporal or system record.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Actor {
    /// Human user.
    User,
    /// Clara Pennington (sole executive cognitive identity).
    Clara,
    /// Delegated Bureau agent (cannot escalate privileges or alter protected user records).
    BureauAgent { agent_id: RecordId, role: String },
    /// Internal supervisor or scheduler daemon.
    System,
}

impl fmt::Display for Actor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::User => write!(f, "user"),
            Self::Clara => write!(f, "clara"),
            Self::BureauAgent { agent_id, role } => write!(f, "bureau:{role}:{agent_id}"),
            Self::System => write!(f, "system"),
        }
    }
}

/// Ownership and mutation policy for a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ownership {
    /// Protected user appointment or commitment; Clara may propose edits, never silently mutate.
    ProtectedUser,
    /// Shared record editable by both User and Clara within granted capabilities.
    Shared,
    /// Clara-owned task, routine, or autonomous project record.
    ClaraOwned,
}

impl fmt::Display for Ownership {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProtectedUser => write!(f, "protected_user"),
            Self::Shared => write!(f, "shared"),
            Self::ClaraOwned => write!(f, "clara_owned"),
        }
    }
}

/// Fine-grained permission capability for temporal operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Permission {
    Read,
    Create,
    Update,
    SoftDelete,
    ProposeEdit,
}

/// Lifecycle status of a temporal record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RecordStatus {
    Pending,
    InProgress,
    Suspended,
    Completed,
    Cancelled,
    Deleted,
}

/// Common metadata envelope shared by all UTO entities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordMeta {
    pub id: RecordId,
    pub revision: Revision,
    pub ownership: Ownership,
    pub status: RecordStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub created_by: Actor,
    pub last_edited_by: Actor,
    pub project_id: Option<RecordId>,
}

impl RecordMeta {
    /// Create metadata for a new record at `now`.
    #[must_use]
    pub fn new(ownership: Ownership, actor: Actor, now: DateTime<Utc>) -> Self {
        Self {
            id: RecordId::new(),
            revision: Revision::INITIAL,
            ownership,
            status: RecordStatus::Pending,
            created_at: now,
            updated_at: now,
            created_by: actor.clone(),
            last_edited_by: actor,
            project_id: None,
        }
    }

    /// Enforce optimistic concurrency and ownership policy before mutating.
    pub fn check_mutation(&self, actor: &Actor, expected_rev: Revision) -> Result<()> {
        if self.revision != expected_rev {
            return Err(ClaraError::RevisionConflict {
                record_id: self.id.to_string(),
                expected: expected_rev.0,
                actual: self.revision.0,
            });
        }
        if !can_mutate(actor, self.ownership) {
            return Err(ClaraError::PermissionDenied {
                actor: actor.to_string(),
                action: "mutate".to_string(),
                record_id: self.id.to_string(),
                ownership: self.ownership.to_string(),
            });
        }
        Ok(())
    }
}

/// Policy check: can `actor` directly mutate a record with `ownership`?
#[must_use]
pub fn can_mutate(actor: &Actor, ownership: Ownership) -> bool {
    match actor {
        Actor::User => true,
        Actor::Clara => matches!(ownership, Ownership::Shared | Ownership::ClaraOwned),
        Actor::BureauAgent { .. } => false, // Bureau agents propose/execute; they do not own schedule policy.
        Actor::System => matches!(ownership, Ownership::ClaraOwned),
    }
}

/// Append-only audit trail entry for temporal record changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEvent {
    pub id: RecordId,
    pub target_record_id: RecordId,
    pub actor: Actor,
    pub timestamp: DateTime<Utc>,
    pub action: String,
    pub before_json: Option<String>,
    pub after_json: Option<String>,
    pub reason: Option<String>,
}

/// TODO / Task entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    pub meta: RecordMeta,
    pub title: String,
    pub description: Option<String>,
    pub priority: u8,
    pub due_at: Option<DateTime<Utc>>,
    pub estimated_minutes: Option<u32>,
    pub tags: Vec<String>,
    /// Optional linked calendar reservation (link, do not duplicate).
    pub linked_event_id: Option<RecordId>,
}

impl Task {
    /// Validate task invariants.
    pub fn validate(&self) -> Result<()> {
        if self.title.trim().is_empty() {
            return Err(ClaraError::Validation("task title cannot be empty".into()));
        }
        Ok(())
    }
}

/// Calendar event entity (time-specific or all-day, UTC instant + IANA timezone).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarEvent {
    pub meta: RecordMeta,
    pub title: String,
    pub starts_at: DateTime<Utc>,
    pub ends_at: DateTime<Utc>,
    pub all_day: bool,
    pub timezone: String,
    pub location: Option<String>,
    pub recurrence_rule: Option<String>,
    pub linked_task_id: Option<RecordId>,
}

impl CalendarEvent {
    /// Validate calendar event invariants.
    pub fn validate(&self) -> Result<()> {
        if self.title.trim().is_empty() {
            return Err(ClaraError::Validation("event title cannot be empty".into()));
        }
        if self.ends_at < self.starts_at {
            return Err(ClaraError::Validation(
                "calendar event ends_at cannot be before starts_at".into(),
            ));
        }
        if self.timezone.trim().is_empty() {
            return Err(ClaraError::Validation(
                "calendar event timezone cannot be empty".into(),
            ));
        }
        Ok(())
    }
}

/// Daily / recurring routine definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutineDefinition {
    pub meta: RecordMeta,
    pub title: String,
    pub pattern: String,
    pub timezone: String,
    pub flexible: bool,
    pub min_duration_minutes: u32,
    pub max_duration_minutes: u32,
    pub linked_task_id: Option<RecordId>,
}

/// Single materialized occurrence of a `RoutineDefinition`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutineOccurrence {
    pub meta: RecordMeta,
    pub routine_id: RecordId,
    pub scheduled_start: DateTime<Utc>,
    pub scheduled_end: DateTime<Utc>,
    pub skipped: bool,
}

/// Autonomous or user-tracked project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Project {
    pub meta: RecordMeta,
    pub title: String,
    pub goal: String,
    pub termination_condition: Option<String>,
}

/// Directed dependency between two tasks or projects.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dependency {
    pub id: RecordId,
    pub predecessor_id: RecordId,
    pub successor_id: RecordId,
    pub created_at: DateTime<Utc>,
}

/// Reminder attached to a task, event, or routine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reminder {
    pub id: RecordId,
    pub target_id: RecordId,
    pub trigger_at: DateTime<Utc>,
    pub delivered: bool,
}

/// Execution record for scheduled work dispatch and resumption.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionRecord {
    pub id: RecordId,
    pub target_id: RecordId,
    pub actor: Actor,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub checkpoint_note: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn clara_cannot_mutate_protected_user_records() {
        let now = Utc::now();
        let meta = RecordMeta::new(Ownership::ProtectedUser, Actor::User, now);

        let err = meta
            .check_mutation(&Actor::Clara, Revision::INITIAL)
            .unwrap_err();
        assert!(matches!(err, ClaraError::PermissionDenied { .. }));
        assert!(meta.check_mutation(&Actor::User, Revision::INITIAL).is_ok());
    }

    #[test]
    fn optimistic_concurrency_rejects_stale_revision() {
        let now = Utc::now();
        let meta = RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now);
        let err = meta
            .check_mutation(&Actor::Clara, Revision(99))
            .unwrap_err();
        assert!(matches!(err, ClaraError::RevisionConflict { .. }));
    }

    #[test]
    fn bureau_agent_cannot_directly_mutate_schedule_records() {
        let agent = Actor::BureauAgent {
            agent_id: RecordId::new(),
            role: "researcher".to_string(),
        };
        assert!(!can_mutate(&agent, Ownership::ClaraOwned));
        assert!(!can_mutate(&agent, Ownership::Shared));
        assert!(!can_mutate(&agent, Ownership::ProtectedUser));
    }

    proptest! {
        #[test]
        fn revision_always_increments(r in 1u64..1_000_000) {
            let rev = Revision(r);
            prop_assert_eq!(rev.next().0, r + 1);
        }
    }
}
