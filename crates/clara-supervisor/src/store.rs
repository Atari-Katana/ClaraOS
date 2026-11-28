//! Durable `SQLite` (WAL mode) persistence for the Cognitive Supervisor.
//!
//! Stores:
//! - Current and historical `LifecycleState`
//! - Priority event queue with idempotency-key deduplication
//! - Work checkpoints for crash/restart recovery
//! - Durable scheduled triggers (foundation for Stage 6 UTO)
//! - Persistent emergency-stop flag

use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use clara_core::temporal::RecordId;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Result, SupervisorError};
use crate::state::LifecycleState;

/// Priority levels for supervisor event dispatch (higher numeric value = higher priority).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum EventPriority {
    Background = 10,
    Normal = 50,
    High = 80,
    UserInterrupt = 95,
    Emergency = 100,
}

impl EventPriority {
    const fn from_i32(v: i32) -> Self {
        match v {
            100.. => Self::Emergency,
            90..=99 => Self::UserInterrupt,
            70..=89 => Self::High,
            30..=69 => Self::Normal,
            _ => Self::Background,
        }
    }
}

/// Queue status for a durable supervisor event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventStatus {
    Pending,
    InFlight,
    Completed,
    Cancelled,
    Failed,
}

impl EventStatus {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InFlight => "in_flight",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// A durable event in the supervisor queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisorEvent {
    pub id: RecordId,
    pub kind: String,
    pub priority: EventPriority,
    pub idempotency_key: Option<String>,
    pub payload_json: String,
    pub status: EventStatus,
    pub available_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
    pub attempts: u32,
}

/// Result of submitting an event to the durable queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnqueueOutcome {
    Enqueued(RecordId),
    Deduplicated(RecordId),
}

/// Durable work checkpoint for crash/restart recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub work_id: RecordId,
    pub step: u32,
    pub state_json: String,
    pub updated_at: DateTime<Utc>,
}

/// Durable scheduled trigger supporting future UTO wakeups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledTrigger {
    pub id: RecordId,
    pub target_record_id: Option<RecordId>,
    pub kind: String,
    pub trigger_at: DateTime<Utc>,
    pub payload_json: String,
    pub dispatched: bool,
    pub cancelled: bool,
}

/// Summary of startup recovery actions taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RecoverySummary {
    pub previous_state: Option<LifecycleState>,
    pub requeued_in_flight: usize,
    pub checkpoints_restored: usize,
}

/// Thread-safe `SQLite` WAL store for supervisor state.
pub struct SupervisorStore {
    conn: Mutex<Connection>,
}

impl SupervisorStore {
    /// Open or create the supervisor `SQLite` database at `db_path`.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| clara_core::ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let conn = Connection::open(db_path)?;
        Self::configure_and_migrate(conn)
    }

    /// Open an in-memory `SQLite` database (for isolated unit tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::configure_and_migrate(conn)
    }

    fn configure_and_migrate(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS supervisor_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS lifecycle_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                from_state TEXT,
                to_state TEXT NOT NULL,
                reason TEXT,
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS event_queue (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                priority INTEGER NOT NULL,
                idempotency_key TEXT UNIQUE,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL,
                available_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_event_queue_dispatch
                ON event_queue(status, priority DESC, available_at ASC, created_at ASC);

            CREATE TABLE IF NOT EXISTS checkpoints (
                work_id TEXT PRIMARY KEY,
                step INTEGER NOT NULL,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scheduled_triggers (
                id TEXT PRIMARY KEY,
                target_record_id TEXT,
                kind TEXT NOT NULL,
                trigger_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                dispatched INTEGER NOT NULL DEFAULT 0,
                cancelled INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_triggers_due
                ON scheduled_triggers(dispatched, cancelled, trigger_at ASC);",
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Read the persisted lifecycle state, if any.
    pub fn get_lifecycle_state(&self) -> Result<Option<LifecycleState>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let val: Option<String> = conn
            .query_row(
                "SELECT value FROM supervisor_meta WHERE key = 'lifecycle_state'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(val.and_then(|s| LifecycleState::from_db_str(&s)))
    }

    /// Persist a lifecycle state transition atomically.
    pub fn set_lifecycle_state(
        &self,
        from: Option<LifecycleState>,
        to: LifecycleState,
        reason: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();

        tx.execute(
            "INSERT INTO supervisor_meta (key, value, updated_at)
             VALUES ('lifecycle_state', ?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            params![to.as_db_str(), now_str],
        )?;

        tx.execute(
            "INSERT INTO lifecycle_history (from_state, to_state, reason, recorded_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![
                from.map(LifecycleState::as_db_str),
                to.as_db_str(),
                reason,
                now_str
            ],
        )?;

        tx.commit()?;
        Ok(())
    }

    /// Persist or clear the emergency stop flag.
    pub fn set_emergency_stop(&self, active: bool, now: DateTime<Utc>) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO supervisor_meta (key, value, updated_at)
             VALUES ('emergency_stop', ?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            params![if active { "1" } else { "0" }, now.to_rfc3339()],
        )?;
        Ok(())
    }

    /// Check whether emergency stop is persisted.
    pub fn is_emergency_stopped(&self) -> Result<bool> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let val: Option<String> = conn
            .query_row(
                "SELECT value FROM supervisor_meta WHERE key = 'emergency_stop'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(val.as_deref() == Some("1"))
    }

    /// Enqueue a durable event with optional idempotency key deduplication.
    pub fn enqueue_event(
        &self,
        kind: &str,
        priority: EventPriority,
        idempotency_key: Option<&str>,
        payload_json: &str,
        available_at: DateTime<Utc>,
        now: DateTime<Utc>,
    ) -> Result<EnqueueOutcome> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        if let Some(key) = idempotency_key {
            let existing: Option<String> = tx
                .query_row(
                    "SELECT id FROM event_queue WHERE idempotency_key = ?1",
                    params![key],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(existing_id) = existing {
                let parsed = Uuid::parse_str(&existing_id).map_err(|e| {
                    SupervisorError::NotFound(format!("invalid uuid '{existing_id}': {e}"))
                })?;
                return Ok(EnqueueOutcome::Deduplicated(RecordId(parsed)));
            }
        }

        let id = RecordId::new();
        tx.execute(
            "INSERT INTO event_queue
             (id, kind, priority, idempotency_key, payload_json, status, available_at, created_at, attempts)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 0)",
            params![
                id.to_string(),
                kind,
                priority as i32,
                idempotency_key,
                payload_json,
                EventStatus::Pending.as_str(),
                available_at.to_rfc3339(),
                now.to_rfc3339(),
            ],
        )?;
        tx.commit()?;
        Ok(EnqueueOutcome::Enqueued(id))
    }

    /// Claim the highest-priority pending event whose `available_at <= now`.
    pub fn claim_next_event(&self, now: DateTime<Utc>) -> Result<Option<SupervisorEvent>> {
        type EventRow = (
            String,
            String,
            i32,
            Option<String>,
            String,
            String,
            String,
            u32,
        );
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();

        let row: Option<EventRow> = tx
            .query_row(
                "SELECT id, kind, priority, idempotency_key, payload_json, available_at, created_at, attempts
                 FROM event_queue
                 WHERE status = 'pending' AND available_at <= ?1
                 ORDER BY priority DESC, available_at ASC, created_at ASC
                 LIMIT 1",
                params![now_str],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                    ))
                },
            )
            .optional()?;

        let Some((id_str, kind, prio, idem, payload, avail_str, created_str, attempts)) = row
        else {
            return Ok(None);
        };

        tx.execute(
            "UPDATE event_queue SET status = 'in_flight', attempts = attempts + 1 WHERE id = ?1",
            params![id_str],
        )?;
        tx.commit()?;

        let uuid = Uuid::parse_str(&id_str)
            .map_err(|e| SupervisorError::NotFound(format!("invalid uuid '{id_str}': {e}")))?;
        let available_at =
            DateTime::parse_from_rfc3339(&avail_str).map_or(now, |dt| dt.with_timezone(&Utc));
        let created_at =
            DateTime::parse_from_rfc3339(&created_str).map_or(now, |dt| dt.with_timezone(&Utc));

        Ok(Some(SupervisorEvent {
            id: RecordId(uuid),
            kind,
            priority: EventPriority::from_i32(prio),
            idempotency_key: idem,
            payload_json: payload,
            status: EventStatus::InFlight,
            available_at,
            created_at,
            attempts: attempts + 1,
        }))
    }

    /// Update an event's status (`Completed`, `Cancelled`, `Failed`, or `Pending` for retry).
    pub fn set_event_status(&self, id: RecordId, status: EventStatus) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let changed = conn.execute(
            "UPDATE event_queue SET status = ?1 WHERE id = ?2",
            params![status.as_str(), id.to_string()],
        )?;
        if changed == 0 {
            return Err(SupervisorError::NotFound(id.to_string()));
        }
        Ok(())
    }

    /// Cancel all pending or in-flight events (used during emergency stop).
    pub fn cancel_all_active_events(&self) -> Result<usize> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = conn.execute(
            "UPDATE event_queue SET status = 'cancelled' WHERE status IN ('pending', 'in_flight')",
            [],
        )?;
        Ok(count)
    }

    /// Save or update a durable work checkpoint.
    pub fn save_checkpoint(
        &self,
        work_id: RecordId,
        step: u32,
        state_json: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO checkpoints (work_id, step, state_json, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(work_id) DO UPDATE SET
                step = excluded.step,
                state_json = excluded.state_json,
                updated_at = excluded.updated_at",
            params![work_id.to_string(), step, state_json, now.to_rfc3339()],
        )?;
        Ok(())
    }

    /// Load a checkpoint for `work_id`.
    pub fn load_checkpoint(&self, work_id: RecordId) -> Result<Option<Checkpoint>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let row: Option<(u32, String, String)> = conn
            .query_row(
                "SELECT step, state_json, updated_at FROM checkpoints WHERE work_id = ?1",
                params![work_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;

        Ok(row.map(|(step, state_json, updated_str)| Checkpoint {
            work_id,
            step,
            state_json,
            updated_at: DateTime::parse_from_rfc3339(&updated_str)
                .map_or_else(|_| Utc::now(), |dt| dt.with_timezone(&Utc)),
        }))
    }

    /// Delete a checkpoint once work has completed or been cancelled.
    pub fn delete_checkpoint(&self, work_id: RecordId) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "DELETE FROM checkpoints WHERE work_id = ?1",
            params![work_id.to_string()],
        )?;
        Ok(())
    }

    /// Schedule a durable future trigger (foundation for Stage 6 UTO).
    pub fn schedule_trigger(
        &self,
        target_record_id: Option<RecordId>,
        kind: &str,
        trigger_at: DateTime<Utc>,
        payload_json: &str,
    ) -> Result<RecordId> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = RecordId::new();
        conn.execute(
            "INSERT INTO scheduled_triggers (id, target_record_id, kind, trigger_at, payload_json)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                id.to_string(),
                target_record_id.map(|r| r.to_string()),
                kind,
                trigger_at.to_rfc3339(),
                payload_json,
            ],
        )?;
        Ok(id)
    }

    /// Collect due triggers (`trigger_at <= now`) and enqueue them atomically.
    pub fn dispatch_due_triggers(&self, now: DateTime<Utc>) -> Result<usize> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();

        let mut stmt = tx.prepare(
            "SELECT id, kind, payload_json FROM scheduled_triggers
             WHERE dispatched = 0 AND cancelled = 0 AND trigger_at <= ?1
             ORDER BY trigger_at ASC
             LIMIT 500",
        )?;
        let rows: Vec<(String, String, String)> = stmt
            .query_map(params![now_str], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut dispatched = 0usize;
        for (trig_id, kind, payload_json) in rows {
            let idem = format!("trigger:{trig_id}");
            let event_id = RecordId::new();
            tx.execute(
                "INSERT OR IGNORE INTO event_queue
                 (id, kind, priority, idempotency_key, payload_json, status, available_at, created_at, attempts)
                 VALUES (?1, ?2, ?3, ?4, ?5, 'pending', ?6, ?6, 0)",
                params![
                    event_id.to_string(),
                    kind,
                    EventPriority::Normal as i32,
                    idem,
                    payload_json,
                    now_str,
                ],
            )?;
            tx.execute(
                "UPDATE scheduled_triggers SET dispatched = 1 WHERE id = ?1",
                params![trig_id],
            )?;
            dispatched += 1;
        }
        tx.commit()?;
        Ok(dispatched)
    }

    /// Perform crash/restart recovery: requeue any `in_flight` events left from an unclean exit.
    pub fn recover_unclean_state(&self) -> Result<RecoverySummary> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let prev_str: Option<String> = tx
            .query_row(
                "SELECT value FROM supervisor_meta WHERE key = 'lifecycle_state'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let previous_state = prev_str.and_then(|s| LifecycleState::from_db_str(&s));

        let requeued_in_flight = tx.execute(
            "UPDATE event_queue SET status = 'pending' WHERE status = 'in_flight'",
            [],
        )?;

        let checkpoints_restored: usize =
            tx.query_row("SELECT COUNT(*) FROM checkpoints", [], |r| r.get(0))?;

        tx.commit()?;
        Ok(RecoverySummary {
            previous_state,
            requeued_in_flight,
            checkpoints_restored,
        })
    }

    /// Count events by status (useful for diagnostics and tests).
    pub fn count_events(&self, status: EventStatus) -> Result<usize> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count: usize = conn.query_row(
            "SELECT COUNT(*) FROM event_queue WHERE status = ?1",
            params![status.as_str()],
            |r| r.get(0),
        )?;
        Ok(count)
    }

    /// Run `SQLite` `PRAGMA quick_check` to verify database integrity.
    pub fn integrity_check(&self) -> Result<bool> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let res: String = conn.query_row("PRAGMA quick_check", [], |r| r.get(0))?;
        Ok(res == "ok")
    }
}
