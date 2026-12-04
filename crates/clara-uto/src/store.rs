//! Authoritative `SQLite` WAL Temporal Store, Conflict Resolver, Reminder Engine,
//! and Audit History for the Unified Temporal Orchestrator (Stage 6).

use std::collections::{HashSet, VecDeque};
use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Duration, NaiveDate, NaiveTime, Timelike, Utc};
use clara_core::temporal::{
    Actor, AuditEvent, CalendarEvent, Dependency, ExecutionRecord, Ownership, Project, RecordId,
    RecordMeta, RecordStatus, Reminder, Revision, RoutineDefinition, RoutineOccurrence, Task,
};
use clara_core::ClaraError;
use rusqlite::{backup, params, Connection, OptionalExtension, TransactionBehavior};
use uuid::Uuid;

use crate::error::{Result, UtoError};
use crate::recurrence::{expand_occurrences, RecurrencePattern};

type TaskRow = (
    String,
    String,
    Option<String>,
    u8,
    Option<String>,
    Option<u32>,
    String,
    Option<String>,
);

/// Quiet-hours configuration for reminder/notification throttling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuietHours {
    pub start_hour_utc: u32,
    pub end_hour_utc: u32,
}

impl QuietHours {
    /// Check if `at` falls inside quiet hours (supports cross-midnight windows like 22..07).
    #[must_use]
    pub fn is_quiet(&self, at: DateTime<Utc>) -> bool {
        let h = at.hour();
        if self.start_hour_utc <= self.end_hour_utc {
            h >= self.start_hour_utc && h < self.end_hour_utc
        } else {
            h >= self.start_hour_utc || h < self.end_hour_utc
        }
    }
}

/// Authoritative transactional `SQLite` store for TODOs, Calendar Events, and Daily Routines.
pub struct TemporalStore {
    conn: Mutex<Connection>,
}

impl TemporalStore {
    /// Open or create a durable `TemporalStore` at `db_path`.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let conn = Connection::open(db_path)?;
        Self::init(conn)
    }

    /// Open an in-memory `TemporalStore` (for isolated tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    #[allow(clippy::too_many_lines)]
    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS uto_projects (
                id TEXT PRIMARY KEY,
                meta_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                title TEXT NOT NULL,
                goal TEXT NOT NULL,
                termination_condition TEXT
            );

            CREATE TABLE IF NOT EXISTS uto_tasks (
                id TEXT PRIMARY KEY,
                meta_json TEXT NOT NULL,
                status TEXT NOT NULL,
                revision INTEGER NOT NULL,
                ownership TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                priority INTEGER NOT NULL,
                due_at TEXT,
                estimated_minutes INTEGER,
                tags_json TEXT NOT NULL,
                linked_event_id TEXT,
                project_id TEXT REFERENCES uto_projects(id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_uto_tasks_status ON uto_tasks(status);
            CREATE INDEX IF NOT EXISTS idx_uto_tasks_project_id ON uto_tasks(project_id);

            CREATE TABLE IF NOT EXISTS uto_calendar_events (
                id TEXT PRIMARY KEY,
                meta_json TEXT NOT NULL,
                status TEXT NOT NULL,
                revision INTEGER NOT NULL,
                ownership TEXT NOT NULL,
                title TEXT NOT NULL,
                starts_at TEXT NOT NULL,
                ends_at TEXT NOT NULL,
                all_day INTEGER NOT NULL,
                timezone TEXT NOT NULL,
                location TEXT,
                recurrence_rule TEXT,
                linked_task_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_uto_events_range ON uto_calendar_events(starts_at, ends_at);

            CREATE TABLE IF NOT EXISTS uto_routines (
                id TEXT PRIMARY KEY,
                meta_json TEXT NOT NULL,
                title TEXT NOT NULL,
                pattern_json TEXT NOT NULL,
                timezone TEXT NOT NULL,
                flexible INTEGER NOT NULL,
                min_duration_minutes INTEGER NOT NULL,
                max_duration_minutes INTEGER NOT NULL,
                linked_task_id TEXT
            );

            CREATE TABLE IF NOT EXISTS uto_routine_occurrences (
                id TEXT PRIMARY KEY,
                meta_json TEXT NOT NULL,
                routine_id TEXT NOT NULL REFERENCES uto_routines(id) ON DELETE CASCADE,
                scheduled_start TEXT NOT NULL,
                scheduled_end TEXT NOT NULL,
                skipped INTEGER NOT NULL DEFAULT 0,
                UNIQUE(routine_id, scheduled_start)
            );

            CREATE TABLE IF NOT EXISTS uto_dependencies (
                id TEXT PRIMARY KEY,
                predecessor_id TEXT NOT NULL REFERENCES uto_tasks(id) ON DELETE CASCADE,
                successor_id TEXT NOT NULL REFERENCES uto_tasks(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                UNIQUE(predecessor_id, successor_id)
            );

            CREATE TABLE IF NOT EXISTS uto_reminders (
                id TEXT PRIMARY KEY,
                target_id TEXT NOT NULL,
                trigger_at TEXT NOT NULL,
                delivered INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_uto_reminders_due ON uto_reminders(delivered, trigger_at);

            CREATE TABLE IF NOT EXISTS uto_execution_records (
                id TEXT PRIMARY KEY,
                target_id TEXT NOT NULL,
                actor_json TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                checkpoint_note TEXT
            );

            CREATE TABLE IF NOT EXISTS uto_audit_events (
                id TEXT PRIMARY KEY,
                target_record_id TEXT NOT NULL,
                actor_json TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                before_json TEXT,
                after_json TEXT,
                reason TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_uto_audit_target ON uto_audit_events(target_record_id);",
        )?;

        let has_project_status: bool = conn
            .prepare("PRAGMA table_info(uto_projects)")?
            .query_map([], |r| r.get::<_, String>(1))?
            .collect::<std::result::Result<Vec<_>, _>>()?
            .iter()
            .any(|col| col == "status");
        if !has_project_status {
            conn.execute(
                "ALTER TABLE uto_projects ADD COLUMN status TEXT NOT NULL DEFAULT 'pending'",
                [],
            )?;
        }

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Create a durable project.
    pub fn create_project(&self, project: &Project) -> Result<()> {
        if project.title.trim().is_empty() {
            return Err(UtoError::Validation("project title cannot be empty".into()));
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO uto_projects (id, meta_json, status, title, goal, termination_condition)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                project.meta.id.to_string(),
                serde_json::to_string(&project.meta)?,
                status_str(project.meta.status),
                project.title,
                project.goal,
                project.termination_condition,
            ],
        )?;
        record_audit(
            &tx,
            project.meta.id,
            &project.meta.created_by,
            project.meta.created_at,
            "create_project",
            None,
            Some(&serde_json::to_string(project)?),
            None,
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Create a TODO / Task.
    pub fn create_task(&self, task: &Task) -> Result<()> {
        task.validate()?;
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO uto_tasks (
                id, meta_json, status, revision, ownership, title, description,
                priority, due_at, estimated_minutes, tags_json, linked_event_id, project_id
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                task.meta.id.to_string(),
                serde_json::to_string(&task.meta)?,
                status_str(task.meta.status),
                task.meta.revision.0,
                task.meta.ownership.to_string(),
                task.title,
                task.description,
                task.priority,
                task.due_at.map(|d| d.to_rfc3339()),
                task.estimated_minutes,
                serde_json::to_string(&task.tags)?,
                task.linked_event_id.map(|id| id.to_string()),
                task.meta.project_id.map(|id| id.to_string()),
            ],
        )?;
        record_audit(
            &tx,
            task.meta.id,
            &task.meta.created_by,
            task.meta.created_at,
            "create_task",
            None,
            Some(&serde_json::to_string(task)?),
            None,
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Fetch a task by ID.
    pub fn get_task(&self, id: RecordId) -> Result<Option<Task>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::get_task_conn(&conn, id)
    }

    fn get_task_conn(conn: &Connection, id: RecordId) -> Result<Option<Task>> {
        let row: Option<TaskRow> = conn
            .query_row(
                "SELECT meta_json, title, description, priority, due_at, estimated_minutes, tags_json, linked_event_id
                 FROM uto_tasks WHERE id = ?1",
                params![id.to_string()],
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

        row.map(Self::task_from_row).transpose()
    }

    fn task_from_row(row: TaskRow) -> Result<Task> {
        let (meta_json, title, description, priority, due_s, est, tags_json, linked_s) = row;
        let meta: RecordMeta = serde_json::from_str(&meta_json)?;
        let tags: Vec<String> = serde_json::from_str(&tags_json)?;
        let due_at = due_s.as_deref().and_then(|s| {
            DateTime::parse_from_rfc3339(s)
                .ok()
                .map(|d| d.with_timezone(&Utc))
        });
        let linked_event_id = linked_s
            .as_deref()
            .and_then(|s| Uuid::parse_str(s).ok().map(RecordId));

        Ok(Task {
            meta,
            title,
            description,
            priority,
            due_at,
            estimated_minutes: est,
            tags,
            linked_event_id,
        })
    }

    /// List persisted tasks from `uto_tasks`, ordered by `updated_at DESC` up to `limit`.
    pub fn list_tasks(&self, limit: usize) -> Result<Vec<Task>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT meta_json, title, description, priority, due_at, estimated_minutes, tags_json, linked_event_id
             FROM uto_tasks
             ORDER BY json_extract(meta_json, '$.updated_at') DESC
             LIMIT ?1",
        )?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let rows = stmt.query_map(params![limit_i64], |r| {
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
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(Self::task_from_row(row?)?);
        }
        Ok(out)
    }

    /// Update a task enforcing optimistic concurrency (`expected_rev`) and `Ownership` policy.
    pub fn update_task(
        &self,
        id: RecordId,
        expected_rev: Revision,
        actor: &Actor,
        new_title: Option<String>,
        new_status: Option<RecordStatus>,
        reason: Option<&str>,
    ) -> Result<Task> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut task =
            Self::get_task_conn(&tx, id)?.ok_or_else(|| UtoError::NotFound(id.to_string()))?;
        task.meta.check_mutation(actor, expected_rev)?;

        let before_json = serde_json::to_string(&task)?;
        if let Some(t) = new_title {
            task.title = t;
        }
        if let Some(s) = new_status {
            task.meta.status = s;
        }
        task.validate()?;
        task.meta.revision = task.meta.revision.next();
        task.meta.updated_at = Utc::now();
        task.meta.last_edited_by = actor.clone();
        let after_json = serde_json::to_string(&task)?;

        let changed = tx.execute(
            "UPDATE uto_tasks
             SET meta_json = ?1, status = ?2, revision = ?3, title = ?4
             WHERE id = ?5 AND revision = ?6",
            params![
                serde_json::to_string(&task.meta)?,
                status_str(task.meta.status),
                task.meta.revision.0,
                task.title,
                id.to_string(),
                expected_rev.0,
            ],
        )?;
        if changed == 0 {
            return Err(UtoError::Validation("concurrent revision conflict".into()));
        }
        record_audit(
            &tx,
            id,
            actor,
            task.meta.updated_at,
            "update_task",
            Some(&before_json),
            Some(&after_json),
            reason,
        )?;
        tx.commit()?;
        Ok(task)
    }

    /// Soft-delete a task (recoverable).
    pub fn soft_delete_task(
        &self,
        id: RecordId,
        expected_rev: Revision,
        actor: &Actor,
    ) -> Result<Task> {
        self.update_task(
            id,
            expected_rev,
            actor,
            None,
            Some(RecordStatus::Deleted),
            Some("soft_delete"),
        )
    }

    /// Restore a soft-deleted task back to `Pending`.
    pub fn restore_task(
        &self,
        id: RecordId,
        expected_rev: Revision,
        actor: &Actor,
    ) -> Result<Task> {
        self.update_task(
            id,
            expected_rev,
            actor,
            None,
            Some(RecordStatus::Pending),
            Some("restore"),
        )
    }

    /// Add a task dependency `predecessor -> successor`, rejecting cycles via BFS/DFS.
    pub fn add_dependency(&self, dep: &Dependency) -> Result<()> {
        if dep.predecessor_id == dep.successor_id {
            return Err(UtoError::DependencyCycle {
                predecessor: dep.predecessor_id.to_string(),
                successor: dep.successor_id.to_string(),
            });
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        // Check if `predecessor_id` is reachable from `successor_id`.
        if has_path(&tx, dep.successor_id, dep.predecessor_id)? {
            return Err(UtoError::DependencyCycle {
                predecessor: dep.predecessor_id.to_string(),
                successor: dep.successor_id.to_string(),
            });
        }
        tx.execute(
            "INSERT INTO uto_dependencies (id, predecessor_id, successor_id, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![
                dep.id.to_string(),
                dep.predecessor_id.to_string(),
                dep.successor_id.to_string(),
                dep.created_at.to_rfc3339(),
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Create a calendar event.
    pub fn create_event(&self, event: &CalendarEvent) -> Result<()> {
        event.validate()?;
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        insert_event_tx(&tx, event)?;
        record_audit(
            &tx,
            event.meta.id,
            &event.meta.created_by,
            event.meta.created_at,
            "create_event",
            None,
            Some(&serde_json::to_string(event)?),
            None,
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Link, do not duplicate: reserve a calendar slot for an existing `Task` atomically.
    pub fn reserve_task_on_calendar(
        &self,
        task_id: RecordId,
        expected_task_rev: Revision,
        actor: &Actor,
        starts_at: DateTime<Utc>,
        ends_at: DateTime<Utc>,
        timezone: &str,
    ) -> Result<CalendarEvent> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut task = Self::get_task_conn(&tx, task_id)?
            .ok_or_else(|| UtoError::NotFound(task_id.to_string()))?;
        task.meta.check_mutation(actor, expected_task_rev)?;

        let mut ev_meta = RecordMeta::new(task.meta.ownership, actor.clone(), Utc::now());
        ev_meta.project_id = task.meta.project_id;
        let event = CalendarEvent {
            meta: ev_meta,
            title: task.title.clone(),
            starts_at,
            ends_at,
            all_day: false,
            timezone: timezone.to_string(),
            location: None,
            recurrence_rule: None,
            linked_task_id: Some(task_id),
        };
        event.validate()?;

        task.linked_event_id = Some(event.meta.id);
        task.meta.revision = task.meta.revision.next();
        task.meta.updated_at = Utc::now();
        task.meta.last_edited_by = actor.clone();

        insert_event_tx(&tx, &event)?;
        let changed = tx.execute(
            "UPDATE uto_tasks SET linked_event_id = ?1, meta_json = ?2, revision = ?3 WHERE id = ?4 AND revision = ?5",
            params![
                event.meta.id.to_string(),
                serde_json::to_string(&task.meta)?,
                task.meta.revision.0,
                task_id.to_string(),
                expected_task_rev.0,
            ],
        )?;
        if changed == 0 {
            return Err(UtoError::Validation("concurrent revision conflict".into()));
        }
        record_audit(
            &tx,
            task_id,
            actor,
            task.meta.updated_at,
            "link_calendar_reservation",
            None,
            Some(&event.meta.id.to_string()),
            Some("link, do not duplicate"),
        )?;
        tx.commit()?;
        Ok(event)
    }

    /// Query active calendar events overlapping `[from, to]`.
    pub fn query_events_in_range(
        &self,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    ) -> Result<Vec<CalendarEvent>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::query_events_in_range_conn(&conn, from, to)
    }

    fn query_events_in_range_conn(
        conn: &Connection,
        from: DateTime<Utc>,
        to: DateTime<Utc>,
    ) -> Result<Vec<CalendarEvent>> {
        let mut stmt = conn.prepare(
            "SELECT meta_json, title, starts_at, ends_at, all_day, timezone, location, recurrence_rule, linked_task_id
             FROM uto_calendar_events
             WHERE status != 'deleted' AND status != 'cancelled'
               AND ends_at > ?1 AND starts_at < ?2
             ORDER BY starts_at ASC
             LIMIT 10000",
        )?;
        let rows = stmt.query_map(params![from.to_rfc3339(), to.to_rfc3339()], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i32>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, Option<String>>(7)?,
                r.get::<_, Option<String>>(8)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (meta_j, title, s_str, e_str, all_day_i, tz, loc, rrule, linked_s) = row?;
            let meta: RecordMeta = serde_json::from_str(&meta_j)?;
            let starts_at =
                DateTime::parse_from_rfc3339(&s_str).map_or(from, |d| d.with_timezone(&Utc));
            let ends_at =
                DateTime::parse_from_rfc3339(&e_str).map_or(to, |d| d.with_timezone(&Utc));
            let linked_task_id = linked_s
                .as_deref()
                .and_then(|s| Uuid::parse_str(s).ok().map(RecordId));
            out.push(CalendarEvent {
                meta,
                title,
                starts_at,
                ends_at,
                all_day: all_day_i != 0,
                timezone: tz,
                location: loc,
                recurrence_rule: rrule,
                linked_task_id,
            });
        }
        Ok(out)
    }

    /// Resolve scheduling conflicts for a Clara-owned flexible event without ever moving
    /// `ProtectedUser` appointments: shifts `[starts_at, ends_at]` to the next open slot.
    pub fn schedule_clara_event_avoiding_protected(
        &self,
        mut event: CalendarEvent,
    ) -> Result<CalendarEvent> {
        const MAX_RESCHEDULE_ATTEMPTS: usize = 10_000;

        if event.meta.ownership == Ownership::ProtectedUser {
            return Err(UtoError::ProtectedConflict(event.meta.id.to_string()));
        }
        event.validate()?;
        let dur = event.ends_at - event.starts_at;
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let next_search_end =
            |from: DateTime<Utc>, min_end: DateTime<Utc>| -> Result<DateTime<Utc>> {
                from.checked_add_signed(Duration::days(2))
                    .map(|end| end.max(min_end))
                    .ok_or_else(|| {
                        UtoError::Validation(
                            "search window timestamp overflow while rescheduling".into(),
                        )
                    })
            };

        let mut search_from = event.starts_at;
        let mut search_end = next_search_end(search_from, event.ends_at)?;
        let mut attempts = 0usize;
        loop {
            if attempts >= MAX_RESCHEDULE_ATTEMPTS {
                return Err(UtoError::Validation(format!(
                    "exceeded maximum reschedule attempts ({MAX_RESCHEDULE_ATTEMPTS})"
                )));
            }
            attempts += 1;

            let existing = Self::query_events_in_range_conn(&tx, search_from, search_end)?;
            let mut shifted = false;
            for blocker in existing {
                if blocker.meta.ownership == Ownership::ProtectedUser
                    && event.starts_at < blocker.ends_at
                    && event.ends_at > blocker.starts_at
                {
                    event.starts_at = blocker.ends_at;
                    event.ends_at = event.starts_at.checked_add_signed(dur).ok_or_else(|| {
                        UtoError::Validation("event timestamp overflow while rescheduling".into())
                    })?;
                    shifted = true;
                }
            }
            if !shifted || event.ends_at <= search_end {
                break;
            }
            search_from = event.starts_at;
            search_end = next_search_end(search_from, event.ends_at)?;
        }

        insert_event_tx(&tx, &event)?;
        record_audit(
            &tx,
            event.meta.id,
            &event.meta.created_by,
            event.meta.created_at,
            "create_event",
            None,
            Some(&serde_json::to_string(&event)?),
            None,
        )?;
        tx.commit()?;
        Ok(event)
    }

    /// Soft-delete a calendar event (enforcing ownership policy and audit trail).
    pub fn delete_event(&self, event_id: RecordId, actor: &Actor) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let meta_json: Option<String> = tx
            .query_row(
                "SELECT meta_json FROM uto_calendar_events WHERE id = ?1",
                params![event_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(mj) = meta_json else {
            return Err(UtoError::NotFound(event_id.to_string()));
        };
        let mut meta: RecordMeta = serde_json::from_str(&mj)?;
        meta.check_mutation(actor, meta.revision)?;
        meta.status = RecordStatus::Deleted;
        meta.revision = meta.revision.next();
        meta.updated_at = Utc::now();
        meta.last_edited_by = actor.clone();

        tx.execute(
            "UPDATE uto_calendar_events SET status = 'deleted', meta_json = ?1, revision = ?2 WHERE id = ?3",
            params![serde_json::to_string(&meta)?, meta.revision.0, event_id.to_string()],
        )?;
        record_audit(
            &tx,
            event_id,
            actor,
            meta.updated_at,
            "delete_event",
            None,
            None,
            Some("user/clara delete"),
        )?;
        tx.commit()?;
        Ok(())
    }

    /// List all non-deleted routines.
    pub fn list_routines(&self) -> Result<Vec<RoutineDefinition>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT meta_json, pattern_json, title, timezone, flexible, min_duration_minutes, max_duration_minutes, linked_task_id
             FROM uto_routines
             LIMIT 500",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i32>(4)?,
                r.get::<_, u32>(5)?,
                r.get::<_, u32>(6)?,
                r.get::<_, Option<String>>(7)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (meta_j, pat_j, title, tz, flex_i, min_m, max_m, linked_s) = row?;
            let meta: RecordMeta = serde_json::from_str(&meta_j)?;
            if meta.status == RecordStatus::Deleted {
                continue;
            }
            let pattern: RecurrencePattern = serde_json::from_str(&pat_j)?;
            out.push(RoutineDefinition {
                meta,
                title,
                pattern: format_recurrence_pattern(&pattern),
                timezone: tz,
                flexible: flex_i != 0,
                min_duration_minutes: min_m,
                max_duration_minutes: max_m,
                linked_task_id: linked_s
                    .as_deref()
                    .and_then(|s| Uuid::parse_str(s).ok().map(RecordId)),
            });
        }
        Ok(out)
    }

    /// Delete a routine definition (cascades its occurrences).
    pub fn delete_routine(&self, routine_id: RecordId, actor: &Actor) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let meta_j: Option<String> = tx
            .query_row(
                "SELECT meta_json FROM uto_routines WHERE id = ?1",
                params![routine_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(mj) = meta_j else {
            return Err(UtoError::NotFound(routine_id.to_string()));
        };
        let meta: RecordMeta = serde_json::from_str(&mj)?;
        meta.check_mutation(actor, meta.revision)?;
        tx.execute(
            "DELETE FROM uto_routines WHERE id = ?1",
            params![routine_id.to_string()],
        )?;
        record_audit(
            &tx,
            routine_id,
            actor,
            Utc::now(),
            "delete_routine",
            None,
            None,
            Some("routine deleted"),
        )?;
        tx.commit()?;
        Ok(())
    }

    /// List all projects in `uto_projects`.
    pub fn list_projects(&self) -> Result<Vec<Project>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT meta_json, title, goal, termination_condition FROM uto_projects LIMIT 500",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (meta_j, title, goal, term) = row?;
            let meta: RecordMeta = serde_json::from_str(&meta_j)?;
            out.push(Project {
                meta,
                title,
                goal,
                termination_condition: term,
            });
        }
        Ok(out)
    }

    /// Delete a project from `uto_projects`.
    pub fn delete_project(&self, project_id: RecordId, actor: &Actor) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let meta_j: Option<String> = tx
            .query_row(
                "SELECT meta_json FROM uto_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(mj) = meta_j else {
            return Err(UtoError::NotFound(project_id.to_string()));
        };
        let meta: RecordMeta = serde_json::from_str(&mj)?;
        meta.check_mutation(actor, meta.revision)?;
        tx.execute(
            "DELETE FROM uto_projects WHERE id = ?1",
            params![project_id.to_string()],
        )?;
        record_audit(
            &tx,
            project_id,
            actor,
            Utc::now(),
            "delete_project",
            None,
            None,
            Some("project deleted"),
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Stop a project without deleting it: marks the project and its active tasks `Cancelled`.
    pub fn stop_project(
        &self,
        project_id: RecordId,
        actor: &Actor,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let meta_j: Option<String> = tx
            .query_row(
                "SELECT meta_json FROM uto_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(mj) = meta_j else {
            return Err(UtoError::NotFound(project_id.to_string()));
        };
        let mut meta: RecordMeta = serde_json::from_str(&mj)?;
        meta.check_mutation(actor, meta.revision)?;
        if matches!(meta.status, RecordStatus::Cancelled | RecordStatus::Deleted) {
            return Ok(());
        }

        meta.status = RecordStatus::Cancelled;
        meta.revision = meta.revision.next();
        meta.updated_at = now;
        meta.last_edited_by = actor.clone();
        let after_meta_json = serde_json::to_string(&meta)?;

        tx.execute(
            "UPDATE uto_projects SET meta_json = ?1, status = ?2 WHERE id = ?3",
            params![
                after_meta_json,
                status_str(meta.status),
                project_id.to_string()
            ],
        )?;

        let task_rows: Vec<(String, String)> = {
            let mut task_stmt = tx.prepare(
                "SELECT id, meta_json FROM uto_tasks
                 WHERE project_id = ?1 AND status IN ('pending', 'in_progress', 'suspended')",
            )?;
            let rows = task_stmt
                .query_map(params![project_id.to_string()], |r| {
                    Ok((r.get(0)?, r.get(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            rows
        };

        for (task_id_str, task_meta_json) in task_rows {
            let mut task_meta: RecordMeta = serde_json::from_str(&task_meta_json)?;
            if task_meta.check_mutation(actor, task_meta.revision).is_err() {
                continue;
            }
            task_meta.status = RecordStatus::Cancelled;
            task_meta.revision = task_meta.revision.next();
            task_meta.updated_at = now;
            task_meta.last_edited_by = actor.clone();
            tx.execute(
                "UPDATE uto_tasks SET meta_json = ?1, status = ?2, revision = ?3 WHERE id = ?4",
                params![
                    serde_json::to_string(&task_meta)?,
                    status_str(RecordStatus::Cancelled),
                    task_meta.revision.0,
                    task_id_str,
                ],
            )?;
        }

        record_audit(
            &tx,
            project_id,
            actor,
            now,
            "stop_project",
            Some(&mj),
            Some(&after_meta_json),
            None,
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Resume a stopped (`Cancelled` or `Suspended`) project back to `InProgress`.
    pub fn resume_project(
        &self,
        project_id: RecordId,
        actor: &Actor,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let meta_j: Option<String> = tx
            .query_row(
                "SELECT meta_json FROM uto_projects WHERE id = ?1",
                params![project_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(mj) = meta_j else {
            return Err(UtoError::NotFound(project_id.to_string()));
        };
        let mut meta: RecordMeta = serde_json::from_str(&mj)?;
        meta.check_mutation(actor, meta.revision)?;
        if meta.status == RecordStatus::InProgress {
            return Ok(());
        }
        if !matches!(
            meta.status,
            RecordStatus::Cancelled | RecordStatus::Suspended
        ) {
            return Err(UtoError::Validation(format!(
                "cannot resume project in status {:?}",
                meta.status
            )));
        }

        meta.status = RecordStatus::InProgress;
        meta.revision = meta.revision.next();
        meta.updated_at = now;
        meta.last_edited_by = actor.clone();
        let after_meta_json = serde_json::to_string(&meta)?;

        tx.execute(
            "UPDATE uto_projects SET meta_json = ?1, status = ?2 WHERE id = ?3",
            params![
                after_meta_json,
                status_str(meta.status),
                project_id.to_string()
            ],
        )?;

        record_audit(
            &tx,
            project_id,
            actor,
            now,
            "resume_project",
            Some(&mj),
            Some(&after_meta_json),
            None,
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Create a Daily Routine definition.
    pub fn create_routine(
        &self,
        routine: &RoutineDefinition,
        pattern: &RecurrencePattern,
    ) -> Result<()> {
        if routine.title.trim().is_empty() {
            return Err(UtoError::Validation("routine title cannot be empty".into()));
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO uto_routines (
                id, meta_json, title, pattern_json, timezone, flexible,
                min_duration_minutes, max_duration_minutes, linked_task_id
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                routine.meta.id.to_string(),
                serde_json::to_string(&routine.meta)?,
                routine.title,
                serde_json::to_string(pattern)?,
                routine.timezone,
                i32::from(routine.flexible),
                routine.min_duration_minutes,
                routine.max_duration_minutes,
                routine.linked_task_id.map(|id| id.to_string()),
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Idempotently materialize occurrences for a routine in `[from_utc, to_utc]`.
    pub fn materialize_routine_occurrences(
        &self,
        routine_id: RecordId,
        local_time: NaiveTime,
        from_utc: DateTime<Utc>,
        to_utc: DateTime<Utc>,
        exceptions: &HashSet<NaiveDate>,
    ) -> Result<Vec<RoutineOccurrence>> {
        let (meta_j, pat_j, tz, dur_min): (String, String, String, u32) = {
            let conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            conn.query_row(
                "SELECT meta_json, pattern_json, timezone, min_duration_minutes
                 FROM uto_routines WHERE id = ?1",
                params![routine_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?
            .ok_or_else(|| UtoError::NotFound(routine_id.to_string()))?
        };
        let routine_meta: RecordMeta = serde_json::from_str(&meta_j)?;
        let pattern: RecurrencePattern = serde_json::from_str(&pat_j)?;
        let windows = expand_occurrences(
            &pattern, &tz, local_time, dur_min, from_utc, to_utc, exceptions,
        )?;

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let rid_str = routine_id.to_string();
        let mut created = Vec::new();
        {
            let mut ins_stmt = tx.prepare_cached(
                "INSERT OR IGNORE INTO uto_routine_occurrences
                 (id, meta_json, routine_id, scheduled_start, scheduled_end, skipped)
                 VALUES (?1, ?2, ?3, ?4, ?5, 0)",
            )?;
            for (start, end) in windows {
                let occ_meta = RecordMeta::new(routine_meta.ownership, Actor::System, Utc::now());
                let occ = RoutineOccurrence {
                    meta: occ_meta,
                    routine_id,
                    scheduled_start: start,
                    scheduled_end: end,
                    skipped: false,
                };
                let inserted = ins_stmt.execute(params![
                    occ.meta.id.to_string(),
                    serde_json::to_string(&occ.meta)?,
                    &rid_str,
                    start.to_rfc3339(),
                    end.to_rfc3339(),
                ])?;
                if inserted > 0 {
                    created.push(occ);
                }
            }
        }
        tx.commit()?;
        Ok(created)
    }

    /// Create a reminder.
    pub fn create_reminder(&self, rem: &Reminder) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO uto_reminders (id, target_id, trigger_at, delivered) VALUES (?1, ?2, ?3, ?4)",
            params![
                rem.id.to_string(),
                rem.target_id.to_string(),
                rem.trigger_at.to_rfc3339(),
                i32::from(rem.delivered),
            ],
        )?;
        Ok(())
    }

    /// Deliver due reminders at `now`, respecting `quiet_hours` (returns empty during quiet hours).
    pub fn poll_due_reminders(
        &self,
        now: DateTime<Utc>,
        quiet_hours: QuietHours,
    ) -> Result<Vec<Reminder>> {
        if quiet_hours.is_quiet(now) {
            return Ok(Vec::new());
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut stmt = tx.prepare(
            "SELECT id, target_id, trigger_at FROM uto_reminders
             WHERE delivered = 0 AND trigger_at <= ?1
             ORDER BY trigger_at ASC
             LIMIT 500",
        )?;
        let rows: Vec<(String, String, String)> = stmt
            .query_map(params![now.to_rfc3339()], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut out = Vec::with_capacity(rows.len());
        {
            let mut upd_stmt =
                tx.prepare_cached("UPDATE uto_reminders SET delivered = 1 WHERE id = ?1")?;
            for (id_s, target_s, trig_s) in rows {
                upd_stmt.execute(params![&id_s])?;
                out.push(Reminder {
                    id: RecordId(Uuid::parse_str(&id_s).unwrap_or_default()),
                    target_id: RecordId(Uuid::parse_str(&target_s).unwrap_or_default()),
                    trigger_at: DateTime::parse_from_rfc3339(&trig_s)
                        .map_or(now, |d| d.with_timezone(&Utc)),
                    delivered: true,
                });
            }
        }
        tx.commit()?;
        Ok(out)
    }

    /// Record execution start/checkpoint for interrupted task resumption.
    pub fn upsert_execution(&self, rec: &ExecutionRecord) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO uto_execution_records (id, target_id, actor_json, started_at, finished_at, checkpoint_note)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET
                finished_at = excluded.finished_at,
                checkpoint_note = excluded.checkpoint_note",
            params![
                rec.id.to_string(),
                rec.target_id.to_string(),
                serde_json::to_string(&rec.actor)?,
                rec.started_at.to_rfc3339(),
                rec.finished_at.map(|d| d.to_rfc3339()),
                rec.checkpoint_note,
            ],
        )?;
        Ok(())
    }

    /// Hot `SQLite` backup to `dest_path`.
    pub fn backup_to(&self, dest_path: &Path) -> Result<()> {
        let mut dst = Connection::open(dest_path)?;
        let src = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bk = backup::Backup::new(&src, &mut dst)?;
        bk.run_to_completion(100, std::time::Duration::from_millis(5), None)?;
        Ok(())
    }

    /// Run `PRAGMA quick_check`.
    pub fn integrity_check(&self) -> Result<bool> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let res: String = conn.query_row("PRAGMA quick_check", [], |r| r.get(0))?;
        Ok(res == "ok")
    }

    /// Fetch append-only audit history for `target_record_id`.
    pub fn audit_history(&self, target_record_id: RecordId) -> Result<Vec<AuditEvent>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT id, target_record_id, actor_json, timestamp, action, before_json, after_json, reason
             FROM uto_audit_events WHERE target_record_id = ?1 ORDER BY timestamp ASC LIMIT 1000",
        )?;
        let rows = stmt.query_map(params![target_record_id.to_string()], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Option<String>>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, Option<String>>(7)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (id_s, tgt_s, act_j, ts_s, action, before_json, after_json, reason) = row?;
            out.push(AuditEvent {
                id: RecordId(Uuid::parse_str(&id_s).unwrap_or_default()),
                target_record_id: RecordId(Uuid::parse_str(&tgt_s).unwrap_or_default()),
                actor: serde_json::from_str(&act_j).unwrap_or(Actor::System),
                timestamp: DateTime::parse_from_rfc3339(&ts_s)
                    .map_or_else(|_| Utc::now(), |d| d.with_timezone(&Utc)),
                action,
                before_json,
                after_json,
                reason,
            });
        }
        Ok(out)
    }
}

fn insert_event_tx(tx: &rusqlite::Transaction<'_>, event: &CalendarEvent) -> Result<()> {
    tx.execute(
        "INSERT INTO uto_calendar_events (
            id, meta_json, status, revision, ownership, title, starts_at, ends_at,
            all_day, timezone, location, recurrence_rule, linked_task_id
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        params![
            event.meta.id.to_string(),
            serde_json::to_string(&event.meta)?,
            status_str(event.meta.status),
            event.meta.revision.0,
            event.meta.ownership.to_string(),
            event.title,
            event.starts_at.to_rfc3339(),
            event.ends_at.to_rfc3339(),
            i32::from(event.all_day),
            event.timezone,
            event.location,
            event.recurrence_rule,
            event.linked_task_id.map(|id| id.to_string()),
        ],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_audit(
    tx: &rusqlite::Transaction<'_>,
    target_record_id: RecordId,
    actor: &Actor,
    timestamp: DateTime<Utc>,
    action: &str,
    before_json: Option<&str>,
    after_json: Option<&str>,
    reason: Option<&str>,
) -> Result<()> {
    tx.execute(
        "INSERT INTO uto_audit_events (id, target_record_id, actor_json, timestamp, action, before_json, after_json, reason)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            RecordId::new().to_string(),
            target_record_id.to_string(),
            serde_json::to_string(actor)?,
            timestamp.to_rfc3339(),
            action,
            before_json,
            after_json,
            reason,
        ],
    )?;
    Ok(())
}

fn has_path(conn: &Connection, start: RecordId, target: RecordId) -> Result<bool> {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(start);
    let mut stmt =
        conn.prepare_cached("SELECT successor_id FROM uto_dependencies WHERE predecessor_id = ?1")?;
    while let Some(cur) = queue.pop_front() {
        if cur == target {
            return Ok(true);
        }
        if !visited.insert(cur) {
            continue;
        }
        let rows = stmt.query_map(params![cur.to_string()], |r| r.get::<_, String>(0))?;
        for s in rows {
            if let Ok(u) = Uuid::parse_str(&s?) {
                queue.push_back(RecordId(u));
            }
        }
    }
    Ok(false)
}

const fn status_str(status: RecordStatus) -> &'static str {
    match status {
        RecordStatus::Pending => "pending",
        RecordStatus::InProgress => "in_progress",
        RecordStatus::Suspended => "suspended",
        RecordStatus::Completed => "completed",
        RecordStatus::Cancelled => "cancelled",
        RecordStatus::Deleted => "deleted",
    }
}

fn format_recurrence_pattern(pattern: &RecurrencePattern) -> String {
    match pattern {
        RecurrencePattern::Daily => "daily".to_string(),
        RecurrencePattern::Weekdays => "weekdays".to_string(),
        RecurrencePattern::Weekends => "weekends".to_string(),
        RecurrencePattern::Weekly { days } => {
            if days.is_empty() {
                "weekly".to_string()
            } else {
                let day_list: Vec<String> = days.iter().map(ToString::to_string).collect();
                format!("weekly ({})", day_list.join(", "))
            }
        }
        RecurrencePattern::EveryNDays { interval, anchor } => {
            format!("every {interval} days (from {anchor})")
        }
        RecurrencePattern::YearlyLeapAware { month, day } => {
            format!("yearly ({month:02}-{day:02})")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use tempfile::TempDir;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn shared_api_links_task_calendar_routine_and_enforces_protected_appointments() {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("uto.sqlite3");
        let store = TemporalStore::open(&db).unwrap();
        let now = Utc.with_ymd_and_hms(2026, 11, 20, 14, 0, 0).unwrap();

        // 1. User creates a protected calendar appointment (15:00 - 16:00)
        let user_appt = CalendarEvent {
            meta: RecordMeta::new(Ownership::ProtectedUser, Actor::User, now),
            title: "Doctor Appointment".into(),
            starts_at: now + Duration::hours(1),
            ends_at: now + Duration::hours(2),
            all_day: false,
            timezone: "America/Chicago".into(),
            location: None,
            recurrence_rule: None,
            linked_task_id: None,
        };
        store.create_event(&user_appt).unwrap();

        // 2. Clara creates a task and reserves a calendar slot (Link, do not duplicate)
        let clara_task = Task {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Read Rust memory paper".into(),
            description: None,
            priority: 1,
            due_at: None,
            estimated_minutes: Some(45),
            tags: vec!["research".into()],
            linked_event_id: None,
        };
        store.create_task(&clara_task).unwrap();
        let reserved = store
            .reserve_task_on_calendar(
                clara_task.meta.id,
                Revision::INITIAL,
                &Actor::Clara,
                now + Duration::hours(3),
                now + Duration::hours(4),
                "America/Chicago",
            )
            .unwrap();
        assert_eq!(reserved.linked_task_id, Some(clara_task.meta.id));
        let reloaded_task = store.get_task(clara_task.meta.id).unwrap().unwrap();
        assert_eq!(reloaded_task.linked_event_id, Some(reserved.meta.id));

        // 3. Clara schedules a flexible event overlapping user's protected appointment -> auto-shifted!
        let conflicting = CalendarEvent {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Clara Study Block".into(),
            starts_at: now + Duration::minutes(90),
            ends_at: now + Duration::minutes(150),
            all_day: false,
            timezone: "America/Chicago".into(),
            location: None,
            recurrence_rule: None,
            linked_task_id: None,
        };
        let shifted = store
            .schedule_clara_event_avoiding_protected(conflicting)
            .unwrap();
        assert_eq!(shifted.starts_at, user_appt.ends_at);

        // 4. Optimistic concurrency + soft delete/restore + audit history
        assert!(store
            .update_task(
                clara_task.meta.id,
                Revision::INITIAL, // stale!
                &Actor::Clara,
                Some("Stale".into()),
                None,
                None
            )
            .is_err());
        let deleted = store
            .soft_delete_task(clara_task.meta.id, Revision(2), &Actor::Clara)
            .unwrap();
        assert_eq!(deleted.meta.status, RecordStatus::Deleted);
        let restored = store
            .restore_task(clara_task.meta.id, deleted.meta.revision, &Actor::User)
            .unwrap();
        assert_eq!(restored.meta.status, RecordStatus::Pending);
        assert!(store.audit_history(clara_task.meta.id).unwrap().len() >= 4);

        // 5. Dependency cycle rejection
        let t2 = Task {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Step 2".into(),
            description: None,
            priority: 1,
            due_at: None,
            estimated_minutes: None,
            tags: vec![],
            linked_event_id: None,
        };
        store.create_task(&t2).unwrap();
        store
            .add_dependency(&Dependency {
                id: RecordId::new(),
                predecessor_id: clara_task.meta.id,
                successor_id: t2.meta.id,
                created_at: now,
            })
            .unwrap();
        let cycle = store.add_dependency(&Dependency {
            id: RecordId::new(),
            predecessor_id: t2.meta.id,
            successor_id: clara_task.meta.id,
            created_at: now,
        });
        assert!(matches!(cycle, Err(UtoError::DependencyCycle { .. })));

        // 6. Daily routine idempotent materialization + quiet hours reminders + backup
        let routine = RoutineDefinition {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Morning Synthesis".into(),
            pattern: "daily".into(),
            timezone: "America/Chicago".into(),
            flexible: true,
            min_duration_minutes: 30,
            max_duration_minutes: 60,
            linked_task_id: Some(clara_task.meta.id),
        };
        store
            .create_routine(&routine, &RecurrencePattern::Daily)
            .unwrap();
        let occs1 = store
            .materialize_routine_occurrences(
                routine.meta.id,
                NaiveTime::from_hms_opt(9, 0, 0).unwrap(),
                now,
                now + Duration::days(3),
                &HashSet::new(),
            )
            .unwrap();
        let occs2 = store
            .materialize_routine_occurrences(
                routine.meta.id,
                NaiveTime::from_hms_opt(9, 0, 0).unwrap(),
                now,
                now + Duration::days(3),
                &HashSet::new(),
            )
            .unwrap();
        assert_eq!(occs1.len(), 3);
        assert_eq!(occs2.len(), 0); // idempotent!

        // Quiet hours check
        let qh = QuietHours {
            start_hour_utc: 22,
            end_hour_utc: 7,
        };
        store
            .create_reminder(&Reminder {
                id: RecordId::new(),
                target_id: clara_task.meta.id,
                trigger_at: now,
                delivered: false,
            })
            .unwrap();
        let quiet_now = Utc.with_ymd_and_hms(2026, 11, 20, 23, 0, 0).unwrap();
        assert!(store.poll_due_reminders(quiet_now, qh).unwrap().is_empty());
        let awake_now = Utc.with_ymd_and_hms(2026, 11, 21, 14, 0, 0).unwrap();
        assert_eq!(store.poll_due_reminders(awake_now, qh).unwrap().len(), 1);

        let bk = tmp.path().join("uto_backup.sqlite3");
        store.backup_to(&bk).unwrap();
        let restored_store = TemporalStore::open(&bk).unwrap();
        assert!(restored_store.integrity_check().unwrap());
    }

    #[test]
    fn list_routines_preserves_non_daily_patterns() {
        let store = TemporalStore::open_in_memory().unwrap();
        let now = Utc.with_ymd_and_hms(2026, 11, 20, 14, 0, 0).unwrap();

        let daily = RoutineDefinition {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Daily Review".into(),
            pattern: "daily".into(),
            timezone: "America/Chicago".into(),
            flexible: true,
            min_duration_minutes: 15,
            max_duration_minutes: 30,
            linked_task_id: None,
        };
        store
            .create_routine(&daily, &RecurrencePattern::Daily)
            .unwrap();

        let weekly = RoutineDefinition {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Weekly Sync".into(),
            pattern: "weekly".into(),
            timezone: "America/Chicago".into(),
            flexible: false,
            min_duration_minutes: 30,
            max_duration_minutes: 60,
            linked_task_id: None,
        };
        let weekly_pattern = RecurrencePattern::Weekly {
            days: vec![chrono::Weekday::Mon, chrono::Weekday::Wed],
        };
        store.create_routine(&weekly, &weekly_pattern).unwrap();

        let routines = store.list_routines().unwrap();
        assert_eq!(routines.len(), 2);

        let listed_daily = routines
            .iter()
            .find(|r| r.meta.id == daily.meta.id)
            .unwrap();
        assert_eq!(listed_daily.pattern, "daily");

        let listed_weekly = routines
            .iter()
            .find(|r| r.meta.id == weekly.meta.id)
            .unwrap();
        assert_ne!(listed_weekly.pattern, "daily");
        assert!(listed_weekly.pattern.contains("weekly"));
        assert!(listed_weekly.pattern.contains("Mon"));
        assert!(listed_weekly.pattern.contains("Wed"));
    }

    #[test]
    fn schedule_clara_event_returns_error_on_timestamp_overflow() {
        let store = TemporalStore::open_in_memory().unwrap();
        let now = Utc.with_ymd_and_hms(2026, 11, 20, 14, 0, 0).unwrap();

        // 1. Search window overflow near DateTime::<Utc>::MAX_UTC
        let near_max_event = CalendarEvent {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Near Max".into(),
            starts_at: DateTime::<Utc>::MAX_UTC - Duration::hours(2),
            ends_at: DateTime::<Utc>::MAX_UTC - Duration::hours(1),
            all_day: false,
            timezone: "UTC".into(),
            location: None,
            recurrence_rule: None,
            linked_task_id: None,
        };
        let err = store
            .schedule_clara_event_avoiding_protected(near_max_event)
            .unwrap_err();
        assert!(matches!(err, UtoError::Validation(_)));

        // 2. Rescheduled event end timestamp overflow when pushed past a blocker near MAX_UTC
        let blocker = CalendarEvent {
            meta: RecordMeta::new(Ownership::ProtectedUser, Actor::User, now),
            title: "Protected Near Max".into(),
            starts_at: DateTime::<Utc>::MAX_UTC - Duration::days(4),
            ends_at: DateTime::<Utc>::MAX_UTC - Duration::days(1),
            all_day: false,
            timezone: "UTC".into(),
            location: None,
            recurrence_rule: None,
            linked_task_id: None,
        };
        store.create_event(&blocker).unwrap();

        let pushed_event = CalendarEvent {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Pushed Past Max".into(),
            starts_at: DateTime::<Utc>::MAX_UTC - Duration::days(5),
            ends_at: DateTime::<Utc>::MAX_UTC - Duration::days(3),
            all_day: false,
            timezone: "UTC".into(),
            location: None,
            recurrence_rule: None,
            linked_task_id: None,
        };
        let err = store
            .schedule_clara_event_avoiding_protected(pushed_event)
            .unwrap_err();
        assert!(matches!(err, UtoError::Validation(_)));
    }

    #[test]
    fn stop_project_preserves_project_and_tasks_and_resume_restores_in_progress() {
        let store = TemporalStore::open_in_memory().unwrap();
        let t0 = Utc.with_ymd_and_hms(2026, 11, 20, 14, 0, 0).unwrap();
        let t1 = t0 + Duration::minutes(10);
        let t2 = t0 + Duration::minutes(20);

        let mut project_meta = RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, t0);
        project_meta.status = RecordStatus::InProgress;
        let project = Project {
            meta: project_meta,
            title: "Alpha Project".into(),
            goal: "Ship Stage 1".into(),
            termination_condition: None,
        };
        store.create_project(&project).unwrap();

        let mut active_meta = RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, t0);
        active_meta.project_id = Some(project.meta.id);
        active_meta.status = RecordStatus::InProgress;
        let active_task = Task {
            meta: active_meta,
            title: "Active task".into(),
            description: None,
            priority: 1,
            due_at: None,
            estimated_minutes: Some(30),
            tags: vec![],
            linked_event_id: None,
        };
        store.create_task(&active_task).unwrap();

        let mut completed_meta = RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, t0);
        completed_meta.project_id = Some(project.meta.id);
        completed_meta.status = RecordStatus::Completed;
        let completed_task = Task {
            meta: completed_meta,
            title: "Done task".into(),
            description: None,
            priority: 2,
            due_at: None,
            estimated_minutes: None,
            tags: vec![],
            linked_event_id: None,
        };
        store.create_task(&completed_task).unwrap();

        let mut protected_meta = RecordMeta::new(Ownership::ProtectedUser, Actor::User, t0);
        protected_meta.project_id = Some(project.meta.id);
        protected_meta.status = RecordStatus::Pending;
        let protected_task = Task {
            meta: protected_meta,
            title: "Protected user task".into(),
            description: None,
            priority: 1,
            due_at: None,
            estimated_minutes: None,
            tags: vec![],
            linked_event_id: None,
        };
        store.create_task(&protected_task).unwrap();

        store
            .stop_project(project.meta.id, &Actor::Clara, t1)
            .unwrap();

        // Project row is preserved and marked Cancelled.
        let projects = store.list_projects().unwrap();
        let stopped_project = projects
            .iter()
            .find(|p| p.meta.id == project.meta.id)
            .expect("project row preserved");
        assert_eq!(stopped_project.meta.status, RecordStatus::Cancelled);
        assert_eq!(stopped_project.meta.revision, Revision(2));
        assert_eq!(stopped_project.meta.updated_at, t1);

        // Idempotent when already Cancelled.
        store
            .stop_project(project.meta.id, &Actor::Clara, t1)
            .unwrap();
        let projects_after_idempotent = store.list_projects().unwrap();
        let still_stopped = projects_after_idempotent
            .iter()
            .find(|p| p.meta.id == project.meta.id)
            .unwrap();
        assert_eq!(still_stopped.meta.revision, Revision(2));

        // Tasks are preserved with their project_id links intact.
        let reloaded_active = store.get_task(active_task.meta.id).unwrap().unwrap();
        assert_eq!(reloaded_active.meta.status, RecordStatus::Cancelled);
        assert_eq!(reloaded_active.meta.project_id, Some(project.meta.id));
        assert_eq!(reloaded_active.meta.revision, Revision(2));

        // Completed task remains Completed.
        let reloaded_completed = store.get_task(completed_task.meta.id).unwrap().unwrap();
        assert_eq!(reloaded_completed.meta.status, RecordStatus::Completed);
        assert_eq!(reloaded_completed.meta.project_id, Some(project.meta.id));

        // ProtectedUser task is not cancelled by Actor::Clara.
        let reloaded_protected = store.get_task(protected_task.meta.id).unwrap().unwrap();
        assert_eq!(reloaded_protected.meta.status, RecordStatus::Pending);
        assert_eq!(reloaded_protected.meta.project_id, Some(project.meta.id));

        // Resume restores InProgress and increments revision.
        store
            .resume_project(project.meta.id, &Actor::Clara, t2)
            .unwrap();
        let projects_after_resume = store.list_projects().unwrap();
        let resumed_project = projects_after_resume
            .iter()
            .find(|p| p.meta.id == project.meta.id)
            .unwrap();
        assert_eq!(resumed_project.meta.status, RecordStatus::InProgress);
        assert_eq!(resumed_project.meta.revision, Revision(3));
        assert_eq!(resumed_project.meta.updated_at, t2);

        // Audit trail recorded stop_project and resume_project.
        let audits = store.audit_history(project.meta.id).unwrap();
        let actions: Vec<&str> = audits.iter().map(|a| a.action.as_str()).collect();
        assert!(actions.contains(&"stop_project"));
        assert!(actions.contains(&"resume_project"));
    }

    #[test]
    fn init_adds_status_column_to_legacy_uto_projects_table() {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("legacy_uto.sqlite3");
        {
            let conn = Connection::open(&db).unwrap();
            conn.execute_batch(
                "CREATE TABLE uto_projects (
                    id TEXT PRIMARY KEY,
                    meta_json TEXT NOT NULL,
                    title TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    termination_condition TEXT
                );",
            )
            .unwrap();
        }

        let store = TemporalStore::open(&db).unwrap();
        let now = Utc.with_ymd_and_hms(2026, 11, 20, 14, 0, 0).unwrap();
        let project = Project {
            meta: RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now),
            title: "Migrated Project".into(),
            goal: "Verify status column".into(),
            termination_condition: None,
        };
        store.create_project(&project).unwrap();
        store
            .stop_project(project.meta.id, &Actor::Clara, now)
            .unwrap();

        let projects = store.list_projects().unwrap();
        assert_eq!(projects[0].meta.status, RecordStatus::Cancelled);
    }
}
