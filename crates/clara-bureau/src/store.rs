//! Durable `SQLite` WAL persistence and append-only audit trail for the Bureau.

use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use clara_core::temporal::RecordId;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use uuid::Uuid;

use crate::error::{BureauError, Result};
use crate::types::{
    AgentLifecycle, AgentResult, BureauCheckpoint, BureauRecoverySummary, BureauRole,
    BureauTaskSpec, ToolCapability,
};

/// Stored task record in the Bureau database.
#[derive(Debug, Clone)]
pub struct StoredBureauTask {
    pub spec: BureauTaskSpec,
    pub lifecycle: AgentLifecycle,
    pub attempts: u32,
    pub result: Option<AgentResult>,
}

/// Durable `SQLite` store for Bureau tasks, checkpoints, and audit trails.
pub struct BureauStore {
    conn: Mutex<Connection>,
}

impl BureauStore {
    /// Open or create a durable Bureau store at `db_path`.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| clara_core::ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let conn = Connection::open(db_path)?;
        Self::init(conn)
    }

    /// Open an in-memory Bureau store for isolated tests.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS bureau_tasks (
                id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                goal TEXT NOT NULL,
                allowed_tools_json TEXT NOT NULL,
                max_tokens INTEGER NOT NULL,
                deadline TEXT NOT NULL,
                parent_task_id TEXT,
                project_id TEXT,
                max_retries INTEGER NOT NULL,
                lifecycle TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bureau_checkpoints (
                task_id TEXT PRIMARY KEY REFERENCES bureau_tasks(id) ON DELETE CASCADE,
                step INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bureau_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                event TEXT NOT NULL,
                detail TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );",
        )?;

        Self::ensure_columns(
            &conn,
            "bureau_tasks",
            &[("project_id", "TEXT"), ("error", "TEXT")],
        )?;

        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_bureau_tasks_lifecycle ON bureau_tasks(lifecycle);
             CREATE INDEX IF NOT EXISTS idx_bureau_tasks_created_at ON bureau_tasks(created_at);
             CREATE INDEX IF NOT EXISTS idx_bureau_tasks_project_id ON bureau_tasks(project_id);
             CREATE INDEX IF NOT EXISTS idx_bureau_audit_task_id ON bureau_audit(task_id);",
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn ensure_columns(conn: &Connection, table: &str, columns: &[(&str, &str)]) -> Result<()> {
        let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let existing: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(std::result::Result::ok)
            .collect();
        for &(column, col_type) in columns {
            if !existing.iter().any(|name| name == column) {
                conn.execute_batch(&format!(
                    "ALTER TABLE {table} ADD COLUMN {column} {col_type};"
                ))?;
            }
        }
        Ok(())
    }

    /// Insert a newly created Bureau task.
    pub fn insert_task(&self, spec: &BureauTaskSpec, now: DateTime<Utc>) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tools_json = serde_json::to_string(&spec.allowed_tools)?;
        let now_str = now.to_rfc3339();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO bureau_tasks (
                id, role, goal, allowed_tools_json, max_tokens, deadline,
                parent_task_id, max_retries, lifecycle, attempts, created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0, ?10, ?10)",
            params![
                spec.id.to_string(),
                spec.role.as_str(),
                spec.goal,
                tools_json,
                spec.max_tokens,
                spec.deadline.to_rfc3339(),
                spec.parent_task_id.map(|p| p.to_string()),
                spec.max_retries,
                AgentLifecycle::Created.as_str(),
                now_str,
            ],
        )?;
        tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'created', ?2, ?3)",
            params![spec.id.to_string(), spec.goal, now_str],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Atomically insert a new task and advance it through `Created -> Validated -> Queued`.
    pub fn insert_and_queue_task(&self, spec: &BureauTaskSpec, now: DateTime<Utc>) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tools_json = serde_json::to_string(&spec.allowed_tools)?;
        let now_str = now.to_rfc3339();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO bureau_tasks (
                id, role, goal, allowed_tools_json, max_tokens, deadline,
                parent_task_id, max_retries, lifecycle, attempts, created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0, ?10, ?10)",
            params![
                spec.id.to_string(),
                spec.role.as_str(),
                spec.goal,
                tools_json,
                spec.max_tokens,
                spec.deadline.to_rfc3339(),
                spec.parent_task_id.map(|p| p.to_string()),
                spec.max_retries,
                AgentLifecycle::Queued.as_str(),
                now_str,
            ],
        )?;
        tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'created', ?2, ?3)",
            params![spec.id.to_string(), spec.goal, now_str],
        )?;
        tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'validated', 'policy validated', ?2)",
            params![spec.id.to_string(), now_str],
        )?;
        tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'queued', 'queued for execution', ?2)",
            params![spec.id.to_string(), now_str],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Count tasks currently in `queued`, `running`, or `verifying` state.
    pub fn count_active_and_queued(&self) -> Result<usize> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM bureau_tasks WHERE lifecycle IN ('queued', 'running', 'verifying')",
            [],
            |r| r.get(0),
        )?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    /// Look up the `BureauRole` of an existing task by `task_id`.
    pub fn get_task_role(&self, task_id: RecordId) -> Result<Option<BureauRole>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let role_str: Option<String> = conn
            .query_row(
                "SELECT role FROM bureau_tasks WHERE id = ?1",
                params![task_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        role_str
            .map(|s| {
                BureauRole::from_db_str(&s).ok_or_else(|| {
                    BureauError::PolicyViolation(format!("corrupt bureau role in DB: {s}"))
                })
            })
            .transpose()
    }

    /// Transition task lifecycle with validation and append-only audit entry.
    pub fn transition(
        &self,
        task_id: RecordId,
        next: AgentLifecycle,
        detail: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let cur_str: Option<String> = tx
            .query_row(
                "SELECT lifecycle FROM bureau_tasks WHERE id = ?1",
                params![task_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(cur_s) = cur_str else {
            return Err(BureauError::NotFound(task_id.to_string()));
        };
        let cur = AgentLifecycle::from_db_str(&cur_s).ok_or_else(|| {
            BureauError::PolicyViolation(format!("corrupt lifecycle state in DB: {cur_s}"))
        })?;
        if cur != next && !cur.can_transition_to(next) {
            return Err(BureauError::InvalidTransition {
                from: cur,
                to: next,
            });
        }
        let now_str = now.to_rfc3339();
        tx.execute(
            "UPDATE bureau_tasks SET lifecycle = ?1, updated_at = ?2 WHERE id = ?3",
            params![next.as_str(), now_str, task_id.to_string()],
        )?;
        tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, ?2, ?3, ?4)",
            params![task_id.to_string(), next.as_str(), detail, now_str],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Claim the oldest `Queued` task and transition it to `Running`.
    pub fn claim_next_queued(&self, now: DateTime<Utc>) -> Result<Option<StoredBureauTask>> {
        type TaskRow = (
            String,
            String,
            String,
            String,
            usize,
            String,
            Option<String>,
            u32,
            u32,
            Option<String>,
        );
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<TaskRow> = tx
            .query_row(
                "SELECT id, role, goal, allowed_tools_json, max_tokens, deadline,
                        parent_task_id, max_retries, attempts, result_json
                 FROM bureau_tasks
                 WHERE lifecycle = 'queued'
                 ORDER BY created_at ASC
                 LIMIT 1",
                [],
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
                        r.get(8)?,
                        r.get(9)?,
                    ))
                },
            )
            .optional()?;

        let Some((
            id_s,
            role_s,
            goal,
            tools_json,
            max_tokens,
            deadline_s,
            parent_s,
            max_retries,
            attempts,
            res_json,
        )) = row
        else {
            return Ok(None);
        };

        let now_str = now.to_rfc3339();
        tx.execute(
            "UPDATE bureau_tasks SET lifecycle = 'running', attempts = attempts + 1, updated_at = ?1 WHERE id = ?2",
            params![now_str, id_s],
        )?;
        tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'running', 'claimed by worker', ?2)",
            params![id_s, now_str],
        )?;
        tx.commit()?;

        let id =
            RecordId(Uuid::parse_str(&id_s).map_err(|e| {
                BureauError::PolicyViolation(format!("corrupt task id in DB: {e}"))
            })?);
        let role = BureauRole::from_db_str(&role_s).ok_or_else(|| {
            BureauError::PolicyViolation(format!("corrupt bureau role in DB: {role_s}"))
        })?;
        let allowed_tools: Vec<ToolCapability> = serde_json::from_str(&tools_json)?;
        let deadline =
            DateTime::parse_from_rfc3339(&deadline_s).map_or(now, |d| d.with_timezone(&Utc));
        let parent_task_id = parent_s
            .as_deref()
            .and_then(|s| Uuid::parse_str(s).ok().map(RecordId));
        let result = res_json
            .as_deref()
            .and_then(|s| serde_json::from_str::<AgentResult>(s).ok());

        Ok(Some(StoredBureauTask {
            spec: BureauTaskSpec {
                id,
                role,
                goal,
                allowed_tools,
                max_tokens,
                deadline,
                parent_task_id,
                max_retries,
            },
            lifecycle: AgentLifecycle::Running,
            attempts: attempts + 1,
            result,
        }))
    }

    /// Save final structured result on a task.
    pub fn save_result(
        &self,
        task_id: RecordId,
        result: &AgentResult,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let json = serde_json::to_string(result)?;
        conn.execute(
            "UPDATE bureau_tasks SET result_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![json, now.to_rfc3339(), task_id.to_string()],
        )?;
        Ok(())
    }

    /// Save or update a task checkpoint.
    pub fn save_checkpoint(
        &self,
        task_id: RecordId,
        step: u32,
        payload_json: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO bureau_checkpoints (task_id, step, payload_json, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(task_id) DO UPDATE SET
                step = excluded.step,
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at",
            params![task_id.to_string(), step, payload_json, now.to_rfc3339()],
        )?;
        Ok(())
    }

    /// Load a persisted checkpoint for `task_id`, if any.
    pub fn load_checkpoint(&self, task_id: RecordId) -> Result<Option<BureauCheckpoint>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let row: Option<(u32, String, String)> = conn
            .query_row(
                "SELECT step, payload_json, updated_at FROM bureau_checkpoints WHERE task_id = ?1",
                params![task_id.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        row.map(|(step, payload_json, updated_str)| {
            let updated_at = DateTime::parse_from_rfc3339(&updated_str)
                .map(|d| d.with_timezone(&Utc))
                .map_err(|e| {
                    BureauError::PolicyViolation(format!(
                        "corrupt checkpoint timestamp for {task_id}: {e}"
                    ))
                })?;
            Ok(BureauCheckpoint {
                task_id,
                step,
                payload_json,
                updated_at,
            })
        })
        .transpose()
    }

    /// Delete any persisted checkpoint for `task_id`.
    pub fn delete_checkpoint(&self, task_id: RecordId) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "DELETE FROM bureau_checkpoints WHERE task_id = ?1",
            params![task_id.to_string()],
        )?;
        Ok(())
    }

    /// Recover any `Running` or `Verifying` tasks after a crash with a detailed summary.
    pub fn recover_interrupted_with_summary(
        &self,
        now: DateTime<Utc>,
    ) -> Result<BureauRecoverySummary> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();

        let rows: Vec<(String, u32, u32, String, bool)> = {
            let mut stmt = tx.prepare(
                "SELECT t.id, t.attempts, t.max_retries, t.deadline, c.step IS NOT NULL
                 FROM bureau_tasks t
                 LEFT JOIN bureau_checkpoints c ON c.task_id = t.id
                 WHERE t.lifecycle IN ('running', 'verifying')",
            )?;
            let mapped = stmt
                .query_map([], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            mapped
        };

        let mut summary = BureauRecoverySummary::default();
        for (id_s, attempts, max_retries, deadline_s, has_ckpt) in rows {
            if has_ckpt {
                summary.checkpoints_available += 1;
            }
            let expired = DateTime::parse_from_rfc3339(&deadline_s)
                .is_ok_and(|d| now > d.with_timezone(&Utc));
            if expired {
                tx.execute(
                    "UPDATE bureau_tasks SET lifecycle = 'failed', error = 'deadline exceeded during crash recovery', updated_at = ?1 WHERE id = ?2",
                    params![now_str, id_s],
                )?;
                tx.execute(
                    "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'failed', 'deadline exceeded during crash recovery', ?2)",
                    params![id_s, now_str],
                )?;
                tx.execute(
                    "DELETE FROM bureau_checkpoints WHERE task_id = ?1",
                    params![id_s],
                )?;
                summary.failed_expired += 1;
            } else if attempts > max_retries {
                tx.execute(
                    "UPDATE bureau_tasks SET lifecycle = 'failed', error = 'max retries exceeded during crash recovery', updated_at = ?1 WHERE id = ?2",
                    params![now_str, id_s],
                )?;
                tx.execute(
                    "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'failed', 'max retries exceeded during crash recovery', ?2)",
                    params![id_s, now_str],
                )?;
                tx.execute(
                    "DELETE FROM bureau_checkpoints WHERE task_id = ?1",
                    params![id_s],
                )?;
                summary.failed_max_retries += 1;
            } else {
                let detail = if has_ckpt {
                    "recovered to queued with checkpoint"
                } else {
                    "recovered to queued (no checkpoint)"
                };
                tx.execute(
                    "UPDATE bureau_tasks SET lifecycle = 'queued', updated_at = ?1 WHERE id = ?2",
                    params![now_str, id_s],
                )?;
                tx.execute(
                    "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'recovering', ?2, ?3)",
                    params![id_s, detail, now_str],
                )?;
                tx.execute(
                    "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, 'queued', ?2, ?3)",
                    params![id_s, detail, now_str],
                )?;
                summary.requeued += 1;
            }
        }
        tx.commit()?;
        Ok(summary)
    }

    /// Recover any `Running` or `Verifying` tasks after a crash: fail tasks that
    /// have exhausted `max_retries` and requeue the rest.
    pub fn recover_interrupted(&self, now: DateTime<Utc>) -> Result<usize> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();
        let failed_count = tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at)
             SELECT id, 'failed', 'max retries exceeded during crash recovery', ?1
             FROM bureau_tasks
             WHERE lifecycle IN ('running', 'verifying') AND attempts > max_retries",
            params![now_str],
        )?;
        if failed_count > 0 {
            tx.execute(
                "UPDATE bureau_tasks SET lifecycle = 'failed', updated_at = ?1
                 WHERE lifecycle IN ('running', 'verifying') AND attempts > max_retries",
                params![now_str],
            )?;
        }
        let requeued_count = tx.execute(
            "UPDATE bureau_tasks SET lifecycle = 'queued', updated_at = ?1
             WHERE lifecycle IN ('running', 'verifying')",
            params![now_str],
        )?;
        if requeued_count > 0 {
            tx.execute(
                "INSERT INTO bureau_audit (task_id, event, detail, recorded_at)
                 VALUES ('system', 'recovering', ?1, ?2)",
                params![
                    format!("requeued {requeued_count} interrupted tasks"),
                    now_str
                ],
            )?;
        }
        tx.commit()?;
        Ok(requeued_count + failed_count)
    }

    /// Associate a Bureau task with a `project_id`.
    pub fn set_task_project(&self, task_id: RecordId, project_id: RecordId) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE bureau_tasks SET project_id = ?1 WHERE id = ?2",
            params![project_id.to_string(), task_id.to_string()],
        )?;
        Ok(())
    }

    /// Fail all active (`queued`, `running`, `verifying`) tasks belonging to `project_id`
    /// without deleting any rows.
    pub fn cancel_project_tasks(&self, project_id: RecordId, now: DateTime<Utc>) -> Result<usize> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();
        let pid = project_id.to_string();
        tx.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at)
             SELECT id, 'failed', 'project stopped', ?1
             FROM bureau_tasks
             WHERE project_id = ?2 AND lifecycle IN ('queued', 'running', 'verifying')",
            params![now_str, pid],
        )?;
        let updated = tx.execute(
            "UPDATE bureau_tasks
             SET lifecycle = 'failed', error = 'project stopped', updated_at = ?1
             WHERE project_id = ?2 AND lifecycle IN ('queued', 'running', 'verifying')",
            params![now_str, pid],
        )?;
        tx.commit()?;
        Ok(updated)
    }

    /// Record an audit event (e.g., tool call or escalation denial).
    pub fn audit(
        &self,
        task_id: RecordId,
        event: &str,
        detail: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO bureau_audit (task_id, event, detail, recorded_at) VALUES (?1, ?2, ?3, ?4)",
            params![task_id.to_string(), event, detail, now.to_rfc3339()],
        )?;
        Ok(())
    }

    /// Fetch current lifecycle state of a task.
    pub fn get_lifecycle(&self, task_id: RecordId) -> Result<Option<AgentLifecycle>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let val: Option<String> = conn
            .query_row(
                "SELECT lifecycle FROM bureau_tasks WHERE id = ?1",
                params![task_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        Ok(val.as_deref().and_then(AgentLifecycle::from_db_str))
    }

    /// Fetch stored result of a task.
    pub fn get_result(&self, task_id: RecordId) -> Result<Option<AgentResult>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let val: Option<Option<String>> = conn
            .query_row(
                "SELECT result_json FROM bureau_tasks WHERE id = ?1",
                params![task_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        Ok(val
            .flatten()
            .and_then(|s| serde_json::from_str::<AgentResult>(&s).ok()))
    }

    /// Count audit entries for a task.
    pub fn audit_count(&self, task_id: RecordId) -> Result<usize> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count: usize = conn.query_row(
            "SELECT COUNT(*) FROM bureau_audit WHERE task_id = ?1",
            params![task_id.to_string()],
            |r| r.get(0),
        )?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use chrono::Duration as ChronoDuration;

    use super::*;

    #[test]
    fn cancel_project_tasks_fails_active_without_deleting_rows() {
        let store = BureauStore::open_in_memory().unwrap();
        let now = Utc::now();
        let project_id = RecordId::new();
        let other_project_id = RecordId::new();

        let make_spec = |goal: &str| BureauTaskSpec {
            id: RecordId::new(),
            role: BureauRole::Engineer,
            goal: goal.to_string(),
            allowed_tools: Vec::new(),
            max_tokens: 128,
            deadline: now + ChronoDuration::minutes(5),
            parent_task_id: None,
            max_retries: 1,
        };

        let queued = make_spec("queued");
        let running = make_spec("running");
        let completed = make_spec("completed");
        let other = make_spec("other");

        for spec in [&queued, &running, &completed, &other] {
            store.insert_task(spec, now).unwrap();
            store
                .transition(spec.id, AgentLifecycle::Validated, "ok", now)
                .unwrap();
            store
                .transition(spec.id, AgentLifecycle::Queued, "ok", now)
                .unwrap();
        }
        store
            .transition(running.id, AgentLifecycle::Running, "ok", now)
            .unwrap();
        store
            .transition(completed.id, AgentLifecycle::Running, "ok", now)
            .unwrap();
        store
            .transition(completed.id, AgentLifecycle::Verifying, "ok", now)
            .unwrap();
        store
            .transition(completed.id, AgentLifecycle::Completed, "ok", now)
            .unwrap();

        store.set_task_project(queued.id, project_id).unwrap();
        store.set_task_project(running.id, project_id).unwrap();
        store.set_task_project(completed.id, project_id).unwrap();
        store.set_task_project(other.id, other_project_id).unwrap();

        let cancelled = store.cancel_project_tasks(project_id, now).unwrap();
        assert_eq!(cancelled, 2);

        assert_eq!(
            store.get_lifecycle(queued.id).unwrap(),
            Some(AgentLifecycle::Failed)
        );
        assert_eq!(
            store.get_lifecycle(running.id).unwrap(),
            Some(AgentLifecycle::Failed)
        );
        assert_eq!(
            store.get_lifecycle(completed.id).unwrap(),
            Some(AgentLifecycle::Completed)
        );
        assert_eq!(
            store.get_lifecycle(other.id).unwrap(),
            Some(AgentLifecycle::Queued)
        );
    }
}
