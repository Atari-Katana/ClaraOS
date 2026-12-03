//! Durable `SQLite` WAL store for the Autonomy Governor.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use clara_core::{ClaraError, GOVERNOR_POLICY_VERSION};
use rusqlite::{backup, params, Connection, OptionalExtension, TransactionBehavior};
use uuid::Uuid;

use crate::error::{GovernorError, Result};
use crate::policy::sha256_hex;
use crate::types::{
    ApprovalCategory, ApprovalRecord, ApprovalStatus, AutonomyControlState, DeletionManifestEntry,
    DeletionPermit, DeletionPlan, ExecutionEvidence, ExplicitUserGrant, ProvenanceKind,
    RetentionPolicy, RetentionQuotaStatus, WorkRecord, WorkStatus,
};

/// Result of a version-preserving file write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionedWriteOutcome {
    pub active_path: PathBuf,
    pub version: u64,
    pub content_hash: String,
    pub backup_path: Option<PathBuf>,
}

/// Parameters for creating or deduplicating an approval request.
#[derive(Debug, Clone)]
pub struct NewApprovalRequest {
    pub categories: Vec<ApprovalCategory>,
    pub action_kind: String,
    pub target_id: String,
    pub target_hash: String,
    pub service_or_payee: Option<String>,
    pub purpose: String,
    pub currency: Option<String>,
    pub max_amount: Option<f64>,
    pub valid_until: Option<DateTime<Utc>>,
    pub recurring: bool,
    pub one_time: bool,
    pub proposed_effects: Vec<String>,
}

/// Timing snapshot `(last_user_activity_at, last_cycle_at, consecutive_idle_cycles)`.
pub type GovernorTimingState = (Option<DateTime<Utc>>, Option<DateTime<Utc>>, u64);

/// Durable `SQLite` store for governor state, approvals, budget reservations, work evidence, and versioned artifacts.
pub struct GovernorStore {
    conn: Mutex<Connection>,
}

impl GovernorStore {
    /// Open or create a durable `GovernorStore` at `db_path`.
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

    /// Open an in-memory `GovernorStore` for isolated tests.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS governor_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                control_state TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                last_user_activity_at TEXT,
                last_cycle_at TEXT,
                consecutive_idle_cycles INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS approval_requests (
                id TEXT PRIMARY KEY,
                categories_json TEXT NOT NULL,
                action_kind TEXT NOT NULL,
                target_id TEXT NOT NULL,
                target_hash TEXT NOT NULL,
                service_or_payee TEXT,
                purpose TEXT NOT NULL,
                currency TEXT,
                max_amount REAL,
                amount_reserved REAL NOT NULL DEFAULT 0.0,
                valid_until TEXT,
                recurring INTEGER NOT NULL DEFAULT 0,
                one_time INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL,
                proposed_effects_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                decided_at TEXT,
                decided_by TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_approvals_status ON approval_requests(status);
            CREATE INDEX IF NOT EXISTS idx_approvals_target ON approval_requests(action_kind, target_id, target_hash);

            CREATE TABLE IF NOT EXISTS budget_reservations (
                id TEXT PRIMARY KEY,
                approval_id TEXT NOT NULL REFERENCES approval_requests(id) ON DELETE RESTRICT,
                idempotency_key TEXT NOT NULL UNIQUE,
                amount_reserved REAL NOT NULL,
                amount_settled REAL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS work_records (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                provenance TEXT NOT NULL,
                execution_id TEXT,
                tool_name TEXT,
                observed_outcome TEXT,
                artifact_ref TEXT,
                source_ref TEXT,
                verified INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_work_project ON work_records(project_id, status);

            CREATE TABLE IF NOT EXISTS versioned_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_path TEXT NOT NULL,
                version INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                backup_path TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_versioned_path ON versioned_artifacts(target_path, version);",
        )?;

        Self::init_retention_schema(&conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn init_retention_schema(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS retention_policies (
                policy_version INTEGER PRIMARY KEY,
                enabled INTEGER NOT NULL,
                policy_json TEXT NOT NULL,
                updated_by TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS retention_quota_ledger (
                id TEXT PRIMARY KEY,
                permit_id TEXT NOT NULL UNIQUE,
                policy_version INTEGER NOT NULL,
                bytes INTEGER NOT NULL,
                status TEXT NOT NULL,
                explicit_forget INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_retention_ledger_window
                ON retention_quota_ledger(status, created_at_ms);

            CREATE TABLE IF NOT EXISTS deletion_manifest (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id TEXT NOT NULL,
                store_kind TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                policy_version INTEGER NOT NULL,
                explicit_forget INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT NOT NULL,
                reason TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_deletion_manifest_record
                ON deletion_manifest(record_id);",
        )?;

        let now_str = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT OR IGNORE INTO governor_state (id, control_state, policy_version, updated_at)
             VALUES (1, ?1, ?2, ?3)",
            params![
                AutonomyControlState::Enabled.as_str(),
                GOVERNOR_POLICY_VERSION,
                now_str
            ],
        )?;

        let default_policy = RetentionPolicy::default();
        let default_policy_json = serde_json::to_string(&default_policy)?;
        conn.execute(
            "INSERT OR IGNORE INTO retention_policies (policy_version, enabled, policy_json, updated_by, updated_at)
             VALUES (?1, ?2, ?3, 'system_default', ?4)",
            params![
                i64::try_from(default_policy.policy_version).unwrap_or(1),
                i32::from(default_policy.enabled),
                default_policy_json,
                now_str
            ],
        )?;
        Ok(())
    }

    /// Read the persisted user-controlled autonomy state (`Enabled`, `Paused`, `Stopped`).
    pub fn control_state(&self) -> Result<AutonomyControlState> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let raw: String = conn.query_row(
            "SELECT control_state FROM governor_state WHERE id = 1",
            [],
            |r| r.get(0),
        )?;
        Ok(AutonomyControlState::from_db_str(&raw).unwrap_or(AutonomyControlState::Paused))
    }

    /// Persist a user-initiated control state transition (`Enabled`, `Paused`, `Stopped`).
    pub fn set_control_state(&self, state: AutonomyControlState, now: DateTime<Utc>) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE governor_state SET control_state = ?1, updated_at = ?2 WHERE id = 1",
            params![state.as_str(), now.to_rfc3339()],
        )?;
        Ok(())
    }

    /// Record user chat/UI activity timestamp for inactivity gating.
    pub fn record_user_activity(&self, now: DateTime<Utc>) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE governor_state SET last_user_activity_at = ?1, consecutive_idle_cycles = 0, updated_at = ?1 WHERE id = 1",
            params![now.to_rfc3339()],
        )?;
        Ok(())
    }

    /// Record completion of a background cycle (for 5-minute cooldown and idle backoff).
    pub fn record_background_cycle(&self, now: DateTime<Utc>, made_progress: bool) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if made_progress {
            conn.execute(
                "UPDATE governor_state SET last_cycle_at = ?1, consecutive_idle_cycles = 0, updated_at = ?1 WHERE id = 1",
                params![now.to_rfc3339()],
            )?;
        } else {
            conn.execute(
                "UPDATE governor_state SET last_cycle_at = ?1, consecutive_idle_cycles = consecutive_idle_cycles + 1, updated_at = ?1 WHERE id = 1",
                params![now.to_rfc3339()],
            )?;
        }
        Ok(())
    }

    /// Read `(last_user_activity_at, last_cycle_at, consecutive_idle_cycles)`.
    pub fn timing_state(&self) -> Result<GovernorTimingState> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (u_raw, c_raw, idle): (Option<String>, Option<String>, i64) = conn.query_row(
            "SELECT last_user_activity_at, last_cycle_at, consecutive_idle_cycles FROM governor_state WHERE id = 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        Ok((
            u_raw.as_deref().and_then(parse_ts),
            c_raw.as_deref().and_then(parse_ts),
            u64::try_from(idle.max(0)).unwrap_or(0),
        ))
    }

    /// Create a pending approval request, or return an existing `Pending` approval for the same
    /// `(action_kind, target_id, target_hash)` so David is asked only once per pending decision.
    pub fn request_approval_dedup(
        &self,
        req: &NewApprovalRequest,
        now: DateTime<Utc>,
    ) -> Result<ApprovalRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let existing_id: Option<String> = tx
            .query_row(
                "SELECT id FROM approval_requests
                 WHERE status = 'pending' AND action_kind = ?1 AND target_id = ?2 AND target_hash = ?3
                 ORDER BY created_at DESC LIMIT 1",
                params![req.action_kind, req.target_id, req.target_hash],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(id) = existing_id {
            let rec = Self::get_approval_locked(&tx, &id)?
                .ok_or_else(|| GovernorError::ApprovalNotFound(id))?;
            tx.commit()?;
            return Ok(rec);
        }

        let id = Uuid::now_v7().to_string();
        let categories_json = serde_json::to_string(&req.categories)?;
        let effects_json = serde_json::to_string(&req.proposed_effects)?;
        let valid_until_str = req.valid_until.map(|t| t.to_rfc3339());
        let now_str = now.to_rfc3339();

        tx.execute(
            "INSERT INTO approval_requests (
                id, categories_json, action_kind, target_id, target_hash,
                service_or_payee, purpose, currency, max_amount, amount_reserved,
                valid_until, recurring, one_time, status, proposed_effects_json, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0.0, ?10, ?11, ?12, 'pending', ?13, ?14)",
            params![
                id,
                categories_json,
                req.action_kind,
                req.target_id,
                req.target_hash,
                req.service_or_payee,
                req.purpose,
                req.currency,
                req.max_amount,
                valid_until_str,
                i32::from(req.recurring),
                i32::from(req.one_time),
                effects_json,
                now_str,
            ],
        )?;

        let rec = Self::get_approval_locked(&tx, &id)?
            .ok_or_else(|| GovernorError::ApprovalNotFound(id))?;
        tx.commit()?;
        Ok(rec)
    }

    /// Record an authenticated user decision (`Approved` or `Declined`).
    pub fn decide_approval(
        &self,
        approval_id: &str,
        approve: bool,
        decided_by: &str,
        now: DateTime<Utc>,
    ) -> Result<ApprovalRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let rec = Self::get_approval_locked(&tx, approval_id)?
            .ok_or_else(|| GovernorError::ApprovalNotFound(approval_id.to_string()))?;

        if rec.status != ApprovalStatus::Pending {
            return Err(GovernorError::InvalidApproval(
                approval_id.to_string(),
                format!("cannot decide approval in status {:?}", rec.status),
            ));
        }

        let new_status = if approve {
            ApprovalStatus::Approved
        } else {
            ApprovalStatus::Declined
        };
        tx.execute(
            "UPDATE approval_requests SET status = ?1, decided_at = ?2, decided_by = ?3 WHERE id = ?4",
            params![new_status.as_str(), now.to_rfc3339(), decided_by, approval_id],
        )?;
        tx.commit()?;
        Self::get_approval_locked(&conn, approval_id)?
            .ok_or_else(|| GovernorError::ApprovalNotFound(approval_id.to_string()))
    }

    /// Revoke a previously approved grant.
    pub fn revoke_approval(&self, approval_id: &str, now: DateTime<Utc>) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let changed = conn.execute(
            "UPDATE approval_requests SET status = 'revoked', decided_at = ?1 WHERE id = ?2 AND status IN ('pending', 'approved')",
            params![now.to_rfc3339(), approval_id],
        )?;
        if changed == 0 {
            return Err(GovernorError::ApprovalNotFound(approval_id.to_string()));
        }
        Ok(())
    }

    /// Atomically validate target binding, category/action binding, expiry, and remaining budget,
    /// reserve `amount`, and consume one-time approvals inside an `IMMEDIATE` transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_and_reserve(
        &self,
        approval_id: &str,
        expected_action_kind: &str,
        expected_categories: &[ApprovalCategory],
        expected_target_id: &str,
        expected_target_hash: &str,
        amount: f64,
        idempotency_key: &str,
        now: DateTime<Utc>,
    ) -> Result<String> {
        if !amount.is_finite() || amount < 0.0 {
            return Err(GovernorError::InvalidApproval(
                approval_id.to_string(),
                format!("invalid reservation amount: {amount}"),
            ));
        }

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        // Idempotency check: if this exact key already reserved, verify it matches the same
        // approval, target, categories/action_kind, and amount before returning the existing ID.
        if let Some(res_id) = Self::check_idempotent_reservation(
            &tx,
            approval_id,
            expected_action_kind,
            expected_categories,
            expected_target_id,
            expected_target_hash,
            amount,
            idempotency_key,
        )? {
            tx.commit()?;
            return Ok(res_id);
        }

        let rec = Self::get_approval_locked(&tx, approval_id)?
            .ok_or_else(|| GovernorError::ApprovalNotFound(approval_id.to_string()))?;

        if rec.status != ApprovalStatus::Approved {
            return Err(GovernorError::InvalidApproval(
                approval_id.to_string(),
                format!("approval status is {:?}, expected Approved", rec.status),
            ));
        }

        if let Some(valid_until) = rec.valid_until {
            if now > valid_until {
                tx.execute(
                    "UPDATE approval_requests SET status = 'expired' WHERE id = ?1",
                    params![approval_id],
                )?;
                tx.commit()?;
                return Err(GovernorError::InvalidApproval(
                    approval_id.to_string(),
                    "approval expired".to_string(),
                ));
            }
        }

        Self::verify_approval_binding(
            &rec,
            expected_action_kind,
            expected_categories,
            expected_target_id,
            expected_target_hash,
        )?;

        if amount > 0.0 {
            let max_amt = rec.max_amount.unwrap_or(0.0);
            if rec.amount_reserved + amount > max_amt + 1e-9 {
                return Err(GovernorError::InvalidApproval(
                    approval_id.to_string(),
                    format!(
                        "budget exceeded: reserved {:.4} + requested {:.4} > cap {:.4}",
                        rec.amount_reserved, amount, max_amt
                    ),
                ));
            }
        }

        let res_id = Uuid::now_v7().to_string();
        tx.execute(
            "INSERT INTO budget_reservations (id, approval_id, idempotency_key, amount_reserved, status, created_at)
             VALUES (?1, ?2, ?3, ?4, 'reserved', ?5)",
            params![res_id, approval_id, idempotency_key, amount, now.to_rfc3339()],
        )?;

        let next_status = if rec.one_time {
            ApprovalStatus::Consumed.as_str()
        } else {
            ApprovalStatus::Approved.as_str()
        };
        tx.execute(
            "UPDATE approval_requests SET amount_reserved = amount_reserved + ?1, status = ?2 WHERE id = ?3",
            params![amount, next_status, approval_id],
        )?;

        tx.commit()?;
        Ok(res_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_idempotent_reservation(
        tx: &Connection,
        approval_id: &str,
        expected_action_kind: &str,
        expected_categories: &[ApprovalCategory],
        expected_target_id: &str,
        expected_target_hash: &str,
        amount: f64,
        idempotency_key: &str,
    ) -> Result<Option<String>> {
        let existing_res: Option<(String, String, f64)> = tx
            .query_row(
                "SELECT id, approval_id, amount_reserved FROM budget_reservations WHERE idempotency_key = ?1",
                params![idempotency_key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((res_id, stored_approval_id, stored_amount)) = existing_res else {
            return Ok(None);
        };
        if stored_approval_id != approval_id {
            return Err(GovernorError::InvalidApproval(
                approval_id.to_string(),
                format!(
                    "idempotency_key '{idempotency_key}' already bound to approval '{stored_approval_id}'"
                ),
            ));
        }
        if (stored_amount - amount).abs() > 1e-9 {
            return Err(GovernorError::InvalidApproval(
                approval_id.to_string(),
                format!(
                    "idempotency_key '{idempotency_key}' amount mismatch: stored {stored_amount} vs requested {amount}"
                ),
            ));
        }
        let rec = Self::get_approval_locked(tx, &stored_approval_id)?
            .ok_or_else(|| GovernorError::ApprovalNotFound(stored_approval_id))?;
        Self::verify_approval_binding(
            &rec,
            expected_action_kind,
            expected_categories,
            expected_target_id,
            expected_target_hash,
        )?;
        Ok(Some(res_id))
    }

    fn verify_approval_binding(
        rec: &ApprovalRecord,
        expected_action_kind: &str,
        expected_categories: &[ApprovalCategory],
        expected_target_id: &str,
        expected_target_hash: &str,
    ) -> Result<()> {
        if rec.action_kind != expected_action_kind {
            return Err(GovernorError::InvalidApproval(
                rec.id.clone(),
                format!(
                    "action_kind mismatch: approved '{}' vs requested '{expected_action_kind}'",
                    rec.action_kind
                ),
            ));
        }

        let categories_match = expected_categories
            .iter()
            .all(|c| rec.categories.contains(c))
            && rec
                .categories
                .iter()
                .all(|c| expected_categories.contains(c));
        if !categories_match {
            return Err(GovernorError::InvalidApproval(
                rec.id.clone(),
                format!(
                    "categories mismatch: approved {:?} vs requested {expected_categories:?}",
                    rec.categories
                ),
            ));
        }

        if rec.target_id != expected_target_id {
            return Err(GovernorError::InvalidApproval(
                rec.id.clone(),
                format!(
                    "target_id mismatch: approved '{}' vs requested '{expected_target_id}'",
                    rec.target_id
                ),
            ));
        }

        if rec.target_hash != expected_target_hash {
            return Err(GovernorError::InvalidApproval(
                rec.id.clone(),
                format!(
                    "target_hash mismatch: approved '{}' vs requested '{expected_target_hash}'",
                    rec.target_hash
                ),
            ));
        }

        Ok(())
    }

    /// List pending approval requests (most recent first, capped at 500).
    pub fn list_pending_approvals(&self) -> Result<Vec<ApprovalRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT id, categories_json, action_kind, target_id, target_hash,
                    service_or_payee, purpose, currency, max_amount, amount_reserved,
                    valid_until, recurring, one_time, status, proposed_effects_json,
                    created_at, decided_at, decided_by
             FROM approval_requests
             WHERE status = 'pending'
             ORDER BY created_at DESC
             LIMIT 500",
        )?;
        let rows = stmt.query_map([], Self::row_to_approval)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(GovernorError::from)
    }

    /// Fetch a single approval record by ID.
    pub fn get_approval(&self, id: &str) -> Result<Option<ApprovalRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::get_approval_locked(&conn, id)
    }

    /// Write `new_content` to `active_path` while preserving any prior version intact in a sibling `.versions/` directory.
    pub fn versioned_write(
        &self,
        active_path: &Path,
        new_content: &[u8],
        now: DateTime<Utc>,
    ) -> Result<VersionedWriteOutcome> {
        let parent = active_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let new_hash = sha256_hex(new_content);
        let path_key = active_path.display().to_string();

        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(parent_dir) = active_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent_dir).map_err(|source| ClaraError::Io {
                path: parent_dir.display().to_string(),
                source,
            })?;
        }

        let max_v: Option<i64> = conn
            .query_row(
                "SELECT MAX(version) FROM versioned_artifacts WHERE target_path = ?1",
                params![path_key],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        let prev_version = u64::try_from(max_v.unwrap_or(0).max(0)).unwrap_or(0);

        let backup_path = if active_path.exists() {
            let existing = std::fs::read(active_path).map_err(|source| ClaraError::Io {
                path: active_path.display().to_string(),
                source,
            })?;
            let existing_hash = sha256_hex(&existing);
            let versions_dir = parent.join(".versions");
            std::fs::create_dir_all(&versions_dir).map_err(|source| ClaraError::Io {
                path: versions_dir.display().to_string(),
                source,
            })?;
            let file_name = active_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("artifact");
            let backup_name = format!(
                "{file_name}.v{}.{}",
                prev_version.max(1),
                &existing_hash[..8.min(existing_hash.len())]
            );
            let bpath = versions_dir.join(backup_name);
            Self::atomic_write_bytes(&bpath, &existing)?;
            Some(bpath)
        } else {
            None
        };

        let next_version = prev_version + 1;
        Self::atomic_write_bytes(active_path, new_content)?;

        conn.execute(
            "INSERT INTO versioned_artifacts (target_path, version, content_hash, backup_path, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                path_key,
                i64::try_from(next_version).unwrap_or(i64::MAX),
                new_hash,
                backup_path.as_ref().map(|p| p.display().to_string()),
                now.to_rfc3339()
            ],
        )?;

        Ok(VersionedWriteOutcome {
            active_path: active_path.to_path_buf(),
            version: next_version,
            content_hash: new_hash,
            backup_path,
        })
    }

    /// Create a `Proposed` or `Queued` work record (never `Completed` without evidence).
    pub fn create_work_record(
        &self,
        project_id: &str,
        title: &str,
        initial_status: WorkStatus,
        provenance: ProvenanceKind,
        now: DateTime<Utc>,
    ) -> Result<WorkRecord> {
        let safe_status = if initial_status == WorkStatus::Completed {
            WorkStatus::Unverified
        } else {
            initial_status
        };
        let id = Uuid::now_v7().to_string();
        let now_str = now.to_rfc3339();
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO work_records (
                id, project_id, title, status, provenance, verified, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6, ?6)",
            params![
                id,
                project_id,
                title,
                safe_status.as_str(),
                provenance.as_str(),
                now_str
            ],
        )?;
        Self::get_work_locked(&conn, &id)?.ok_or_else(|| GovernorError::WorkNotFound(id))
    }

    /// Attach real execution evidence and transition to `Completed` ONLY if verified;
    /// otherwise transitions to `Failed` or `Unverified`.
    pub fn record_execution_outcome(
        &self,
        work_id: &str,
        evidence: &ExecutionEvidence,
    ) -> Result<WorkRecord> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let has_ref = evidence
            .artifact_ref
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || evidence
                .source_ref
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());

        let status = if !evidence.verified {
            if evidence.execution_id.trim().is_empty() {
                WorkStatus::Unverified
            } else {
                WorkStatus::Failed
            }
        } else if evidence.execution_id.trim().is_empty()
            || evidence.observed_outcome.trim().is_empty()
            || !has_ref
        {
            WorkStatus::Unverified
        } else {
            WorkStatus::Completed
        };

        let changed = conn.execute(
            "UPDATE work_records SET
                status = ?1,
                execution_id = ?2,
                tool_name = ?3,
                observed_outcome = ?4,
                artifact_ref = ?5,
                source_ref = ?6,
                verified = ?7,
                updated_at = ?8
             WHERE id = ?9",
            params![
                status.as_str(),
                evidence.execution_id,
                evidence.tool_name,
                evidence.observed_outcome,
                evidence.artifact_ref,
                evidence.source_ref,
                i32::from(status == WorkStatus::Completed),
                evidence.timestamp.to_rfc3339(),
                work_id,
            ],
        )?;
        if changed == 0 {
            return Err(GovernorError::WorkNotFound(work_id.to_string()));
        }
        Self::get_work_locked(&conn, work_id)?
            .ok_or_else(|| GovernorError::WorkNotFound(work_id.to_string()))
    }

    /// Read the active persisted retention policy.
    pub fn retention_policy(&self) -> Result<RetentionPolicy> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::retention_policy_locked(&conn)
    }

    /// Update and persist the retention policy, rejecting untrusted/non-user actors and invalid configs.
    pub fn set_retention_policy(
        &self,
        mut policy: RetentionPolicy,
        grant: Option<&ExplicitUserGrant>,
        actor: &str,
        now: DateTime<Utc>,
    ) -> Result<RetentionPolicy> {
        if !is_trusted_user_actor(actor) {
            return Err(GovernorError::RetentionDenied(format!(
                "untrusted or non-user actor '{actor}' cannot modify retention policy"
            )));
        }
        policy.validate()?;

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let tx = if let Some(g) = grant {
            let (tx, _rec) = Self::validate_delete_grant_locked(tx, g, now)?;
            tx
        } else {
            tx
        };

        let current = Self::retention_policy_locked(&tx)?;
        policy.policy_version = current.policy_version.saturating_add(1);
        let policy_json = serde_json::to_string(&policy)?;
        tx.execute(
            "INSERT INTO retention_policies (policy_version, enabled, policy_json, updated_by, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                i64::try_from(policy.policy_version).map_err(|_| {
                    GovernorError::InvalidRetentionPolicy("policy_version overflow".to_string())
                })?,
                i32::from(policy.enabled),
                policy_json,
                actor.trim(),
                now.to_rfc3339(),
            ],
        )?;
        tx.commit()?;
        Ok(policy)
    }

    /// Disable the retention policy, zero all deletion quotas, and bump `policy_version`.
    pub fn revoke_retention_policy(&self, now: DateTime<Utc>) -> Result<RetentionPolicy> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let mut policy = Self::retention_policy_locked(&tx)?;
        policy.policy_version = policy.policy_version.saturating_add(1);
        policy.enabled = false;
        policy.max_records_per_sweep = 0;
        policy.max_uncompressed_bytes_per_sweep = 0;
        policy.max_fraction_bps_per_sweep = 0;
        policy.max_uncompressed_bytes_per_24h = 0;
        policy.allow_pinned = false;

        let policy_json = serde_json::to_string(&policy)?;
        tx.execute(
            "INSERT INTO retention_policies (policy_version, enabled, policy_json, updated_by, updated_at)
             VALUES (?1, 0, ?2, 'revoked', ?3)",
            params![
                i64::try_from(policy.policy_version).map_err(|_| {
                    GovernorError::InvalidRetentionPolicy("policy_version overflow".to_string())
                })?,
                policy_json,
                now.to_rfc3339(),
            ],
        )?;
        tx.commit()?;
        Ok(policy)
    }

    /// Inspect rolling 24-hour retention quota usage and remaining allowance.
    pub fn retention_quota_status(&self, now: DateTime<Utc>) -> Result<RetentionQuotaStatus> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let policy = Self::retention_policy_locked(&conn)?;
        let (used_bytes_24h, reserved_bytes_24h) = Self::quota_usage_24h_locked(&conn, now)?;
        let consumed = used_bytes_24h.saturating_add(reserved_bytes_24h);
        let remaining_bytes_24h = policy
            .max_uncompressed_bytes_per_24h
            .saturating_sub(consumed);
        Ok(RetentionQuotaStatus {
            policy_version: policy.policy_version,
            enabled: policy.enabled,
            used_bytes_24h,
            reserved_bytes_24h,
            remaining_bytes_24h,
            max_bytes_24h: policy.max_uncompressed_bytes_per_24h,
        })
    }

    /// Validate a proposed deletion plan against the active policy and atomically reserve quota.
    #[allow(clippy::too_many_lines)]
    pub fn authorize_retention_plan(
        &self,
        plan: &DeletionPlan,
        now: DateTime<Utc>,
    ) -> Result<DeletionPermit> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let policy = Self::retention_policy_locked(&tx)?;
        if !policy.enabled {
            return Err(GovernorError::RetentionDenied(
                "retention policy is disabled".to_string(),
            ));
        }
        if plan.explicit_forget {
            return Err(GovernorError::RetentionDenied(
                "explicit_forget plan must use authorize_explicit_forget".to_string(),
            ));
        }
        if plan.policy_version != policy.policy_version {
            return Err(GovernorError::RetentionDenied(format!(
                "stale deletion plan: plan policy_version {} != active {}",
                plan.policy_version, policy.policy_version
            )));
        }
        if plan.items.is_empty() {
            return Err(GovernorError::RetentionDenied(
                "deletion plan contains no items".to_string(),
            ));
        }
        if policy.max_records_per_sweep == 0 {
            return Err(GovernorError::RetentionDenied(
                "max_records_per_sweep is 0 (no deletion allowed)".to_string(),
            ));
        }
        if policy.max_uncompressed_bytes_per_sweep == 0 {
            return Err(GovernorError::RetentionDenied(
                "max_uncompressed_bytes_per_sweep is 0 (no deletion allowed)".to_string(),
            ));
        }
        if policy.max_fraction_bps_per_sweep == 0 {
            return Err(GovernorError::RetentionDenied(
                "max_fraction_bps_per_sweep is 0 (no deletion allowed)".to_string(),
            ));
        }
        if policy.max_uncompressed_bytes_per_24h == 0 {
            return Err(GovernorError::RetentionDenied(
                "max_uncompressed_bytes_per_24h is 0 (no deletion allowed)".to_string(),
            ));
        }

        let mut seen_ids = HashSet::with_capacity(plan.items.len());
        let mut sum_bytes: u64 = 0;
        for item in &plan.items {
            if !seen_ids.insert(item.record_id.as_str()) {
                return Err(GovernorError::RetentionDenied(format!(
                    "duplicate record_id '{}' in deletion plan",
                    item.record_id
                )));
            }
            if item.pinned && !policy.allow_pinned {
                return Err(GovernorError::RetentionDenied(format!(
                    "record '{}' is pinned and allow_pinned is false",
                    item.record_id
                )));
            }
            if item.age_secs < policy.min_age_secs {
                return Err(GovernorError::RetentionDenied(format!(
                    "record '{}' age ({}s) is below min_age_secs ({}s)",
                    item.record_id, item.age_secs, policy.min_age_secs
                )));
            }
            if !policy.eligible_classes.is_empty()
                && !policy
                    .eligible_classes
                    .iter()
                    .any(|c| c == &item.store_kind)
            {
                return Err(GovernorError::RetentionDenied(format!(
                    "record '{}' store_kind '{}' is not in eligible_classes",
                    item.record_id, item.store_kind
                )));
            }
            sum_bytes = sum_bytes
                .checked_add(item.uncompressed_bytes)
                .ok_or_else(|| {
                    GovernorError::RetentionDenied("plan byte total overflow".to_string())
                })?;
        }

        if sum_bytes != plan.total_uncompressed_bytes {
            return Err(GovernorError::RetentionDenied(format!(
                "plan total_uncompressed_bytes ({}) does not match item sum ({sum_bytes})",
                plan.total_uncompressed_bytes
            )));
        }

        let record_count = u64::try_from(plan.items.len()).unwrap_or(u64::MAX);
        if record_count > policy.max_records_per_sweep {
            return Err(GovernorError::RetentionDenied(format!(
                "plan record count ({record_count}) exceeds max_records_per_sweep ({})",
                policy.max_records_per_sweep
            )));
        }
        if sum_bytes > policy.max_uncompressed_bytes_per_sweep {
            return Err(GovernorError::RetentionDenied(format!(
                "plan bytes ({sum_bytes}) exceeds max_uncompressed_bytes_per_sweep ({})",
                policy.max_uncompressed_bytes_per_sweep
            )));
        }

        let max_fraction_records = (u128::from(plan.eligible_snapshot_count)
            * u128::from(policy.max_fraction_bps_per_sweep))
            / 10_000u128;
        if u128::from(record_count) > max_fraction_records {
            return Err(GovernorError::RetentionDenied(format!(
                "plan record count ({record_count}) exceeds fraction cap ({max_fraction_records} of {} eligible at {} bps)",
                plan.eligible_snapshot_count, policy.max_fraction_bps_per_sweep
            )));
        }

        let (used_24h, reserved_24h) = Self::quota_usage_24h_locked(&tx, now)?;
        let projected_24h = used_24h
            .checked_add(reserved_24h)
            .and_then(|v| v.checked_add(sum_bytes))
            .ok_or_else(|| {
                GovernorError::RetentionDenied("24h quota arithmetic overflow".to_string())
            })?;
        if projected_24h > policy.max_uncompressed_bytes_per_24h {
            return Err(GovernorError::RetentionDenied(format!(
                "24h quota exceeded: used ({used_24h}) + reserved ({reserved_24h}) + requested ({sum_bytes}) = {projected_24h} > max ({})",
                policy.max_uncompressed_bytes_per_24h
            )));
        }

        let permit =
            Self::reserve_permit_locked(&tx, policy.policy_version, plan, sum_bytes, false, now)?;
        tx.commit()?;
        Ok(permit)
    }

    /// Authorize an explicit user forget plan backed by a valid `ExplicitUserGrant`.
    pub fn authorize_explicit_forget(
        &self,
        plan: &DeletionPlan,
        grant: &ExplicitUserGrant,
        now: DateTime<Utc>,
    ) -> Result<DeletionPermit> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let policy = Self::retention_policy_locked(&tx)?;
        if plan.items.is_empty() {
            return Err(GovernorError::RetentionDenied(
                "explicit forget plan contains no items".to_string(),
            ));
        }

        let mut seen_ids = HashSet::with_capacity(plan.items.len());
        let mut sum_bytes: u64 = 0;
        for item in &plan.items {
            if !seen_ids.insert(item.record_id.as_str()) {
                return Err(GovernorError::RetentionDenied(format!(
                    "duplicate record_id '{}' in explicit forget plan",
                    item.record_id
                )));
            }
            if item.pinned && !policy.allow_pinned {
                return Err(GovernorError::RetentionDenied(format!(
                    "record '{}' is pinned and allow_pinned is false",
                    item.record_id
                )));
            }
            sum_bytes = sum_bytes
                .checked_add(item.uncompressed_bytes)
                .ok_or_else(|| {
                    GovernorError::RetentionDenied("plan byte total overflow".to_string())
                })?;
        }

        if sum_bytes != plan.total_uncompressed_bytes {
            return Err(GovernorError::RetentionDenied(format!(
                "plan total_uncompressed_bytes ({}) does not match item sum ({sum_bytes})",
                plan.total_uncompressed_bytes
            )));
        }

        let (tx, rec) = Self::validate_delete_grant_locked(tx, grant, now)?;
        let expected_target = grant.target_id.as_deref().unwrap_or(&rec.target_id);
        let scope_matches = plan.plan_id == expected_target
            || (plan.items.len() == 1 && plan.items[0].record_id == expected_target);
        if !scope_matches {
            return Err(GovernorError::InvalidApproval(
                grant.approval_id.clone(),
                format!("explicit forget scope mismatch for target '{expected_target}'"),
            ));
        }
        if let Some(expected_hash) = grant.target_hash.as_deref() {
            if rec.target_hash != expected_hash {
                return Err(GovernorError::InvalidApproval(
                    grant.approval_id.clone(),
                    format!(
                        "target_hash mismatch: approved '{}' vs grant '{expected_hash}'",
                        rec.target_hash
                    ),
                ));
            }
        }
        for item in &plan.items {
            if item.content_sha256 != rec.target_hash {
                return Err(GovernorError::InvalidApproval(
                    grant.approval_id.clone(),
                    format!(
                        "item '{}' content_sha256 '{}' does not match approved target_hash '{}'",
                        item.record_id, item.content_sha256, rec.target_hash
                    ),
                ));
            }
        }

        let permit =
            Self::reserve_permit_locked(&tx, policy.policy_version, plan, sum_bytes, true, now)?;
        tx.commit()?;
        Ok(permit)
    }

    /// Commit a reserved deletion permit and record content-free manifest entries.
    pub fn complete_deletion_permit(
        &self,
        permit: &DeletionPermit,
        manifest_entries: &[DeletionManifestEntry],
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let row: Option<(String, String)> = tx
            .query_row(
                "SELECT permit_id, status FROM retention_quota_ledger WHERE id = ?1",
                params![permit.reservation_id()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((stored_permit_id, status)) = row else {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                "reservation not found".to_string(),
            ));
        };
        if stored_permit_id != permit.permit_id() {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                "permit_id mismatch".to_string(),
            ));
        }
        if status != "reserved" {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                format!("permit status is '{status}', expected 'reserved'"),
            ));
        }

        let mut seen = HashSet::with_capacity(manifest_entries.len());
        for entry in manifest_entries {
            if !permit.contains_record(&entry.record_id) {
                return Err(GovernorError::InvalidRetentionPermit(
                    permit.permit_id().to_string(),
                    format!("record '{}' is not authorized by permit", entry.record_id),
                ));
            }
            if !seen.insert(entry.record_id.as_str()) {
                return Err(GovernorError::InvalidRetentionPermit(
                    permit.permit_id().to_string(),
                    format!("duplicate manifest entry for '{}'", entry.record_id),
                ));
            }
            if entry.policy_version != permit.policy_version() {
                return Err(GovernorError::InvalidRetentionPermit(
                    permit.permit_id().to_string(),
                    format!(
                        "manifest policy_version {} != permit {}",
                        entry.policy_version,
                        permit.policy_version()
                    ),
                ));
            }
            if entry.explicit_forget != permit.explicit_forget() {
                return Err(GovernorError::InvalidRetentionPermit(
                    permit.permit_id().to_string(),
                    "manifest explicit_forget flag does not match permit".to_string(),
                ));
            }
        }

        tx.execute(
            "UPDATE retention_quota_ledger SET status = 'committed', updated_at = ?1 WHERE id = ?2",
            params![now.to_rfc3339(), permit.reservation_id()],
        )?;

        for entry in manifest_entries {
            tx.execute(
                "INSERT INTO deletion_manifest (
                    record_id, store_kind, content_sha256, policy_version,
                    explicit_forget, deleted_at, reason
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    entry.record_id,
                    entry.store_kind,
                    entry.content_sha256,
                    i64::try_from(entry.policy_version).unwrap_or(i64::MAX),
                    i32::from(entry.explicit_forget),
                    entry.deleted_at.to_rfc3339(),
                    entry.reason,
                ],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Release an unused or failed deletion permit reservation.
    pub fn release_deletion_permit(
        &self,
        permit: &DeletionPermit,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let row: Option<(String, String)> = tx
            .query_row(
                "SELECT permit_id, status FROM retention_quota_ledger WHERE id = ?1",
                params![permit.reservation_id()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((stored_permit_id, status)) = row else {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                "reservation not found".to_string(),
            ));
        };
        if stored_permit_id != permit.permit_id() {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                "permit_id mismatch".to_string(),
            ));
        }
        if status != "reserved" {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                format!("permit status is '{status}', expected 'reserved'"),
            ));
        }

        tx.execute(
            "UPDATE retention_quota_ledger SET status = 'released', updated_at = ?1 WHERE id = ?2",
            params![now.to_rfc3339(), permit.reservation_id()],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// List recent content-free deletion manifest entries (newest first).
    pub fn list_deletion_manifest(&self, limit: usize) -> Result<Vec<DeletionManifestEntry>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT record_id, store_kind, content_sha256, policy_version,
                    explicit_forget, deleted_at, reason
             FROM deletion_manifest
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![i64::try_from(limit).unwrap_or(i64::MAX)], |r| {
            let pv: i64 = r.get(3)?;
            let ef: i32 = r.get(4)?;
            let dt_raw: String = r.get(5)?;
            Ok(DeletionManifestEntry {
                record_id: r.get(0)?,
                store_kind: r.get(1)?,
                content_sha256: r.get(2)?,
                policy_version: u64::try_from(pv.max(0)).unwrap_or(0),
                explicit_forget: ef != 0,
                deleted_at: parse_ts(&dt_raw).unwrap_or_else(Utc::now),
                reason: r.get(6)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Check whether `record_id` has been recorded as deleted in the manifest.
    pub fn is_deleted_in_manifest(&self, record_id: &str) -> Result<bool> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let exists: Option<i32> = conn
            .query_row(
                "SELECT 1 FROM deletion_manifest WHERE record_id = ?1 LIMIT 1",
                params![record_id],
                |r| r.get(0),
            )
            .optional()?;
        Ok(exists.is_some())
    }

    /// Create a hot `SQLite` backup at `dest_path`.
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

    fn retention_policy_locked(conn: &Connection) -> Result<RetentionPolicy> {
        let raw: Option<String> = conn
            .query_row(
                "SELECT policy_json FROM retention_policies ORDER BY policy_version DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        match raw {
            Some(json) => Ok(serde_json::from_str(&json)?),
            None => Ok(RetentionPolicy::default()),
        }
    }

    fn quota_usage_24h_locked(conn: &Connection, now: DateTime<Utc>) -> Result<(u64, u64)> {
        let cutoff_ms = (now - Duration::hours(24)).timestamp_millis();
        let used_raw: i64 = conn.query_row(
            "SELECT COALESCE(SUM(bytes), 0)
             FROM retention_quota_ledger
             WHERE status = 'committed' AND created_at_ms > ?1",
            params![cutoff_ms],
            |r| r.get(0),
        )?;
        let reserved_raw: i64 = conn.query_row(
            "SELECT COALESCE(SUM(bytes), 0)
             FROM retention_quota_ledger
             WHERE status = 'reserved' AND created_at_ms > ?1",
            params![cutoff_ms],
            |r| r.get(0),
        )?;
        Ok((
            u64::try_from(used_raw.max(0)).unwrap_or(0),
            u64::try_from(reserved_raw.max(0)).unwrap_or(0),
        ))
    }

    fn validate_delete_grant_locked<'a>(
        tx: rusqlite::Transaction<'a>,
        grant: &ExplicitUserGrant,
        now: DateTime<Utc>,
    ) -> Result<(rusqlite::Transaction<'a>, ApprovalRecord)> {
        let rec = Self::get_approval_locked(&tx, &grant.approval_id)?
            .ok_or_else(|| GovernorError::ApprovalNotFound(grant.approval_id.clone()))?;
        if rec.status != ApprovalStatus::Approved {
            return Err(GovernorError::InvalidApproval(
                grant.approval_id.clone(),
                format!("approval status is {:?}, expected Approved", rec.status),
            ));
        }
        if let Some(valid_until) = rec.valid_until {
            if now > valid_until {
                tx.execute(
                    "UPDATE approval_requests SET status = 'expired' WHERE id = ?1",
                    params![grant.approval_id],
                )?;
                tx.commit()?;
                return Err(GovernorError::InvalidApproval(
                    grant.approval_id.clone(),
                    "approval expired".to_string(),
                ));
            }
        }
        if !rec.categories.contains(&ApprovalCategory::Delete) {
            return Err(GovernorError::InvalidApproval(
                grant.approval_id.clone(),
                "approval does not authorize Delete category".to_string(),
            ));
        }
        if let Some(gtid) = grant.target_id.as_deref() {
            if rec.target_id != gtid {
                return Err(GovernorError::InvalidApproval(
                    grant.approval_id.clone(),
                    format!(
                        "target_id mismatch: approved '{}' vs grant '{gtid}'",
                        rec.target_id
                    ),
                ));
            }
        }
        if rec.one_time {
            tx.execute(
                "UPDATE approval_requests SET status = ?1 WHERE id = ?2",
                params![ApprovalStatus::Consumed.as_str(), grant.approval_id],
            )?;
        }
        Ok((tx, rec))
    }

    fn reserve_permit_locked(
        tx: &Connection,
        policy_version: u64,
        plan: &DeletionPlan,
        total_bytes: u64,
        explicit_forget: bool,
        now: DateTime<Utc>,
    ) -> Result<DeletionPermit> {
        let reservation_id = Uuid::now_v7().to_string();
        let permit_id = Uuid::now_v7().to_string();
        let bytes_i64 = i64::try_from(total_bytes).map_err(|_| {
            GovernorError::RetentionDenied("byte count exceeds SQLite integer range".to_string())
        })?;
        let pv_i64 = i64::try_from(policy_version).map_err(|_| {
            GovernorError::RetentionDenied(
                "policy_version exceeds SQLite integer range".to_string(),
            )
        })?;
        let now_str = now.to_rfc3339();
        tx.execute(
            "INSERT INTO retention_quota_ledger (
                id, permit_id, policy_version, bytes, status, explicit_forget,
                created_at, created_at_ms, updated_at
             ) VALUES (?1, ?2, ?3, ?4, 'reserved', ?5, ?6, ?7, ?6)",
            params![
                reservation_id,
                permit_id,
                pv_i64,
                bytes_i64,
                i32::from(explicit_forget),
                now_str,
                now.timestamp_millis(),
            ],
        )?;
        let record_ids = plan.items.iter().map(|i| i.record_id.clone()).collect();
        Ok(DeletionPermit::new(
            permit_id,
            reservation_id,
            policy_version,
            record_ids,
            total_bytes,
            explicit_forget,
            now,
        ))
    }

    fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<()> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let tmp_path = parent.join(format!(".tmp.{}", Uuid::now_v7()));
        std::fs::write(&tmp_path, data).map_err(|source| ClaraError::Io {
            path: tmp_path.display().to_string(),
            source,
        })?;
        if let Err(source) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(GovernorError::from(ClaraError::Io {
                path: path.display().to_string(),
                source,
            }));
        }
        Ok(())
    }

    fn row_to_approval(r: &rusqlite::Row<'_>) -> rusqlite::Result<ApprovalRecord> {
        let cats_json: String = r.get(1)?;
        let effects_json: String = r.get(14)?;
        let valid_until_raw: Option<String> = r.get(10)?;
        let status_raw: String = r.get(13)?;
        let created_raw: String = r.get(15)?;
        let decided_raw: Option<String> = r.get(16)?;
        Ok(ApprovalRecord {
            id: r.get(0)?,
            categories: serde_json::from_str(&cats_json).unwrap_or_default(),
            action_kind: r.get(2)?,
            target_id: r.get(3)?,
            target_hash: r.get(4)?,
            service_or_payee: r.get(5)?,
            purpose: r.get(6)?,
            currency: r.get(7)?,
            max_amount: r.get(8)?,
            amount_reserved: r.get(9)?,
            valid_until: valid_until_raw.as_deref().and_then(parse_ts),
            recurring: r.get::<_, i32>(11)? != 0,
            one_time: r.get::<_, i32>(12)? != 0,
            status: ApprovalStatus::from_db_str(&status_raw).unwrap_or(ApprovalStatus::Pending),
            proposed_effects: serde_json::from_str(&effects_json).unwrap_or_default(),
            created_at: parse_ts(&created_raw).unwrap_or_else(Utc::now),
            decided_at: decided_raw.as_deref().and_then(parse_ts),
            decided_by: r.get(17)?,
        })
    }

    fn get_approval_locked(conn: &Connection, id: &str) -> Result<Option<ApprovalRecord>> {
        conn.query_row(
            "SELECT id, categories_json, action_kind, target_id, target_hash,
                    service_or_payee, purpose, currency, max_amount, amount_reserved,
                    valid_until, recurring, one_time, status, proposed_effects_json,
                    created_at, decided_at, decided_by
             FROM approval_requests WHERE id = ?1",
            params![id],
            Self::row_to_approval,
        )
        .optional()
        .map_err(GovernorError::from)
    }

    fn get_work_locked(conn: &Connection, id: &str) -> Result<Option<WorkRecord>> {
        conn.query_row(
            "SELECT id, project_id, title, status, provenance, execution_id,
                    tool_name, observed_outcome, artifact_ref, source_ref, verified,
                    created_at, updated_at
             FROM work_records WHERE id = ?1",
            params![id],
            |r| {
                let status_raw: String = r.get(3)?;
                let prov_raw: String = r.get(4)?;
                let created_raw: String = r.get(11)?;
                let updated_raw: String = r.get(12)?;
                Ok(WorkRecord {
                    id: r.get(0)?,
                    project_id: r.get(1)?,
                    title: r.get(2)?,
                    status: WorkStatus::from_db_str(&status_raw).unwrap_or(WorkStatus::Unverified),
                    provenance: ProvenanceKind::from_db_str(&prov_raw)
                        .unwrap_or(ProvenanceKind::Factual),
                    execution_id: r.get(5)?,
                    tool_name: r.get(6)?,
                    observed_outcome: r.get(7)?,
                    artifact_ref: r.get(8)?,
                    source_ref: r.get(9)?,
                    verified: r.get::<_, i32>(10)? != 0,
                    created_at: parse_ts(&created_raw).unwrap_or_else(Utc::now),
                    updated_at: parse_ts(&updated_raw).unwrap_or_else(Utc::now),
                })
            },
        )
        .optional()
        .map_err(GovernorError::from)
    }
}

fn parse_ts(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw)
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn is_trusted_user_actor(actor: &str) -> bool {
    matches!(
        actor.trim().to_ascii_lowercase().as_str(),
        "user" | "david" | "ui" | "owner" | "human"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DeletionPlanItem;
    use chrono::Duration;

    fn make_item(id: &str, content_sha256: &str) -> DeletionPlanItem {
        DeletionPlanItem {
            record_id: id.to_string(),
            store_kind: "context_turn".to_string(),
            revision: 1,
            uncompressed_bytes: 128,
            content_sha256: content_sha256.to_string(),
            pinned: false,
            age_secs: 60,
            dependencies: Vec::new(),
        }
    }

    #[test]
    fn authorize_explicit_forget_rejects_hash_mismatch_when_grant_hash_is_none() {
        let store = GovernorStore::open_in_memory().unwrap();
        let now = Utc::now();

        let app = store
            .request_approval_dedup(
                &NewApprovalRequest {
                    categories: vec![ApprovalCategory::Delete],
                    action_kind: "explicit_forget".to_string(),
                    target_id: "rec-1".to_string(),
                    target_hash: "expected-sha256".to_string(),
                    service_or_payee: None,
                    purpose: "forget rec-1".to_string(),
                    currency: None,
                    max_amount: None,
                    valid_until: None,
                    recurring: false,
                    one_time: true,
                    proposed_effects: vec!["delete rec-1".to_string()],
                },
                now,
            )
            .unwrap();
        store.decide_approval(&app.id, true, "David", now).unwrap();

        let grant = ExplicitUserGrant {
            approval_id: app.id.clone(),
            target_id: None,
            target_hash: None,
            idempotency_key: "idem-1".to_string(),
            reserve_amount: 0.0,
        };

        // Single-item plan with mismatched content_sha256 must be rejected even when grant.target_hash is None.
        let single_mismatch = DeletionPlan {
            plan_id: "plan-single".to_string(),
            policy_version: 1,
            eligible_snapshot_count: 1,
            items: vec![make_item("rec-1", "wrong-sha256")],
            excluded_ids: Vec::new(),
            total_uncompressed_bytes: 128,
            reason: "explicit forget".to_string(),
            explicit_forget: true,
            created_at: now,
        };
        let err = store
            .authorize_explicit_forget(&single_mismatch, &grant, now)
            .unwrap_err();
        assert!(matches!(err, GovernorError::InvalidApproval(_, _)));

        // Multi-item plan where one item has a mismatched hash must also be rejected.
        let multi_app = store
            .request_approval_dedup(
                &NewApprovalRequest {
                    categories: vec![ApprovalCategory::Delete],
                    action_kind: "explicit_forget".to_string(),
                    target_id: "plan-multi".to_string(),
                    target_hash: "expected-sha256".to_string(),
                    service_or_payee: None,
                    purpose: "forget batch".to_string(),
                    currency: None,
                    max_amount: None,
                    valid_until: None,
                    recurring: false,
                    one_time: true,
                    proposed_effects: vec!["delete batch".to_string()],
                },
                now,
            )
            .unwrap();
        store
            .decide_approval(&multi_app.id, true, "David", now)
            .unwrap();

        let multi_grant = ExplicitUserGrant {
            approval_id: multi_app.id,
            target_id: None,
            target_hash: None,
            idempotency_key: "idem-2".to_string(),
            reserve_amount: 0.0,
        };
        let multi_mismatch = DeletionPlan {
            plan_id: "plan-multi".to_string(),
            policy_version: 1,
            eligible_snapshot_count: 2,
            items: vec![
                make_item("rec-a", "expected-sha256"),
                make_item("rec-b", "tampered-sha256"),
            ],
            excluded_ids: Vec::new(),
            total_uncompressed_bytes: 256,
            reason: "explicit forget".to_string(),
            explicit_forget: true,
            created_at: now,
        };
        let err = store
            .authorize_explicit_forget(&multi_mismatch, &multi_grant, now)
            .unwrap_err();
        assert!(matches!(err, GovernorError::InvalidApproval(_, _)));
    }

    #[test]
    fn expired_delete_grant_persists_expired_status() {
        let store = GovernorStore::open_in_memory().unwrap();
        let created = Utc::now();
        let valid_until = created + Duration::seconds(30);
        let after_expiry = valid_until + Duration::seconds(1);

        let app = store
            .request_approval_dedup(
                &NewApprovalRequest {
                    categories: vec![ApprovalCategory::Delete],
                    action_kind: "explicit_forget".to_string(),
                    target_id: "rec-exp".to_string(),
                    target_hash: "sha-exp".to_string(),
                    service_or_payee: None,
                    purpose: "forget rec-exp".to_string(),
                    currency: None,
                    max_amount: None,
                    valid_until: Some(valid_until),
                    recurring: false,
                    one_time: true,
                    proposed_effects: vec!["delete rec-exp".to_string()],
                },
                created,
            )
            .unwrap();
        store
            .decide_approval(&app.id, true, "David", created)
            .unwrap();

        let grant = ExplicitUserGrant {
            approval_id: app.id.clone(),
            target_id: Some("rec-exp".to_string()),
            target_hash: Some("sha-exp".to_string()),
            idempotency_key: "idem-exp".to_string(),
            reserve_amount: 0.0,
        };
        let plan = DeletionPlan {
            plan_id: "plan-exp".to_string(),
            policy_version: 1,
            eligible_snapshot_count: 1,
            items: vec![make_item("rec-exp", "sha-exp")],
            excluded_ids: Vec::new(),
            total_uncompressed_bytes: 128,
            reason: "explicit forget".to_string(),
            explicit_forget: true,
            created_at: after_expiry,
        };

        let err = store
            .authorize_explicit_forget(&plan, &grant, after_expiry)
            .unwrap_err();
        assert!(matches!(err, GovernorError::InvalidApproval(_, _)));

        let stored = store.get_approval(&app.id).unwrap().unwrap();
        assert_eq!(stored.status, ApprovalStatus::Expired);
    }
}
