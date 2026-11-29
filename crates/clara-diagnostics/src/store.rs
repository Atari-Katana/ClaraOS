//! Durable `SQLite` + JSONL + atomic JSON report persistence for `clara-diagnostics`.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};

use crate::error::{DiagnosticsError, Result};
use crate::repairs::{RepairActionKind, RepairPlan, RepairPlanStatus};
use crate::types::{
    compute_aggregate, CheckOutcome, CheckResult, DiagnosticProgressEvent, DiagnosticRunRecord,
    EvidenceKind, RunAggregate, RunProfile, DIAGNOSTICS_SCHEMA_VERSION,
};

/// Supported report export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// Machine-readable JSON report.
    Json,
    /// Human-readable Markdown summary.
    Markdown,
    /// CI-compatible `JUnit` XML report.
    JunitXml,
}

impl std::str::FromStr for ExportFormat {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "md" | "markdown" => Ok(Self::Markdown),
            "junit" | "xml" | "junit-xml" | "junitxml" => Ok(Self::JunitXml),
            other => Err(format!("unknown export format '{other}'")),
        }
    }
}

/// Durable diagnostics store backed by `SQLite` WAL, `events.jsonl`, and atomic JSON reports.
pub struct DiagnosticsStore {
    root_dir: PathBuf,
    conn: Mutex<Connection>,
}

impl DiagnosticsStore {
    /// Open (or initialize) the diagnostics store at `dir` (typically `paths.state_dir.join("diagnostics")`).
    ///
    /// Automatically reconciles any orphaned `running` runs from a prior crash/restart
    /// as [`RunAggregate::Incomplete`] with `stale_reason = "interrupted_by_restart"`.
    pub fn open(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir).map_err(|source| DiagnosticsError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let reports_dir = dir.join("reports");
        fs::create_dir_all(&reports_dir).map_err(|source| DiagnosticsError::Io {
            path: reports_dir.display().to_string(),
            source,
        })?;

        let db_path = dir.join("diagnostics.sqlite3");
        let conn = Connection::open(&db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS diagnostic_runs (
                run_id TEXT PRIMARY KEY,
                parent_run_id TEXT,
                parent_repair_id TEXT,
                profile TEXT NOT NULL,
                aggregate TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                elapsed_ms INTEGER NOT NULL,
                planned_checks_json TEXT NOT NULL,
                source_root TEXT,
                source_revision TEXT,
                config_hash TEXT NOT NULL,
                hardware_summary TEXT NOT NULL,
                stale_reason TEXT
            );
            CREATE TABLE IF NOT EXISTS diagnostic_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                check_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                evidence_kind TEXT NOT NULL,
                observed TEXT NOT NULL,
                expected TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                reason_code TEXT,
                command_args_json TEXT NOT NULL,
                exit_code INTEGER,
                redacted_output TEXT NOT NULL,
                artifact_hashes_json TEXT NOT NULL,
                next_action TEXT,
                FOREIGN KEY(run_id) REFERENCES diagnostic_runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_diagnostic_results_run_id
                ON diagnostic_results(run_id);
            CREATE TABLE IF NOT EXISTS repair_plans (
                plan_id TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                finding_id TEXT,
                target_path TEXT NOT NULL,
                target_hash_before TEXT NOT NULL,
                preserved_backup_path TEXT,
                proposed_summary TEXT NOT NULL,
                effects_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS repair_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id TEXT NOT NULL,
                action TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT NOT NULL,
                verification_run_id TEXT,
                recorded_at TEXT NOT NULL
            );",
        )?;

        let store = Self {
            root_dir: dir.to_path_buf(),
            conn: Mutex::new(conn),
        };
        store.reconcile_orphaned_runs()?;
        Ok(store)
    }

    /// Root directory of this store.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Path to the underlying `SQLite` database.
    #[must_use]
    pub fn db_path(&self) -> PathBuf {
        self.root_dir.join("diagnostics.sqlite3")
    }

    fn reconcile_orphaned_runs(&self) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let orphaned_ids: Vec<String> = {
            let conn = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt =
                conn.prepare("SELECT run_id FROM diagnostic_runs WHERE status = 'running'")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            let mut ids = Vec::new();
            for row in rows {
                ids.push(row?);
            }
            if !ids.is_empty() {
                conn.execute(
                    "UPDATE diagnostic_runs
                     SET status = 'incomplete',
                         aggregate = ?1,
                         stale_reason = 'interrupted_by_restart',
                         ended_at = COALESCE(ended_at, ?2)
                     WHERE status = 'running'",
                    params![serde_json::to_string(&RunAggregate::Incomplete)?, now,],
                )?;
            }
            ids
        };

        for run_id in orphaned_ids {
            let _ = self.append_event_json(&serde_json::json!({
                "event": "RunReconciled",
                "run_id": run_id,
                "aggregate": "Incomplete",
                "stale_reason": "interrupted_by_restart",
                "timestamp": Utc::now().to_rfc3339(),
            }));
        }
        Ok(())
    }

    /// Persist the start of a diagnostic run (`status = 'running'`).
    pub fn begin_run(&self, record: &DiagnosticRunRecord) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO diagnostic_runs (
                run_id, parent_run_id, parent_repair_id, profile, aggregate, status,
                started_at, ended_at, elapsed_ms, planned_checks_json,
                source_root, source_revision, config_hash, hardware_summary, stale_reason
            ) VALUES (?1, ?2, ?3, ?4, ?5, 'running', ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                record.run_id,
                record.parent_run_id,
                record.parent_repair_id,
                serde_json::to_string(&record.profile)?,
                serde_json::to_string(&record.aggregate)?,
                record.started_at.to_rfc3339(),
                record.ended_at.map(|t| t.to_rfc3339()),
                i64::try_from(record.elapsed_ms).unwrap_or(i64::MAX),
                serde_json::to_string(&record.planned_checks)?,
                record.source_root.as_ref().map(|p| p.display().to_string()),
                record.source_revision,
                record.config_hash,
                record.hardware_summary,
                record.stale_reason,
            ],
        )?;
        drop(conn);

        self.append_progress_event(&DiagnosticProgressEvent::RunStarted {
            run_id: record.run_id.clone(),
            profile: record.profile,
            planned_count: record.planned_checks.len(),
        })?;
        Ok(())
    }

    /// Persist an individual check result and append to `events.jsonl`.
    pub fn record_check_result(
        &self,
        run_id: &str,
        result: &CheckResult,
        index: usize,
        total: usize,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO diagnostic_results (
                run_id, check_id, attempt, outcome, evidence_kind, observed, expected,
                duration_ms, reason_code, command_args_json, exit_code, redacted_output,
                artifact_hashes_json, next_action
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                run_id,
                result.check_id,
                i64::from(result.attempt),
                serde_json::to_string(&result.outcome)?,
                serde_json::to_string(&result.evidence_kind)?,
                result.observed,
                result.expected,
                i64::try_from(result.duration_ms).unwrap_or(i64::MAX),
                result.reason_code,
                serde_json::to_string(&result.command_args)?,
                result.exit_code,
                result.redacted_output,
                serde_json::to_string(&result.artifact_hashes)?,
                result.next_action,
            ],
        )?;
        drop(conn);

        self.append_progress_event(&DiagnosticProgressEvent::CheckCompleted {
            run_id: run_id.to_string(),
            result: result.clone(),
            index,
            total,
        })?;
        Ok(())
    }

    /// Finalize a diagnostic run, write atomic `reports/<run_id>.json`, and append `RunFinished`.
    pub fn finish_run(&self, record: &DiagnosticRunRecord) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE diagnostic_runs
             SET aggregate = ?1,
                 status = 'finished',
                 ended_at = ?2,
                 elapsed_ms = ?3,
                 stale_reason = ?4
             WHERE run_id = ?5",
            params![
                serde_json::to_string(&record.aggregate)?,
                record.ended_at.map(|t| t.to_rfc3339()),
                i64::try_from(record.elapsed_ms).unwrap_or(i64::MAX),
                record.stale_reason,
                record.run_id,
            ],
        )?;
        drop(conn);

        let report_path = self
            .root_dir
            .join("reports")
            .join(format!("{}.json", record.run_id));
        let json = serde_json::to_string_pretty(record)?;
        write_atomic(&report_path, json.as_bytes())?;

        self.append_progress_event(&DiagnosticProgressEvent::RunFinished {
            run_id: record.run_id.clone(),
            aggregate: record.aggregate,
            elapsed_ms: record.elapsed_ms,
        })?;
        Ok(())
    }

    /// Load a single [`DiagnosticRunRecord`] by `run_id`.
    #[allow(clippy::too_many_lines)]
    pub fn get_run(&self, run_id: &str) -> Result<Option<DiagnosticRunRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let row = conn
            .query_row(
                "SELECT run_id, parent_run_id, parent_repair_id, profile, aggregate,
                        started_at, ended_at, elapsed_ms, planned_checks_json,
                        source_root, source_revision, config_hash, hardware_summary, stale_reason
                 FROM diagnostic_runs WHERE run_id = ?1",
                params![run_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<String>>(1)?,
                        r.get::<_, Option<String>>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, Option<String>>(6)?,
                        r.get::<_, i64>(7)?,
                        r.get::<_, String>(8)?,
                        r.get::<_, Option<String>>(9)?,
                        r.get::<_, Option<String>>(10)?,
                        r.get::<_, String>(11)?,
                        r.get::<_, String>(12)?,
                        r.get::<_, Option<String>>(13)?,
                    ))
                },
            )
            .optional()?;

        let Some((
            id,
            parent_run_id,
            parent_repair_id,
            profile_json,
            aggregate_json,
            started_str,
            ended_str,
            elapsed_ms,
            planned_json,
            source_root,
            source_revision,
            config_hash,
            hardware_summary,
            stale_reason,
        )) = row
        else {
            return Ok(None);
        };

        let mut stmt = conn.prepare(
            "SELECT check_id, attempt, outcome, evidence_kind, observed, expected,
                    duration_ms, reason_code, command_args_json, exit_code, redacted_output,
                    artifact_hashes_json, next_action
             FROM diagnostic_results WHERE run_id = ?1 ORDER BY id ASC",
        )?;
        let result_rows = stmt.query_map(params![&id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, Option<String>>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, Option<i32>>(9)?,
                r.get::<_, String>(10)?,
                r.get::<_, String>(11)?,
                r.get::<_, Option<String>>(12)?,
            ))
        })?;

        let mut results = Vec::new();
        for item in result_rows {
            let (
                check_id,
                attempt,
                outcome_json,
                evidence_json,
                observed,
                expected,
                duration_ms,
                reason_code,
                command_args_json,
                exit_code,
                redacted_output,
                artifact_hashes_json,
                next_action,
            ) = item?;
            results.push(CheckResult {
                check_id,
                attempt: u32::try_from(attempt).unwrap_or(1),
                outcome: serde_json::from_str::<CheckOutcome>(&outcome_json)?,
                evidence_kind: serde_json::from_str::<EvidenceKind>(&evidence_json)?,
                observed,
                expected,
                duration_ms: u64::try_from(duration_ms).unwrap_or(0),
                reason_code,
                command_args: serde_json::from_str::<Vec<String>>(&command_args_json)?,
                exit_code,
                redacted_output,
                artifact_hashes: serde_json::from_str::<BTreeMap<String, String>>(
                    &artifact_hashes_json,
                )?,
                next_action,
            });
        }

        let planned_checks: Vec<String> = serde_json::from_str(&planned_json)?;
        let profile: RunProfile = serde_json::from_str(&profile_json)?;
        let stored_aggregate: RunAggregate = serde_json::from_str(&aggregate_json)?;
        let aggregate = if stale_reason.is_some()
            || (results.is_empty() && stored_aggregate != RunAggregate::Passed)
        {
            stored_aggregate
        } else {
            compute_aggregate(&planned_checks, &results)
        };

        let started_at = DateTime::parse_from_rfc3339(&started_str)
            .map_or_else(|_| Utc::now(), |dt| dt.with_timezone(&Utc));
        let ended_at = ended_str.and_then(|s| {
            DateTime::parse_from_rfc3339(&s)
                .ok()
                .map(|dt| dt.with_timezone(&Utc))
        });

        Ok(Some(DiagnosticRunRecord {
            schema_version: DIAGNOSTICS_SCHEMA_VERSION,
            run_id: id,
            parent_run_id,
            parent_repair_id,
            profile,
            aggregate,
            started_at,
            ended_at,
            elapsed_ms: u64::try_from(elapsed_ms).unwrap_or(0),
            planned_checks,
            results,
            source_root: source_root.map(PathBuf::from),
            source_revision,
            config_hash,
            hardware_summary,
            stale_reason,
        }))
    }

    /// List recent run IDs (newest first).
    pub fn list_run_ids(&self, limit: usize) -> Result<Vec<String>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt =
            conn.prepare("SELECT run_id FROM diagnostic_runs ORDER BY started_at DESC LIMIT ?1")?;
        let rows = stmt.query_map(params![i64::try_from(limit).unwrap_or(100)], |r| {
            r.get::<_, String>(0)
        })?;
        let mut ids = Vec::new();
        for row in rows {
            ids.push(row?);
        }
        Ok(ids)
    }

    /// Persist a newly created [`RepairPlan`].
    pub fn save_repair_plan(&self, plan: &RepairPlan) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO repair_plans (
                plan_id, action, finding_id, target_path, target_hash_before,
                preserved_backup_path, proposed_summary, effects_json, status,
                created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                plan.plan_id,
                serde_json::to_string(&plan.action)?,
                plan.finding_id,
                plan.target_path.display().to_string(),
                plan.target_hash_before,
                plan.preserved_backup_path
                    .as_ref()
                    .map(|p| p.display().to_string()),
                plan.proposed_summary,
                serde_json::to_string(&plan.effects)?,
                serde_json::to_string(&plan.status)?,
                plan.created_at.to_rfc3339(),
                now,
            ],
        )?;
        Ok(())
    }

    /// Load a [`RepairPlan`] by `plan_id`.
    pub fn get_repair_plan(&self, plan_id: &str) -> Result<Option<RepairPlan>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let row = conn
            .query_row(
                "SELECT plan_id, action, finding_id, target_path, target_hash_before,
                        preserved_backup_path, proposed_summary, effects_json, status, created_at
                 FROM repair_plans WHERE plan_id = ?1",
                params![plan_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, Option<String>>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, Option<String>>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, String>(7)?,
                        r.get::<_, String>(8)?,
                        r.get::<_, String>(9)?,
                    ))
                },
            )
            .optional()?;

        let Some((
            id,
            action_json,
            finding_id,
            target_path,
            target_hash_before,
            preserved_backup_path,
            proposed_summary,
            effects_json,
            status_json,
            created_str,
        )) = row
        else {
            return Ok(None);
        };

        let created_at = DateTime::parse_from_rfc3339(&created_str)
            .map_or_else(|_| Utc::now(), |dt| dt.with_timezone(&Utc));

        Ok(Some(RepairPlan {
            plan_id: id,
            action: serde_json::from_str::<RepairActionKind>(&action_json)?,
            finding_id,
            target_path: PathBuf::from(target_path),
            target_hash_before,
            preserved_backup_path: preserved_backup_path.map(PathBuf::from),
            proposed_summary,
            effects: serde_json::from_str::<Vec<String>>(&effects_json)?,
            status: serde_json::from_str::<RepairPlanStatus>(&status_json)?,
            created_at,
        }))
    }

    /// Update the status (and optional preserved backup path) of a [`RepairPlan`].
    pub fn update_repair_plan_status(
        &self,
        plan_id: &str,
        status: RepairPlanStatus,
        preserved_backup_path: Option<&Path>,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "UPDATE repair_plans
             SET status = ?1,
                 preserved_backup_path = COALESCE(?2, preserved_backup_path),
                 updated_at = ?3
             WHERE plan_id = ?4",
            params![
                serde_json::to_string(&status)?,
                preserved_backup_path.map(|p| p.display().to_string()),
                now,
                plan_id,
            ],
        )?;
        Ok(())
    }

    /// Append an entry to `repair_history`.
    pub fn record_repair_history(
        &self,
        plan_id: &str,
        action: RepairActionKind,
        status: RepairPlanStatus,
        message: &str,
        verification_run_id: Option<&str>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO repair_history (
                plan_id, action, status, message, verification_run_id, recorded_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                plan_id,
                serde_json::to_string(&action)?,
                serde_json::to_string(&status)?,
                message,
                verification_run_id,
                Utc::now().to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Append a [`DiagnosticProgressEvent`] to `events.jsonl`.
    pub fn append_progress_event(&self, event: &DiagnosticProgressEvent) -> Result<()> {
        let val = serde_json::to_value(event)?;
        self.append_event_json(&val)
    }

    fn append_event_json(&self, value: &serde_json::Value) -> Result<()> {
        let events_path = self.root_dir.join("events.jsonl");
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&events_path)
            .map_err(|source| DiagnosticsError::Io {
                path: events_path.display().to_string(),
                source,
            })?;
        let line = serde_json::to_string(value)?;
        writeln!(file, "{line}").map_err(|source| DiagnosticsError::Io {
            path: events_path.display().to_string(),
            source,
        })?;
        Ok(())
    }

    /// Export a run report in the requested [`ExportFormat`], optionally writing to `out_path`.
    pub fn export_report(
        &self,
        run_id: &str,
        format: ExportFormat,
        out_path: Option<&Path>,
    ) -> Result<String> {
        let record = self
            .get_run(run_id)?
            .ok_or_else(|| DiagnosticsError::NotFound(format!("diagnostic run '{run_id}'")))?;

        let rendered = match format {
            ExportFormat::Json => serde_json::to_string_pretty(&record)?,
            ExportFormat::Markdown => render_markdown(&record),
            ExportFormat::JunitXml => render_junit_xml(&record),
        };

        if let Some(path) = out_path {
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent).map_err(|source| DiagnosticsError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
            write_atomic(path, rendered.as_bytes())?;
        }

        Ok(rendered)
    }
}

/// Redact sensitive tokens, credentials, and secret environment variables from diagnostic output.
#[must_use]
pub fn redact_sensitive(text: &str) -> String {
    let mut out_lines = Vec::new();
    for line in text.lines() {
        out_lines.push(redact_line(line));
    }
    let mut joined = out_lines.join("\n");
    if text.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

fn redact_line(line: &str) -> String {
    let mut s = line.to_string();

    // Redact Bearer tokens
    if let Some(idx) = s.to_ascii_lowercase().find("bearer ") {
        let prefix = &s[..idx + 7];
        let rest = &s[idx + 7..];
        let token_len = rest
            .find(|c: char| c.is_whitespace() || c == '"' || c == '\'')
            .unwrap_or(rest.len());
        if token_len > 0 {
            s = format!("{prefix}[REDACTED]{}", &rest[token_len..]);
        }
    }

    // Redact well-known token prefixes (sk-, ghp_, gho_, github_pat_, hf_)
    for prefix in ["sk-", "ghp_", "gho_", "github_pat_", "hf_"] {
        while let Some(pos) = s.find(prefix) {
            let after = &s[pos + prefix.len()..];
            let tok_len = after
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
                .unwrap_or(after.len());
            if tok_len >= 6 {
                let before = &s[..pos];
                let tail = &after[tok_len..];
                s = format!("{before}[REDACTED]{tail}");
            } else {
                break;
            }
        }
    }

    // Redact KEY=VALUE or KEY: VALUE where KEY looks like a secret
    for sep in ['=', ':'] {
        if let Some(pos) = s.find(sep) {
            let key = s[..pos].trim();
            let key_upper = key.to_ascii_uppercase();
            let is_secret_key = [
                "TOKEN",
                "SECRET",
                "PASSWORD",
                "PASSWD",
                "API_KEY",
                "APIKEY",
                "CREDENTIAL",
                "PRIVATE_KEY",
                "AUTHORIZATION",
            ]
            .iter()
            .any(|needle| key_upper.contains(needle));

            if is_secret_key && !s[pos + 1..].trim().is_empty() {
                let left = &s[..=pos];
                let space = if sep == ':' && s[pos + 1..].starts_with(' ') {
                    " "
                } else {
                    ""
                };
                s = format!("{left}{space}[REDACTED]");
                break;
            }
        }
    }

    s
}

/// Atomically write `bytes` to `path` via a sibling temporary file and rename.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let tmp = parent.join(format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::now_v7()
    ));
    fs::write(&tmp, bytes).map_err(|source| DiagnosticsError::Io {
        path: tmp.display().to_string(),
        source,
    })?;
    if let Err(source) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(DiagnosticsError::Io {
            path: path.display().to_string(),
            source,
        });
    }
    Ok(())
}

fn render_markdown(record: &DiagnosticRunRecord) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(out, "# Clara Diagnostics Report: `{}`", record.run_id);
    let _ = writeln!(out);
    let _ = writeln!(out, "- **Profile:** {}", record.profile);
    let _ = writeln!(out, "- **Aggregate:** {}", record.aggregate);
    let _ = writeln!(out, "- **Started:** {}", record.started_at.to_rfc3339());
    if let Some(ended) = record.ended_at {
        let _ = writeln!(out, "- **Ended:** {}", ended.to_rfc3339());
    }
    let _ = writeln!(out, "- **Elapsed:** {} ms", record.elapsed_ms);
    let _ = writeln!(out, "- **Config Hash:** `{}`", record.config_hash);
    if let Some(reason) = &record.stale_reason {
        let _ = writeln!(out, "- **Stale Reason:** `{reason}`");
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "| Check | Outcome | Duration (ms) | Observed |");
    let _ = writeln!(out, "|---|---|---:|---|");
    for res in &record.results {
        let obs = res.observed.replace('|', "\\|").replace('\n', " ");
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} |",
            res.check_id, res.outcome, res.duration_ms, obs
        );
    }
    out
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn render_junit_xml(record: &DiagnosticRunRecord) -> String {
    use std::fmt::Write;
    let total = record.results.len();
    let failures = record
        .results
        .iter()
        .filter(|r| matches!(r.outcome, CheckOutcome::Fail | CheckOutcome::TimedOut))
        .count();
    let errors = record
        .results
        .iter()
        .filter(|r| r.outcome == CheckOutcome::Error)
        .count();
    let skipped = record
        .results
        .iter()
        .filter(|r| {
            matches!(
                r.outcome,
                CheckOutcome::Blocked
                    | CheckOutcome::NotRun
                    | CheckOutcome::NotApplicable
                    | CheckOutcome::Cancelled
            )
        })
        .count();

    let mut out = String::new();
    let _ = writeln!(out, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    #[allow(clippy::cast_precision_loss)]
    let total_secs = record.elapsed_ms as f64 / 1000.0;
    let _ = writeln!(
        out,
        r#"<testsuite name="clara-diagnostics" tests="{total}" failures="{failures}" errors="{errors}" skipped="{skipped}" time="{total_secs:.3}">"#
    );
    for res in &record.results {
        #[allow(clippy::cast_precision_loss)]
        let secs = res.duration_ms as f64 / 1000.0;
        let name = xml_escape(&res.check_id);
        let _ = writeln!(
            out,
            r#"  <testcase name="{name}" classname="clara.diagnostics" time="{secs:.3}">"#
        );
        match res.outcome {
            CheckOutcome::Fail | CheckOutcome::TimedOut => {
                let msg = xml_escape(&res.observed);
                let body = xml_escape(&res.redacted_output);
                let _ = writeln!(
                    out,
                    r#"    <failure message="{msg}" type="{}">{body}</failure>"#,
                    res.outcome
                );
            }
            CheckOutcome::Error => {
                let msg = xml_escape(&res.observed);
                let body = xml_escape(&res.redacted_output);
                let _ = writeln!(out, r#"    <error message="{msg}">{body}</error>"#);
            }
            CheckOutcome::Blocked
            | CheckOutcome::NotRun
            | CheckOutcome::NotApplicable
            | CheckOutcome::Cancelled => {
                let msg = xml_escape(&res.observed);
                let _ = writeln!(out, r#"    <skipped message="{msg}"/>"#);
            }
            CheckOutcome::Pass | CheckOutcome::Warning => {}
        }
        let _ = writeln!(out, "  </testcase>");
    }
    let _ = writeln!(out, "</testsuite>");
    out
}
