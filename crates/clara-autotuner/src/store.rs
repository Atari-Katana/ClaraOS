//! Durable `SQLite` WAL store for autotuner trials and profile history.

use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use clara_core::ClaraError;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{AutotunerError, Result};
use crate::registry::TunableSnapshot;

/// Measured performance and resource telemetry for a tuning trial (v2 schema).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrialMetrics {
    pub schema_version: u32,
    pub context_prep_ms: f64,
    pub scheduler_queue_wait_ms: f64,
    pub backend_ttft_ms: Option<f64>,
    pub user_ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub end_to_end_tps: Option<f64>,
    pub engine_decode_tps: Option<f64>,
    pub completion_tokens: u64,
    pub prompt_tokens: u64,
    pub reasoning_tokens: u64,
    pub token_count_method: String,
    pub vram_used_mib: Option<f64>,
    pub rss_kib: Option<u64>,
    pub cold_load_ms: f64,
    pub succeeded: bool,
    pub error: Option<String>,
}

impl Default for TrialMetrics {
    fn default() -> Self {
        Self {
            schema_version: 2,
            context_prep_ms: 0.0,
            scheduler_queue_wait_ms: 0.0,
            backend_ttft_ms: None,
            user_ttft_ms: None,
            total_ms: 0.0,
            end_to_end_tps: None,
            engine_decode_tps: None,
            completion_tokens: 0,
            prompt_tokens: 0,
            reasoning_tokens: 0,
            token_count_method: String::new(),
            vram_used_mib: None,
            rss_kib: None,
            cold_load_ms: 0.0,
            succeeded: false,
            error: None,
        }
    }
}

/// Lifecycle state of an autotuner trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialStatus {
    Evaluated,
    Applied,
    Reverted,
    Failed,
}

impl TrialStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Evaluated => "evaluated",
            Self::Applied => "applied",
            Self::Reverted => "reverted",
            Self::Failed => "failed",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "evaluated" => Some(Self::Evaluated),
            "applied" => Some(Self::Applied),
            "reverted" => Some(Self::Reverted),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// Persisted autotuner trial record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialRecord {
    pub id: String,
    pub snapshot: TunableSnapshot,
    pub metrics: TrialMetrics,
    pub score: f64,
    pub status: TrialStatus,
    pub note: String,
    pub created_at: DateTime<Utc>,
}

/// Durable `SQLite` store for autotuner trials.
pub struct AutotunerStore {
    conn: Mutex<Connection>,
}

impl AutotunerStore {
    /// Open or create an `AutotunerStore` at `db_path`.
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

    /// Open an in-memory `AutotunerStore` for tests.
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
            "CREATE TABLE IF NOT EXISTS autotuner_trials (
                id TEXT PRIMARY KEY,
                snapshot_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                score REAL NOT NULL,
                status TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trials_score ON autotuner_trials(score DESC);",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Persist a new trial record.
    pub fn record_trial(
        &self,
        snapshot: &TunableSnapshot,
        metrics: &TrialMetrics,
        score: f64,
        status: TrialStatus,
        note: &str,
        now: DateTime<Utc>,
    ) -> Result<TrialRecord> {
        let id = Uuid::now_v7().to_string();
        let snap_json = serde_json::to_string(snapshot)?;
        let metrics_json = serde_json::to_string(metrics)?;
        let now_str = now.to_rfc3339();
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO autotuner_trials (id, snapshot_json, metrics_json, score, status, note, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![id, snap_json, metrics_json, score, status.as_str(), note, now_str],
        )?;
        Ok(TrialRecord {
            id,
            snapshot: snapshot.clone(),
            metrics: metrics.clone(),
            score,
            status,
            note: note.to_string(),
            created_at: now,
        })
    }

    /// Mark a trial's status (e.g. `Applied` or `Reverted`).
    pub fn set_trial_status(&self, trial_id: &str, status: TrialStatus) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let changed = conn.execute(
            "UPDATE autotuner_trials SET status = ?1 WHERE id = ?2",
            params![status.as_str(), trial_id],
        )?;
        if changed == 0 {
            return Err(AutotunerError::TrialNotFound(trial_id.to_string()));
        }
        Ok(())
    }

    /// Mark a trial as [`TrialStatus::Reverted`].
    pub fn mark_reverted(&self, trial_id: &str) -> Result<()> {
        self.set_trial_status(trial_id, TrialStatus::Reverted)
    }

    /// Return the highest-scoring non-failed, non-reverted trial.
    pub fn best_trial(&self) -> Result<Option<TrialRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.query_row(
            "SELECT id, snapshot_json, metrics_json, score, status, note, created_at
             FROM autotuner_trials
             WHERE status NOT IN ('failed', 'reverted')
             ORDER BY score DESC, created_at DESC LIMIT 1",
            [],
            row_to_trial,
        )
        .optional()
        .map_err(AutotunerError::from)
    }

    /// Fetch a single trial record by `trial_id`.
    pub fn get_trial(&self, trial_id: &str) -> Result<Option<TrialRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.query_row(
            "SELECT id, snapshot_json, metrics_json, score, status, note, created_at
             FROM autotuner_trials
             WHERE id = ?1",
            params![trial_id],
            row_to_trial,
        )
        .optional()
        .map_err(AutotunerError::from)
    }

    /// List recent trials ordered by score descending.
    pub fn list_trials(&self, limit: usize) -> Result<Vec<TrialRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT id, snapshot_json, metrics_json, score, status, note, created_at
             FROM autotuner_trials
             ORDER BY score DESC, created_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![i64::try_from(limit).unwrap_or(100)], row_to_trial)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}

fn row_to_trial(r: &rusqlite::Row<'_>) -> rusqlite::Result<TrialRecord> {
    let snap_json: String = r.get(1)?;
    let metrics_json: String = r.get(2)?;
    let status_raw: String = r.get(4)?;
    let created_raw: String = r.get(6)?;
    let snapshot: TunableSnapshot =
        serde_json::from_str(&snap_json).unwrap_or_else(|_| TunableSnapshot {
            values: std::collections::BTreeMap::new(),
        });
    let metrics: TrialMetrics = serde_json::from_str(&metrics_json).unwrap_or_default();
    let created_at = DateTime::parse_from_rfc3339(&created_raw)
        .map_or_else(|_| Utc::now(), |dt| dt.with_timezone(&Utc));
    Ok(TrialRecord {
        id: r.get(0)?,
        snapshot,
        metrics,
        score: r.get(3)?,
        status: TrialStatus::from_db_str(&status_raw).unwrap_or(TrialStatus::Evaluated),
        note: r.get(5)?,
        created_at,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use clara_inference::LlamaCppConfig;
    use clara_sandbox::SandboxPolicy;

    use super::*;
    use crate::registry::{SettingRegistry, SettingValue};

    #[test]
    fn optional_int_round_trips_through_store_validate_and_apply() {
        let store = AutotunerStore::open_in_memory().unwrap();
        let registry = SettingRegistry::new();

        let mut values = BTreeMap::new();
        values.insert(
            "inference.llamacpp.threads".to_string(),
            SettingValue::OptionalInt(Some(8)),
        );
        values.insert(
            "sandbox.max_pids".to_string(),
            SettingValue::OptionalInt(Some(8)),
        );
        values.insert(
            "inference.llamacpp.batch_size".to_string(),
            SettingValue::OptionalInt(None),
        );
        let snapshot = TunableSnapshot { values };

        store
            .record_trial(
                &snapshot,
                &TrialMetrics {
                    succeeded: true,
                    ..Default::default()
                },
                1.0,
                TrialStatus::Evaluated,
                "optional int round-trip",
                Utc::now(),
            )
            .unwrap();

        let best = store.best_trial().unwrap().expect("expected best trial");
        for (key, val) in &best.snapshot.values {
            registry.validate(key, val).unwrap();
        }

        let tmp_root = std::env::temp_dir().join("clara_autotuner_optional_int_test");
        let mut llamacpp = LlamaCppConfig::isolated(&tmp_root, None, 4096).unwrap();
        llamacpp.batch_size = Some(512);
        best.snapshot.apply_to_llamacpp_config(&mut llamacpp);
        assert_eq!(llamacpp.threads, Some(8));
        assert_eq!(llamacpp.batch_size, None);

        let mut sandbox = SandboxPolicy::strict(tmp_root);
        best.snapshot.apply_to_sandbox_policy(&mut sandbox);
        assert_eq!(sandbox.max_pids, Some(8));
    }

    #[test]
    fn v1_trial_metrics_json_deserializes_with_defaults() {
        let v1_json = r#"{
            "decode_tps": 42.5,
            "ttft_ms": 110.0,
            "cold_load_ms": 500.0,
            "vram_used_mib": 4096,
            "rss_kib": 250000,
            "succeeded": true,
            "error": null
        }"#;
        let metrics: TrialMetrics = serde_json::from_str(v1_json).unwrap();
        assert_eq!(metrics.schema_version, 2);
        assert_eq!(metrics.vram_used_mib, Some(4096.0));
        assert_eq!(metrics.rss_kib, Some(250_000));
        assert!(metrics.succeeded);
        assert_eq!(metrics.completion_tokens, 0);
        assert_eq!(metrics.backend_ttft_ms, None);
    }

    #[test]
    fn mark_reverted_excludes_trial_from_best_trial() {
        let store = AutotunerStore::open_in_memory().unwrap();
        let snap = TunableSnapshot {
            values: BTreeMap::new(),
        };
        let valid_metrics = TrialMetrics {
            backend_ttft_ms: Some(100.0),
            engine_decode_tps: Some(50.0),
            completion_tokens: 32,
            succeeded: true,
            ..Default::default()
        };
        let t1 = store
            .record_trial(
                &snap,
                &valid_metrics,
                100.0,
                TrialStatus::Applied,
                "t1",
                Utc::now(),
            )
            .unwrap();
        let t2 = store
            .record_trial(
                &snap,
                &valid_metrics,
                200.0,
                TrialStatus::Applied,
                "t2",
                Utc::now(),
            )
            .unwrap();

        assert_eq!(store.best_trial().unwrap().unwrap().id, t2.id);
        store.mark_reverted(&t2.id).unwrap();
        let updated = store.get_trial(&t2.id).unwrap().unwrap();
        assert_eq!(updated.status, TrialStatus::Reverted);
        assert_eq!(store.best_trial().unwrap().unwrap().id, t1.id);
    }
}
