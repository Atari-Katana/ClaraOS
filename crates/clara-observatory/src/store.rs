//! Append-only, SHA-256 hash-chained `SQLite` store for the Emergence Observatory.

use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use clara_core::temporal::{Actor, RecordId};
use clara_core::ClaraError;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::{ObservatoryError, Result};
use crate::types::{
    BehaviorOrigin, LongitudinalSummary, NewObservation, ObservationCategory, ObservationRecord,
};

const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const PAGE_SIZE: usize = 1000;

struct ChainVerifier {
    expected_seq: i64,
    expected_prev: String,
    count: usize,
}

impl ChainVerifier {
    fn new() -> Self {
        Self {
            expected_seq: 1,
            expected_prev: GENESIS_HASH.to_string(),
            count: 0,
        }
    }

    fn verify_batch(&mut self, records: &[ObservationRecord]) -> Result<()> {
        for rec in records {
            if rec.seq != self.expected_seq {
                return Err(ObservatoryError::TamperDetected {
                    seq: rec.seq,
                    reason: format!(
                        "sequence gap: expected {}, got {}",
                        self.expected_seq, rec.seq
                    ),
                });
            }
            if rec.prev_hash != self.expected_prev {
                return Err(ObservatoryError::TamperDetected {
                    seq: rec.seq,
                    reason: "prev_hash mismatch".to_string(),
                });
            }
            let actor_json = serde_json::to_string(&rec.actor)?;
            let recomputed = compute_hash(
                &rec.prev_hash,
                rec.seq,
                &rec.id.to_string(),
                &rec.recorded_at.to_rfc3339(),
                rec.origin.as_str(),
                rec.category.as_str(),
                &actor_json,
                &rec.summary,
                rec.tokens_cost,
            );
            if rec.entry_hash != recomputed {
                return Err(ObservatoryError::TamperDetected {
                    seq: rec.seq,
                    reason: "entry_hash mismatch (record modified)".to_string(),
                });
            }
            self.expected_prev.clone_from(&rec.entry_hash);
            self.expected_seq += 1;
            self.count += 1;
        }
        Ok(())
    }
}

/// Independent append-only Observatory store.
pub struct ObservatoryStore {
    conn: Mutex<Connection>,
}

impl ObservatoryStore {
    /// Open or create a durable `ObservatoryStore` at `db_path`.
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

    /// Open an in-memory `ObservatoryStore` for isolated tests.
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
            "CREATE TABLE IF NOT EXISTS observatory_log (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                recorded_at TEXT NOT NULL,
                origin TEXT NOT NULL,
                category TEXT NOT NULL,
                actor_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                tokens_cost INTEGER NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_obs_cat_time ON observatory_log(category, recorded_at);",
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Append a new tamper-evident observation to the log.
    pub fn record(&self, obs: NewObservation) -> Result<ObservationRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let prev: Option<(i64, String)> = tx
            .query_row(
                "SELECT seq, entry_hash FROM observatory_log ORDER BY seq DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        let (next_seq, prev_hash) = match prev {
            Some((s, h)) => (s + 1, h),
            None => (1, GENESIS_HASH.to_string()),
        };

        let id = RecordId::new();
        let actor_json = serde_json::to_string(&obs.actor)?;
        let recorded_s = obs.recorded_at.to_rfc3339();
        let entry_hash = compute_hash(
            &prev_hash,
            next_seq,
            &id.to_string(),
            &recorded_s,
            obs.origin.as_str(),
            obs.category.as_str(),
            &actor_json,
            &obs.summary,
            obs.tokens_cost,
        );

        tx.execute(
            "INSERT INTO observatory_log (
                seq, id, recorded_at, origin, category, actor_json, summary,
                tokens_cost, prev_hash, entry_hash
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                next_seq,
                id.to_string(),
                recorded_s,
                obs.origin.as_str(),
                obs.category.as_str(),
                actor_json,
                obs.summary,
                obs.tokens_cost,
                prev_hash,
                entry_hash,
            ],
        )?;
        tx.commit()?;

        Ok(ObservationRecord {
            seq: next_seq,
            id,
            recorded_at: obs.recorded_at,
            origin: obs.origin,
            category: obs.category,
            actor: obs.actor,
            summary: obs.summary,
            tokens_cost: obs.tokens_cost,
            prev_hash,
            entry_hash,
        })
    }

    /// Verify the SHA-256 hash chain across all persisted records from `seq = 1`.
    pub fn verify_chain(&self) -> Result<usize> {
        let mut verifier = ChainVerifier::new();
        self.for_each_page(PAGE_SIZE, |page| verifier.verify_batch(&page))?;
        Ok(verifier.count)
    }

    /// Detect repeated identical summaries within `[now - window, now]`.
    pub fn detect_repeated_loops(
        &self,
        now: DateTime<Utc>,
        window: Duration,
        threshold: usize,
    ) -> Result<Vec<(String, usize)>> {
        let cutoff = now - window;
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT summary FROM observatory_log
             WHERE recorded_at >= ?1 AND recorded_at <= ?2
             ORDER BY seq DESC LIMIT 10000",
        )?;
        let rows = stmt.query_map(params![cutoff.to_rfc3339(), now.to_rfc3339()], |r| {
            r.get::<_, String>(0)
        })?;
        let mut counts: HashMap<String, usize> = HashMap::new();
        for row in rows {
            *counts.entry(row?).or_insert(0) += 1;
        }
        Ok(counts
            .into_iter()
            .filter(|(_, c)| *c >= threshold)
            .collect())
    }

    /// Reconstruct a longitudinal summary from all persisted records and verify chain integrity.
    pub fn longitudinal_summary(&self) -> Result<LongitudinalSummary> {
        let mut verifier = ChainVerifier::new();
        let mut chain_verified = true;
        let mut sum = LongitudinalSummary::default();

        self.for_each_page(PAGE_SIZE, |page| {
            if chain_verified && verifier.verify_batch(&page).is_err() {
                chain_verified = false;
            }
            sum.total_records += page.len();
            for r in page {
                match r.origin {
                    BehaviorOrigin::AutonomousChoice => sum.autonomous_choices += 1,
                    BehaviorOrigin::EmergentPattern => sum.emergent_patterns += 1,
                    BehaviorOrigin::UserIntervention => sum.user_interventions += 1,
                    _ => {}
                }
                match r.category {
                    ObservationCategory::IdlePeriod => sum.idle_periods += 1,
                    ObservationCategory::Failure => sum.failures += 1,
                    _ => {}
                }
                sum.total_tokens_cost += r.tokens_cost;
            }
            Ok(())
        })?;

        sum.chain_verified = chain_verified;
        Ok(sum)
    }

    /// Export chronological records as JSON Lines (`.jsonl`) atomically via a sibling temp file.
    pub fn export_jsonl(&self, dest_path: &Path) -> Result<usize> {
        let parent = dest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = dest_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("export.jsonl");
        let tmp_path = parent.join(format!(".{file_name}.tmp.{}", Uuid::now_v7()));

        let write_result = (|| -> Result<usize> {
            let file = std::fs::File::create(&tmp_path).map_err(|source| ClaraError::Io {
                path: tmp_path.display().to_string(),
                source,
            })?;
            let mut writer = BufWriter::new(file);
            let mut count = 0usize;

            self.for_each_page(PAGE_SIZE, |page| {
                for r in &page {
                    serde_json::to_writer(&mut writer, r)?;
                    writer.write_all(b"\n").map_err(|source| ClaraError::Io {
                        path: tmp_path.display().to_string(),
                        source,
                    })?;
                }
                count += page.len();
                Ok(())
            })?;

            writer.flush().map_err(|source| ClaraError::Io {
                path: tmp_path.display().to_string(),
                source,
            })?;
            Ok(count)
        })();

        let count = match write_result {
            Ok(count) => count,
            Err(err) => {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(err);
            }
        };

        if let Err(source) = std::fs::rename(&tmp_path, dest_path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(ObservatoryError::from(ClaraError::Io {
                path: dest_path.display().to_string(),
                source,
            }));
        }
        Ok(count)
    }

    /// List records in chronological `seq ASC` order (bounded to `10_000` entries).
    pub fn list_all(&self) -> Result<Vec<ObservationRecord>> {
        self.query_records_page(10_000, 0)
    }

    fn for_each_page<F>(&self, page_size: usize, mut f: F) -> Result<()>
    where
        F: FnMut(Vec<ObservationRecord>) -> Result<()>,
    {
        let mut offset = 0usize;
        loop {
            let page = self.query_records_page(page_size, offset)?;
            if page.is_empty() {
                break;
            }
            let len = page.len();
            f(page)?;
            if len < page_size {
                break;
            }
            offset += len;
        }
        Ok(())
    }

    fn query_records_page(&self, limit: usize, offset: usize) -> Result<Vec<ObservationRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT seq, id, recorded_at, origin, category, actor_json, summary,
                    tokens_cost, prev_hash, entry_hash
             FROM observatory_log ORDER BY seq ASC LIMIT ?1 OFFSET ?2",
        )?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let offset_i64 = i64::try_from(offset).unwrap_or(i64::MAX);
        let rows = stmt.query_map(params![limit_i64, offset_i64], |r| {
            let seq: i64 = r.get(0)?;
            let id_s: String = r.get(1)?;
            let ts_s: String = r.get(2)?;
            let orig_s: String = r.get(3)?;
            let cat_s: String = r.get(4)?;
            let actor_j: String = r.get(5)?;
            let id = Uuid::parse_str(&id_s).map(RecordId).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    1,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
            let recorded_at = DateTime::parse_from_rfc3339(&ts_s)
                .map(|d| d.with_timezone(&Utc))
                .map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        2,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })?;
            let origin = BehaviorOrigin::from_db_str(&orig_s).ok_or_else(|| {
                rusqlite::Error::FromSqlConversionFailure(
                    3,
                    rusqlite::types::Type::Text,
                    format!("invalid origin: {orig_s}").into(),
                )
            })?;
            let category = ObservationCategory::from_db_str(&cat_s).ok_or_else(|| {
                rusqlite::Error::FromSqlConversionFailure(
                    4,
                    rusqlite::types::Type::Text,
                    format!("invalid category: {cat_s}").into(),
                )
            })?;
            let actor: Actor = serde_json::from_str(&actor_j).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    5,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?;
            Ok(ObservationRecord {
                seq,
                id,
                recorded_at,
                origin,
                category,
                actor,
                summary: r.get(6)?,
                tokens_cost: r.get(7)?,
                prev_hash: r.get(8)?,
                entry_hash: r.get(9)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(ObservatoryError::from)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_hash(
    prev_hash: &str,
    seq: i64,
    id: &str,
    recorded_at: &str,
    origin: &str,
    category: &str,
    actor_json: &str,
    summary: &str,
    tokens_cost: u64,
) -> String {
    let mut hasher = Sha256::new();
    for part in [
        prev_hash,
        &seq.to_string(),
        id,
        recorded_at,
        origin,
        category,
        actor_json,
        summary,
        &tokens_cost.to_string(),
    ] {
        hasher.update(part.as_bytes());
        hasher.update(b"\x1f");
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn hash_chain_loop_detection_export_and_tamper_detection() {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("observatory.sqlite3");
        let store = ObservatoryStore::open(&db).unwrap();
        let now = Utc::now();

        for i in 0..3 {
            store
                .record(NewObservation {
                    recorded_at: now + Duration::seconds(i),
                    origin: BehaviorOrigin::AutonomousChoice,
                    category: ObservationCategory::Decision,
                    actor: Actor::Clara,
                    summary: "Check memory contradictions".into(),
                    tokens_cost: 25,
                })
                .unwrap();
        }
        store
            .record(NewObservation {
                recorded_at: now + Duration::seconds(10),
                origin: BehaviorOrigin::SystemIdleFailure,
                category: ObservationCategory::IdlePeriod,
                actor: Actor::System,
                summary: "Idle restraint: no work queued".into(),
                tokens_cost: 0,
            })
            .unwrap();

        assert_eq!(store.verify_chain().unwrap(), 4);
        let loops = store
            .detect_repeated_loops(now + Duration::seconds(20), Duration::minutes(5), 3)
            .unwrap();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].1, 3);

        let sum = store.longitudinal_summary().unwrap();
        assert_eq!(sum.total_records, 4);
        assert_eq!(sum.autonomous_choices, 3);
        assert_eq!(sum.idle_periods, 1);
        assert_eq!(sum.total_tokens_cost, 75);
        assert!(sum.chain_verified);

        let export = tmp.path().join("obs.jsonl");
        assert_eq!(store.export_jsonl(&export).unwrap(), 4);
        assert!(export.exists());

        // Tamper with record #2 directly in SQLite -> verify_chain MUST detect it!
        {
            let conn = store.conn.lock().unwrap();
            conn.execute(
                "UPDATE observatory_log SET summary = 'TAMPERED' WHERE seq = 2",
                [],
            )
            .unwrap();
        }
        assert!(matches!(
            store.verify_chain(),
            Err(ObservatoryError::TamperDetected { seq: 2, .. })
        ));
    }

    #[test]
    fn verify_chain_and_export_jsonl_work_across_multiple_pages() {
        let store = ObservatoryStore::open_in_memory().unwrap();
        let now = Utc::now();
        let total = PAGE_SIZE * 2 + 5;

        for i in 0..total {
            store
                .record(NewObservation {
                    recorded_at: now + Duration::seconds(i64::try_from(i).unwrap()),
                    origin: BehaviorOrigin::AutonomousChoice,
                    category: ObservationCategory::Decision,
                    actor: Actor::Clara,
                    summary: format!("observation-{i}"),
                    tokens_cost: 1,
                })
                .unwrap();
        }

        assert_eq!(store.verify_chain().unwrap(), total);

        let sum = store.longitudinal_summary().unwrap();
        assert_eq!(sum.total_records, total);
        assert_eq!(sum.autonomous_choices, total);
        assert_eq!(sum.total_tokens_cost, u64::try_from(total).unwrap());
        assert!(sum.chain_verified);

        let tmp = TempDir::new().unwrap();
        let export = tmp.path().join("multi-page.jsonl");
        assert_eq!(store.export_jsonl(&export).unwrap(), total);

        let contents = std::fs::read_to_string(&export).unwrap();
        assert_eq!(contents.lines().count(), total);
    }
}
