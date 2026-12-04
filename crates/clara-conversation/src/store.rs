//! Durable `SQLite` (WAL mode) persistence for conversation sessions, turns, and summaries.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, TimeDelta, Utc};
use clara_core::temporal::RecordId;
use clara_core::{decode_utf8, encode_utf8, ClaraError};
use clara_governor::{DeletionManifestEntry, DeletionPermit, GovernorError};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::{ConversationError, Result};

const SCHEMA_VERSION: u32 = 2;
const MAX_LIST_TURNS: usize = 10_000;
const MAX_RESTORED_TURNS: usize = 1_000;

const TURN_SELECT_COLS: &str =
    "id, session_id, seq, request_id, role, content, payload_blob, status,
    prompt_tokens, completion_tokens, reasoning_tokens,
    ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at";

/// Lifecycle status of a durable conversation session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionStatus {
    Active,
    Interrupted,
    Completed,
    Archived,
}

impl SessionStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Interrupted => "interrupted",
            Self::Completed => "completed",
            Self::Archived => "archived",
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "active" => Ok(Self::Active),
            "interrupted" => Ok(Self::Interrupted),
            "completed" => Ok(Self::Completed),
            "archived" => Ok(Self::Archived),
            other => Err(ClaraError::Validation(format!("unknown session status: {other}")).into()),
        }
    }
}

/// Execution status of a single conversation turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnStatus {
    Pending,
    Streaming,
    Completed,
    Interrupted,
    Failed,
    Cancelled,
}

impl TurnStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Streaming => "streaming",
            Self::Completed => "completed",
            Self::Interrupted => "interrupted",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "pending" => Ok(Self::Pending),
            "streaming" => Ok(Self::Streaming),
            "completed" => Ok(Self::Completed),
            "interrupted" => Ok(Self::Interrupted),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            other => Err(ClaraError::Validation(format!("unknown turn status: {other}")).into()),
        }
    }
}

/// Durable conversation session record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: RecordId,
    pub title: String,
    pub status: SessionStatus,
    pub fresh_context: bool,
    pub latest_seq: u64,
    pub last_completed_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Durable conversation turn record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnRecord {
    pub id: RecordId,
    pub session_id: RecordId,
    pub seq: u64,
    pub request_id: String,
    pub role: String,
    pub content: String,
    pub status: TurnStatus,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub total_ms: Option<f64>,
    pub model: Option<String>,
    pub tool_evidence_json: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Durable rolling summary record for a contiguous turn sequence range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummaryRecord {
    pub id: RecordId,
    pub session_id: RecordId,
    pub start_seq: u64,
    pub end_seq: u64,
    pub revision: u64,
    pub superseded: bool,
    pub summary: String,
    pub created_at: DateTime<Utc>,
}

/// Lifecycle status of a `learning_outbox` item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxStatus {
    Pending,
    Claimed,
    Completed,
    Failed,
}

impl OutboxStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Claimed => "claimed",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "pending" => Ok(Self::Pending),
            "claimed" => Ok(Self::Claimed),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            other => Err(ClaraError::Validation(format!("unknown outbox status: {other}")).into()),
        }
    }
}

/// Durable outbox entry for atomic learning/ingestion handoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboxItem {
    pub id: String,
    pub source_kind: String,
    pub source_id: String,
    pub session_id: Option<String>,
    pub source_revision: u64,
    pub payload_hash: String,
    pub idempotency_key: String,
    pub status: OutboxStatus,
    pub attempts: u64,
    pub last_error: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Durable `SQLite`-backed store for conversation sessions, turns, and summaries.
pub struct SessionStore {
    conn: Mutex<Connection>,
}

impl SessionStore {
    /// Open or create a durable `SessionStore` at `db_path`.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
        }
        let conn = Connection::open(db_path)?;
        Self::init(conn)
    }

    /// Open an in-memory `SessionStore` for tests.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversation_sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                fresh_context INTEGER NOT NULL DEFAULT 0,
                latest_seq INTEGER NOT NULL DEFAULT 0,
                last_completed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversation_turns (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES conversation_sessions(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                request_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                payload_blob BLOB,
                uncompressed_bytes INTEGER NOT NULL DEFAULT 0,
                compressed_bytes INTEGER NOT NULL DEFAULT 0,
                pinned INTEGER NOT NULL DEFAULT 0,
                tombstoned_at TEXT,
                purge_after TEXT,
                status TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                ttft_ms REAL,
                total_ms REAL,
                model TEXT,
                tool_evidence_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(session_id, request_id, role)
            );
            CREATE INDEX IF NOT EXISTS idx_turns_session_seq
                ON conversation_turns(session_id, seq);
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES conversation_sessions(id) ON DELETE CASCADE,
                start_seq INTEGER NOT NULL,
                end_seq INTEGER NOT NULL,
                revision INTEGER NOT NULL DEFAULT 1,
                superseded INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL,
                source_turn_ids_json TEXT NOT NULL DEFAULT '[]',
                source_revision INTEGER NOT NULL DEFAULT 1,
                invalidated_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_summaries_session_seq
                ON conversation_summaries(session_id, start_seq, end_seq);
            CREATE TABLE IF NOT EXISTS learning_outbox (
                id TEXT PRIMARY KEY,
                source_kind TEXT NOT NULL,
                source_id TEXT NOT NULL,
                session_id TEXT,
                source_revision INTEGER NOT NULL,
                payload_hash TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_learning_outbox_status_created
                ON learning_outbox(status, created_at);
            CREATE TABLE IF NOT EXISTS learning_cursor (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                last_seq INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );",
        )?;

        apply_additive_migrations(&conn)?;
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_turns_tombstone_seq
                ON conversation_turns(session_id, tombstoned_at, seq);",
        )?;
        conn.execute(
            "UPDATE learning_outbox SET status = 'pending', updated_at = ?1 WHERE status = 'claimed'",
            params![Utc::now().to_rfc3339()],
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Return the current `PRAGMA user_version` schema version.
    pub fn schema_version(&self) -> Result<u32> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let version: u32 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        Ok(version)
    }

    /// Hot `SQLite` backup to `dest_path`.
    pub fn backup_to(&self, dest_path: &Path) -> Result<()> {
        if let Some(parent) = dest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let mut dst = Connection::open(dest_path)?;
        let src = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bk = rusqlite::backup::Backup::new(&src, &mut dst)?;
        bk.run_to_completion(100, std::time::Duration::from_millis(5), None)?;
        Ok(())
    }

    /// Create a new durable conversation session.
    pub fn create_session(
        &self,
        title: &str,
        fresh_context: bool,
        now: DateTime<Utc>,
    ) -> Result<SessionRecord> {
        let id = RecordId::new();
        let now_str = now.to_rfc3339();
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO conversation_sessions
                (id, title, status, fresh_context, latest_seq, last_completed_at, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 0, NULL, ?5, ?5)",
            params![
                id.to_string(),
                title,
                SessionStatus::Active.as_str(),
                i64::from(fresh_context),
                now_str,
            ],
        )?;
        Ok(SessionRecord {
            id,
            title: title.to_string(),
            status: SessionStatus::Active,
            fresh_context,
            latest_seq: 0,
            last_completed_at: None,
            created_at: now,
            updated_at: now,
        })
    }

    /// Fetch a session by ID.
    pub fn get_session(&self, session_id: RecordId) -> Result<Option<SessionRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.query_row(
            "SELECT id, title, status, fresh_context, latest_seq, last_completed_at, created_at, updated_at
             FROM conversation_sessions
             WHERE id = ?1",
            params![session_id.to_string()],
            row_to_session,
        )
        .optional()
        .map_err(Into::into)
    }

    /// Restore the most recent resumable (`active`/`interrupted`) session, or else the most
    /// recent session with at least one `completed` turn.
    pub fn restore_latest_session(&self) -> Result<Option<(SessionRecord, Vec<TurnRecord>)>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let resumable: Option<SessionRecord> = conn
            .query_row(
                "SELECT id, title, status, fresh_context, latest_seq, last_completed_at, created_at, updated_at
                 FROM conversation_sessions
                 WHERE status IN ('active', 'interrupted')
                 ORDER BY updated_at DESC, COALESCE(last_completed_at, '') DESC, latest_seq DESC
                 LIMIT 1",
                [],
                row_to_session,
            )
            .optional()?;

        let session = if let Some(s) = resumable {
            Some(s)
        } else {
            conn.query_row(
                "SELECT s.id, s.title, s.status, s.fresh_context, s.latest_seq, s.last_completed_at, s.created_at, s.updated_at
                 FROM conversation_sessions s
                 WHERE EXISTS (
                     SELECT 1 FROM conversation_turns t
                     WHERE t.session_id = s.id AND t.status = 'completed'
                 )
                 ORDER BY COALESCE(s.last_completed_at, '') DESC, s.latest_seq DESC, s.updated_at DESC
                 LIMIT 1",
                [],
                row_to_session,
            )
            .optional()?
        };

        let Some(session) = session else {
            return Ok(None);
        };
        let turns = list_recent_turns_conn(&conn, session.id, MAX_RESTORED_TURNS)?;
        Ok(Some((session, turns)))
    }

    /// Fetch a non-tombstoned turn by its primary-key `id`.
    pub fn get_turn_by_id(&self, turn_id: &str) -> Result<Option<TurnRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sql = format!(
            "SELECT {TURN_SELECT_COLS}
             FROM conversation_turns
             WHERE id = ?1 AND tombstoned_at IS NULL"
        );
        let mut stmt = conn.prepare_cached(&sql)?;
        stmt.query_row(params![turn_id], row_to_turn)
            .optional()
            .map_err(Into::into)
    }

    /// List turns for a session ordered by `seq ASC`.
    pub fn list_turns(
        &self,
        session_id: RecordId,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<TurnRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        list_turns_conn(&conn, session_id, limit.min(MAX_LIST_TURNS), offset)
    }

    /// List the most recent `limit` turns for a session in chronological `seq ASC` order.
    pub fn list_recent_turns(&self, session_id: RecordId, limit: usize) -> Result<Vec<TurnRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        list_recent_turns_conn(&conn, session_id, limit.min(MAX_LIST_TURNS))
    }

    /// Keyset-paginated query for non-tombstoned turns in chronological `seq ASC` order.
    pub fn list_turns_page(
        &self,
        session_id: RecordId,
        before_seq: Option<u64>,
        limit: usize,
    ) -> Result<Vec<TurnRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let limit_i64 = u64_to_i64(u64::try_from(limit.min(MAX_LIST_TURNS)).unwrap_or(u64::MAX));
        let sql = if before_seq.is_some() {
            format!(
                "SELECT {TURN_SELECT_COLS}
                 FROM conversation_turns
                 WHERE session_id = ?1 AND tombstoned_at IS NULL AND seq < ?2
                 ORDER BY seq DESC
                 LIMIT ?3"
            )
        } else {
            format!(
                "SELECT {TURN_SELECT_COLS}
                 FROM conversation_turns
                 WHERE session_id = ?1 AND tombstoned_at IS NULL
                 ORDER BY seq DESC
                 LIMIT ?2"
            )
        };
        let mut stmt = conn.prepare_cached(&sql)?;
        let mut rows = if let Some(seq) = before_seq {
            stmt.query_map(
                params![session_id.to_string(), u64_to_i64(seq), limit_i64],
                row_to_turn,
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?
        } else {
            stmt.query_map(params![session_id.to_string(), limit_i64], row_to_turn)?
                .collect::<rusqlite::Result<Vec<_>>>()?
        };
        rows.reverse();
        Ok(rows)
    }

    /// Persist a user turn idempotently by `(session_id, request_id, 'user')` before dispatch.
    pub fn submit_user_turn(
        &self,
        session_id: RecordId,
        request_id: &str,
        content: &str,
        now: DateTime<Utc>,
    ) -> Result<TurnRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sid_str = session_id.to_string();

        let existing_sql = format!(
            "SELECT {TURN_SELECT_COLS}
             FROM conversation_turns
             WHERE session_id = ?1 AND request_id = ?2 AND role = 'user'"
        );
        if let Some(existing) = tx
            .query_row(&existing_sql, params![sid_str, request_id], row_to_turn)
            .optional()?
        {
            tx.commit()?;
            return Ok(existing);
        }

        let next_seq = allocate_next_seq(&tx, &sid_str, now)?;
        let turn_id = RecordId::new();
        let now_str = now.to_rfc3339();
        let (payload_blob, uncompressed_bytes, compressed_bytes) =
            encode_turn_content(content, turn_id, next_seq)?;
        tx.execute(
            "INSERT INTO conversation_turns
                (id, session_id, seq, request_id, role, content, payload_blob,
                 uncompressed_bytes, compressed_bytes, status,
                 prompt_tokens, completion_tokens, reasoning_tokens,
                 ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 'user', '', ?5, ?6, ?7, ?8, 0, 0, 0, NULL, NULL, NULL, NULL, ?9, ?9)",
            params![
                turn_id.to_string(),
                sid_str,
                u64_to_i64(next_seq),
                request_id,
                payload_blob,
                u64_to_i64(uncompressed_bytes),
                u64_to_i64(compressed_bytes),
                TurnStatus::Completed.as_str(),
                now_str,
            ],
        )?;
        enqueue_turn_outbox(&tx, turn_id, session_id, content, &now_str)?;
        tx.commit()?;

        Ok(TurnRecord {
            id: turn_id,
            session_id,
            seq: next_seq,
            request_id: request_id.to_string(),
            role: "user".to_string(),
            content: content.to_string(),
            status: TurnStatus::Completed,
            prompt_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            ttft_ms: None,
            total_ms: None,
            model: None,
            tool_evidence_json: None,
            created_at: now,
            updated_at: now,
        })
    }

    /// Begin an assistant turn idempotently by `(session_id, request_id, 'assistant')`.
    pub fn begin_assistant_turn(
        &self,
        session_id: RecordId,
        request_id: &str,
        model: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<TurnRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sid_str = session_id.to_string();

        let existing_sql = format!(
            "SELECT {TURN_SELECT_COLS}
             FROM conversation_turns
             WHERE session_id = ?1 AND request_id = ?2 AND role = 'assistant'"
        );
        if let Some(existing) = tx
            .query_row(&existing_sql, params![sid_str, request_id], row_to_turn)
            .optional()?
        {
            tx.commit()?;
            return Ok(existing);
        }

        let next_seq = allocate_next_seq(&tx, &sid_str, now)?;
        let turn_id = RecordId::new();
        let now_str = now.to_rfc3339();
        let (payload_blob, uncompressed_bytes, compressed_bytes) =
            encode_turn_content("", turn_id, next_seq)?;
        tx.execute(
            "INSERT INTO conversation_turns
                (id, session_id, seq, request_id, role, content, payload_blob,
                 uncompressed_bytes, compressed_bytes, status,
                 prompt_tokens, completion_tokens, reasoning_tokens,
                 ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 'assistant', '', ?5, ?6, ?7, ?8, 0, 0, 0, NULL, NULL, ?9, NULL, ?10, ?10)",
            params![
                turn_id.to_string(),
                sid_str,
                u64_to_i64(next_seq),
                request_id,
                payload_blob,
                u64_to_i64(uncompressed_bytes),
                u64_to_i64(compressed_bytes),
                TurnStatus::Pending.as_str(),
                model,
                now_str,
            ],
        )?;
        tx.commit()?;

        Ok(TurnRecord {
            id: turn_id,
            session_id,
            seq: next_seq,
            request_id: request_id.to_string(),
            role: "assistant".to_string(),
            content: String::new(),
            status: TurnStatus::Pending,
            prompt_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            ttft_ms: None,
            total_ms: None,
            model: model.map(str::to_string),
            tool_evidence_json: None,
            created_at: now,
            updated_at: now,
        })
    }

    /// Checkpoint partial assistant output while streaming.
    pub fn checkpoint_assistant_turn(
        &self,
        turn_id: RecordId,
        partial_content: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let tid_str = turn_id.to_string();
        let row: Option<(String, i64)> = tx
            .query_row(
                "SELECT session_id, seq FROM conversation_turns WHERE id = ?1",
                params![tid_str],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((session_id_str, seq_i64)) = row else {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        };
        let seq = i64_to_u64(seq_i64);
        let (payload_blob, uncompressed_bytes, compressed_bytes) =
            encode_turn_content(partial_content, turn_id, seq)?;
        let now_str = now.to_rfc3339();
        tx.execute(
            "UPDATE conversation_turns
             SET content = '',
                 payload_blob = ?2,
                 uncompressed_bytes = ?3,
                 compressed_bytes = ?4,
                 status = ?5,
                 updated_at = ?6
             WHERE id = ?1",
            params![
                tid_str,
                payload_blob,
                u64_to_i64(uncompressed_bytes),
                u64_to_i64(compressed_bytes),
                TurnStatus::Streaming.as_str(),
                now_str,
            ],
        )?;
        tx.execute(
            "UPDATE conversation_sessions
             SET updated_at = ?2
             WHERE id = ?1",
            params![session_id_str, now_str],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Alias for [`Self::checkpoint_assistant_turn`] for streaming checkpoint callers.
    pub fn checkpoint_streaming_turn(
        &self,
        turn_id: RecordId,
        partial_content: &str,
        now: DateTime<Utc>,
    ) -> Result<()> {
        self.checkpoint_assistant_turn(turn_id, partial_content, now)
    }

    /// Finalize an assistant turn; only updates `last_completed_at` when `status == TurnStatus::Completed`.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_assistant_turn(
        &self,
        turn_id: RecordId,
        status: TurnStatus,
        content: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        reasoning_tokens: u64,
        ttft_ms: Option<f64>,
        total_ms: f64,
        now: DateTime<Utc>,
    ) -> Result<TurnRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();
        let tid_str = turn_id.to_string();

        let seq_opt: Option<i64> = tx
            .query_row(
                "SELECT seq FROM conversation_turns WHERE id = ?1",
                params![tid_str],
                |r| r.get(0),
            )
            .optional()?;
        let Some(seq_i64) = seq_opt else {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        };
        let seq = i64_to_u64(seq_i64);
        let (payload_blob, uncompressed_bytes, compressed_bytes) =
            encode_turn_content(content, turn_id, seq)?;

        tx.execute(
            "UPDATE conversation_turns
             SET status = ?2,
                 content = '',
                 payload_blob = ?3,
                 uncompressed_bytes = ?4,
                 compressed_bytes = ?5,
                 prompt_tokens = ?6,
                 completion_tokens = ?7,
                 reasoning_tokens = ?8,
                 ttft_ms = ?9,
                 total_ms = ?10,
                 updated_at = ?11
             WHERE id = ?1",
            params![
                tid_str,
                status.as_str(),
                payload_blob,
                u64_to_i64(uncompressed_bytes),
                u64_to_i64(compressed_bytes),
                u64_to_i64(prompt_tokens),
                u64_to_i64(completion_tokens),
                u64_to_i64(reasoning_tokens),
                ttft_ms,
                total_ms,
                now_str,
            ],
        )?;

        let select_sql = format!(
            "SELECT {TURN_SELECT_COLS}
             FROM conversation_turns
             WHERE id = ?1"
        );
        let turn = tx.query_row(&select_sql, params![tid_str], row_to_turn)?;

        if status == TurnStatus::Completed {
            tx.execute(
                "UPDATE conversation_sessions
                 SET last_completed_at = ?2, updated_at = ?2
                 WHERE id = ?1",
                params![turn.session_id.to_string(), now_str],
            )?;
            enqueue_turn_outbox(&tx, turn.id, turn.session_id, content, &now_str)?;
        } else if status == TurnStatus::Interrupted {
            tx.execute(
                "UPDATE conversation_sessions
                 SET status = ?2, updated_at = ?3
                 WHERE id = ?1",
                params![
                    turn.session_id.to_string(),
                    SessionStatus::Interrupted.as_str(),
                    now_str
                ],
            )?;
        } else {
            tx.execute(
                "UPDATE conversation_sessions
                 SET updated_at = ?2
                 WHERE id = ?1",
                params![turn.session_id.to_string(), now_str],
            )?;
        }

        tx.commit()?;
        Ok(turn)
    }

    /// Compress legacy turns where `payload_blob IS NULL` in batches of `batch_size`.
    pub fn backfill_compressed_turns(&self, batch_size: usize) -> Result<usize> {
        if batch_size == 0 {
            return Ok(0);
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let limit_i64 = u64_to_i64(u64::try_from(batch_size).unwrap_or(u64::MAX));
        let rows: Vec<(String, i64, String)> = {
            let mut stmt = tx.prepare(
                "SELECT id, seq, content
                 FROM conversation_turns
                 WHERE payload_blob IS NULL
                 ORDER BY seq ASC
                 LIMIT ?1",
            )?;
            let collected = stmt
                .query_map(params![limit_i64], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            collected
        };
        let mut updated_count = 0usize;
        for (id_str, seq_i64, content) in rows {
            let turn_id = parse_record_id(&id_str)?;
            let seq = i64_to_u64(seq_i64);
            let (payload_blob, uncompressed_bytes, compressed_bytes) =
                encode_turn_content(&content, turn_id, seq)?;
            tx.execute(
                "UPDATE conversation_turns
                 SET payload_blob = ?2,
                     uncompressed_bytes = ?3,
                     compressed_bytes = ?4,
                     content = ''
                 WHERE id = ?1",
                params![
                    id_str,
                    payload_blob,
                    u64_to_i64(uncompressed_bytes),
                    u64_to_i64(compressed_bytes),
                ],
            )?;
            updated_count += 1;
        }
        tx.commit()?;
        Ok(updated_count)
    }

    /// Return the source session ID and last `max_turns` completed turns for cross-session continuity.
    pub fn latest_completed_continuity(
        &self,
        exclude_session_id: Option<RecordId>,
        max_turns: usize,
    ) -> Result<Option<(RecordId, Vec<TurnRecord>)>> {
        if max_turns == 0 {
            return Ok(None);
        }
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let exclude_str = exclude_session_id.map(|id| id.to_string());
        let source_session: Option<String> = conn
            .query_row(
                "SELECT s.id
                 FROM conversation_sessions s
                 WHERE (?1 IS NULL OR s.id != ?1)
                   AND s.fresh_context = 0
                   AND s.last_completed_at IS NOT NULL
                   AND EXISTS (
                       SELECT 1 FROM conversation_turns t
                       WHERE t.session_id = s.id AND t.status = 'completed' AND t.tombstoned_at IS NULL
                   )
                 ORDER BY COALESCE(s.last_completed_at, '') DESC, s.latest_seq DESC, s.updated_at DESC
                 LIMIT 1",
                params![exclude_str],
                |row| row.get(0),
            )
            .optional()?;

        let Some(sid_str) = source_session else {
            return Ok(None);
        };
        let sid = parse_record_id(&sid_str)?;
        let limit = i64::try_from(max_turns.min(MAX_LIST_TURNS)).unwrap_or(i64::MAX);
        let sql = format!(
            "SELECT {TURN_SELECT_COLS}
             FROM conversation_turns
             WHERE session_id = ?1 AND status = 'completed' AND tombstoned_at IS NULL
             ORDER BY seq DESC
             LIMIT ?2"
        );
        let mut stmt = conn.prepare(&sql)?;
        let mut turns = stmt
            .query_map(params![sid_str, limit], row_to_turn)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        turns.reverse();
        if turns.is_empty() {
            Ok(None)
        } else {
            Ok(Some((sid, turns)))
        }
    }

    /// Record a rolling summary for a sequence range `[start_seq, end_seq]`.
    pub fn record_summary(
        &self,
        session_id: RecordId,
        start_seq: u64,
        end_seq: u64,
        summary: &str,
        now: DateTime<Utc>,
    ) -> Result<SessionSummaryRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sid_str = session_id.to_string();

        let prev_rev: i64 = tx.query_row(
            "SELECT COALESCE(MAX(revision), 0)
             FROM conversation_summaries
             WHERE session_id = ?1 AND start_seq = ?2 AND end_seq = ?3",
            params![sid_str, u64_to_i64(start_seq), u64_to_i64(end_seq)],
            |row| row.get(0),
        )?;
        let revision = i64_to_u64(prev_rev) + 1;

        let source_turn_ids: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM conversation_turns
                 WHERE session_id = ?1 AND seq >= ?2 AND seq <= ?3 AND tombstoned_at IS NULL
                 ORDER BY seq ASC",
            )?;
            let collected = stmt
                .query_map(
                    params![sid_str, u64_to_i64(start_seq), u64_to_i64(end_seq)],
                    |r| r.get(0),
                )?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            collected
        };
        let source_turn_ids_json = serde_json::to_string(&source_turn_ids)
            .map_err(|e| ClaraError::Validation(format!("serialize source_turn_ids: {e}")))?;

        let id = RecordId::new();
        let now_str = now.to_rfc3339();

        tx.execute(
            "INSERT INTO conversation_summaries
                (id, session_id, start_seq, end_seq, revision, superseded, summary,
                 source_turn_ids_json, source_revision, invalidated_at, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6, ?7, ?5, NULL, ?8)",
            params![
                id.to_string(),
                sid_str,
                u64_to_i64(start_seq),
                u64_to_i64(end_seq),
                u64_to_i64(revision),
                summary,
                source_turn_ids_json,
                now_str,
            ],
        )?;
        tx.commit()?;

        Ok(SessionSummaryRecord {
            id,
            session_id,
            start_seq,
            end_seq,
            revision,
            superseded: false,
            summary: summary.to_string(),
            created_at: now,
        })
    }

    /// Mark any active summaries covering sequence numbers `>= from_seq` as superseded.
    pub fn supersede_summaries_from_seq(
        &self,
        session_id: RecordId,
        from_seq: u64,
    ) -> Result<usize> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = conn.execute(
            "UPDATE conversation_summaries
             SET superseded = 1
             WHERE session_id = ?1 AND end_seq >= ?2 AND superseded = 0",
            params![session_id.to_string(), u64_to_i64(from_seq)],
        )?;
        Ok(count)
    }

    /// List non-superseded, non-invalidated summaries for a session ordered by `start_seq ASC, revision DESC`.
    pub fn list_active_summaries(&self, session_id: RecordId) -> Result<Vec<SessionSummaryRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT id, session_id, start_seq, end_seq, revision, superseded, summary, created_at
             FROM conversation_summaries
             WHERE session_id = ?1 AND superseded = 0 AND invalidated_at IS NULL
             ORDER BY start_seq ASC, revision DESC",
        )?;
        let rows = stmt
            .query_map(params![session_id.to_string()], row_to_summary)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Claim up to `limit` pending items from `learning_outbox`.
    pub fn claim_pending_outbox(
        &self,
        limit: usize,
        now: DateTime<Utc>,
    ) -> Result<Vec<OutboxItem>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let limit_i64 = u64_to_i64(u64::try_from(limit.min(MAX_LIST_TURNS)).unwrap_or(u64::MAX));
        let mut items: Vec<OutboxItem> = {
            let mut stmt = tx.prepare(
                "SELECT id, source_kind, source_id, session_id, source_revision, payload_hash,
                        idempotency_key, status, attempts, last_error, created_at, updated_at
                 FROM learning_outbox
                 WHERE status = 'pending'
                 ORDER BY created_at ASC, id ASC
                 LIMIT ?1",
            )?;
            let collected = stmt
                .query_map(params![limit_i64], row_to_outbox)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            collected
        };
        let now_str = now.to_rfc3339();
        {
            let mut upd_stmt = tx.prepare_cached(
                "UPDATE learning_outbox
                 SET status = 'claimed', attempts = attempts + 1, updated_at = ?2
                 WHERE id = ?1",
            )?;
            for item in &mut items {
                upd_stmt.execute(params![&item.id, &now_str])?;
                item.status = OutboxStatus::Claimed;
                item.attempts = item.attempts.saturating_add(1);
                item.updated_at = now;
            }
        }
        tx.commit()?;
        Ok(items)
    }

    /// Mark an outbox item completed and advance `learning_cursor.last_seq`.
    pub fn complete_outbox_item(&self, id: &str, seq: u64, now: DateTime<Utc>) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();
        let updated = tx.execute(
            "UPDATE learning_outbox
             SET status = 'completed', last_error = NULL, updated_at = ?2
             WHERE id = ?1",
            params![id, now_str],
        )?;
        if updated == 0 {
            return Err(ConversationError::NotFound(format!("outbox item {id}")));
        }
        tx.execute(
            "INSERT INTO learning_cursor (id, last_seq, updated_at)
             VALUES (1, ?1, ?2)
             ON CONFLICT(id) DO UPDATE SET
                 last_seq = MAX(learning_cursor.last_seq, excluded.last_seq),
                 updated_at = excluded.updated_at",
            params![u64_to_i64(seq), now_str],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Mark an outbox item failed with an error message.
    pub fn fail_outbox_item(&self, id: &str, err: &str, now: DateTime<Utc>) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();
        let updated = tx.execute(
            "UPDATE learning_outbox
             SET status = 'failed', last_error = ?2, updated_at = ?3
             WHERE id = ?1",
            params![id, err, now_str],
        )?;
        if updated == 0 {
            return Err(ConversationError::NotFound(format!("outbox item {id}")));
        }
        tx.commit()?;
        Ok(())
    }

    /// Return `(pending_count, last_cursor_seq)` for `learning_outbox` and `learning_cursor`.
    pub fn outbox_stats(&self) -> Result<(usize, u64)> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pending_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM learning_outbox WHERE status = 'pending'",
            [],
            |r| r.get(0),
        )?;
        let last_seq: i64 = conn
            .query_row(
                "SELECT last_seq FROM learning_cursor WHERE id = 1",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        Ok((
            usize::try_from(pending_count).unwrap_or(0),
            i64_to_u64(last_seq),
        ))
    }

    /// Pin or unpin a turn to protect it from non-explicit retention deletion.
    pub fn set_turn_pinned(
        &self,
        turn_id: RecordId,
        pinned: bool,
        now: DateTime<Utc>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let updated = conn.execute(
            "UPDATE conversation_turns
             SET pinned = ?2, updated_at = ?3
             WHERE id = ?1",
            params![turn_id.to_string(), i64::from(pinned), now.to_rfc3339()],
        )?;
        if updated == 0 {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        }
        Ok(())
    }

    /// Soft-delete (tombstone) a turn with a grace period, authorized by a `DeletionPermit`.
    pub fn tombstone_turn(
        &self,
        turn_id: RecordId,
        permit: &DeletionPermit,
        grace_period_secs: u64,
        now: DateTime<Utc>,
    ) -> Result<DeletionManifestEntry> {
        let tid_str = turn_id.to_string();
        if !permit.contains_record(&tid_str) {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                format!("turn '{tid_str}' is not authorized by permit"),
            )
            .into());
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<(i64, String, Option<Vec<u8>>, i64)> = tx
            .query_row(
                "SELECT seq, content, payload_blob, pinned
                 FROM conversation_turns
                 WHERE id = ?1",
                params![tid_str],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some((seq_i64, legacy_content, payload_blob, pinned_i64)) = row else {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        };
        if pinned_i64 != 0 && !permit.explicit_forget() {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                format!("cannot tombstone pinned turn '{tid_str}' without explicit_forget"),
            )
            .into());
        }
        let content = decode_turn_content(
            turn_id,
            i64_to_u64(seq_i64),
            payload_blob.as_deref(),
            &legacy_content,
        )?;
        let content_sha256 = sha256_hex(content.as_bytes());
        let purge_after =
            now + TimeDelta::seconds(i64::try_from(grace_period_secs).unwrap_or(i64::MAX));
        let now_str = now.to_rfc3339();
        tx.execute(
            "UPDATE conversation_turns
             SET tombstoned_at = ?2, purge_after = ?3, updated_at = ?2
             WHERE id = ?1",
            params![tid_str, now_str, purge_after.to_rfc3339()],
        )?;
        tx.commit()?;
        Ok(DeletionManifestEntry {
            record_id: tid_str,
            store_kind: "conversation_turns".to_string(),
            content_sha256,
            policy_version: permit.policy_version(),
            explicit_forget: permit.explicit_forget(),
            deleted_at: now,
            reason: "tombstone_turn".to_string(),
        })
    }

    /// Restore a tombstoned turn back to active visibility.
    pub fn restore_tombstoned_turn(
        &self,
        turn_id: RecordId,
        now: DateTime<Utc>,
    ) -> Result<TurnRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let tid_str = turn_id.to_string();
        let updated = tx.execute(
            "UPDATE conversation_turns
             SET tombstoned_at = NULL, purge_after = NULL, updated_at = ?2
             WHERE id = ?1",
            params![tid_str, now.to_rfc3339()],
        )?;
        if updated == 0 {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        }
        let select_sql = format!(
            "SELECT {TURN_SELECT_COLS}
             FROM conversation_turns
             WHERE id = ?1"
        );
        let turn = tx.query_row(&select_sql, params![tid_str], row_to_turn)?;
        tx.commit()?;
        Ok(turn)
    }

    /// Permanently delete a turn (authorized by `DeletionPermit`) and invalidate affected summaries.
    pub fn forget_turn(
        &self,
        turn_id: RecordId,
        permit: &DeletionPermit,
        now: DateTime<Utc>,
    ) -> Result<DeletionManifestEntry> {
        let tid_str = turn_id.to_string();
        if !permit.contains_record(&tid_str) {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                format!("turn '{tid_str}' is not authorized by permit"),
            )
            .into());
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        #[allow(clippy::type_complexity)]
        let row: Option<(String, i64, String, Option<Vec<u8>>, i64)> = tx
            .query_row(
                "SELECT session_id, seq, content, payload_blob, pinned
                 FROM conversation_turns
                 WHERE id = ?1",
                params![tid_str],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;
        let Some((session_id_str, seq_i64, legacy_content, payload_blob, pinned_i64)) = row else {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        };
        if pinned_i64 != 0 && !permit.explicit_forget() {
            return Err(GovernorError::InvalidRetentionPermit(
                permit.permit_id().to_string(),
                format!("cannot forget pinned turn '{tid_str}' without explicit_forget"),
            )
            .into());
        }
        let content = decode_turn_content(
            turn_id,
            i64_to_u64(seq_i64),
            payload_blob.as_deref(),
            &legacy_content,
        )?;
        let content_sha256 = sha256_hex(content.as_bytes());
        let now_str = now.to_rfc3339();

        tx.execute(
            "UPDATE conversation_summaries
             SET invalidated_at = ?4, superseded = 1
             WHERE session_id = ?1
               AND invalidated_at IS NULL
               AND ((start_seq <= ?2 AND end_seq >= ?2) OR instr(source_turn_ids_json, ?3) > 0)",
            params![session_id_str, seq_i64, tid_str, now_str],
        )?;
        tx.execute(
            "DELETE FROM learning_outbox WHERE source_id = ?1 AND status = 'pending'",
            params![tid_str],
        )?;
        tx.execute(
            "DELETE FROM conversation_turns WHERE id = ?1",
            params![tid_str],
        )?;
        tx.commit()?;
        Ok(DeletionManifestEntry {
            record_id: tid_str,
            store_kind: "conversation_turns".to_string(),
            content_sha256,
            policy_version: permit.policy_version(),
            explicit_forget: permit.explicit_forget(),
            deleted_at: now,
            reason: "forget_turn".to_string(),
        })
    }

    /// Return `(turn_count, uncompressed_bytes, compressed_bytes, pinned_count)` across stored turns.
    pub fn storage_stats(&self) -> Result<(usize, u64, u64, usize)> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (count, uncompressed, compressed, pinned): (i64, i64, i64, i64) = conn.query_row(
            "SELECT
                 COUNT(*),
                 COALESCE(SUM(uncompressed_bytes), 0),
                 COALESCE(SUM(compressed_bytes), 0),
                 COALESCE(SUM(CASE WHEN pinned != 0 THEN 1 ELSE 0 END), 0)
             FROM conversation_turns",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )?;
        Ok((
            usize::try_from(count).unwrap_or(0),
            i64_to_u64(uncompressed),
            i64_to_u64(compressed),
            usize::try_from(pinned).unwrap_or(0),
        ))
    }
}

fn apply_additive_migrations(conn: &Connection) -> Result<()> {
    let current_version: u32 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    let turn_cols = table_columns(conn, "conversation_turns")?;
    for (col, alter_sql) in [
        (
            "payload_blob",
            "ALTER TABLE conversation_turns ADD COLUMN payload_blob BLOB",
        ),
        (
            "uncompressed_bytes",
            "ALTER TABLE conversation_turns ADD COLUMN uncompressed_bytes INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "compressed_bytes",
            "ALTER TABLE conversation_turns ADD COLUMN compressed_bytes INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "pinned",
            "ALTER TABLE conversation_turns ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "tombstoned_at",
            "ALTER TABLE conversation_turns ADD COLUMN tombstoned_at TEXT",
        ),
        (
            "purge_after",
            "ALTER TABLE conversation_turns ADD COLUMN purge_after TEXT",
        ),
    ] {
        if !turn_cols.iter().any(|name| name == col) {
            conn.execute_batch(alter_sql)?;
        }
    }

    let summary_cols = table_columns(conn, "conversation_summaries")?;
    for (col, alter_sql) in [
        (
            "source_turn_ids_json",
            "ALTER TABLE conversation_summaries ADD COLUMN source_turn_ids_json TEXT NOT NULL DEFAULT '[]'",
        ),
        (
            "source_revision",
            "ALTER TABLE conversation_summaries ADD COLUMN source_revision INTEGER NOT NULL DEFAULT 1",
        ),
        (
            "invalidated_at",
            "ALTER TABLE conversation_summaries ADD COLUMN invalidated_at TEXT",
        ),
    ] {
        if !summary_cols.iter().any(|name| name == col) {
            conn.execute_batch(alter_sql)?;
        }
    }

    if current_version < SCHEMA_VERSION {
        let now_str = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at)
             VALUES (1, 'initial_conversation_schema', ?1)",
            params![now_str],
        )?;
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at)
             VALUES (?1, 'lz4_outbox_retention', ?2)",
            params![SCHEMA_VERSION, now_str],
        )?;
        conn.execute_batch(&format!("PRAGMA user_version = {SCHEMA_VERSION};"))?;
    }
    Ok(())
}

fn table_columns(conn: &Connection, table: &str) -> Result<Vec<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let cols = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(cols)
}

fn encode_turn_content(content: &str, turn_id: RecordId, seq: u64) -> Result<(Vec<u8>, u64, u64)> {
    let (blob, metrics) = encode_utf8(content, turn_id, seq)?;
    let uncompressed = u64::try_from(metrics.uncompressed_bytes).unwrap_or(u64::MAX);
    let compressed = u64::try_from(metrics.encoded_bytes).unwrap_or(u64::MAX);
    Ok((blob, uncompressed, compressed))
}

fn decode_turn_content(
    turn_id: RecordId,
    seq: u64,
    payload_blob: Option<&[u8]>,
    legacy_content: &str,
) -> Result<String> {
    if let Some(blob) = payload_blob {
        let (text, _, _) = decode_utf8(blob, Some(turn_id), Some(seq))?;
        Ok(text)
    } else {
        Ok(legacy_content.to_string())
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn enqueue_turn_outbox(
    tx: &rusqlite::Transaction<'_>,
    turn_id: RecordId,
    session_id: RecordId,
    content: &str,
    now_str: &str,
) -> Result<()> {
    let payload_hash = sha256_hex(content.as_bytes());
    let idempotency_key = format!("turn:{turn_id}:v1");
    tx.execute(
        "INSERT OR IGNORE INTO learning_outbox
            (id, source_kind, source_id, session_id, source_revision, payload_hash,
             idempotency_key, status, attempts, last_error, created_at, updated_at)
         VALUES (?1, 'conversation_turn', ?2, ?3, 1, ?4, ?5, 'pending', 0, NULL, ?6, ?6)",
        params![
            RecordId::new().to_string(),
            turn_id.to_string(),
            session_id.to_string(),
            payload_hash,
            idempotency_key,
            now_str,
        ],
    )?;
    Ok(())
}

fn allocate_next_seq(
    tx: &rusqlite::Transaction<'_>,
    sid_str: &str,
    now: DateTime<Utc>,
) -> Result<u64> {
    let current_seq: Option<i64> = tx
        .query_row(
            "SELECT latest_seq FROM conversation_sessions WHERE id = ?1",
            params![sid_str],
            |row| row.get(0),
        )
        .optional()?;
    let Some(current_seq) = current_seq else {
        return Err(ConversationError::NotFound(format!("session {sid_str}")));
    };
    let next_seq = i64_to_u64(current_seq) + 1;
    tx.execute(
        "UPDATE conversation_sessions
         SET latest_seq = ?2, status = ?3, updated_at = ?4
         WHERE id = ?1",
        params![
            sid_str,
            u64_to_i64(next_seq),
            SessionStatus::Active.as_str(),
            now.to_rfc3339(),
        ],
    )?;
    Ok(next_seq)
}

fn list_turns_conn(
    conn: &Connection,
    session_id: RecordId,
    limit: usize,
    offset: usize,
) -> Result<Vec<TurnRecord>> {
    let limit_i64 = i64::try_from(limit.min(MAX_LIST_TURNS)).unwrap_or(i64::MAX);
    let offset_i64 = i64::try_from(offset).unwrap_or(i64::MAX);
    let sql = format!(
        "SELECT {TURN_SELECT_COLS}
         FROM conversation_turns
         WHERE session_id = ?1 AND tombstoned_at IS NULL
         ORDER BY seq ASC
         LIMIT ?2 OFFSET ?3"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt
        .query_map(
            params![session_id.to_string(), limit_i64, offset_i64],
            row_to_turn,
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

fn list_recent_turns_conn(
    conn: &Connection,
    session_id: RecordId,
    limit: usize,
) -> Result<Vec<TurnRecord>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let limit_i64 = i64::try_from(limit.min(MAX_LIST_TURNS)).unwrap_or(i64::MAX);
    let sql = format!(
        "SELECT {TURN_SELECT_COLS}
         FROM conversation_turns
         WHERE session_id = ?1 AND tombstoned_at IS NULL
         ORDER BY seq DESC
         LIMIT ?2"
    );
    let mut stmt = conn.prepare(&sql)?;
    let mut rows = stmt
        .query_map(params![session_id.to_string(), limit_i64], row_to_turn)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    rows.reverse();
    Ok(rows)
}

fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRecord> {
    let id_str: String = row.get(0)?;
    let status_str: String = row.get(2)?;
    let fresh_int: i64 = row.get(3)?;
    let latest_seq: i64 = row.get(4)?;
    let last_completed_str: Option<String> = row.get(5)?;
    let created_str: String = row.get(6)?;
    let updated_str: String = row.get(7)?;

    Ok(SessionRecord {
        id: parse_record_id(&id_str).map_err(to_sql_err)?,
        title: row.get(1)?,
        status: SessionStatus::from_str(&status_str).map_err(to_sql_err)?,
        fresh_context: fresh_int != 0,
        latest_seq: i64_to_u64(latest_seq),
        last_completed_at: last_completed_str
            .as_deref()
            .map(parse_dt)
            .transpose()
            .map_err(to_sql_err)?,
        created_at: parse_dt(&created_str).map_err(to_sql_err)?,
        updated_at: parse_dt(&updated_str).map_err(to_sql_err)?,
    })
}

fn row_to_turn(row: &rusqlite::Row<'_>) -> rusqlite::Result<TurnRecord> {
    let id_str: String = row.get(0)?;
    let session_id_str: String = row.get(1)?;
    let seq_i64: i64 = row.get(2)?;
    let legacy_content: String = row.get(5)?;
    let payload_blob: Option<Vec<u8>> = row.get(6)?;
    let status_str: String = row.get(7)?;
    let prompt_tokens: i64 = row.get(8)?;
    let completion_tokens: i64 = row.get(9)?;
    let reasoning_tokens: i64 = row.get(10)?;
    let created_str: String = row.get(15)?;
    let updated_str: String = row.get(16)?;

    let id = parse_record_id(&id_str).map_err(to_sql_err)?;
    let seq = i64_to_u64(seq_i64);
    let content = decode_turn_content(id, seq, payload_blob.as_deref(), &legacy_content)
        .map_err(to_sql_err)?;

    Ok(TurnRecord {
        id,
        session_id: parse_record_id(&session_id_str).map_err(to_sql_err)?,
        seq,
        request_id: row.get(3)?,
        role: row.get(4)?,
        content,
        status: TurnStatus::from_str(&status_str).map_err(to_sql_err)?,
        prompt_tokens: i64_to_u64(prompt_tokens),
        completion_tokens: i64_to_u64(completion_tokens),
        reasoning_tokens: i64_to_u64(reasoning_tokens),
        ttft_ms: row.get(11)?,
        total_ms: row.get(12)?,
        model: row.get(13)?,
        tool_evidence_json: row.get(14)?,
        created_at: parse_dt(&created_str).map_err(to_sql_err)?,
        updated_at: parse_dt(&updated_str).map_err(to_sql_err)?,
    })
}

fn row_to_summary(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionSummaryRecord> {
    let id_str: String = row.get(0)?;
    let session_id_str: String = row.get(1)?;
    let start_seq: i64 = row.get(2)?;
    let end_seq: i64 = row.get(3)?;
    let revision: i64 = row.get(4)?;
    let superseded: i64 = row.get(5)?;
    let created_str: String = row.get(7)?;

    Ok(SessionSummaryRecord {
        id: parse_record_id(&id_str).map_err(to_sql_err)?,
        session_id: parse_record_id(&session_id_str).map_err(to_sql_err)?,
        start_seq: i64_to_u64(start_seq),
        end_seq: i64_to_u64(end_seq),
        revision: i64_to_u64(revision),
        superseded: superseded != 0,
        summary: row.get(6)?,
        created_at: parse_dt(&created_str).map_err(to_sql_err)?,
    })
}

fn row_to_outbox(row: &rusqlite::Row<'_>) -> rusqlite::Result<OutboxItem> {
    let status_str: String = row.get(7)?;
    let source_revision: i64 = row.get(4)?;
    let attempts: i64 = row.get(8)?;
    let created_str: String = row.get(10)?;
    let updated_str: String = row.get(11)?;

    Ok(OutboxItem {
        id: row.get(0)?,
        source_kind: row.get(1)?,
        source_id: row.get(2)?,
        session_id: row.get(3)?,
        source_revision: i64_to_u64(source_revision),
        payload_hash: row.get(5)?,
        idempotency_key: row.get(6)?,
        status: OutboxStatus::from_str(&status_str).map_err(to_sql_err)?,
        attempts: i64_to_u64(attempts),
        last_error: row.get(9)?,
        created_at: parse_dt(&created_str).map_err(to_sql_err)?,
        updated_at: parse_dt(&updated_str).map_err(to_sql_err)?,
    })
}

fn parse_record_id(s: &str) -> Result<RecordId> {
    let uuid = Uuid::parse_str(s)
        .map_err(|e| ClaraError::Validation(format!("invalid RecordId '{s}': {e}")))?;
    Ok(RecordId(uuid))
}

fn parse_dt(s: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| ClaraError::Validation(format!("invalid RFC3339 timestamp '{s}': {e}")).into())
}

fn u64_to_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

fn i64_to_u64(v: i64) -> u64 {
    u64::try_from(v).unwrap_or(0)
}

fn to_sql_err(err: ConversationError) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeDelta;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn transcript_persistence_idempotency_partial_recovery_and_restore_latest() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("sessions.db");
        let store = SessionStore::open(&db_path).unwrap();

        let t0 = Utc::now();
        let s1 = store.create_session("First session", false, t0).unwrap();
        let u1 = store
            .submit_user_turn(s1.id, "req-1", "Hello Clara", t0)
            .unwrap();
        // Idempotent duplicate submit_user_turn
        let u1_dup = store
            .submit_user_turn(
                s1.id,
                "req-1",
                "Hello Clara (ignored)",
                t0 + TimeDelta::seconds(1),
            )
            .unwrap();
        assert_eq!(u1.id, u1_dup.id);
        assert_eq!(u1.seq, 1);
        assert_eq!(u1_dup.content, "Hello Clara");

        let a1 = store
            .begin_assistant_turn(s1.id, "req-1", Some("qwen3.5"), t0)
            .unwrap();
        let a1_dup = store
            .begin_assistant_turn(s1.id, "req-1", Some("other"), t0 + TimeDelta::seconds(1))
            .unwrap();
        assert_eq!(a1.id, a1_dup.id);
        assert_eq!(a1.seq, 2);

        store
            .finish_assistant_turn(
                a1.id,
                TurnStatus::Completed,
                "Hi! How can I help?",
                120,
                18,
                0,
                Some(42.5),
                210.0,
                t0 + TimeDelta::seconds(2),
            )
            .unwrap();

        // Second session with an interrupted partial turn
        let t1 = t0 + TimeDelta::seconds(10);
        let s2 = store
            .create_session("Interrupted session", false, t1)
            .unwrap();
        let _u2 = store
            .submit_user_turn(s2.id, "req-2", "Start report", t1)
            .unwrap();
        let a2 = store
            .begin_assistant_turn(s2.id, "req-2", Some("qwen3.5"), t1)
            .unwrap();
        store
            .checkpoint_assistant_turn(
                a2.id,
                "Partial report: section 1",
                t1 + TimeDelta::seconds(1),
            )
            .unwrap();
        store
            .finish_assistant_turn(
                a2.id,
                TurnStatus::Interrupted,
                "Partial report: section 1",
                80,
                10,
                0,
                Some(30.0),
                100.0,
                t1 + TimeDelta::seconds(2),
            )
            .unwrap();

        // Interrupted turn must NOT set last_completed_at on s2
        let s2_loaded = store.get_session(s2.id).unwrap().unwrap();
        assert_eq!(s2_loaded.status, SessionStatus::Interrupted);
        assert!(s2_loaded.last_completed_at.is_none());

        // Reopen from disk: s2 retains its interrupted partial turn, and restore_latest_session
        // selects s2 (the most recently updated resumable session).
        drop(store);
        let reopened = SessionStore::open(&db_path).unwrap();
        let s2_turns = reopened.list_turns(s2.id, 10, 0).unwrap();
        assert_eq!(s2_turns.len(), 2);
        assert_eq!(s2_turns[1].status, TurnStatus::Interrupted);
        assert_eq!(s2_turns[1].content, "Partial report: section 1");

        let (restored, turns) = reopened.restore_latest_session().unwrap().unwrap();
        assert_eq!(restored.id, s2.id);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[1].content, "Partial report: section 1");

        // Now complete a third session and verify restore_latest_session picks the most recent
        // active/completed exchange by last_completed_at DESC
        let t2 = t1 + TimeDelta::seconds(20);
        let s3 = reopened
            .create_session("Latest completed", false, t2)
            .unwrap();
        reopened
            .submit_user_turn(s3.id, "req-3", "Final question", t2)
            .unwrap();
        let a3 = reopened
            .begin_assistant_turn(s3.id, "req-3", Some("qwen3.5"), t2)
            .unwrap();
        reopened
            .finish_assistant_turn(
                a3.id,
                TurnStatus::Completed,
                "Final answer",
                50,
                12,
                0,
                Some(15.0),
                90.0,
                t2 + TimeDelta::seconds(1),
            )
            .unwrap();

        let (restored2, turns2) = reopened.restore_latest_session().unwrap().unwrap();
        assert_eq!(restored2.id, s3.id);
        assert_eq!(turns2.len(), 2);
        assert_eq!(turns2[1].content, "Final answer");
    }

    #[test]
    fn summaries_record_and_supersede() {
        let store = SessionStore::open_in_memory().unwrap();
        let now = Utc::now();
        let s = store.create_session("Summary test", false, now).unwrap();

        let sum1 = store
            .record_summary(s.id, 1, 10, "First summary", now)
            .unwrap();
        assert_eq!(sum1.revision, 1);
        assert!(!sum1.superseded);

        let sum2 = store
            .record_summary(s.id, 11, 20, "Second summary", now)
            .unwrap();
        assert_eq!(sum2.revision, 1);

        let superseded_count = store.supersede_summaries_from_seq(s.id, 10).unwrap();
        assert_eq!(superseded_count, 2);
        assert!(store.list_active_summaries(s.id).unwrap().is_empty());
    }

    #[test]
    fn restore_latest_session_prefers_newer_interrupted_or_active_over_older_completed() {
        let store = SessionStore::open_in_memory().unwrap();
        let t0 = Utc::now();

        let completed = store.create_session("Completed", false, t0).unwrap();
        store
            .submit_user_turn(completed.id, "req-c", "Old question", t0)
            .unwrap();
        let a_c = store
            .begin_assistant_turn(completed.id, "req-c", Some("qwen3.5"), t0)
            .unwrap();
        store
            .finish_assistant_turn(
                a_c.id,
                TurnStatus::Completed,
                "Old answer",
                10,
                10,
                0,
                None,
                50.0,
                t0 + TimeDelta::seconds(1),
            )
            .unwrap();

        // Newer interrupted session (last_completed_at is None) must win over older completed.
        let t1 = t0 + TimeDelta::seconds(10);
        let interrupted = store.create_session("Interrupted", false, t1).unwrap();
        store
            .submit_user_turn(interrupted.id, "req-i", "Interrupted question", t1)
            .unwrap();
        let a_i = store
            .begin_assistant_turn(interrupted.id, "req-i", Some("qwen3.5"), t1)
            .unwrap();
        store
            .finish_assistant_turn(
                a_i.id,
                TurnStatus::Interrupted,
                "Partial",
                10,
                5,
                0,
                None,
                25.0,
                t1 + TimeDelta::seconds(1),
            )
            .unwrap();

        let (restored, _) = store.restore_latest_session().unwrap().unwrap();
        assert_eq!(restored.id, interrupted.id);

        // Newer active session without any completed turns must also win.
        let t2 = t1 + TimeDelta::seconds(10);
        let active = store.create_session("Active fresh", false, t2).unwrap();
        store
            .submit_user_turn(active.id, "req-a", "New question", t2)
            .unwrap();

        let (restored2, turns2) = store.restore_latest_session().unwrap().unwrap();
        assert_eq!(restored2.id, active.id);
        assert_eq!(turns2.len(), 1);
        assert_eq!(turns2[0].content, "New question");
    }

    #[test]
    fn latest_completed_continuity_skips_fresh_context_sessions() {
        let store = SessionStore::open_in_memory().unwrap();
        let t0 = Utc::now();

        let normal = store.create_session("Normal", false, t0).unwrap();
        store
            .submit_user_turn(normal.id, "req-n", "Normal prompt", t0)
            .unwrap();
        let a_n = store
            .begin_assistant_turn(normal.id, "req-n", Some("qwen3.5"), t0)
            .unwrap();
        store
            .finish_assistant_turn(
                a_n.id,
                TurnStatus::Completed,
                "Normal reply",
                10,
                10,
                0,
                None,
                50.0,
                t0 + TimeDelta::seconds(1),
            )
            .unwrap();

        let t1 = t0 + TimeDelta::seconds(10);
        let fresh = store.create_session("Fresh", true, t1).unwrap();
        store
            .submit_user_turn(fresh.id, "req-f", "Secret fresh prompt", t1)
            .unwrap();
        let a_f = store
            .begin_assistant_turn(fresh.id, "req-f", Some("qwen3.5"), t1)
            .unwrap();
        store
            .finish_assistant_turn(
                a_f.id,
                TurnStatus::Completed,
                "Secret fresh reply",
                10,
                10,
                0,
                None,
                50.0,
                t1 + TimeDelta::seconds(1),
            )
            .unwrap();

        let current = store
            .create_session("Current", false, t1 + TimeDelta::seconds(10))
            .unwrap();

        let (source_id, turns) = store
            .latest_completed_continuity(Some(current.id), 10)
            .unwrap()
            .unwrap();
        assert_eq!(source_id, normal.id);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[1].content, "Normal reply");

        // Excluding `normal` when only `fresh` remains must yield None.
        assert!(store
            .latest_completed_continuity(Some(normal.id), 10)
            .unwrap()
            .is_none());
    }

    #[test]
    fn list_recent_turns_returns_latest_chronological_beyond_1000() {
        let store = SessionStore::open_in_memory().unwrap();
        let t0 = Utc::now();
        let s = store.create_session("Long session", false, t0).unwrap();

        for i in 1..=1050_u64 {
            let req = format!("req-{i}");
            let ts = t0 + TimeDelta::seconds(i64::try_from(i).unwrap_or(i64::MAX));
            store
                .submit_user_turn(s.id, &req, &format!("msg-{i}"), ts)
                .unwrap();
        }

        let recent = store.list_recent_turns(s.id, 5).unwrap();
        assert_eq!(recent.len(), 5);
        let seqs: Vec<u64> = recent.iter().map(|t| t.seq).collect();
        assert_eq!(seqs, vec![1046, 1047, 1048, 1049, 1050]);
        assert_eq!(recent[0].content, "msg-1046");
        assert_eq!(recent[4].content, "msg-1050");
        assert!(store.list_recent_turns(s.id, 0).unwrap().is_empty());
    }

    #[test]
    fn migration_backfill_compression_and_hot_backup() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("legacy_v1.sqlite3");
        let backup_path = dir.path().join("backup.sqlite3");

        // Create a legacy v1 database without payload_blob or user_version.
        let legacy_session_id = RecordId::new();
        let legacy_turn_id = RecordId::new();
        let now_str = Utc::now().to_rfc3339();
        let legacy_text = "Legacy uncompressed turn content ".repeat(20);
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE conversation_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    fresh_context INTEGER NOT NULL DEFAULT 0,
                    latest_seq INTEGER NOT NULL DEFAULT 0,
                    last_completed_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE conversation_turns (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    request_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                    ttft_ms REAL,
                    total_ms REAL,
                    model TEXT,
                    tool_evidence_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(session_id, request_id, role)
                );
                CREATE TABLE conversation_summaries (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    start_seq INTEGER NOT NULL,
                    end_seq INTEGER NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1,
                    superseded INTEGER NOT NULL DEFAULT 0,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO conversation_sessions VALUES (?1, 'Legacy', 'active', 0, 1, NULL, ?2, ?2)",
                params![legacy_session_id.to_string(), now_str],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO conversation_turns
                    (id, session_id, seq, request_id, role, content, status, created_at, updated_at)
                 VALUES (?1, ?2, 1, 'r1', 'user', ?3, 'completed', ?4, ?4)",
                params![
                    legacy_turn_id.to_string(),
                    legacy_session_id.to_string(),
                    legacy_text,
                    now_str
                ],
            )
            .unwrap();
        }

        let store = SessionStore::open(&db_path).unwrap();
        assert_eq!(store.schema_version().unwrap(), SCHEMA_VERSION);

        // Before backfill, legacy turn falls back to legacy content column.
        let before = store.list_turns(legacy_session_id, 10, 0).unwrap();
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].content, legacy_text);

        // Backfill compresses into payload_blob and updates storage_stats.
        assert_eq!(store.backfill_compressed_turns(10).unwrap(), 1);
        assert_eq!(store.backfill_compressed_turns(10).unwrap(), 0);
        let after = store.list_turns(legacy_session_id, 10, 0).unwrap();
        assert_eq!(after[0].content, legacy_text);

        let (turn_count, uncompressed, compressed, pinned) = store.storage_stats().unwrap();
        assert_eq!(turn_count, 1);
        assert_eq!(uncompressed, legacy_text.len() as u64);
        assert!(compressed > 0 && compressed < uncompressed);
        assert_eq!(pinned, 0);

        // Hot backup preserves everything.
        store.backup_to(&backup_path).unwrap();
        let backed_up = SessionStore::open(&backup_path).unwrap();
        assert_eq!(backed_up.schema_version().unwrap(), SCHEMA_VERSION);
        assert_eq!(
            backed_up.list_turns(legacy_session_id, 10, 0).unwrap()[0].content,
            legacy_text
        );
    }

    #[test]
    fn outbox_atomic_enqueue_claim_complete_and_fail() {
        let store = SessionStore::open_in_memory().unwrap();
        let t0 = Utc::now();
        let s = store.create_session("Outbox", false, t0).unwrap();

        let _u = store
            .submit_user_turn(s.id, "req-1", "Hello Clara", t0)
            .unwrap();
        let a_ok = store
            .begin_assistant_turn(s.id, "req-1", Some("qwen"), t0)
            .unwrap();
        store
            .finish_assistant_turn(
                a_ok.id,
                TurnStatus::Completed,
                "Hi there!",
                10,
                5,
                0,
                None,
                20.0,
                t0 + TimeDelta::seconds(1),
            )
            .unwrap();

        // Failed assistant turn must NOT enqueue into learning_outbox.
        let a_fail = store
            .begin_assistant_turn(s.id, "req-2", Some("qwen"), t0 + TimeDelta::seconds(2))
            .unwrap();
        store
            .finish_assistant_turn(
                a_fail.id,
                TurnStatus::Failed,
                "",
                0,
                0,
                0,
                None,
                0.0,
                t0 + TimeDelta::seconds(3),
            )
            .unwrap();

        let (pending, cursor_seq) = store.outbox_stats().unwrap();
        assert_eq!(pending, 2);
        assert_eq!(cursor_seq, 0);

        let claimed = store
            .claim_pending_outbox(1, t0 + TimeDelta::seconds(4))
            .unwrap();
        assert_eq!(claimed.len(), 1);
        assert_eq!(claimed[0].status, OutboxStatus::Claimed);
        assert_eq!(claimed[0].attempts, 1);

        store
            .complete_outbox_item(&claimed[0].id, 1, t0 + TimeDelta::seconds(5))
            .unwrap();
        let (pending2, cursor_seq2) = store.outbox_stats().unwrap();
        assert_eq!(pending2, 1);
        assert_eq!(cursor_seq2, 1);

        let claimed2 = store
            .claim_pending_outbox(10, t0 + TimeDelta::seconds(6))
            .unwrap();
        assert_eq!(claimed2.len(), 1);
        store
            .fail_outbox_item(&claimed2[0].id, "timeout", t0 + TimeDelta::seconds(7))
            .unwrap();
        let (pending3, cursor_seq3) = store.outbox_stats().unwrap();
        assert_eq!(pending3, 0);
        assert_eq!(cursor_seq3, 1);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn paging_pinning_tombstone_restore_and_forget_invalidates_summaries() {
        use std::sync::Arc;

        use clara_governor::store::NewApprovalRequest;
        use clara_governor::{
            ApprovalCategory, AutonomyGovernor, DeletionPlan, DeletionPlanItem, ExplicitUserGrant,
            GovernorStore,
        };

        let store = SessionStore::open_in_memory().unwrap();
        let gov = AutonomyGovernor::new(Arc::new(GovernorStore::open_in_memory().unwrap()));
        let t0 = Utc::now();
        let s = store.create_session("Retention", false, t0).unwrap();

        let mut turns = Vec::new();
        for i in 1..=5_u64 {
            let turn = store
                .submit_user_turn(
                    s.id,
                    &format!("r-{i}"),
                    &format!("Turn {i} payload"),
                    t0 + TimeDelta::seconds(i64::try_from(i).unwrap_or(0)),
                )
                .unwrap();
            turns.push(turn);
        }

        // Keyset paging
        let page1 = store.list_turns_page(s.id, None, 2).unwrap();
        assert_eq!(page1.iter().map(|t| t.seq).collect::<Vec<_>>(), vec![4, 5]);
        let page2 = store.list_turns_page(s.id, Some(4), 2).unwrap();
        assert_eq!(page2.iter().map(|t| t.seq).collect::<Vec<_>>(), vec![2, 3]);

        // Record a summary covering seq 1..=3
        store
            .record_summary(s.id, 1, 3, "Summary of 1..3", t0 + TimeDelta::seconds(10))
            .unwrap();
        assert_eq!(store.list_active_summaries(s.id).unwrap().len(), 1);

        // Pin turn 2 and verify storage_stats counts it
        store
            .set_turn_pinned(turns[1].id, true, t0 + TimeDelta::seconds(11))
            .unwrap();
        let (_, _, _, pinned_count) = store.storage_stats().unwrap();
        assert_eq!(pinned_count, 1);
        store
            .set_turn_pinned(turns[1].id, false, t0 + TimeDelta::seconds(11))
            .unwrap();

        // Issue an explicit forget grant + permit via clara-governor for turns[1]
        let t_id_str = turns[1].id.to_string();
        let target_hash = sha256_hex(turns[1].content.as_bytes());
        let app = gov
            .store()
            .request_approval_dedup(
                &NewApprovalRequest {
                    categories: vec![ApprovalCategory::Delete],
                    action_kind: "explicit_forget".to_string(),
                    target_id: t_id_str.clone(),
                    target_hash: target_hash.clone(),
                    service_or_payee: None,
                    purpose: "forget turn".to_string(),
                    currency: None,
                    max_amount: None,
                    valid_until: None,
                    recurring: false,
                    one_time: true,
                    proposed_effects: vec![format!("forget {t_id_str}")],
                },
                t0,
            )
            .unwrap();
        gov.decide_approval(&app.id, true, "David", t0).unwrap();
        let grant = ExplicitUserGrant {
            approval_id: app.id,
            target_id: Some(t_id_str.clone()),
            target_hash: Some(target_hash.clone()),
            idempotency_key: "forget-turn-2".to_string(),
            reserve_amount: 0.0,
        };
        let plan = DeletionPlan {
            plan_id: "plan-1".to_string(),
            policy_version: 1,
            eligible_snapshot_count: 1,
            items: vec![DeletionPlanItem {
                record_id: t_id_str.clone(),
                store_kind: "conversation_turns".to_string(),
                revision: 1,
                uncompressed_bytes: 14,
                content_sha256: target_hash,
                pinned: false,
                age_secs: 0,
                dependencies: Vec::new(),
            }],
            excluded_ids: Vec::new(),
            total_uncompressed_bytes: 14,
            reason: "explicit forget".to_string(),
            explicit_forget: true,
            created_at: t0,
        };
        let permit = gov.authorize_explicit_forget(&plan, &grant, t0).unwrap();

        // Tombstone hides turn from paging, restore brings it back
        let tomb_entry = store
            .tombstone_turn(turns[1].id, &permit, 3600, t0 + TimeDelta::seconds(12))
            .unwrap();
        assert_eq!(tomb_entry.record_id, t_id_str);
        let after_tomb = store.list_turns_page(s.id, Some(4), 3).unwrap();
        assert_eq!(
            after_tomb.iter().map(|t| t.seq).collect::<Vec<_>>(),
            vec![1, 3]
        );

        store
            .restore_tombstoned_turn(turns[1].id, t0 + TimeDelta::seconds(13))
            .unwrap();
        let after_restore = store.list_turns_page(s.id, Some(4), 3).unwrap();
        assert_eq!(
            after_restore.iter().map(|t| t.seq).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );

        // Forget hard-deletes the turn and invalidates the covering summary
        let forget_entry = store
            .forget_turn(turns[1].id, &permit, t0 + TimeDelta::seconds(14))
            .unwrap();
        assert_eq!(forget_entry.record_id, t_id_str);
        assert!(store.list_active_summaries(s.id).unwrap().is_empty());
        let after_forget = store.list_turns_page(s.id, Some(4), 3).unwrap();
        assert_eq!(
            after_forget.iter().map(|t| t.seq).collect::<Vec<_>>(),
            vec![1, 3]
        );
    }

    #[test]
    fn claimed_outbox_rows_are_recovered_on_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("sessions.db");
        let t0 = Utc::now();

        {
            let store = SessionStore::open(&db_path).unwrap();
            let s = store.create_session("Outbox crash", false, t0).unwrap();
            store
                .submit_user_turn(s.id, "req-1", "Remember this", t0)
                .unwrap();
            let a = store.begin_assistant_turn(s.id, "req-1", None, t0).unwrap();
            store
                .finish_assistant_turn(
                    a.id,
                    TurnStatus::Completed,
                    "Saved",
                    10,
                    5,
                    0,
                    None,
                    12.0,
                    t0 + TimeDelta::seconds(1),
                )
                .unwrap();

            let claimed = store
                .claim_pending_outbox(10, t0 + TimeDelta::seconds(2))
                .unwrap();
            assert_eq!(claimed.len(), 2);
            assert!(claimed.iter().all(|c| c.status == OutboxStatus::Claimed));
            assert_eq!(store.outbox_stats().unwrap().0, 0);
        }

        // Reopen simulates process restart after a worker crashed mid-claim.
        let reopened = SessionStore::open(&db_path).unwrap();
        assert_eq!(reopened.outbox_stats().unwrap().0, 2);
        let reclaimed = reopened
            .claim_pending_outbox(10, t0 + TimeDelta::seconds(3))
            .unwrap();
        assert_eq!(reclaimed.len(), 2);
        assert!(reclaimed
            .iter()
            .all(|c| c.status == OutboxStatus::Claimed && c.attempts == 2));
    }
}
