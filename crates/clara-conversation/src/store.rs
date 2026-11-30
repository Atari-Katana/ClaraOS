//! Durable `SQLite` (WAL mode) persistence for conversation sessions, turns, and summaries.

use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use clara_core::temporal::RecordId;
use clara_core::ClaraError;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{ConversationError, Result};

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
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS conversation_sessions (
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
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_summaries_session_seq
                ON conversation_summaries(session_id, start_seq, end_seq);",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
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
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let turns = list_turns_conn(&conn, session.id, usize::MAX, 0)?;
        Ok(Some((session, turns)))
    }

    /// List turns for a session ordered by `seq ASC`.
    pub fn list_turns(
        &self,
        session_id: RecordId,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<TurnRecord>> {
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        list_turns_conn(&conn, session_id, limit, offset)
    }

    /// List the most recent `limit` turns for a session in chronological `seq ASC` order.
    pub fn list_recent_turns(&self, session_id: RecordId, limit: usize) -> Result<Vec<TurnRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut stmt = conn.prepare(
            "SELECT id, session_id, seq, request_id, role, content, status,
                    prompt_tokens, completion_tokens, reasoning_tokens,
                    ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at
             FROM conversation_turns
             WHERE session_id = ?1
             ORDER BY seq DESC
             LIMIT ?2",
        )?;
        let mut rows = stmt
            .query_map(params![session_id.to_string(), limit_i64], row_to_turn)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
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
        let mut conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sid_str = session_id.to_string();

        if let Some(existing) = tx
            .query_row(
                "SELECT id, session_id, seq, request_id, role, content, status,
                        prompt_tokens, completion_tokens, reasoning_tokens,
                        ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at
                 FROM conversation_turns
                 WHERE session_id = ?1 AND request_id = ?2 AND role = 'user'",
                params![sid_str, request_id],
                row_to_turn,
            )
            .optional()?
        {
            tx.commit()?;
            return Ok(existing);
        }

        let next_seq = allocate_next_seq(&tx, &sid_str, now)?;
        let turn_id = RecordId::new();
        let now_str = now.to_rfc3339();
        tx.execute(
            "INSERT INTO conversation_turns
                (id, session_id, seq, request_id, role, content, status,
                 prompt_tokens, completion_tokens, reasoning_tokens,
                 ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 'user', ?5, ?6, 0, 0, 0, NULL, NULL, NULL, NULL, ?7, ?7)",
            params![
                turn_id.to_string(),
                sid_str,
                u64_to_i64(next_seq),
                request_id,
                content,
                TurnStatus::Completed.as_str(),
                now_str,
            ],
        )?;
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
        let mut conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sid_str = session_id.to_string();

        if let Some(existing) = tx
            .query_row(
                "SELECT id, session_id, seq, request_id, role, content, status,
                        prompt_tokens, completion_tokens, reasoning_tokens,
                        ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at
                 FROM conversation_turns
                 WHERE session_id = ?1 AND request_id = ?2 AND role = 'assistant'",
                params![sid_str, request_id],
                row_to_turn,
            )
            .optional()?
        {
            tx.commit()?;
            return Ok(existing);
        }

        let next_seq = allocate_next_seq(&tx, &sid_str, now)?;
        let turn_id = RecordId::new();
        let now_str = now.to_rfc3339();
        tx.execute(
            "INSERT INTO conversation_turns
                (id, session_id, seq, request_id, role, content, status,
                 prompt_tokens, completion_tokens, reasoning_tokens,
                 ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 'assistant', '', ?5, 0, 0, 0, NULL, NULL, ?6, NULL, ?7, ?7)",
            params![
                turn_id.to_string(),
                sid_str,
                u64_to_i64(next_seq),
                request_id,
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
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let now_str = now.to_rfc3339();
        let updated = conn.execute(
            "UPDATE conversation_turns
             SET content = ?2, status = ?3, updated_at = ?4
             WHERE id = ?1",
            params![
                turn_id.to_string(),
                partial_content,
                TurnStatus::Streaming.as_str(),
                now_str,
            ],
        )?;
        if updated == 0 {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        }
        conn.execute(
            "UPDATE conversation_sessions
             SET updated_at = ?2
             WHERE id = (SELECT session_id FROM conversation_turns WHERE id = ?1)",
            params![turn_id.to_string(), now_str],
        )?;
        Ok(())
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
        let mut conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_str = now.to_rfc3339();
        let tid_str = turn_id.to_string();

        let updated = tx.execute(
            "UPDATE conversation_turns
             SET status = ?2,
                 content = ?3,
                 prompt_tokens = ?4,
                 completion_tokens = ?5,
                 reasoning_tokens = ?6,
                 ttft_ms = ?7,
                 total_ms = ?8,
                 updated_at = ?9
             WHERE id = ?1",
            params![
                tid_str,
                status.as_str(),
                content,
                u64_to_i64(prompt_tokens),
                u64_to_i64(completion_tokens),
                u64_to_i64(reasoning_tokens),
                ttft_ms,
                total_ms,
                now_str,
            ],
        )?;
        if updated == 0 {
            return Err(ConversationError::NotFound(format!("turn {turn_id}")));
        }

        let turn = tx.query_row(
            "SELECT id, session_id, seq, request_id, role, content, status,
                    prompt_tokens, completion_tokens, reasoning_tokens,
                    ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at
             FROM conversation_turns
             WHERE id = ?1",
            params![tid_str],
            row_to_turn,
        )?;

        if status == TurnStatus::Completed {
            tx.execute(
                "UPDATE conversation_sessions
                 SET last_completed_at = ?2, updated_at = ?2
                 WHERE id = ?1",
                params![turn.session_id.to_string(), now_str],
            )?;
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

    /// Return the source session ID and last `max_turns` completed turns for cross-session continuity.
    pub fn latest_completed_continuity(
        &self,
        exclude_session_id: Option<RecordId>,
        max_turns: usize,
    ) -> Result<Option<(RecordId, Vec<TurnRecord>)>> {
        if max_turns == 0 {
            return Ok(None);
        }
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
                       WHERE t.session_id = s.id AND t.status = 'completed'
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
        let limit = i64::try_from(max_turns).unwrap_or(i64::MAX);
        let mut stmt = conn.prepare(
            "SELECT id, session_id, seq, request_id, role, content, status,
                    prompt_tokens, completion_tokens, reasoning_tokens,
                    ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at
             FROM conversation_turns
             WHERE session_id = ?1 AND status = 'completed'
             ORDER BY seq DESC
             LIMIT ?2",
        )?;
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
        let mut conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let id = RecordId::new();
        let now_str = now.to_rfc3339();

        tx.execute(
            "INSERT INTO conversation_summaries
                (id, session_id, start_seq, end_seq, revision, superseded, summary, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6, ?7)",
            params![
                id.to_string(),
                sid_str,
                u64_to_i64(start_seq),
                u64_to_i64(end_seq),
                u64_to_i64(revision),
                summary,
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
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = conn.execute(
            "UPDATE conversation_summaries
             SET superseded = 1
             WHERE session_id = ?1 AND end_seq >= ?2 AND superseded = 0",
            params![session_id.to_string(), u64_to_i64(from_seq)],
        )?;
        Ok(count)
    }

    /// List non-superseded summaries for a session ordered by `start_seq ASC, revision DESC`.
    pub fn list_active_summaries(&self, session_id: RecordId) -> Result<Vec<SessionSummaryRecord>> {
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT id, session_id, start_seq, end_seq, revision, superseded, summary, created_at
             FROM conversation_summaries
             WHERE session_id = ?1 AND superseded = 0
             ORDER BY start_seq ASC, revision DESC",
        )?;
        let rows = stmt
            .query_map(params![session_id.to_string()], row_to_summary)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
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
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let offset_i64 = i64::try_from(offset).unwrap_or(i64::MAX);
    let mut stmt = conn.prepare(
        "SELECT id, session_id, seq, request_id, role, content, status,
                prompt_tokens, completion_tokens, reasoning_tokens,
                ttft_ms, total_ms, model, tool_evidence_json, created_at, updated_at
         FROM conversation_turns
         WHERE session_id = ?1
         ORDER BY seq ASC
         LIMIT ?2 OFFSET ?3",
    )?;
    let rows = stmt
        .query_map(
            params![session_id.to_string(), limit_i64, offset_i64],
            row_to_turn,
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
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
    let seq: i64 = row.get(2)?;
    let status_str: String = row.get(6)?;
    let prompt_tokens: i64 = row.get(7)?;
    let completion_tokens: i64 = row.get(8)?;
    let reasoning_tokens: i64 = row.get(9)?;
    let created_str: String = row.get(14)?;
    let updated_str: String = row.get(15)?;

    Ok(TurnRecord {
        id: parse_record_id(&id_str).map_err(to_sql_err)?,
        session_id: parse_record_id(&session_id_str).map_err(to_sql_err)?,
        seq: i64_to_u64(seq),
        request_id: row.get(3)?,
        role: row.get(4)?,
        content: row.get(5)?,
        status: TurnStatus::from_str(&status_str).map_err(to_sql_err)?,
        prompt_tokens: i64_to_u64(prompt_tokens),
        completion_tokens: i64_to_u64(completion_tokens),
        reasoning_tokens: i64_to_u64(reasoning_tokens),
        ttft_ms: row.get(10)?,
        total_ms: row.get(11)?,
        model: row.get(12)?,
        tool_evidence_json: row.get(13)?,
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
}
