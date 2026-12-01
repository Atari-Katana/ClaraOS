//! Spontaneous notification dispatcher with deduplication, throttling, and quiet hours.

use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use clara_core::temporal::RecordId;
use clara_core::ClaraError;
use clara_uto::QuietHours;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::error::Result;

/// A spontaneous notification initiated by Clara.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpontaneousNotice {
    pub id: RecordId,
    pub idempotency_key: String,
    pub title: String,
    pub body: String,
    pub created_at: DateTime<Utc>,
    pub delivered_at: Option<DateTime<Utc>>,
}

/// Deduplicated, quiet-hours-aware notification dispatcher.
pub struct NotificationDispatcher {
    conn: Mutex<Connection>,
    quiet_hours: QuietHours,
    min_interval: Duration,
}

impl NotificationDispatcher {
    /// Open or create a durable `NotificationDispatcher` at `db_path`.
    pub fn open(db_path: &Path, quiet_hours: QuietHours, min_interval_secs: i64) -> Result<Self> {
        if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| ClaraError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let conn = Connection::open(db_path)?;
        Self::init(conn, quiet_hours, min_interval_secs)
    }

    /// Open an in-memory dispatcher for tests.
    pub fn open_in_memory(quiet_hours: QuietHours, min_interval_secs: i64) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn, quiet_hours, min_interval_secs)
    }

    fn init(conn: Connection, quiet_hours: QuietHours, min_interval_secs: i64) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;",
        )?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS notifications (
                id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                delivered_at TEXT
            );",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
            quiet_hours,
            min_interval: Duration::seconds(min_interval_secs.max(0)),
        })
    }

    /// Queue a spontaneous notice idempotently (returns `false` if already queued/sent).
    pub fn enqueue(
        &self,
        idempotency_key: &str,
        title: &str,
        body: &str,
        now: DateTime<Utc>,
    ) -> Result<bool> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let inserted = conn.execute(
            "INSERT OR IGNORE INTO notifications (id, idempotency_key, title, body, created_at, delivered_at)
             VALUES (?1, ?2, ?3, ?4, ?5, NULL)",
            params![
                RecordId::new().to_string(),
                idempotency_key,
                title,
                body,
                now.to_rfc3339(),
            ],
        )?;
        Ok(inserted > 0)
    }

    /// Deliver at most one pending notice if outside `quiet_hours` and `min_interval` has elapsed.
    pub fn poll_next(&self, now: DateTime<Utc>) -> Result<Option<SpontaneousNotice>> {
        if self.quiet_hours.is_quiet(now) {
            return Ok(None);
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let last_delivered: Option<String> = conn
            .query_row(
                "SELECT delivered_at FROM notifications WHERE delivered_at IS NOT NULL ORDER BY delivered_at DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(ts) = last_delivered {
            if let Ok(dt) = DateTime::parse_from_rfc3339(&ts) {
                if now - dt.with_timezone(&Utc) < self.min_interval {
                    return Ok(None);
                }
            }
        }

        let tx = conn.transaction()?;
        let row: Option<(String, String, String, String, String)> = tx
            .query_row(
                "SELECT id, idempotency_key, title, body, created_at
                 FROM notifications
                 WHERE delivered_at IS NULL
                 ORDER BY created_at ASC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;

        let Some((id_s, idem, title, body, created_s)) = row else {
            return Ok(None);
        };

        let id = uuid::Uuid::parse_str(&id_s)
            .map(RecordId)
            .map_err(|e| ClaraError::Validation(format!("invalid notification id '{id_s}': {e}")))?;

        tx.execute(
            "UPDATE notifications SET delivered_at = ?1 WHERE id = ?2",
            params![now.to_rfc3339(), id_s],
        )?;
        tx.commit()?;

        Ok(Some(SpontaneousNotice {
            id,
            idempotency_key: idem,
            title,
            body,
            created_at: DateTime::parse_from_rfc3339(&created_s)
                .map_or(now, |d| d.with_timezone(&Utc)),
            delivered_at: Some(now),
        }))
    }
}
