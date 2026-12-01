//! Durable `SQLite` (WAL mode) persistence for Clara's homeostatic [`AffectiveState`].

use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use clara_core::{AffectiveState, AffectiveTrigger, EmotionLabel, EmotionTransition};
use rusqlite::{params, Connection, TransactionBehavior};

use crate::error::{Result, RuntimeError};

const MAX_RECENT_TRANSITIONS: usize = 1_000;

/// Durable `SQLite` WAL store for Clara's affective state and transition history.
#[derive(Debug)]
pub struct EmotionStore {
    conn: Mutex<Connection>,
}

impl EmotionStore {
    /// Open (or create) a durable `EmotionStore` at `db_path` with WAL mode and `synchronous = FULL`.
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        Self::init_connection(conn)
    }

    /// Open an in-memory `EmotionStore` for testing.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = FULL;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS emotion_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                valence REAL NOT NULL,
                arousal REAL NOT NULL,
                dominance REAL NOT NULL,
                warmth REAL NOT NULL,
                curiosity REAL NOT NULL,
                concern REAL NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS emotion_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                previous_label TEXT NOT NULL,
                new_label TEXT NOT NULL,
                trigger_kind TEXT NOT NULL,
                valence REAL NOT NULL,
                arousal REAL NOT NULL,
                warmth REAL NOT NULL,
                curiosity REAL NOT NULL,
                concern REAL NOT NULL,
                observed_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_emotion_history_observed_at
                ON emotion_history(observed_at DESC, id DESC);
            ",
        )?;

        let base = AffectiveState::default();
        conn.execute(
            "INSERT OR IGNORE INTO emotion_state (
                id, valence, arousal, dominance, warmth, curiosity, concern, updated_at
             ) VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                base.valence,
                base.arousal,
                base.dominance,
                base.warmth,
                base.curiosity,
                base.concern,
                base.updated_at.to_rfc3339(),
            ],
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Read the current persisted [`AffectiveState`].
    pub fn current_state(&self) -> Result<AffectiveState> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        read_state(&conn)
    }

    /// Load the current [`AffectiveState`], decay it toward baseline up to `now`, and persist it.
    pub fn load_and_decay(&self, now: DateTime<Utc>) -> Result<AffectiveState> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut state = read_state(&tx)?;
        state.decay_toward_baseline(now);
        write_state(&tx, &state)?;
        tx.commit()?;
        Ok(state)
    }

    /// Apply an [`AffectiveTrigger`] at `now`, persisting both the updated state and transition log.
    pub fn apply_trigger(
        &self,
        trigger: &AffectiveTrigger,
        now: DateTime<Utc>,
    ) -> Result<EmotionTransition> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut state = read_state(&tx)?;
        let transition = state.apply_trigger(trigger, now);

        write_state(&tx, &transition.state)?;
        tx.execute(
            "INSERT INTO emotion_history (
                previous_label, new_label, trigger_kind,
                valence, arousal, warmth, curiosity, concern, observed_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                transition.previous_label.as_str(),
                transition.new_label.as_str(),
                transition.trigger_kind,
                transition.state.valence,
                transition.state.arousal,
                transition.state.warmth,
                transition.state.curiosity,
                transition.state.concern,
                transition.observed_at.to_rfc3339(),
            ],
        )?;
        tx.commit()?;
        Ok(transition)
    }

    /// Return up to `limit` most recent [`EmotionTransition`] entries, newest first.
    pub fn recent_transitions(&self, limit: usize) -> Result<Vec<EmotionTransition>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let capped = limit.min(MAX_RECENT_TRANSITIONS);
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT previous_label, new_label, trigger_kind,
                    valence, arousal, warmth, curiosity, concern, observed_at
             FROM emotion_history
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let limit_i64 = i64::try_from(capped).unwrap_or(i64::MAX);
        let rows = stmt.query_map(params![limit_i64], |row| {
            let prev_str: String = row.get(0)?;
            let new_str: String = row.get(1)?;
            let trigger_kind: String = row.get(2)?;
            let valence: f64 = row.get(3)?;
            let arousal: f64 = row.get(4)?;
            let warmth: f64 = row.get(5)?;
            let curiosity: f64 = row.get(6)?;
            let concern: f64 = row.get(7)?;
            let observed_str: String = row.get(8)?;
            Ok((
                prev_str,
                new_str,
                trigger_kind,
                valence,
                arousal,
                warmth,
                curiosity,
                concern,
                observed_str,
            ))
        })?;

        let mut transitions = Vec::new();
        for row in rows {
            let (
                prev_str,
                new_str,
                trigger_kind,
                valence,
                arousal,
                warmth,
                curiosity,
                concern,
                observed_str,
            ) = row?;
            let observed_at = parse_utc(&observed_str)?;
            let mut state = AffectiveState {
                valence,
                arousal,
                dominance: AffectiveState::default().dominance,
                warmth,
                curiosity,
                concern,
                updated_at: observed_at,
            };
            state.clamp_in_place();
            transitions.push(EmotionTransition {
                previous_label: EmotionLabel::from_db_str(&prev_str).unwrap_or(EmotionLabel::Calm),
                new_label: EmotionLabel::from_db_str(&new_str).unwrap_or(EmotionLabel::Calm),
                state,
                trigger_kind,
                observed_at,
            });
        }
        Ok(transitions)
    }

    /// Hot `SQLite` backup to `dest_path`.
    pub fn backup_to(&self, dest_path: &Path) -> Result<()> {
        if let Some(parent) = dest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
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
}

fn read_state(conn: &Connection) -> Result<AffectiveState> {
    let (valence, arousal, dominance, warmth, curiosity, concern, updated_at_str): (
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        String,
    ) = conn.query_row(
        "SELECT valence, arousal, dominance, warmth, curiosity, concern, updated_at
         FROM emotion_state WHERE id = 1",
        [],
        |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
                row.get(6)?,
            ))
        },
    )?;
    let updated_at = parse_utc(&updated_at_str)?;
    let mut state = AffectiveState {
        valence,
        arousal,
        dominance,
        warmth,
        curiosity,
        concern,
        updated_at,
    };
    state.clamp_in_place();
    Ok(state)
}

fn write_state(conn: &Connection, state: &AffectiveState) -> Result<()> {
    conn.execute(
        "UPDATE emotion_state
         SET valence = ?1, arousal = ?2, dominance = ?3,
             warmth = ?4, curiosity = ?5, concern = ?6, updated_at = ?7
         WHERE id = 1",
        params![
            state.valence,
            state.arousal,
            state.dominance,
            state.warmth,
            state.curiosity,
            state.concern,
            state.updated_at.to_rfc3339(),
        ],
    )?;
    Ok(())
}

fn parse_utc(raw: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| RuntimeError::Unavailable(format!("invalid emotion timestamp '{raw}': {e}")))
}

#[cfg(test)]
mod tests {
    use chrono::Duration;
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn emotion_store_persists_triggers_decays_and_backs_up() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("emotion.sqlite3");
        let backup_path = tmp.path().join("backup/emotion.sqlite3");

        let store = EmotionStore::open(&db_path).unwrap();
        let initial = store.current_state().unwrap();
        assert_eq!(initial.label(), EmotionLabel::Calm);

        let t0 = initial.updated_at + Duration::seconds(10);
        let transition = store
            .apply_trigger(
                &AffectiveTrigger::UserMessage {
                    sentiment_hint: 0.6,
                    is_question: true,
                    is_correction: false,
                },
                t0,
            )
            .unwrap();
        assert_eq!(transition.trigger_kind, "user_message");
        assert!(transition.state.curiosity > initial.curiosity);

        let t1 = t0 + Duration::seconds(5);
        let _err_transition = store
            .apply_trigger(&AffectiveTrigger::SystemError { severity: 0.9 }, t1)
            .unwrap();

        let recent = store.recent_transitions(10).unwrap();
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].trigger_kind, "system_error");
        assert_eq!(recent[1].trigger_kind, "user_message");
        assert!(store.recent_transitions(0).unwrap().is_empty());

        let decayed = store.load_and_decay(t1 + Duration::hours(6)).unwrap();
        assert!((decayed.concern - AffectiveState::default().concern).abs() < 0.01);

        store.backup_to(&backup_path).unwrap();
        let restored = EmotionStore::open(&backup_path).unwrap();
        assert_eq!(restored.recent_transitions(10).unwrap().len(), 2);
        assert!((restored.current_state().unwrap().concern - decayed.concern).abs() < 1e-9);
    }
}
