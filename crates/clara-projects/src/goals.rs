//! Goal & Objective Generator (`GoalGenerator`) with motivational weighting,
//! `SQLite` WAL persistence, cooldowns, and bounded sub-goal decomposition.

use std::path::Path;
use std::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use clara_core::temporal::RecordId;
use clara_core::{
    BehavioralProfile, ConsolidationFeedback, DriveSignal, GoalFeedback, GoalStatus,
    MotivationalWeights,
};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{ProjectError, Result};

/// Lifecycle state of an autonomous goal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalState {
    Pending,
    Active,
    Blocked,
    Overridden,
    Completed,
    Abandoned,
}

impl GoalState {
    /// Canonical `snake_case` database representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Active => "active",
            Self::Blocked => "blocked",
            Self::Overridden => "overridden",
            Self::Completed => "completed",
            Self::Abandoned => "abandoned",
        }
    }

    /// Parse a [`GoalState`] from its database string representation.
    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "pending" => Some(Self::Pending),
            "active" => Some(Self::Active),
            "blocked" => Some(Self::Blocked),
            "overridden" => Some(Self::Overridden),
            "completed" => Some(Self::Completed),
            "abandoned" => Some(Self::Abandoned),
            _ => None,
        }
    }

    /// Returns `true` if the goal is in a terminal state (`Completed` or `Abandoned`).
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Abandoned)
    }
}

/// Durable autonomous goal record persisted in `SQLite`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoalRecord {
    pub id: RecordId,
    pub parent_goal_id: Option<RecordId>,
    pub drive_id: Option<RecordId>,
    pub title: String,
    pub rationale: String,
    pub domain_tags: Vec<String>,
    pub priority_score: f64,
    pub state: GoalState,
    pub depth: u32,
    pub retry_count: u32,
    pub cooldown_until: Option<DateTime<Utc>>,
    pub last_status_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Policy configuration for [`GoalGenerator`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GoalPolicy {
    pub weights: MotivationalWeights,
    pub max_retries: u32,
    pub max_subgoal_depth: u32,
    pub blocked_backoff_secs: i64,
    pub overridden_cooldown_secs: i64,
    pub max_active_goals: usize,
}

impl Default for GoalPolicy {
    fn default() -> Self {
        Self {
            weights: MotivationalWeights::default(),
            max_retries: 3,
            max_subgoal_depth: 2,
            blocked_backoff_secs: 60,
            overridden_cooldown_secs: 30,
            max_active_goals: 16,
        }
    }
}

/// Goal & Objective Generator backed by `SQLite` WAL.
pub struct GoalGenerator {
    conn: Mutex<Connection>,
    policy: GoalPolicy,
    behavioral_profile: Mutex<BehavioralProfile>,
}

impl GoalGenerator {
    /// Open or create a durable [`GoalGenerator`] at `db_path`.
    pub fn open(db_path: &Path, policy: GoalPolicy) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| clara_core::ClaraError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
        }
        let conn = Connection::open(db_path)?;
        Self::init(conn, policy)
    }

    /// Open an in-memory [`GoalGenerator`] for tests.
    pub fn open_in_memory(policy: GoalPolicy) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn, policy)
    }

    fn init(conn: Connection, policy: GoalPolicy) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS goals (
                id TEXT PRIMARY KEY,
                parent_goal_id TEXT,
                drive_id TEXT,
                title TEXT NOT NULL,
                rationale TEXT NOT NULL,
                domain_tags_json TEXT NOT NULL,
                priority_score REAL NOT NULL,
                state TEXT NOT NULL,
                depth INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                cooldown_until TEXT,
                last_status_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_goals_state_priority
                ON goals(state, priority_score DESC, created_at ASC);
            CREATE INDEX IF NOT EXISTS idx_goals_drive_id
                ON goals(drive_id);
            CREATE TABLE IF NOT EXISTS goal_behavioral_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                profile_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );",
        )?;

        let persisted_profile: Option<String> = conn
            .query_row(
                "SELECT profile_json FROM goal_behavioral_profile WHERE id = 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let profile = match persisted_profile {
            Some(json_str) => serde_json::from_str(&json_str).map_err(|e| {
                ProjectError::PolicyViolation(format!(
                    "failed to deserialize goal_behavioral_profile: {e}"
                ))
            })?,
            None => BehavioralProfile {
                weights: policy.weights,
                ..Default::default()
            },
        };

        Ok(Self {
            conn: Mutex::new(conn),
            policy,
            behavioral_profile: Mutex::new(profile),
        })
    }

    /// Ingest [`DriveSignal`]s, compute motivational priority via the live `behavioral_profile`
    /// weights (optionally modulated by [`clara_core::AffectiveState`]), deduplicate against
    /// existing non-terminal goals for the same `drive_id` (updating `priority_score` if higher),
    /// enforce `max_active_goals`, and persist to `goals`.
    pub fn ingest_drive_signals_with_affect(
        &self,
        signals: &[DriveSignal],
        affect: Option<&clara_core::AffectiveState>,
        now: DateTime<Utc>,
    ) -> Result<Vec<GoalRecord>> {
        let weights = self
            .behavioral_profile
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .weights;
        let (curiosity_mult, caution_boost) = affect.map_or(
            (1.0, 0.0),
            clara_core::AffectiveState::motivational_modulation,
        );

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let mut non_terminal_count = count_non_terminal_in_conn(&tx)?;
        let mut results = Vec::new();
        let now_s = now.to_rfc3339();

        for sig in signals {
            if sig.title.trim().is_empty() || sig.rationale.trim().is_empty() {
                continue;
            }
            let base_priority = weights.score(sig);
            let is_caution_drive = sig.domain_tags.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "knowledge_gap" | "verification" | "contradiction"
                )
            });
            let boost = if caution_boost > 0.0 && is_caution_drive {
                caution_boost
            } else {
                0.0
            };
            let priority = (base_priority * curiosity_mult + boost).clamp(0.0, 1.0);

            if let Some(mut existing) = find_non_terminal_by_drive_in_conn(&tx, sig.drive_id)? {
                if priority > existing.priority_score {
                    existing.priority_score = priority;
                    existing.updated_at = now;
                    tx.execute(
                        "UPDATE goals SET priority_score = ?1, updated_at = ?2 WHERE id = ?3",
                        params![existing.priority_score, now_s, existing.id.to_string()],
                    )?;
                }
                results.push(existing);
                continue;
            }

            if non_terminal_count >= self.policy.max_active_goals {
                continue;
            }

            let rec = GoalRecord {
                id: RecordId::new(),
                parent_goal_id: None,
                drive_id: Some(sig.drive_id),
                title: sig.title.clone(),
                rationale: sig.rationale.clone(),
                domain_tags: sig.domain_tags.clone(),
                priority_score: priority,
                state: GoalState::Pending,
                depth: 0,
                retry_count: 0,
                cooldown_until: None,
                last_status_reason: None,
                created_at: now,
                updated_at: now,
            };
            insert_goal_in_conn(&tx, &rec)?;
            non_terminal_count += 1;
            results.push(rec);
        }

        tx.commit()?;
        Ok(results)
    }

    /// Ingest [`DriveSignal`]s, compute motivational priority via the live `behavioral_profile`
    /// weights, deduplicate against existing non-terminal goals for the same `drive_id` (updating
    /// `priority_score` if higher), enforce `max_active_goals`, and persist to `goals`.
    pub fn ingest_drive_signals(
        &self,
        signals: &[DriveSignal],
        now: DateTime<Utc>,
    ) -> Result<Vec<GoalRecord>> {
        self.ingest_drive_signals_with_affect(signals, None, now)
    }

    /// Return a snapshot of the live [`BehavioralProfile`].
    #[must_use]
    pub fn behavioral_profile(&self) -> BehavioralProfile {
        *self
            .behavioral_profile
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Update the live [`BehavioralProfile`] from [`ConsolidationFeedback`] and persist it to `SQLite`.
    pub fn apply_consolidation_feedback(
        &self,
        feedback: &ConsolidationFeedback,
    ) -> Result<BehavioralProfile> {
        let mut profile_guard = self
            .behavioral_profile
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut updated = *profile_guard;
        updated.apply_consolidation(feedback);

        let profile_json = serde_json::to_string(&updated).map_err(|e| {
            ProjectError::PolicyViolation(format!("failed to serialize behavioral_profile: {e}"))
        })?;

        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        conn.execute(
            "INSERT INTO goal_behavioral_profile (id, profile_json, updated_at)
             VALUES (1, ?1, ?2)
             ON CONFLICT(id) DO UPDATE SET
                 profile_json = excluded.profile_json,
                 updated_at = excluded.updated_at",
            params![profile_json, feedback.observed_at.to_rfc3339()],
        )?;

        *profile_guard = updated;
        Ok(updated)
    }

    /// Manually enqueue a goal into the `Pending` queue.
    pub fn enqueue_goal(
        &self,
        title: &str,
        rationale: &str,
        domain_tags: Vec<String>,
        priority_score: f64,
        drive_id: Option<RecordId>,
        now: DateTime<Utc>,
    ) -> Result<GoalRecord> {
        if title.trim().is_empty() || rationale.trim().is_empty() {
            return Err(ProjectError::PolicyViolation(
                "goal title and rationale must be non-empty".to_string(),
            ));
        }
        if !priority_score.is_finite() {
            return Err(ProjectError::PolicyViolation(
                "priority_score must be finite".to_string(),
            ));
        }

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let non_terminal_count = count_non_terminal_in_conn(&tx)?;
        if non_terminal_count >= self.policy.max_active_goals {
            return Err(ProjectError::PolicyViolation(format!(
                "max_active_goals ({}) reached",
                self.policy.max_active_goals
            )));
        }

        let rec = GoalRecord {
            id: RecordId::new(),
            parent_goal_id: None,
            drive_id,
            title: title.to_string(),
            rationale: rationale.to_string(),
            domain_tags,
            priority_score: priority_score.clamp(0.0, 1.0),
            state: GoalState::Pending,
            depth: 0,
            retry_count: 0,
            cooldown_until: None,
            last_status_reason: None,
            created_at: now,
            updated_at: now,
        };
        insert_goal_in_conn(&tx, &rec)?;
        tx.commit()?;
        Ok(rec)
    }

    /// Select the highest-priority `Pending`, `Blocked`, or `Overridden` goal whose
    /// `cooldown_until` is `None` or `<= now`, transition it to `GoalState::Active`,
    /// and return it.
    pub fn next_ranked_goal(&self, now: DateTime<Utc>) -> Result<Option<GoalRecord>> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let candidates: Vec<GoalRecord> = {
            let mut stmt = tx.prepare(
                "SELECT id, parent_goal_id, drive_id, title, rationale, domain_tags_json,
                        priority_score, state, depth, retry_count, cooldown_until,
                        last_status_reason, created_at, updated_at
                 FROM goals
                 WHERE state IN ('pending', 'blocked', 'overridden')
                 ORDER BY priority_score DESC, created_at ASC",
            )?;
            let rows = stmt.query_map([], row_to_goal)?;
            rows.collect::<std::result::Result<Vec<_>, _>>()?
        };

        let Some(mut chosen) = candidates
            .into_iter()
            .find(|g| g.cooldown_until.is_none_or(|until| until <= now))
        else {
            return Ok(None);
        };

        chosen.state = GoalState::Active;
        chosen.updated_at = now;
        tx.execute(
            "UPDATE goals SET state = ?1, updated_at = ?2 WHERE id = ?3",
            params![
                chosen.state.as_str(),
                chosen.updated_at.to_rfc3339(),
                chosen.id.to_string(),
            ],
        )?;

        tx.commit()?;
        Ok(Some(chosen))
    }

    /// Apply structured closed-loop feedback to a goal.
    ///
    /// When `GoalStatus::Blocked` exhausts `max_retries` and `depth < max_subgoal_depth`,
    /// the parent goal is marked `Abandoned` and a bounded `Pending` sub-goal (`depth + 1`)
    /// is inserted; the updated parent `GoalRecord` is returned.
    pub fn apply_feedback(&self, feedback: &GoalFeedback) -> Result<GoalRecord> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let mut goal = get_goal_in_conn(&tx, feedback.goal_id)?
            .ok_or_else(|| ProjectError::NotFound(feedback.goal_id.to_string()))?;

        if goal.state.is_terminal() {
            return Err(ProjectError::PolicyViolation(format!(
                "cannot apply feedback to terminal goal '{}' in state '{}'",
                goal.id,
                goal.state.as_str()
            )));
        }

        goal.updated_at = feedback.observed_at;

        match &feedback.status {
            GoalStatus::Complete { reason, .. } => {
                goal.state = GoalState::Completed;
                goal.cooldown_until = None;
                goal.last_status_reason = Some(reason.clone());
            }
            GoalStatus::Blocked { reason, .. } => {
                goal.retry_count = goal.retry_count.saturating_add(1);
                goal.last_status_reason = Some(reason.clone());

                if goal.retry_count >= self.policy.max_retries {
                    goal.state = GoalState::Abandoned;
                    goal.cooldown_until = None;

                    if goal.depth < self.policy.max_subgoal_depth {
                        let subgoal = GoalRecord {
                            id: RecordId::new(),
                            parent_goal_id: Some(goal.id),
                            drive_id: goal.drive_id,
                            title: format!("Subgoal (d{}): {}", goal.depth + 1, goal.title),
                            rationale: format!(
                                "Decomposed after {} blocked retries: {}",
                                goal.retry_count, reason
                            ),
                            domain_tags: goal.domain_tags.clone(),
                            priority_score: (goal.priority_score * 0.85).clamp(0.0, 1.0),
                            state: GoalState::Pending,
                            depth: goal.depth + 1,
                            retry_count: 0,
                            cooldown_until: None,
                            last_status_reason: None,
                            created_at: feedback.observed_at,
                            updated_at: feedback.observed_at,
                        };
                        insert_goal_in_conn(&tx, &subgoal)?;
                    }
                } else {
                    goal.state = GoalState::Blocked;
                    let shift = goal.retry_count.saturating_sub(1).min(10);
                    let backoff_secs = self
                        .policy
                        .blocked_backoff_secs
                        .saturating_mul(1_i64 << shift);
                    goal.cooldown_until =
                        Some(feedback.observed_at + Duration::seconds(backoff_secs));
                }
            }
            GoalStatus::Overridden { reason, .. } => {
                goal.state = GoalState::Overridden;
                goal.cooldown_until = Some(
                    feedback.observed_at + Duration::seconds(self.policy.overridden_cooldown_secs),
                );
                goal.priority_score = (goal.priority_score * 0.9).clamp(0.0, 1.0);
                goal.last_status_reason = Some(reason.clone());
            }
        }

        tx.execute(
            "UPDATE goals
             SET priority_score = ?1, state = ?2, retry_count = ?3,
                 cooldown_until = ?4, last_status_reason = ?5, updated_at = ?6
             WHERE id = ?7",
            params![
                goal.priority_score,
                goal.state.as_str(),
                goal.retry_count,
                goal.cooldown_until.map(|dt| dt.to_rfc3339()),
                goal.last_status_reason,
                goal.updated_at.to_rfc3339(),
                goal.id.to_string(),
            ],
        )?;

        tx.commit()?;
        Ok(goal)
    }

    /// List all persisted goals ordered by `priority_score` descending, then `created_at` ascending.
    pub fn list_goals(&self) -> Result<Vec<GoalRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT id, parent_goal_id, drive_id, title, rationale, domain_tags_json,
                    priority_score, state, depth, retry_count, cooldown_until,
                    last_status_reason, created_at, updated_at
             FROM goals
             ORDER BY priority_score DESC, created_at ASC",
        )?;
        let rows = stmt.query_map([], row_to_goal)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(ProjectError::from)
    }

    /// Fetch a single goal by its [`RecordId`].
    pub fn get_goal(&self, id: RecordId) -> Result<Option<GoalRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        get_goal_in_conn(&conn, id)
    }
}

fn count_non_terminal_in_conn(conn: &Connection) -> Result<usize> {
    let count: usize = conn.query_row(
        "SELECT COUNT(*) FROM goals WHERE state IN ('pending', 'active', 'blocked', 'overridden')",
        [],
        |r| r.get(0),
    )?;
    Ok(count)
}

fn find_non_terminal_by_drive_in_conn(
    conn: &Connection,
    drive_id: RecordId,
) -> Result<Option<GoalRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, parent_goal_id, drive_id, title, rationale, domain_tags_json,
                priority_score, state, depth, retry_count, cooldown_until,
                last_status_reason, created_at, updated_at
         FROM goals
         WHERE drive_id = ?1 AND state IN ('pending', 'active', 'blocked', 'overridden')
         ORDER BY created_at ASC
         LIMIT 1",
    )?;
    stmt.query_row(params![drive_id.to_string()], row_to_goal)
        .optional()
        .map_err(ProjectError::from)
}

fn get_goal_in_conn(conn: &Connection, id: RecordId) -> Result<Option<GoalRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, parent_goal_id, drive_id, title, rationale, domain_tags_json,
                priority_score, state, depth, retry_count, cooldown_until,
                last_status_reason, created_at, updated_at
         FROM goals WHERE id = ?1",
    )?;
    stmt.query_row(params![id.to_string()], row_to_goal)
        .optional()
        .map_err(ProjectError::from)
}

fn insert_goal_in_conn(conn: &Connection, rec: &GoalRecord) -> Result<()> {
    let tags_json = serde_json::to_string(&rec.domain_tags).map_err(|e| {
        ProjectError::PolicyViolation(format!("failed to serialize domain_tags: {e}"))
    })?;
    conn.execute(
        "INSERT INTO goals (
            id, parent_goal_id, drive_id, title, rationale, domain_tags_json,
            priority_score, state, depth, retry_count, cooldown_until,
            last_status_reason, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            rec.id.to_string(),
            rec.parent_goal_id.map(|id| id.to_string()),
            rec.drive_id.map(|id| id.to_string()),
            rec.title,
            rec.rationale,
            tags_json,
            rec.priority_score,
            rec.state.as_str(),
            rec.depth,
            rec.retry_count,
            rec.cooldown_until.map(|dt| dt.to_rfc3339()),
            rec.last_status_reason,
            rec.created_at.to_rfc3339(),
            rec.updated_at.to_rfc3339(),
        ],
    )?;
    Ok(())
}

fn row_to_goal(r: &rusqlite::Row<'_>) -> rusqlite::Result<GoalRecord> {
    let id_s: String = r.get(0)?;
    let parent_s: Option<String> = r.get(1)?;
    let drive_s: Option<String> = r.get(2)?;
    let tags_j: String = r.get(5)?;
    let state_s: String = r.get(7)?;
    let cooldown_s: Option<String> = r.get(10)?;
    let created_s: String = r.get(12)?;
    let updated_s: String = r.get(13)?;

    let parse_dt = |s: &str| {
        DateTime::parse_from_rfc3339(s).map_or_else(|_| Utc::now(), |d| d.with_timezone(&Utc))
    };
    let parse_id = |s: &str| RecordId(Uuid::parse_str(s).unwrap_or_default());

    Ok(GoalRecord {
        id: parse_id(&id_s),
        parent_goal_id: parent_s.as_deref().map(parse_id),
        drive_id: drive_s.as_deref().map(parse_id),
        title: r.get(3)?,
        rationale: r.get(4)?,
        domain_tags: serde_json::from_str(&tags_j).unwrap_or_default(),
        priority_score: r.get(6)?,
        state: GoalState::from_db_str(&state_s).unwrap_or(GoalState::Pending),
        depth: r.get(8)?,
        retry_count: r.get(9)?,
        cooldown_until: cooldown_s.as_deref().map(parse_dt),
        last_status_reason: r.get(11)?,
        created_at: parse_dt(&created_s),
        updated_at: parse_dt(&updated_s),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_signal(
        drive_id: RecordId,
        title: &str,
        relevance: f64,
        now: DateTime<Utc>,
    ) -> DriveSignal {
        DriveSignal {
            drive_id,
            title: title.to_string(),
            rationale: "Investigate open knowledge gap".to_string(),
            domain_tags: vec!["systems".into()],
            novelty_score: 0.8,
            relevance_score: relevance,
            urgency_score: 0.7,
            context_weight: 0.6,
            emitted_at: now,
        }
    }

    #[test]
    fn ingest_weights_deduplicates_and_ranks_goals() {
        let now = Utc::now();
        let gen = GoalGenerator::open_in_memory(GoalPolicy::default()).unwrap();

        let d_low = RecordId::new();
        let d_high = RecordId::new();
        let low = sample_signal(d_low, "Low priority curiosity", 0.2, now);
        let high = sample_signal(d_high, "High priority curiosity", 0.95, now);

        let ingested = gen.ingest_drive_signals(&[low, high], now).unwrap();
        assert_eq!(ingested.len(), 2);

        // Re-ingesting the same drive_id with higher score updates priority instead of duplicating.
        let mut low_boosted = sample_signal(d_low, "Low priority curiosity", 0.99, now);
        low_boosted.novelty_score = 1.0;
        low_boosted.urgency_score = 1.0;
        low_boosted.context_weight = 1.0;
        let updated = gen
            .ingest_drive_signals(&[low_boosted], now + Duration::seconds(1))
            .unwrap();
        assert_eq!(updated.len(), 1);
        assert_eq!(gen.list_goals().unwrap().len(), 2);

        // Next ranked goal should be the boosted one, transitioning Pending -> Active.
        let first = gen
            .next_ranked_goal(now + Duration::seconds(2))
            .unwrap()
            .unwrap();
        assert_eq!(first.drive_id, Some(d_low));
        assert_eq!(first.state, GoalState::Active);

        let second = gen
            .next_ranked_goal(now + Duration::seconds(2))
            .unwrap()
            .unwrap();
        assert_eq!(second.drive_id, Some(d_high));
        assert_eq!(second.state, GoalState::Active);

        // No more pending/blocked/overridden goals left.
        assert!(gen
            .next_ranked_goal(now + Duration::seconds(3))
            .unwrap()
            .is_none());
    }

    #[test]
    fn complete_and_overridden_feedback_respect_cooldown_and_priority_decay() {
        let now = Utc::now();
        let policy = GoalPolicy {
            overridden_cooldown_secs: 30,
            ..GoalPolicy::default()
        };
        let gen = GoalGenerator::open_in_memory(policy).unwrap();

        let g1 = gen
            .enqueue_goal("Goal One", "First", vec![], 0.80, None, now)
            .unwrap();
        let g2 = gen
            .enqueue_goal("Goal Two", "Second", vec![], 0.50, None, now)
            .unwrap();

        let active = gen.next_ranked_goal(now).unwrap().unwrap();
        assert_eq!(active.id, g1.id);

        // Override g1 -> enters Overridden with 30s cooldown and 0.9x priority (0.72).
        let overridden = gen
            .apply_feedback(&GoalFeedback {
                goal_id: g1.id,
                drive_id: None,
                status: GoalStatus::Overridden {
                    reason: "User interrupt".into(),
                    metadata: json!({}),
                },
                tokens_used: 42,
                observed_at: now + Duration::seconds(5),
            })
            .unwrap();
        assert_eq!(overridden.state, GoalState::Overridden);
        assert!((overridden.priority_score - 0.72).abs() < 1e-6);

        // At now + 10s (within cooldown), g1 is skipped and g2 is selected.
        let next = gen
            .next_ranked_goal(now + Duration::seconds(10))
            .unwrap()
            .unwrap();
        assert_eq!(next.id, g2.id);

        // Complete g2.
        let completed = gen
            .apply_feedback(&GoalFeedback {
                goal_id: g2.id,
                drive_id: None,
                status: GoalStatus::Complete {
                    reason: "Done".into(),
                    metadata: json!({}),
                },
                tokens_used: 100,
                observed_at: now + Duration::seconds(15),
            })
            .unwrap();
        assert_eq!(completed.state, GoalState::Completed);

        // After g1's cooldown expires (now + 36s), g1 becomes eligible and Active again.
        let resumed = gen
            .next_ranked_goal(now + Duration::seconds(36))
            .unwrap()
            .unwrap();
        assert_eq!(resumed.id, g1.id);
        assert_eq!(resumed.state, GoalState::Active);
    }

    #[test]
    fn blocked_feedback_applies_exponential_backoff_decomposes_and_bounds_depth() {
        let now = Utc::now();
        let policy = GoalPolicy {
            max_retries: 2,
            max_subgoal_depth: 1,
            blocked_backoff_secs: 60,
            ..GoalPolicy::default()
        };
        let gen = GoalGenerator::open_in_memory(policy).unwrap();

        let root = gen
            .enqueue_goal(
                "Root Goal",
                "Investigate",
                vec!["research".into()],
                0.90,
                None,
                now,
            )
            .unwrap();

        // Activate root.
        let active_root = gen.next_ranked_goal(now).unwrap().unwrap();
        assert_eq!(active_root.id, root.id);

        // 1st Blocked -> retry_count=1 < max_retries(2), Blocked with 60s backoff.
        let b1 = gen
            .apply_feedback(&GoalFeedback {
                goal_id: root.id,
                drive_id: None,
                status: GoalStatus::Blocked {
                    reason: "Missing dependency".into(),
                    metadata: json!({}),
                },
                tokens_used: 10,
                observed_at: now + Duration::seconds(10),
            })
            .unwrap();
        assert_eq!(b1.state, GoalState::Blocked);
        assert_eq!(b1.retry_count, 1);
        assert_eq!(b1.cooldown_until, Some(now + Duration::seconds(70)));

        // Still in backoff at now + 69s.
        assert!(gen
            .next_ranked_goal(now + Duration::seconds(69))
            .unwrap()
            .is_none());

        // Re-activated at now + 70s.
        let reactivated = gen
            .next_ranked_goal(now + Duration::seconds(70))
            .unwrap()
            .unwrap();
        assert_eq!(reactivated.id, root.id);

        // 2nd Blocked -> retry_count=2 >= max_retries(2), depth=0 < max_subgoal_depth(1):
        // root is Abandoned and a depth=1 subgoal is spawned as Pending.
        let b2 = gen
            .apply_feedback(&GoalFeedback {
                goal_id: root.id,
                drive_id: None,
                status: GoalStatus::Blocked {
                    reason: "Still blocked".into(),
                    metadata: json!({}),
                },
                tokens_used: 10,
                observed_at: now + Duration::seconds(80),
            })
            .unwrap();
        assert_eq!(b2.state, GoalState::Abandoned);

        let sub = gen
            .next_ranked_goal(now + Duration::seconds(81))
            .unwrap()
            .unwrap();
        assert_eq!(sub.parent_goal_id, Some(root.id));
        assert_eq!(sub.depth, 1);
        assert_eq!(sub.state, GoalState::Active);

        // Exhaust retries on the depth=1 subgoal (= max_subgoal_depth): must Abandon without spawning depth=2.
        let _ = gen
            .apply_feedback(&GoalFeedback {
                goal_id: sub.id,
                drive_id: None,
                status: GoalStatus::Blocked {
                    reason: "Subgoal block 1".into(),
                    metadata: json!({}),
                },
                tokens_used: 5,
                observed_at: now + Duration::seconds(90),
            })
            .unwrap();
        let _ = gen
            .next_ranked_goal(now + Duration::seconds(200))
            .unwrap()
            .unwrap();
        let sub_final = gen
            .apply_feedback(&GoalFeedback {
                goal_id: sub.id,
                drive_id: None,
                status: GoalStatus::Blocked {
                    reason: "Subgoal block 2".into(),
                    metadata: json!({}),
                },
                tokens_used: 5,
                observed_at: now + Duration::seconds(210),
            })
            .unwrap();
        assert_eq!(sub_final.state, GoalState::Abandoned);
        assert!(gen
            .next_ranked_goal(now + Duration::seconds(500))
            .unwrap()
            .is_none());
        assert_eq!(gen.list_goals().unwrap().len(), 2);
    }

    #[test]
    fn apply_consolidation_feedback_updates_behavioral_profile_and_ingest_priority() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("goals.db");
        let policy = GoalPolicy::default();
        let gen = GoalGenerator::open(&db_path, policy).unwrap();
        let now = Utc::now();

        let initial_profile = gen.behavioral_profile();
        assert_eq!(initial_profile.weights, policy.weights);
        assert!(initial_profile.updated_at.is_none());

        let sig_before = DriveSignal {
            drive_id: RecordId::new(),
            title: "Signal before consolidation".into(),
            rationale: "Measure baseline priority score".into(),
            domain_tags: vec!["research".into()],
            novelty_score: 0.80,
            relevance_score: 0.70,
            urgency_score: 0.50,
            context_weight: 0.50,
            emitted_at: now,
        };
        let goals_before = gen
            .ingest_drive_signals(std::slice::from_ref(&sig_before), now)
            .unwrap();
        assert_eq!(goals_before.len(), 1);
        let priority_before = goals_before[0].priority_score;
        assert!((priority_before - initial_profile.weights.score(&sig_before)).abs() < 1e-9);

        // Apply consolidation feedback that increases novelty, relevance, and personality bias.
        let feedback = ConsolidationFeedback {
            consolidated_count: 6,
            deduplicated_count: 1,
            promoted_patterns: vec!["p1".into(), "p2".into()],
            top_themes: vec!["research".into()],
            novelty_baseline_delta: 0.20,
            relevance_baseline_delta: 0.16,
            observed_at: now + Duration::seconds(5),
        };
        let updated_profile = gen.apply_consolidation_feedback(&feedback).unwrap();
        assert!(updated_profile.weights.novelty_weight > initial_profile.weights.novelty_weight);
        assert!(
            updated_profile.weights.relevance_weight > initial_profile.weights.relevance_weight
        );
        assert!(
            updated_profile.weights.personality_bias > initial_profile.weights.personality_bias
        );
        assert_eq!(updated_profile.updated_at, Some(feedback.observed_at));
        assert_eq!(gen.behavioral_profile(), updated_profile);

        // Reopen from disk to verify behavioral profile persists across restarts.
        drop(gen);
        let reopened = GoalGenerator::open(&db_path, policy).unwrap();
        let reopened_profile = reopened.behavioral_profile();
        assert!((reopened_profile.curiosity_bias - updated_profile.curiosity_bias).abs() < 1e-12);
        assert!((reopened_profile.caution_bias - updated_profile.caution_bias).abs() < 1e-12);
        assert!(
            (reopened_profile.persistence_bias - updated_profile.persistence_bias).abs() < 1e-12
        );
        assert!(
            (reopened_profile.weights.novelty_weight - updated_profile.weights.novelty_weight)
                .abs()
                < 1e-12
        );
        assert!(
            (reopened_profile.weights.relevance_weight - updated_profile.weights.relevance_weight)
                .abs()
                < 1e-12
        );
        assert!(
            (reopened_profile.weights.personality_bias - updated_profile.weights.personality_bias)
                .abs()
                < 1e-12
        );
        assert_eq!(reopened_profile.updated_at, updated_profile.updated_at);

        // Ingest an identical-scoring signal with a new drive_id and verify higher priority.
        let sig_after = DriveSignal {
            drive_id: RecordId::new(),
            title: "Signal after consolidation".into(),
            ..sig_before
        };
        let goals_after = reopened
            .ingest_drive_signals(
                std::slice::from_ref(&sig_after),
                now + Duration::seconds(10),
            )
            .unwrap();
        assert_eq!(goals_after.len(), 1);
        let priority_after = goals_after[0].priority_score;
        assert!((priority_after - updated_profile.weights.score(&sig_after)).abs() < 1e-9);
        assert!(priority_after > priority_before);
    }

    #[test]
    fn ingest_drive_signals_with_affect_changes_priority_ranking() {
        let now = Utc::now();
        let d_explore = RecordId::new();
        let d_verify = RecordId::new();

        let explore_sig = DriveSignal {
            drive_id: d_explore,
            title: "Explore new memory layout".into(),
            rationale: "Investigate cache-friendly index structure".into(),
            domain_tags: vec!["systems".into()],
            novelty_score: 0.90,
            relevance_score: 0.75,
            urgency_score: 0.70,
            context_weight: 0.60,
            emitted_at: now,
        };
        let verify_sig = DriveSignal {
            drive_id: d_verify,
            title: "Verify contradictory claim".into(),
            rationale: "Resolve conflicting memory claims".into(),
            domain_tags: vec!["knowledge_gap".into(), "verification".into()],
            novelty_score: 0.50,
            relevance_score: 0.55,
            urgency_score: 0.55,
            context_weight: 0.85,
            emitted_at: now,
        };

        // Baseline (no affect): exploratory signal has higher priority than verification signal.
        let baseline_gen = GoalGenerator::open_in_memory(GoalPolicy::default()).unwrap();
        baseline_gen
            .ingest_drive_signals(&[explore_sig.clone(), verify_sig.clone()], now)
            .unwrap();
        let baseline_top = baseline_gen.next_ranked_goal(now).unwrap().unwrap();
        assert_eq!(baseline_top.drive_id, Some(d_explore));

        // High concern affect: caution_boost promotes verification signal above exploratory signal.
        let high_concern = clara_core::AffectiveState {
            curiosity: 0.1,
            concern: 1.0,
            updated_at: now,
            ..clara_core::AffectiveState::default()
        };
        let concern_gen = GoalGenerator::open_in_memory(GoalPolicy::default()).unwrap();
        let concern_goals = concern_gen
            .ingest_drive_signals_with_affect(&[explore_sig, verify_sig], Some(&high_concern), now)
            .unwrap();
        assert!(concern_goals
            .iter()
            .all(|g| (0.0..=1.0).contains(&g.priority_score)));
        let concern_top = concern_gen.next_ranked_goal(now).unwrap().unwrap();
        assert_eq!(concern_top.drive_id, Some(d_verify));
    }
}
