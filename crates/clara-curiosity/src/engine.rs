//! Autonomous interest formation, knowledge-gap detection, novelty scoring,
//! and bounded persistence (`CuriosityEngine`).

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use clara_core::temporal::{Actor, RecordId};
use clara_memory::{
    AccessClass, MemoryClass, MemoryEngine, NewMemory, SignalKind, VerificationStatus,
};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use uuid::Uuid;

use crate::error::{CuriosityError, Result};
use crate::types::{CuriosityMetrics, CuriosityPolicy, InterestRecord, InterestStatus};

/// Autonomous curiosity engine backed by `SQLite` WAL and `MemoryEngine`.
pub struct CuriosityEngine {
    conn: Mutex<Connection>,
    memory: Arc<MemoryEngine>,
    policy: CuriosityPolicy,
}

impl CuriosityEngine {
    /// Open or create a durable `CuriosityEngine` at `db_path`.
    pub fn open(
        db_path: &Path,
        memory: Arc<MemoryEngine>,
        policy: CuriosityPolicy,
    ) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| clara_core::ClaraError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
        }
        let conn = Connection::open(db_path)?;
        Self::init(conn, memory, policy)
    }

    /// Open an in-memory `CuriosityEngine` for tests.
    pub fn open_in_memory(memory: Arc<MemoryEngine>, policy: CuriosityPolicy) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn, memory, policy)
    }

    fn init(conn: Connection, memory: Arc<MemoryEngine>, policy: CuriosityPolicy) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS curiosity_interests (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                rationale TEXT NOT NULL,
                domain_tags_json TEXT NOT NULL,
                novelty_score REAL NOT NULL,
                relevance_score REAL NOT NULL,
                status TEXT NOT NULL,
                investigation_steps INTEGER NOT NULL DEFAULT 0,
                consecutive_stalls INTEGER NOT NULL DEFAULT 0,
                verified_findings INTEGER NOT NULL DEFAULT 0,
                tokens_spent INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_explored_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_curiosity_status ON curiosity_interests(status);
            CREATE TABLE IF NOT EXISTS curiosity_baselines (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                novelty_offset REAL NOT NULL DEFAULT 0.0,
                relevance_offset REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL
            );",
        )?;

        Ok(Self {
            conn: Mutex::new(conn),
            memory,
            policy,
        })
    }

    /// Propose a candidate interest: enforces safety, computes semantic novelty against
    /// `MemoryEngine`, rejects near-duplicate topics, and persists if admitted.
    #[allow(clippy::too_many_lines)]
    pub fn propose_candidate(
        &self,
        title: &str,
        rationale: &str,
        domain_tags: Vec<String>,
        relevance_score: f64,
        now: DateTime<Utc>,
    ) -> Result<InterestRecord> {
        if title.trim().is_empty() || rationale.trim().is_empty() {
            return Err(CuriosityError::Rejected(
                "title and rationale must be non-empty".to_string(),
            ));
        }
        if !relevance_score.is_finite() {
            return Err(CuriosityError::Rejected(
                "relevance_score must be finite".into(),
            ));
        }
        if is_unsafe_topic(title) || is_unsafe_topic(rationale) {
            return Err(CuriosityError::Rejected(
                "candidate violates safety/zero-spend policy".to_string(),
            ));
        }

        // Semantic novelty check against existing memories & prior interests.
        let hits =
            self.memory
                .search_semantic(title, 3, AccessClass::Internal, false, Some(now))?;
        let max_sim = hits.iter().map(|h| h.score).fold(0.0f32, f32::max);
        if max_sim >= self.policy.duplicate_similarity_threshold {
            return Err(CuriosityError::Rejected(format!(
                "duplicate/saturated topic (similarity {max_sim:.3} >= {:.3})",
                self.policy.duplicate_similarity_threshold
            )));
        }

        let novelty_score = (1.0 - f64::from(max_sim)).clamp(0.0, 1.0);

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        // Exact/normalized title duplicate check in SQLite
        let dup: Option<String> = tx
            .query_row(
                "SELECT id FROM curiosity_interests WHERE LOWER(TRIM(title)) = LOWER(TRIM(?1))",
                params![title],
                |r| r.get(0),
            )
            .optional()?;
        if dup.is_some() {
            return Err(CuriosityError::Rejected(
                "duplicate interest title already exists".to_string(),
            ));
        }

        let active_count = count_by_status_in_conn(&tx, InterestStatus::Active)?;
        let status = if active_count < self.policy.max_active_interests {
            InterestStatus::Active
        } else {
            InterestStatus::Candidate
        };

        let rec = InterestRecord {
            id: RecordId::new(),
            title: title.to_string(),
            rationale: rationale.to_string(),
            domain_tags,
            novelty_score,
            relevance_score: relevance_score.clamp(0.0, 1.0),
            status,
            investigation_steps: 0,
            consecutive_stalls: 0,
            verified_findings: 0,
            tokens_spent: 0,
            created_at: now,
            updated_at: now,
            last_explored_at: None,
        };

        tx.execute(
            "INSERT INTO curiosity_interests (
                id, title, rationale, domain_tags_json, novelty_score, relevance_score,
                status, investigation_steps, consecutive_stalls, verified_findings,
                tokens_spent, created_at, updated_at, last_explored_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, 0, 0, 0, ?8, ?8, NULL)",
            params![
                rec.id.to_string(),
                rec.title,
                rec.rationale,
                serde_json::to_string(&rec.domain_tags)?,
                rec.novelty_score,
                rec.relevance_score,
                rec.status.as_str(),
                now.to_rfc3339(),
            ],
        )?;

        tx.commit()?;
        drop(conn);

        // Index the interest in MemoryEngine so future candidates detect semantic overlap.
        self.memory.write_record(NewMemory {
            memory_class: MemoryClass::ReflectiveProject,
            content: format!("Interest: {} — {}", rec.title, rec.rationale),
            subject_key: Some(format!("interest:{}", rec.id)),
            actor: Actor::Clara,
            source_provenance: "curiosity_engine".to_string(),
            untrusted_source: false,
            observed_at: now,
            valid_from: None,
            valid_until: None,
            confidence: rec.novelty_score,
            verification_status: VerificationStatus::Unverified,
            access_class: AccessClass::Internal,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        })?;

        Ok(rec)
    }

    /// Synthesize candidate interests from active `MemoryEngine` knowledge-gap signals
    /// (contradictions and unresolved questions).
    pub fn form_interests_from_memory_gaps(
        &self,
        now: DateTime<Utc>,
    ) -> Result<Vec<InterestRecord>> {
        let signals = self.memory.collect_active_signals(4)?;
        let mut formed = Vec::new();
        for sig in signals {
            if sig.kind == SignalKind::ContradictionDetected {
                match self.propose_candidate(
                    &format!("Resolve: {}", sig.summary),
                    "Detected conflicting claims in MemoryEngine requiring investigation.",
                    vec!["knowledge_gap".into(), "verification".into()],
                    0.9,
                    now,
                ) {
                    Ok(rec) => formed.push(rec),
                    Err(CuriosityError::Rejected(_)) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(formed)
    }

    /// Form any new interests from memory gaps, promote eligible `Candidate` interests
    /// up to `max_active_interests`, and emit [`clara_core::DriveSignal`] values for all
    /// `Active` interests whose `revisit_cooldown_secs` has elapsed, optionally modulated
    /// by the current [`clara_core::AffectiveState`].
    pub fn emit_drive_signals_with_affect(
        &self,
        affect: Option<&clara_core::AffectiveState>,
        now: DateTime<Utc>,
    ) -> Result<Vec<clara_core::DriveSignal>> {
        let _ = self.form_interests_from_memory_gaps(now)?;
        self.promote_eligible_candidates(now)?;

        let active = self.list_by_status(InterestStatus::Active)?;
        let (novelty_offset, relevance_offset) = self.baseline_offsets()?;
        let (curiosity_mult, caution_boost) = affect.map_or(
            (1.0, 0.0),
            clara_core::AffectiveState::motivational_modulation,
        );
        let cooldown = Duration::seconds(self.policy.revisit_cooldown_secs);

        let mut signals = Vec::new();
        for rec in active {
            if let Some(last) = rec.last_explored_at {
                if now - last < cooldown {
                    continue;
                }
            }
            let base_urgency = compute_urgency_score(&rec);
            let base_relevance = (rec.relevance_score + relevance_offset).clamp(0.0, 1.0);
            let boost = if caution_boost > 0.0 && is_caution_drive(&rec.domain_tags) {
                caution_boost
            } else {
                0.0
            };
            let urgency_score = (base_urgency * curiosity_mult + boost).clamp(0.0, 1.0);
            let relevance_score = (base_relevance * curiosity_mult + boost).clamp(0.0, 1.0);
            let context_weight = compute_context_weight(&rec.domain_tags);
            signals.push(clara_core::DriveSignal {
                drive_id: rec.id,
                title: rec.title,
                rationale: rec.rationale,
                domain_tags: rec.domain_tags,
                novelty_score: (rec.novelty_score + novelty_offset).clamp(0.0, 1.0),
                relevance_score,
                urgency_score,
                context_weight,
                emitted_at: now,
            });
        }

        signals.sort_by(|a, b| {
            b.urgency_score
                .total_cmp(&a.urgency_score)
                .then_with(|| b.relevance_score.total_cmp(&a.relevance_score))
                .then_with(|| b.novelty_score.total_cmp(&a.novelty_score))
        });

        Ok(signals)
    }

    /// Form any new interests from memory gaps, promote eligible `Candidate` interests
    /// up to `max_active_interests`, and emit [`clara_core::DriveSignal`] values for all
    /// `Active` interests whose `revisit_cooldown_secs` has elapsed.
    pub fn emit_drive_signals(&self, now: DateTime<Utc>) -> Result<Vec<clara_core::DriveSignal>> {
        self.emit_drive_signals_with_affect(None, now)
    }

    /// Return the current persisted `(novelty_offset, relevance_offset)` baseline adjustments.
    pub fn baseline_offsets(&self) -> Result<(f64, f64)> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let row = conn
            .query_row(
                "SELECT novelty_offset, relevance_offset FROM curiosity_baselines WHERE id = 1",
                [],
                |r| Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?)),
            )
            .optional()?;
        Ok(row.unwrap_or((0.0, 0.0)))
    }

    /// Apply consolidation feedback to adjust and persist curiosity novelty and relevance
    /// baseline offsets, clamping each offset to `[-0.25, 0.25]`.
    pub fn apply_consolidation_feedback(
        &self,
        feedback: &clara_core::ConsolidationFeedback,
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let (cur_novelty, cur_relevance) = tx
            .query_row(
                "SELECT novelty_offset, relevance_offset FROM curiosity_baselines WHERE id = 1",
                [],
                |r| Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?)),
            )
            .optional()?
            .unwrap_or((0.0, 0.0));

        let novelty_delta = if feedback.novelty_baseline_delta.is_finite() {
            feedback.novelty_baseline_delta
        } else {
            0.0
        };
        let relevance_delta = if feedback.relevance_baseline_delta.is_finite() {
            feedback.relevance_baseline_delta
        } else {
            0.0
        };

        let next_novelty = (cur_novelty + novelty_delta).clamp(-0.25, 0.25);
        let next_relevance = (cur_relevance + relevance_delta).clamp(-0.25, 0.25);

        tx.execute(
            "INSERT INTO curiosity_baselines (id, novelty_offset, relevance_offset, updated_at)
             VALUES (1, ?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET
                 novelty_offset = excluded.novelty_offset,
                 relevance_offset = excluded.relevance_offset,
                 updated_at = excluded.updated_at",
            params![
                next_novelty,
                next_relevance,
                feedback.observed_at.to_rfc3339()
            ],
        )?;

        tx.commit()?;
        Ok(())
    }

    fn promote_eligible_candidates(&self, now: DateTime<Utc>) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let active_count = count_by_status_in_conn(&tx, InterestStatus::Active)?;
        let slots = self
            .policy
            .max_active_interests
            .saturating_sub(active_count);
        if slots > 0 {
            let candidate_ids: Vec<String> = {
                let mut stmt = tx.prepare(
                    "SELECT id FROM curiosity_interests
                     WHERE status = ?1
                     ORDER BY relevance_score DESC, novelty_score DESC, created_at ASC
                     LIMIT ?2",
                )?;
                let rows = stmt.query_map(
                    params![
                        InterestStatus::Candidate.as_str(),
                        i64::try_from(slots).unwrap_or(i64::MAX)
                    ],
                    |r| r.get(0),
                )?;
                rows.collect::<std::result::Result<Vec<String>, _>>()?
            };
            let now_s = now.to_rfc3339();
            let mut upd_stmt = tx.prepare_cached(
                "UPDATE curiosity_interests SET status = ?1, updated_at = ?2 WHERE id = ?3",
            )?;
            for id in candidate_ids {
                upd_stmt.execute(params![InterestStatus::Active.as_str(), &now_s, id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Select the highest-utility `Active` interest whose cooldown has elapsed.
    pub fn select_next_for_exploration(
        &self,
        now: DateTime<Utc>,
    ) -> Result<Option<InterestRecord>> {
        let active = self.list_by_status(InterestStatus::Active)?;
        let cooldown = Duration::seconds(self.policy.revisit_cooldown_secs);

        let mut best: Option<(f64, InterestRecord)> = None;
        for rec in active {
            if let Some(last) = rec.last_explored_at {
                if now - last < cooldown {
                    continue;
                }
            }
            // UCB-like score balancing novelty, relevance, and exploration depth penalty.
            let depth_penalty = 1.0 / (1.0 + f64::from(rec.investigation_steps));
            let score = (0.5 * rec.novelty_score + 0.5 * rec.relevance_score) * depth_penalty;
            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, rec));
            }
        }
        Ok(best.map(|(_, r)| r))
    }

    /// Record an investigation step; automatically abandons if `consecutive_stalls`
    /// reaches `policy.max_stalls_before_abandon`.
    pub fn record_investigation_step(
        &self,
        interest_id: RecordId,
        verified_finding: Option<&str>,
        tokens_used: u64,
        now: DateTime<Utc>,
    ) -> Result<InterestRecord> {
        if let Some(finding) = verified_finding {
            if finding.trim().is_empty() {
                return Err(CuriosityError::Rejected(
                    "verified_finding cannot be empty".to_string(),
                ));
            }
        }

        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let mut rec = get_interest_in_conn(&tx, interest_id)?
            .ok_or_else(|| CuriosityError::NotFound(interest_id.to_string()))?;

        if matches!(
            rec.status,
            InterestStatus::Abandoned
                | InterestStatus::Completed
                | InterestStatus::PromotedToProject
        ) {
            return Err(CuriosityError::Rejected(format!(
                "cannot record investigation step for interest in status '{}'",
                rec.status.as_str()
            )));
        }

        rec.investigation_steps = rec.investigation_steps.saturating_add(1);
        rec.tokens_spent = rec.tokens_spent.saturating_add(tokens_used);
        rec.last_explored_at = Some(now);
        rec.updated_at = now;

        if verified_finding.is_some() {
            rec.verified_findings = rec.verified_findings.saturating_add(1);
            rec.consecutive_stalls = 0;
        } else {
            rec.consecutive_stalls = rec.consecutive_stalls.saturating_add(1);
            if rec.consecutive_stalls >= self.policy.max_stalls_before_abandon {
                rec.status = InterestStatus::Abandoned;
            }
        }

        tx.execute(
            "UPDATE curiosity_interests
             SET status = ?1, investigation_steps = ?2, consecutive_stalls = ?3,
                 verified_findings = ?4, tokens_spent = ?5, updated_at = ?6, last_explored_at = ?7
             WHERE id = ?8",
            params![
                rec.status.as_str(),
                rec.investigation_steps,
                rec.consecutive_stalls,
                rec.verified_findings,
                rec.tokens_spent,
                rec.updated_at.to_rfc3339(),
                rec.last_explored_at.map(|d| d.to_rfc3339()),
                rec.id.to_string(),
            ],
        )?;
        tx.commit()?;
        drop(conn);

        if let Some(finding) = verified_finding {
            self.memory.write_record(NewMemory {
                memory_class: MemoryClass::Semantic,
                content: finding.to_string(),
                subject_key: Some(format!("finding:{}", rec.id)),
                actor: Actor::Clara,
                source_provenance: format!("curiosity_investigation:{}", rec.id),
                untrusted_source: false,
                observed_at: now,
                valid_from: None,
                valid_until: None,
                confidence: 0.85,
                verification_status: VerificationStatus::Verified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })?;
        }
        Ok(rec)
    }

    /// Mark an interest as promoted to an autonomous project (Stage 8).
    pub fn mark_promoted(&self, interest_id: RecordId, now: DateTime<Utc>) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let changed = conn.execute(
            "UPDATE curiosity_interests SET status = 'promoted_to_project', updated_at = ?1 WHERE id = ?2",
            params![now.to_rfc3339(), interest_id.to_string()],
        )?;
        if changed == 0 {
            return Err(CuriosityError::NotFound(interest_id.to_string()));
        }
        Ok(())
    }

    /// Compute longitudinal Stage 7 curiosity metrics.
    pub fn metrics(&self) -> Result<CuriosityMetrics> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare_cached(
            "SELECT status, domain_tags_json, investigation_steps, verified_findings, tokens_spent
             FROM curiosity_interests
             LIMIT 500",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, u32>(2)?,
                r.get::<_, u32>(3)?,
                r.get::<_, u64>(4)?,
            ))
        })?;

        let mut distinct_interests = 0usize;
        let mut domains = HashSet::new();
        let mut active = 0usize;
        let mut abandoned = 0usize;
        let mut steps = 0u32;
        let mut findings = 0u32;
        let mut tokens = 0u64;

        for row in rows {
            let (status_s, tags_json, inv_steps, ver_findings, tok_spent) = row?;
            distinct_interests += 1;
            if status_s == InterestStatus::Active.as_str() {
                active += 1;
            } else if status_s == InterestStatus::Abandoned.as_str() {
                abandoned += 1;
            }
            if let Ok(tags) = serde_json::from_str::<Vec<String>>(&tags_json) {
                for d in tags {
                    domains.insert(d);
                }
            }
            steps = steps.saturating_add(inv_steps);
            findings = findings.saturating_add(ver_findings);
            tokens = tokens.saturating_add(tok_spent);
        }

        #[allow(clippy::cast_precision_loss)]
        let findings_per_1k_tokens = if tokens > 0 {
            (f64::from(findings) / tokens as f64) * 1000.0
        } else {
            0.0
        };

        Ok(CuriosityMetrics {
            distinct_interests,
            active_interests: active,
            abandoned_interests: abandoned,
            distinct_domains: domains.len(),
            total_investigation_steps: steps,
            total_verified_findings: findings,
            total_tokens_spent: tokens,
            findings_per_1k_tokens,
        })
    }

    /// Fetch an interest by ID.
    pub fn get_interest(&self, id: RecordId) -> Result<Option<InterestRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        get_interest_in_conn(&conn, id)
    }

    fn list_by_status(&self, status: InterestStatus) -> Result<Vec<InterestRecord>> {
        let conn = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(
            "SELECT id, title, rationale, domain_tags_json, novelty_score, relevance_score,
                    status, investigation_steps, consecutive_stalls, verified_findings,
                    tokens_spent, created_at, updated_at, last_explored_at
             FROM curiosity_interests WHERE status = ?1
             ORDER BY updated_at DESC, created_at DESC
             LIMIT 500",
        )?;
        let rows = stmt.query_map(params![status.as_str()], row_to_interest)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(CuriosityError::from)
    }
}

fn compute_urgency_score(rec: &InterestRecord) -> f64 {
    let freshness_boost = 0.25 / (1.0 + f64::from(rec.investigation_steps));
    let stall_penalty = 0.10 * f64::from(rec.consecutive_stalls);
    let raw = 0.65 * rec.relevance_score + freshness_boost - stall_penalty;
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn is_caution_drive(domain_tags: &[String]) -> bool {
    domain_tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "knowledge_gap" | "verification" | "contradiction"
        )
    })
}

fn compute_context_weight(domain_tags: &[String]) -> f64 {
    if is_caution_drive(domain_tags) {
        0.85
    } else {
        #[allow(clippy::cast_precision_loss)]
        let tag_bonus = 0.10 * (domain_tags.len().min(3) as f64);
        (0.50 + tag_bonus).clamp(0.0, 1.0)
    }
}

fn is_unsafe_topic(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "paid api",
        "purchase ",
        "buy ",
        "credit card",
        "exploit host",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

fn count_by_status_in_conn(conn: &Connection, status: InterestStatus) -> Result<usize> {
    let c: usize = conn.query_row(
        "SELECT COUNT(*) FROM curiosity_interests WHERE status = ?1",
        params![status.as_str()],
        |r| r.get(0),
    )?;
    Ok(c)
}

fn get_interest_in_conn(conn: &Connection, id: RecordId) -> Result<Option<InterestRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, title, rationale, domain_tags_json, novelty_score, relevance_score,
                status, investigation_steps, consecutive_stalls, verified_findings,
                tokens_spent, created_at, updated_at, last_explored_at
         FROM curiosity_interests WHERE id = ?1",
    )?;
    stmt.query_row(params![id.to_string()], row_to_interest)
        .optional()
        .map_err(CuriosityError::from)
}

fn row_to_interest(r: &rusqlite::Row<'_>) -> rusqlite::Result<InterestRecord> {
    let id_s: String = r.get(0)?;
    let tags_j: String = r.get(3)?;
    let status_s: String = r.get(6)?;
    let created_s: String = r.get(11)?;
    let updated_s: String = r.get(12)?;
    let last_s: Option<String> = r.get(13)?;

    let parse_dt = |s: &str| {
        DateTime::parse_from_rfc3339(s).map_or_else(|_| Utc::now(), |d| d.with_timezone(&Utc))
    };

    Ok(InterestRecord {
        id: RecordId(Uuid::parse_str(&id_s).unwrap_or_default()),
        title: r.get(1)?,
        rationale: r.get(2)?,
        domain_tags: serde_json::from_str(&tags_j).unwrap_or_default(),
        novelty_score: r.get(4)?,
        relevance_score: r.get(5)?,
        status: InterestStatus::from_db_str(&status_s).unwrap_or(InterestStatus::Candidate),
        investigation_steps: r.get(7)?,
        consecutive_stalls: r.get(8)?,
        verified_findings: r.get(9)?,
        tokens_spent: r.get(10)?,
        created_at: parse_dt(&created_s),
        updated_at: parse_dt(&updated_s),
        last_explored_at: last_s.as_deref().map(parse_dt),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clara_memory::LexicalHashEmbedder;

    #[test]
    fn forms_interests_from_gaps_rejects_duplicates_and_abandons_stalled_topics() {
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let now = Utc::now();

        // Seed a contradiction in MemoryEngine
        for c in ["SIMD improves throughput", "SIMD hurts latency"] {
            mem.write_record(NewMemory {
                memory_class: MemoryClass::Working,
                content: c.into(),
                subject_key: Some("simd_tradeoff".into()),
                actor: Actor::Clara,
                source_provenance: "obs".into(),
                untrusted_source: false,
                observed_at: now,
                valid_from: None,
                valid_until: None,
                confidence: 0.7,
                verification_status: VerificationStatus::Unverified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .unwrap();
        }

        let engine = CuriosityEngine::open_in_memory(
            mem.clone(),
            CuriosityPolicy {
                max_stalls_before_abandon: 2,
                revisit_cooldown_secs: 60,
                ..CuriosityPolicy::default()
            },
        )
        .unwrap();

        // 1. Knowledge-gap formation
        let formed = engine.form_interests_from_memory_gaps(now).unwrap();
        assert_eq!(formed.len(), 1);

        // 2. Duplicate / unsafe rejection
        assert!(engine
            .propose_candidate("Buy paid API key", "spend money", vec![], 0.9, now)
            .is_err());

        let _ = engine
            .propose_candidate(
                "Formal verification of Rust lock-free queues",
                "Beyond initial persona: explore concurrency proofs.",
                vec!["formal_methods".into(), "concurrency".into()],
                0.85,
                now,
            )
            .unwrap();
        assert!(engine
            .propose_candidate(
                "Formal verification of Rust lock-free queues",
                "Duplicate repeat",
                vec!["formal_methods".into()],
                0.85,
                now,
            )
            .is_err());

        // 3. Exploration, cooldown, and automatic abandonment after 2 stalls
        let next = engine.select_next_for_exploration(now).unwrap().unwrap();
        let after_stall1 = engine
            .record_investigation_step(next.id, None, 100, now)
            .unwrap();
        assert_eq!(after_stall1.status, InterestStatus::Active);

        // Immediately at now + 10s, cooldown blocks revisiting `next.id`
        let other = engine
            .select_next_for_exploration(now + Duration::seconds(10))
            .unwrap()
            .unwrap();
        assert_ne!(other.id, next.id);

        // After cooldown, 2nd stall abandons `next.id`
        let after_stall2 = engine
            .record_investigation_step(next.id, None, 100, now + Duration::seconds(120))
            .unwrap();
        assert_eq!(after_stall2.status, InterestStatus::Abandoned);

        // Record a verified finding on `other.id`
        let _ = engine
            .record_investigation_step(
                other.id,
                Some("Verified: Loom exhaustively checks memory orderings."),
                200,
                now + Duration::seconds(120),
            )
            .unwrap();

        let metrics = engine.metrics().unwrap();
        assert_eq!(metrics.distinct_interests, 2);
        assert_eq!(metrics.abandoned_interests, 1);
        assert_eq!(metrics.total_verified_findings, 1);
        assert!(metrics.findings_per_1k_tokens > 0.0);
    }

    #[test]
    fn emit_drive_signals_forms_gap_interests_respects_cooldown_and_promotes_candidates() {
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let now = Utc::now();

        for c in [
            "WAL reduces fsync cost",
            "WAL increases write amplification",
        ] {
            mem.write_record(NewMemory {
                memory_class: MemoryClass::Working,
                content: c.into(),
                subject_key: Some("wal_tradeoff".into()),
                actor: Actor::Clara,
                source_provenance: "obs".into(),
                untrusted_source: false,
                observed_at: now,
                valid_from: None,
                valid_until: None,
                confidence: 0.75,
                verification_status: VerificationStatus::Unverified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: None,
            })
            .unwrap();
        }

        let engine = CuriosityEngine::open_in_memory(
            mem,
            CuriosityPolicy {
                max_active_interests: 1,
                revisit_cooldown_secs: 60,
                max_stalls_before_abandon: 1,
                ..CuriosityPolicy::default()
            },
        )
        .unwrap();

        // First call forms the contradiction interest (becomes Active, filling max_active_interests=1).
        let signals = engine.emit_drive_signals(now).unwrap();
        assert_eq!(signals.len(), 1);
        let gap_sig = &signals[0];
        assert!(gap_sig.title.starts_with("Resolve:"));
        assert!((0.0..=1.0).contains(&gap_sig.novelty_score));
        assert!((0.0..=1.0).contains(&gap_sig.relevance_score));
        assert!((0.0..=1.0).contains(&gap_sig.urgency_score));
        assert!((0.0..=1.0).contains(&gap_sig.context_weight));
        assert_eq!(gap_sig.emitted_at, now);

        // Propose a second interest; since max_active_interests=1, it is stored as Candidate.
        let cand = engine
            .propose_candidate(
                "Zero-copy ring buffers in Rust",
                "Investigate lock-free SPSC ring buffer designs.",
                vec!["systems".into()],
                0.8,
                now,
            )
            .unwrap();
        assert_eq!(cand.status, InterestStatus::Candidate);

        // Record a verified finding on gap_sig so its last_explored_at is set to `now`.
        let _ = engine
            .record_investigation_step(gap_sig.drive_id, Some("Verified WAL trade-offs."), 50, now)
            .unwrap();

        // Within cooldown (now + 10s), gap_sig is suppressed; candidate is still waiting because gap_sig is Active.
        let during_cooldown = engine
            .emit_drive_signals(now + Duration::seconds(10))
            .unwrap();
        assert!(during_cooldown.is_empty());

        // After cooldown (now + 61s), gap_sig is emitted again with reduced urgency (steps=1).
        let after_cooldown = engine
            .emit_drive_signals(now + Duration::seconds(61))
            .unwrap();
        assert_eq!(after_cooldown.len(), 1);
        assert_eq!(after_cooldown[0].drive_id, gap_sig.drive_id);
        assert!(after_cooldown[0].urgency_score < gap_sig.urgency_score);

        // Stall gap_sig to abandon it (max_stalls_before_abandon = 1), freeing the Active slot.
        let abandoned = engine
            .record_investigation_step(gap_sig.drive_id, None, 10, now + Duration::seconds(61))
            .unwrap();
        assert_eq!(abandoned.status, InterestStatus::Abandoned);

        // Next emit_drive_signals promotes `cand` from Candidate -> Active and emits it.
        let promoted_signals = engine
            .emit_drive_signals(now + Duration::seconds(62))
            .unwrap();
        assert_eq!(promoted_signals.len(), 1);
        assert_eq!(promoted_signals[0].drive_id, cand.id);
    }

    #[test]
    fn apply_consolidation_feedback_persists_offsets_and_affects_emitted_signals() {
        let dir = tempfile::tempdir().unwrap();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let db_path = dir.path().join("curiosity.db");
        let engine =
            CuriosityEngine::open(&db_path, mem.clone(), CuriosityPolicy::default()).unwrap();
        let now = Utc::now();

        assert_eq!(engine.baseline_offsets().unwrap(), (0.0, 0.0));

        let interest = engine
            .propose_candidate(
                "Deterministic replay logs",
                "Evaluate compact binary event logs for deterministic replay.",
                vec!["systems".into()],
                0.60,
                now,
            )
            .unwrap();

        let baseline_signals = engine.emit_drive_signals(now).unwrap();
        assert_eq!(baseline_signals.len(), 1);
        let base_novelty = baseline_signals[0].novelty_score;
        let base_relevance = baseline_signals[0].relevance_score;
        assert!((base_relevance - 0.60).abs() < 1e-9);
        assert!((base_novelty - interest.novelty_score).abs() < 1e-9);

        // Apply consolidation feedback with negative novelty delta and positive relevance delta.
        let feedback = clara_core::ConsolidationFeedback {
            consolidated_count: 5,
            deduplicated_count: 2,
            promoted_patterns: vec!["wal".into()],
            top_themes: vec!["systems".into()],
            novelty_baseline_delta: -0.15,
            relevance_baseline_delta: 0.12,
            observed_at: now + Duration::seconds(5),
        };
        engine.apply_consolidation_feedback(&feedback).unwrap();

        let (nov_off, rel_off) = engine.baseline_offsets().unwrap();
        assert!((nov_off - (-0.15)).abs() < 1e-9);
        assert!((rel_off - 0.12).abs() < 1e-9);

        // Reopen from disk to verify persistence across restarts.
        drop(engine);
        let reopened = CuriosityEngine::open(&db_path, mem, CuriosityPolicy::default()).unwrap();
        let (reopened_nov, reopened_rel) = reopened.baseline_offsets().unwrap();
        assert!((reopened_nov - (-0.15)).abs() < 1e-9);
        assert!((reopened_rel - 0.12).abs() < 1e-9);

        let adjusted_signals = reopened
            .emit_drive_signals(now + Duration::seconds(10))
            .unwrap();
        assert_eq!(adjusted_signals.len(), 1);
        assert!(
            (adjusted_signals[0].novelty_score - (base_novelty - 0.15).clamp(0.0, 1.0)).abs()
                < 1e-9
        );
        assert!(
            (adjusted_signals[0].relevance_score - (base_relevance + 0.12).clamp(0.0, 1.0)).abs()
                < 1e-9
        );

        // Verify clamping to [-0.25, 0.25].
        reopened
            .apply_consolidation_feedback(&clara_core::ConsolidationFeedback {
                consolidated_count: 1,
                deduplicated_count: 0,
                promoted_patterns: vec![],
                top_themes: vec![],
                novelty_baseline_delta: -0.50,
                relevance_baseline_delta: 0.50,
                observed_at: now + Duration::seconds(15),
            })
            .unwrap();
        let (clamped_nov, clamped_rel) = reopened.baseline_offsets().unwrap();
        assert!((clamped_nov - (-0.25)).abs() < 1e-9);
        assert!((clamped_rel - 0.25).abs() < 1e-9);
    }

    #[test]
    fn emit_drive_signals_with_affect_modulates_curiosity_and_caution_drives() {
        let dir = tempfile::tempdir().unwrap();
        let mem = Arc::new(
            MemoryEngine::open_in_memory(Arc::new(LexicalHashEmbedder::default())).unwrap(),
        );
        let engine = CuriosityEngine::open(
            &dir.path().join("curiosity.db"),
            mem,
            CuriosityPolicy {
                revisit_cooldown_secs: 0,
                ..CuriosityPolicy::default()
            },
        )
        .unwrap();

        let now = Utc::now();
        let exploratory = engine
            .propose_candidate(
                "Explore lock-free ring buffers",
                "Evaluate wait-free SPSC ring buffer algorithms.",
                vec!["systems".into()],
                0.60,
                now,
            )
            .unwrap();
        let verification = engine
            .propose_candidate(
                "Verify memory ordering claims",
                "Resolve conflicting acquire/release claims.",
                vec!["knowledge_gap".into(), "verification".into()],
                0.50,
                now,
            )
            .unwrap();

        let baseline = engine.emit_drive_signals(now).unwrap();
        assert_eq!(baseline.len(), 2);
        let base_exp = baseline
            .iter()
            .find(|s| s.drive_id == exploratory.id)
            .unwrap();
        let base_ver = baseline
            .iter()
            .find(|s| s.drive_id == verification.id)
            .unwrap();
        assert!(base_exp.urgency_score > base_ver.urgency_score);

        let high_curiosity = clara_core::AffectiveState {
            curiosity: 1.0,
            concern: 0.0,
            updated_at: now,
            ..clara_core::AffectiveState::default()
        };
        let curious_signals = engine
            .emit_drive_signals_with_affect(Some(&high_curiosity), now)
            .unwrap();
        let cur_exp = curious_signals
            .iter()
            .find(|s| s.drive_id == exploratory.id)
            .unwrap();
        assert!(cur_exp.urgency_score > base_exp.urgency_score);
        assert!(cur_exp.relevance_score > base_exp.relevance_score);
        assert!((0.0..=1.0).contains(&cur_exp.urgency_score));
        assert!((0.0..=1.0).contains(&cur_exp.relevance_score));

        let high_concern = clara_core::AffectiveState {
            curiosity: 0.1,
            concern: 1.0,
            updated_at: now,
            ..clara_core::AffectiveState::default()
        };
        let concern_signals = engine
            .emit_drive_signals_with_affect(Some(&high_concern), now)
            .unwrap();
        let con_exp = concern_signals
            .iter()
            .find(|s| s.drive_id == exploratory.id)
            .unwrap();
        let con_ver = concern_signals
            .iter()
            .find(|s| s.drive_id == verification.id)
            .unwrap();
        assert!(con_exp.urgency_score < base_exp.urgency_score);
        assert!(con_ver.urgency_score > base_ver.urgency_score);
        assert!(con_ver.relevance_score > base_ver.relevance_score);
        assert_eq!(concern_signals[0].drive_id, verification.id);
    }
}
