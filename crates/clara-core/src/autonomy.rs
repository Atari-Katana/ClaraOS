//! Shared closed-loop autonomy, motivational weighting, goal feedback, and
//! action telemetry data contracts across `clara-curiosity`, `clara-projects`,
//! `clara-cognition`, and `clara-memory`.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::temporal::RecordId;

/// Internal drive or curiosity signal emitted toward the Goal & Objective Generator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriveSignal {
    /// Originating interest or drive identifier.
    pub drive_id: RecordId,
    /// Human-readable title of the drive/curiosity.
    pub title: String,
    /// Rationale explaining why this drive was triggered.
    pub rationale: String,
    /// Domain classification tags.
    pub domain_tags: Vec<String>,
    /// Novelty score in `[0.0, 1.0]`.
    pub novelty_score: f64,
    /// Relevance score in `[0.0, 1.0]`.
    pub relevance_score: f64,
    /// Urgency score in `[0.0, 1.0]`.
    pub urgency_score: f64,
    /// Contextual / personality alignment weight in `[0.0, 1.0]`.
    pub context_weight: f64,
    /// Timestamp when the drive signal was emitted.
    pub emitted_at: DateTime<Utc>,
}

/// Configurable weights used by the Goal & Objective Generator to compute
/// motivational priority scores from incoming [`DriveSignal`]s.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotivationalWeights {
    pub novelty_weight: f64,
    pub relevance_weight: f64,
    pub urgency_weight: f64,
    pub context_weight: f64,
    pub personality_bias: f64,
}

impl Default for MotivationalWeights {
    fn default() -> Self {
        Self {
            novelty_weight: 0.30,
            relevance_weight: 0.35,
            urgency_weight: 0.20,
            context_weight: 0.15,
            personality_bias: 0.10,
        }
    }
}

impl MotivationalWeights {
    /// Compute a bounded, finite motivational priority score in `[0.0, 1.0]`
    /// for a [`DriveSignal`].
    #[must_use]
    pub fn score(&self, signal: &DriveSignal) -> f64 {
        let novelty = signal.novelty_score.clamp(0.0, 1.0);
        let relevance = signal.relevance_score.clamp(0.0, 1.0);
        let urgency = signal.urgency_score.clamp(0.0, 1.0);
        let context = signal.context_weight.clamp(0.0, 1.0);
        let raw = novelty * self.novelty_weight
            + relevance * self.relevance_weight
            + urgency * self.urgency_weight
            + context * self.context_weight
            + self.personality_bias;
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Outcome status reported by the Action & Decision Engine back to the
/// Goal & Objective Generator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum GoalStatus {
    /// Goal was executed to completion.
    Complete {
        reason: String,
        #[serde(default)]
        metadata: Value,
    },
    /// Goal execution was blocked or stalled and needs backoff/decomposition.
    Blocked {
        reason: String,
        #[serde(default)]
        metadata: Value,
    },
    /// Goal was preempted or overridden by a reactive interrupt or higher-priority event.
    Overridden {
        reason: String,
        #[serde(default)]
        metadata: Value,
    },
}

impl GoalStatus {
    /// Canonical `snake_case` status label.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Complete { .. } => "complete",
            Self::Blocked { .. } => "blocked",
            Self::Overridden { .. } => "overridden",
        }
    }

    /// Human-readable reason string.
    #[must_use]
    pub fn reason(&self) -> &str {
        match self {
            Self::Complete { reason, .. }
            | Self::Blocked { reason, .. }
            | Self::Overridden { reason, .. } => reason,
        }
    }

    /// Structured metadata attached to the status transition.
    #[must_use]
    pub const fn metadata(&self) -> &Value {
        match self {
            Self::Complete { metadata, .. }
            | Self::Blocked { metadata, .. }
            | Self::Overridden { metadata, .. } => metadata,
        }
    }
}

/// Structured closed-loop feedback payload delivered from the Action & Decision Engine
/// to the Goal & Objective Generator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoalFeedback {
    pub goal_id: RecordId,
    pub drive_id: Option<RecordId>,
    pub status: GoalStatus,
    pub tokens_used: usize,
    pub observed_at: DateTime<Utc>,
}

/// Structured telemetry record emitted by the Action & Decision Engine into
/// Episodic Memory upon autonomous action execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionTelemetry {
    pub drive_id: Option<RecordId>,
    pub drive_label: Option<String>,
    pub goal_id: Option<RecordId>,
    pub goal_title: Option<String>,
    pub action_taken: String,
    pub outcome: String,
    pub reason: String,
    pub tokens_used: usize,
    pub observed_at: DateTime<Utc>,
}

/// Summary feedback emitted by the Memory Consolidation Engine upward to
/// update `BehavioralProfile` / `MotivationalWeights` and `CuriosityEngine` baselines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationFeedback {
    pub consolidated_count: usize,
    pub deduplicated_count: usize,
    pub promoted_patterns: Vec<String>,
    pub top_themes: Vec<String>,
    pub novelty_baseline_delta: f64,
    pub relevance_baseline_delta: f64,
    pub observed_at: DateTime<Utc>,
}

/// Adaptive personality & behavioral baseline updated from memory consolidation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BehavioralProfile {
    pub curiosity_bias: f64,
    pub caution_bias: f64,
    pub persistence_bias: f64,
    pub weights: MotivationalWeights,
    pub updated_at: Option<DateTime<Utc>>,
}

impl Default for BehavioralProfile {
    fn default() -> Self {
        Self {
            curiosity_bias: 0.5,
            caution_bias: 0.5,
            persistence_bias: 0.5,
            weights: MotivationalWeights::default(),
            updated_at: None,
        }
    }
}

impl BehavioralProfile {
    /// Update behavioral biases and motivational weights from a [`ConsolidationFeedback`].
    pub fn apply_consolidation(&mut self, feedback: &ConsolidationFeedback) {
        if feedback.novelty_baseline_delta.is_finite() {
            self.curiosity_bias =
                (self.curiosity_bias + feedback.novelty_baseline_delta).clamp(0.1, 0.95);
            self.weights.novelty_weight =
                (self.weights.novelty_weight + feedback.novelty_baseline_delta * 0.25)
                    .clamp(0.05, 0.70);
        }
        if feedback.relevance_baseline_delta.is_finite() {
            self.persistence_bias =
                (self.persistence_bias + feedback.relevance_baseline_delta).clamp(0.1, 0.95);
            self.weights.relevance_weight =
                (self.weights.relevance_weight + feedback.relevance_baseline_delta * 0.25)
                    .clamp(0.05, 0.70);
        }
        if !feedback.promoted_patterns.is_empty() {
            let count =
                f64::from(u32::try_from(feedback.promoted_patterns.len()).unwrap_or(u32::MAX));
            let bonus = (count * 0.02).min(0.10);
            self.weights.personality_bias =
                (self.weights.personality_bias + bonus).clamp(0.05, 0.30);
        }
        self.updated_at = Some(feedback.observed_at);
    }
}
