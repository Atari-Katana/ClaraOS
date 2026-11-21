//! Interest lifecycle, candidate assessment, and curiosity metrics.

use chrono::{DateTime, Utc};
use clara_core::temporal::RecordId;
use serde::{Deserialize, Serialize};

/// Lifecycle status of an autonomous interest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterestStatus {
    Candidate,
    Active,
    Paused,
    PromotedToProject,
    Abandoned,
    Completed,
}

impl InterestStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Active => "active",
            Self::Paused => "paused",
            Self::PromotedToProject => "promoted_to_project",
            Self::Abandoned => "abandoned",
            Self::Completed => "completed",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "candidate" => Some(Self::Candidate),
            "active" => Some(Self::Active),
            "paused" => Some(Self::Paused),
            "promoted_to_project" => Some(Self::PromotedToProject),
            "abandoned" => Some(Self::Abandoned),
            "completed" => Some(Self::Completed),
            _ => None,
        }
    }
}

/// Durable autonomous interest record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterestRecord {
    pub id: RecordId,
    pub title: String,
    pub rationale: String,
    pub domain_tags: Vec<String>,
    pub novelty_score: f64,
    pub relevance_score: f64,
    pub status: InterestStatus,
    pub investigation_steps: u32,
    pub consecutive_stalls: u32,
    pub verified_findings: u32,
    pub tokens_spent: u64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_explored_at: Option<DateTime<Utc>>,
}

/// Configuration for loop-free, safe autonomous curiosity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CuriosityPolicy {
    /// Cosine similarity threshold above which a candidate is rejected as duplicate.
    pub duplicate_similarity_threshold: f32,
    /// Minimum seconds before revisiting the same interest.
    pub revisit_cooldown_secs: i64,
    /// Consecutive non-productive steps before automatic abandonment.
    pub max_stalls_before_abandon: u32,
    /// Maximum concurrently active interests.
    pub max_active_interests: usize,
}

impl Default for CuriosityPolicy {
    fn default() -> Self {
        Self {
            duplicate_similarity_threshold: 0.85,
            revisit_cooldown_secs: 3600,
            max_stalls_before_abandon: 3,
            max_active_interests: 8,
        }
    }
}

/// Measurable longitudinal metrics for Stage 7 evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct CuriosityMetrics {
    pub distinct_interests: usize,
    pub active_interests: usize,
    pub abandoned_interests: usize,
    pub distinct_domains: usize,
    pub total_investigation_steps: u32,
    pub total_verified_findings: u32,
    pub total_tokens_spent: u64,
    pub findings_per_1k_tokens: f64,
}
