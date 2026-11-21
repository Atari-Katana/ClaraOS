//! Observation categories, behavior origins, and longitudinal report types.

use chrono::{DateTime, Utc};
use clara_core::temporal::{Actor, RecordId};
use serde::{Deserialize, Serialize};

/// Distinguishes scripted behavior, stochastic variation, autonomous choices,
/// and emergent higher-order patterns per Section 4.9.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviorOrigin {
    Scripted,
    Stochastic,
    AutonomousChoice,
    EmergentPattern,
    UserIntervention,
    SystemIdleFailure,
}

impl BehaviorOrigin {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scripted => "scripted",
            Self::Stochastic => "stochastic",
            Self::AutonomousChoice => "autonomous_choice",
            Self::EmergentPattern => "emergent_pattern",
            Self::UserIntervention => "user_intervention",
            Self::SystemIdleFailure => "system_idle_failure",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "scripted" => Some(Self::Scripted),
            "stochastic" => Some(Self::Stochastic),
            "autonomous_choice" => Some(Self::AutonomousChoice),
            "emergent_pattern" => Some(Self::EmergentPattern),
            "user_intervention" => Some(Self::UserIntervention),
            "system_idle_failure" => Some(Self::SystemIdleFailure),
            _ => None,
        }
    }
}

/// Categories of observable events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationCategory {
    Decision,
    InterestFormation,
    GoalShift,
    CrossDomainDiscovery,
    LoopWarning,
    ProjectOutcome,
    UserIntervention,
    IdlePeriod,
    Failure,
    ResourceCost,
}

impl ObservationCategory {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decision => "decision",
            Self::InterestFormation => "interest_formation",
            Self::GoalShift => "goal_shift",
            Self::CrossDomainDiscovery => "cross_domain_discovery",
            Self::LoopWarning => "loop_warning",
            Self::ProjectOutcome => "project_outcome",
            Self::UserIntervention => "user_intervention",
            Self::IdlePeriod => "idle_period",
            Self::Failure => "failure",
            Self::ResourceCost => "resource_cost",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "decision" => Some(Self::Decision),
            "interest_formation" => Some(Self::InterestFormation),
            "goal_shift" => Some(Self::GoalShift),
            "cross_domain_discovery" => Some(Self::CrossDomainDiscovery),
            "loop_warning" => Some(Self::LoopWarning),
            "project_outcome" => Some(Self::ProjectOutcome),
            "user_intervention" => Some(Self::UserIntervention),
            "idle_period" => Some(Self::IdlePeriod),
            "failure" => Some(Self::Failure),
            "resource_cost" => Some(Self::ResourceCost),
            _ => None,
        }
    }
}

/// Single tamper-evident append-only observation entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationRecord {
    pub seq: i64,
    pub id: RecordId,
    pub recorded_at: DateTime<Utc>,
    pub origin: BehaviorOrigin,
    pub category: ObservationCategory,
    pub actor: Actor,
    pub summary: String,
    pub tokens_cost: u64,
    pub prev_hash: String,
    pub entry_hash: String,
}

/// Input payload to append a new observation.
#[derive(Debug, Clone)]
pub struct NewObservation {
    pub recorded_at: DateTime<Utc>,
    pub origin: BehaviorOrigin,
    pub category: ObservationCategory,
    pub actor: Actor,
    pub summary: String,
    pub tokens_cost: u64,
}

/// Longitudinal summary reconstructed from actual Observatory records.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LongitudinalSummary {
    pub total_records: usize,
    pub autonomous_choices: usize,
    pub emergent_patterns: usize,
    pub user_interventions: usize,
    pub idle_periods: usize,
    pub failures: usize,
    pub total_tokens_cost: u64,
    pub chain_verified: bool,
}
