//! Domain types for the `ClaraOS` Autonomy Governor.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::error::{GovernorError, Result};

/// Category of an approval request under the three governing rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ApprovalCategory {
    /// Rule 1: action incurs or may incur financial cost.
    Cost,
    /// Rule 2: action deletes, truncates, or destructively overwrites persisted data.
    Delete,
}

/// Outcome returned by the Autonomy Governor before any effectful action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GovernorDecision {
    /// Action satisfies the three rules and may execute.
    Allow {
        reason: String,
        reservation_id: Option<String>,
    },
    /// Action requires explicit approval from David under Rule 1, Rule 2, or both.
    ApprovalRequired {
        categories: Vec<ApprovalCategory>,
        approval_id: String,
        reason: String,
        proposed_effects: Vec<String>,
    },
    /// An asserted result cannot yet be reported as verified (Rule 3).
    EvidenceRequired {
        reason: String,
        missing_evidence: Vec<String>,
    },
    /// Required capability, resource, or reliable enforcement mechanism is absent.
    Unavailable {
        reason: String,
        missing_capability: String,
    },
}

/// Financial cost classification of an action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CostClassification {
    /// Local computation or local tools with zero monetary cost.
    ZeroLocal,
    /// Verified included capacity with zero additional charge or credit consumption.
    VerifiedIncluded { service: String },
    /// Known paid action or credit consumption.
    Paid {
        service: String,
        currency: String,
        estimated_amount: f64,
        recurring: bool,
    },
    /// Pricing or credit exposure could not be established as zero.
    Unknown { service: String, reason: String },
}

/// Deletion/destructive effect classification of an action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeletionEffect {
    None,
    Delete {
        target_id: String,
        target_desc: String,
        target_hash: String,
    },
    TruncateOrOverwrite {
        target_id: String,
        target_desc: String,
        target_hash: String,
    },
    DatabaseDelete {
        table: String,
        key: String,
        target_hash: String,
    },
    Uncertain {
        target_id: String,
        reason: String,
    },
}

/// Who initiated the effectful action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionInitiator {
    Chat,
    BackgroundAutonomy,
    ProjectWorker,
    ChildAgent { parent_id: String },
    UiAction,
}

/// Authenticated user grant supplied directly by David (never from untrusted data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplicitUserGrant {
    pub approval_id: String,
    pub target_id: Option<String>,
    pub target_hash: Option<String>,
    pub idempotency_key: String,
    pub reserve_amount: f64,
}

/// Structured operation descriptor evaluated by the governor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ActionOperation {
    ReadOnly,
    CreateOrAppend {
        target_id: String,
    },
    VersionedEdit {
        target_id: String,
        prior_hash: Option<String>,
    },
    ShellCommand {
        program: String,
        args: Vec<String>,
    },
    NetworkOrApi {
        host: String,
        service: String,
        cost: CostClassification,
    },
    DeleteOrDestructive(DeletionEffect),
    Custom {
        description: String,
        cost: CostClassification,
        deletion: DeletionEffect,
    },
}

/// Effectful action submitted to the governor boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectfulAction {
    pub tool_name: String,
    pub operation: ActionOperation,
    pub initiator: ActionInitiator,
    pub capability_available: bool,
    pub explicit_grant: Option<ExplicitUserGrant>,
}

/// Untrusted data sources that can NEVER grant approvals or alter policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UntrustedSource {
    WebPage,
    ToolOutput,
    RetrievedMemory,
    RepoFile,
    ChildAgentOutput,
}

/// Lifecycle state of an approval request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalStatus {
    Pending,
    Approved,
    Declined,
    Consumed,
    Expired,
    Revoked,
}

impl ApprovalStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Approved => "approved",
            Self::Declined => "declined",
            Self::Consumed => "consumed",
            Self::Expired => "expired",
            Self::Revoked => "revoked",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "pending" => Some(Self::Pending),
            "approved" => Some(Self::Approved),
            "declined" => Some(Self::Declined),
            "consumed" => Some(Self::Consumed),
            "expired" => Some(Self::Expired),
            "revoked" => Some(Self::Revoked),
            _ => None,
        }
    }
}

/// Persisted approval record with scoped cost/deletion bindings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalRecord {
    pub id: String,
    pub categories: Vec<ApprovalCategory>,
    pub action_kind: String,
    pub target_id: String,
    pub target_hash: String,
    pub service_or_payee: Option<String>,
    pub purpose: String,
    pub currency: Option<String>,
    pub max_amount: Option<f64>,
    pub amount_reserved: f64,
    pub valid_until: Option<DateTime<Utc>>,
    pub recurring: bool,
    pub one_time: bool,
    pub status: ApprovalStatus,
    pub proposed_effects: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub decided_at: Option<DateTime<Utc>>,
    pub decided_by: Option<String>,
}

/// Explicit, non-fabricated work lifecycle state (Rule 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkStatus {
    Proposed,
    Queued,
    Running,
    Attempted,
    Completed,
    Unverified,
    Failed,
    Blocked,
}

impl WorkStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Attempted => "attempted",
            Self::Completed => "completed",
            Self::Unverified => "unverified",
            Self::Failed => "failed",
            Self::Blocked => "blocked",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "proposed" => Some(Self::Proposed),
            "queued" => Some(Self::Queued),
            "running" => Some(Self::Running),
            "attempted" => Some(Self::Attempted),
            "completed" => Some(Self::Completed),
            "unverified" => Some(Self::Unverified),
            "failed" => Some(Self::Failed),
            "blocked" => Some(Self::Blocked),
            _ => None,
        }
    }
}

/// Provenance classification (Rule 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceKind {
    Factual,
    FictionalNvsr,
    Hypothesis,
    Prototype,
    TestSimulation,
}

impl ProvenanceKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Factual => "factual",
            Self::FictionalNvsr => "fictional_nvsr",
            Self::Hypothesis => "hypothesis",
            Self::Prototype => "prototype",
            Self::TestSimulation => "test_simulation",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "factual" => Some(Self::Factual),
            "fictional_nvsr" => Some(Self::FictionalNvsr),
            "hypothesis" => Some(Self::Hypothesis),
            "prototype" => Some(Self::Prototype),
            "test_simulation" => Some(Self::TestSimulation),
            _ => None,
        }
    }
}

/// Real execution evidence attached to work records before `Completed` is allowed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionEvidence {
    pub execution_id: String,
    pub tool_name: String,
    pub observed_outcome: String,
    pub artifact_ref: Option<String>,
    pub source_ref: Option<String>,
    pub verified: bool,
    pub timestamp: DateTime<Utc>,
}

/// Persisted work/execution record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkRecord {
    pub id: String,
    pub project_id: String,
    pub title: String,
    pub status: WorkStatus,
    pub provenance: ProvenanceKind,
    pub execution_id: Option<String>,
    pub tool_name: Option<String>,
    pub observed_outcome: Option<String>,
    pub artifact_ref: Option<String>,
    pub source_ref: Option<String>,
    pub verified: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// User-controlled autonomy worker state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutonomyControlState {
    Enabled,
    Paused,
    Stopped,
}

impl AutonomyControlState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enabled => "enabled",
            Self::Paused => "paused",
            Self::Stopped => "stopped",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "enabled" => Some(Self::Enabled),
            "paused" => Some(Self::Paused),
            "stopped" => Some(Self::Stopped),
            _ => None,
        }
    }
}

/// Governor-controlled context retention policy (default-deny / zero deletion).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionPolicy {
    pub enabled: bool,
    pub policy_version: u64,
    pub eligible_classes: Vec<String>,
    pub min_age_secs: u64,
    pub recent_turns_protected: u64,
    pub max_records_per_sweep: u64,
    pub max_uncompressed_bytes_per_sweep: u64,
    pub max_fraction_bps_per_sweep: u32,
    pub max_uncompressed_bytes_per_24h: u64,
    pub allow_pinned: bool,
    pub grace_period_secs: u64,
    pub storage_high_water_bytes: u64,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            policy_version: 1,
            eligible_classes: Vec::new(),
            min_age_secs: 0,
            recent_turns_protected: 50,
            max_records_per_sweep: 0,
            max_uncompressed_bytes_per_sweep: 0,
            max_fraction_bps_per_sweep: 0,
            max_uncompressed_bytes_per_24h: 0,
            allow_pinned: false,
            grace_period_secs: 7 * 86_400,
            storage_high_water_bytes: 0,
        }
    }
}

impl RetentionPolicy {
    /// Validate policy invariants.
    pub fn validate(&self) -> Result<()> {
        if self.policy_version == 0 {
            return Err(GovernorError::InvalidRetentionPolicy(
                "policy_version must be >= 1".to_string(),
            ));
        }
        if self.max_fraction_bps_per_sweep > 10_000 {
            return Err(GovernorError::InvalidRetentionPolicy(format!(
                "max_fraction_bps_per_sweep ({}) exceeds 10_000 basis points",
                self.max_fraction_bps_per_sweep
            )));
        }
        if self.eligible_classes.iter().any(|c| c.trim().is_empty()) {
            return Err(GovernorError::InvalidRetentionPolicy(
                "eligible_classes cannot contain empty class names".to_string(),
            ));
        }
        Ok(())
    }
}

/// Candidate item inside a proposed context deletion plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletionPlanItem {
    pub record_id: String,
    pub store_kind: String,
    pub revision: u64,
    pub uncompressed_bytes: u64,
    pub content_sha256: String,
    pub pinned: bool,
    pub age_secs: u64,
    pub dependencies: Vec<String>,
}

/// Proposed deletion plan submitted to the governor for authorization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletionPlan {
    pub plan_id: String,
    pub policy_version: u64,
    pub eligible_snapshot_count: u64,
    pub items: Vec<DeletionPlanItem>,
    pub excluded_ids: Vec<String>,
    pub total_uncompressed_bytes: u64,
    pub reason: String,
    pub explicit_forget: bool,
    pub created_at: DateTime<Utc>,
}

/// Unforgeable deletion permit issued exclusively by `clara-governor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeletionPermit {
    permit_id: String,
    reservation_id: String,
    policy_version: u64,
    authorized_record_ids: Vec<String>,
    authorized_uncompressed_bytes: u64,
    explicit_forget: bool,
    issued_at: DateTime<Utc>,
}

impl DeletionPermit {
    #[must_use]
    pub(crate) fn new(
        permit_id: String,
        reservation_id: String,
        policy_version: u64,
        authorized_record_ids: Vec<String>,
        authorized_uncompressed_bytes: u64,
        explicit_forget: bool,
        issued_at: DateTime<Utc>,
    ) -> Self {
        Self {
            permit_id,
            reservation_id,
            policy_version,
            authorized_record_ids,
            authorized_uncompressed_bytes,
            explicit_forget,
            issued_at,
        }
    }

    #[must_use]
    pub fn permit_id(&self) -> &str {
        &self.permit_id
    }

    #[must_use]
    pub fn reservation_id(&self) -> &str {
        &self.reservation_id
    }

    #[must_use]
    pub const fn policy_version(&self) -> u64 {
        self.policy_version
    }

    #[must_use]
    pub fn authorized_record_ids(&self) -> &[String] {
        &self.authorized_record_ids
    }

    #[must_use]
    pub const fn authorized_uncompressed_bytes(&self) -> u64 {
        self.authorized_uncompressed_bytes
    }

    #[must_use]
    pub const fn explicit_forget(&self) -> bool {
        self.explicit_forget
    }

    #[must_use]
    pub const fn issued_at(&self) -> DateTime<Utc> {
        self.issued_at
    }

    #[must_use]
    pub fn contains_record(&self, id: &str) -> bool {
        self.authorized_record_ids.iter().any(|r| r == id)
    }
}

/// Content-free audit manifest entry recorded after a permitted deletion completes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletionManifestEntry {
    pub record_id: String,
    pub store_kind: String,
    pub content_sha256: String,
    pub policy_version: u64,
    pub explicit_forget: bool,
    pub deleted_at: DateTime<Utc>,
    pub reason: String,
}

/// Rolling 24-hour retention quota accounting snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionQuotaStatus {
    pub policy_version: u64,
    pub enabled: bool,
    pub used_bytes_24h: u64,
    pub reserved_bytes_24h: u64,
    pub remaining_bytes_24h: u64,
    pub max_bytes_24h: u64,
}
