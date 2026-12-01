//! Clara OS Autonomy Governor (`clara-governor`).
//!
//! Enforces the three governing rules outside the language model:
//! 1. Do not cost David money without his approval.
//! 2. Do not delete anything without his approval.
//! 3. Do not fake anything.

pub mod error;
pub mod governor;
pub mod policy;
pub mod store;
pub mod types;

pub use error::{GovernorError, Result};
pub use governor::AutonomyGovernor;
pub use policy::{inspect_shell_command, is_untrusted_authorization_attempt, sha256_hex};
pub use store::{GovernorStore, VersionedWriteOutcome};
pub use types::{
    ActionInitiator, ActionOperation, ApprovalCategory, ApprovalRecord, ApprovalStatus,
    AutonomyControlState, CostClassification, DeletionEffect, DeletionManifestEntry,
    DeletionPermit, DeletionPlan, DeletionPlanItem, EffectfulAction, ExecutionEvidence,
    ExplicitUserGrant, GovernorDecision, ProvenanceKind, RetentionPolicy, RetentionQuotaStatus,
    UntrustedSource, WorkRecord, WorkStatus,
};
