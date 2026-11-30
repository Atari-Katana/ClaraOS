//! Native Rust Bureau and dynamic agent pool (`clara-bureau`, Stage 5).
//!
//! Clara owns goals; the Bureau executes delegated tasks with capability-based
//! policy enforcement, shared Dreadnought inference, and Critic/Verifier gating.

pub mod bureau;
pub mod error;
pub mod policy;
pub mod store;
pub mod types;
pub mod verifier;

pub use bureau::{BureauExecutor, BureauRuntime, DreadnoughtBureauExecutor};
pub use error::{BureauError, Result};
pub use policy::PolicyEngine;
pub use store::{BureauStore, StoredBureauTask};
pub use types::{
    AgentLifecycle, AgentResult, BureauCheckpoint, BureauCheckpointStage, BureauRecoverySummary,
    BureauRole, BureauTaskSpec, HandoffContract, ToolCapability, TransitionGuard,
};
pub use verifier::{
    ClaimOutcome, CommandCheckResult, CompletionPredicate, EvidenceKind, EvidenceVerifier,
    TypedEvidenceRef, VerificationVerdict,
};
