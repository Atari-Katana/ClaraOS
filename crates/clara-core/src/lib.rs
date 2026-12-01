//! Core foundational types for Clara OS.
//!
//! Includes location-agnostic XDG configuration, executive identity foundations,
//! structured errors, and early Unified Temporal Orchestrator (UTO) data primitives.

pub mod autonomy;
pub mod config;
pub mod error;
pub mod identity;
pub mod license;
pub mod onboarding;
pub mod temporal;

pub use autonomy::{
    ActionTelemetry, BehavioralProfile, ConsolidationFeedback, DriveSignal, GoalFeedback,
    GoalStatus, MotivationalWeights,
};
pub use config::{
    atomic_write_bytes, authoritative_autonomy_policy_section, AutonomyConfig, ClaraConfig,
    ClaraPaths, InferenceConfig, ResourceLimits, VoiceConfig, GOVERNOR_POLICY_VERSION,
};
pub use error::{ClaraError, Result};
pub use identity::PersonaIdentity;
pub use license::{
    resolve_and_verify_license, verify_ed25519, verify_offline_license, LicensePayload,
    CLARA_LICENSE_PUBLIC_KEY,
};
pub use onboarding::{
    probe_hardware, recommend_model, verify_sha256_file, HardwareProfile, ModelRecommendation,
    ResumableDownloadPlan,
};
