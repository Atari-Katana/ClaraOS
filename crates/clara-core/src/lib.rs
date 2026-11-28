//! Core foundational types for Clara OS.
//!
//! Includes location-agnostic XDG configuration, executive identity foundations,
//! structured errors, and early Unified Temporal Orchestrator (UTO) data primitives.

pub mod config;
pub mod error;
pub mod identity;
pub mod temporal;

pub use config::{
    authoritative_autonomy_policy_section, AutonomyConfig, ClaraConfig, ClaraPaths,
    InferenceConfig, ResourceLimits, GOVERNOR_POLICY_VERSION,
};
pub use error::{ClaraError, Result};
pub use identity::PersonaIdentity;
