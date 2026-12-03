//! Core foundational types for Clara OS.
//!
//! Includes location-agnostic XDG configuration, executive identity foundations,
//! structured errors, and early Unified Temporal Orchestrator (UTO) data primitives.

pub mod autonomy;
pub mod codec;
pub mod config;
pub mod emotion;
pub mod error;
pub mod identity;
pub mod license;
pub mod onboarding;
pub mod temporal;
pub mod truth_guard;

pub use autonomy::{
    ActionTelemetry, BehavioralProfile, ConsolidationFeedback, DriveSignal, GoalFeedback,
    GoalStatus, MotivationalWeights,
};
pub use codec::{
    decode_bytes, decode_json, decode_utf8, encode_bytes, encode_bytes_with_policy, encode_json,
    encode_utf8, parse_header, CodecError, CodecKind, CodecMetrics, EnvelopeHeader,
    SerializationKind, ENVELOPE_HEADER_LEN, ENVELOPE_MAGIC, ENVELOPE_VERSION, MAX_COMPRESSED_BYTES,
    MAX_DECOMPRESSED_BYTES, RAW_THRESHOLD_BYTES,
};
pub use config::{
    atomic_write_bytes, authoritative_autonomy_policy_section, AutonomyConfig, ClaraConfig,
    ClaraPaths, InferenceConfig, ResourceLimits, VoiceConfig, GOVERNOR_POLICY_VERSION,
};
pub use emotion::{
    classify_user_message_trigger, AffectiveState, AffectiveTrigger, EmotionLabel,
    EmotionTransition,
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
pub use truth_guard::{
    guard_status, ApprovedStatusSet, StatusGuardDecision, StatusGuardMetrics,
    StatusGuardMetricsSnapshot, StatusGuardOutcome, StatusScope, TruthGuardError,
    MAX_APPROVED_ENTRIES_PER_SCOPE, MAX_APPROVED_TOTAL_BYTES_PER_SCOPE, MAX_STATUS_BYTES,
    TRUTH_RULES, UNVERIFIED_STATUS,
};
