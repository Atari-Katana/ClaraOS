//! Error types for `clara-supervisor`.

use thiserror::Error;

use crate::state::LifecycleState;

/// Supervisor result alias.
pub type Result<T> = std::result::Result<T, SupervisorError>;

/// Errors produced by the Persistent Cognitive Supervisor.
#[derive(Debug, Error)]
pub enum SupervisorError {
    /// Core configuration or validation error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// `SQLite` persistence error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON serialization/deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Invalid lifecycle state transition attempted.
    #[error("invalid lifecycle transition from {from} to {to}")]
    InvalidTransition {
        from: LifecycleState,
        to: LifecycleState,
    },

    /// Operation blocked because emergency stop is active.
    #[error("operation blocked: emergency stop is active")]
    EmergencyStopped,

    /// Requested event or checkpoint was not found.
    #[error("record not found: {0}")]
    NotFound(String),
}
