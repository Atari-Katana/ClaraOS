//! Error types for `clara-uto`.

use thiserror::Error;

/// Result alias for `clara-uto`.
pub type Result<T> = std::result::Result<T, UtoError>;

/// Errors produced by the Unified Temporal Orchestrator.
#[derive(Debug, Error)]
pub enum UtoError {
    /// Core validation, revision conflict, or permission error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// `SQLite` persistence error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Record not found.
    #[error("temporal record not found: {0}")]
    NotFound(String),

    /// Invalid IANA timezone identifier.
    #[error("invalid IANA timezone '{0}'")]
    InvalidTimezone(String),

    /// Adding dependency would create a cycle.
    #[error("dependency cycle detected between {predecessor} and {successor}")]
    DependencyCycle {
        predecessor: String,
        successor: String,
    },

    /// Conflict with a protected user appointment.
    #[error("cannot displace protected user event {0}")]
    ProtectedConflict(String),

    /// Validation error.
    #[error("temporal validation error: {0}")]
    Validation(String),
}
