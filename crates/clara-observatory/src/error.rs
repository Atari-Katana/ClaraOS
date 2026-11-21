//! Error types for `clara-observatory`.

use thiserror::Error;

/// Result alias for `clara-observatory`.
pub type Result<T> = std::result::Result<T, ObservatoryError>;

/// Errors produced by the Emergence Observatory.
#[derive(Debug, Error)]
pub enum ObservatoryError {
    /// Core error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// `SQLite` error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Tampering detected in the append-only hash chain.
    #[error("observatory tamper detected at seq {seq}: {reason}")]
    TamperDetected { seq: i64, reason: String },
}
