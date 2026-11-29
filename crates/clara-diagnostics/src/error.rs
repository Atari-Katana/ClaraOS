//! Error types for `clara-diagnostics`.

use thiserror::Error;

/// Crate-wide result type for `clara-diagnostics`.
pub type Result<T> = std::result::Result<T, DiagnosticsError>;

/// Errors returned by diagnostics execution, storage, and repair operations.
#[derive(Debug, Error)]
pub enum DiagnosticsError {
    /// Filesystem I/O failure.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path associated with the I/O failure.
        path: String,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// `SQLite` database error.
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON serialization/deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// TOML deserialization error.
    #[error("TOML error: {0}")]
    Toml(#[from] toml::de::Error),

    /// Error from `clara-core`.
    #[error("core error: {0}")]
    Core(#[from] clara_core::ClaraError),

    /// Error from `clara-memory`.
    #[error("memory error: {0}")]
    Memory(#[from] clara_memory::MemoryError),

    /// Requested run, check, or repair plan was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Invalid CLI or API argument.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Repair plan is stale or already consumed.
    #[error("stale repair plan {plan_id}: {reason}")]
    StalePlan {
        /// Identifier of the stale plan.
        plan_id: String,
        /// Reason the plan could not be applied.
        reason: String,
    },

    /// Concurrent modification detected on target path.
    #[error("concurrent edit conflict at {path}: expected {expected_hash}, found {actual_hash}")]
    ConflictDetected {
        /// Path where the conflict was detected.
        path: String,
        /// Hash recorded when the plan/backup was prepared.
        expected_hash: String,
        /// Actual hash observed on disk.
        actual_hash: String,
    },

    /// Bounded repair failed.
    #[error("repair failed: {0}")]
    RepairFailed(String),
}
