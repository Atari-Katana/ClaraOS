//! Error types for `clara-memory`.

use thiserror::Error;

/// Memory engine result alias.
pub type Result<T> = std::result::Result<T, MemoryError>;

/// Errors produced by the Clara Memory Engine.
#[derive(Debug, Error)]
pub enum MemoryError {
    /// Core error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// Codec error.
    #[error("codec error: {0}")]
    Codec(#[from] clara_core::CodecError),

    /// `SQLite` error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Vector index (`USearch`) error.
    #[error("vector index error: {0}")]
    VectorIndex(String),

    /// JSON error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Policy violation (e.g., untrusted text attempting to write autobiographical/foundation memory).
    #[error("memory policy violation: {0}")]
    PolicyViolation(String),

    /// Record not found.
    #[error("memory record not found: {0}")]
    NotFound(String),

    /// Validation error.
    #[error("memory validation error: {0}")]
    Validation(String),
}
