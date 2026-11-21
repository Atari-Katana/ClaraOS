//! Error types for `clara-curiosity`.

use thiserror::Error;

/// Result alias for `clara-curiosity`.
pub type Result<T> = std::result::Result<T, CuriosityError>;

/// Errors produced by autonomous interest formation.
#[derive(Debug, Error)]
pub enum CuriosityError {
    /// Core error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// Memory engine error.
    #[error(transparent)]
    Memory(#[from] clara_memory::MemoryError),

    /// `SQLite` error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Candidate rejected by safety or novelty/duplicate policy.
    #[error("interest candidate rejected: {0}")]
    Rejected(String),

    /// Interest not found.
    #[error("interest not found: {0}")]
    NotFound(String),
}
