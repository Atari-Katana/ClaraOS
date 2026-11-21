//! Error types for `clara-projects`.

use thiserror::Error;

/// Result alias for `clara-projects`.
pub type Result<T> = std::result::Result<T, ProjectError>;

/// Errors produced by autonomous project execution.
#[derive(Debug, Error)]
pub enum ProjectError {
    /// Core error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// Curiosity error.
    #[error(transparent)]
    Curiosity(#[from] clara_curiosity::CuriosityError),

    /// UTO error.
    #[error(transparent)]
    Uto(#[from] clara_uto::UtoError),

    /// Bureau error.
    #[error(transparent)]
    Bureau(#[from] clara_bureau::BureauError),

    /// `SQLite` error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Policy or path-traversal violation.
    #[error("project policy violation: {0}")]
    PolicyViolation(String),

    /// Project not found.
    #[error("project not found: {0}")]
    NotFound(String),
}
