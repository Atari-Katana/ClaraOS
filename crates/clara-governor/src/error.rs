//! Error types for `clara-governor`.

use thiserror::Error;

/// Governor result alias.
pub type Result<T> = std::result::Result<T, GovernorError>;

/// Errors produced by the Autonomy Governor.
#[derive(Debug, Error)]
pub enum GovernorError {
    #[error("core error: {0}")]
    Core(#[from] clara_core::ClaraError),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("approval '{0}' not found")]
    ApprovalNotFound(String),

    #[error("approval '{0}' invalid: {1}")]
    InvalidApproval(String, String),

    #[error("work record '{0}' not found")]
    WorkNotFound(String),
}
