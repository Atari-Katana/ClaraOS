//! Error types for `clara-autotuner`.

use thiserror::Error;

/// Autotuner result alias.
pub type Result<T> = std::result::Result<T, AutotunerError>;

/// Errors produced by the Clara OS autotuner.
#[derive(Debug, Error)]
pub enum AutotunerError {
    #[error("core error: {0}")]
    Core(#[from] clara_core::ClaraError),

    #[error("inference error: {0}")]
    Inference(#[from] clara_inference::InferenceError),

    #[error("governor error: {0}")]
    Governor(#[from] clara_governor::GovernorError),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("unknown tunable setting '{0}'")]
    UnknownSetting(String),

    #[error("invalid value for '{key}': {reason}")]
    InvalidValue { key: String, reason: String },

    #[error("trial '{0}' not found")]
    TrialNotFound(String),
}
