//! Error types for `clara-cognition`.

use thiserror::Error;

/// Result alias for `clara-cognition`.
pub type Result<T> = std::result::Result<T, CognitionError>;

/// Errors produced by the continuous cognitive loop.
#[derive(Debug, Error)]
pub enum CognitionError {
    /// Supervisor error.
    #[error(transparent)]
    Supervisor(#[from] clara_supervisor::SupervisorError),

    /// Memory engine error.
    #[error(transparent)]
    Memory(#[from] clara_memory::MemoryError),

    /// Project/goal error.
    #[error(transparent)]
    Projects(#[from] clara_projects::ProjectError),

    /// Inference error.
    #[error(transparent)]
    Inference(#[from] clara_inference::InferenceError),

    /// JSON parse error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Cycle cancelled.
    #[error("cognitive cycle cancelled")]
    Cancelled,
}
