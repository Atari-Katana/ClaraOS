//! Error types for `clara-inference`.

use thiserror::Error;

/// Inference result alias.
pub type Result<T> = std::result::Result<T, InferenceError>;

/// Errors produced by the inference runtime and Infer adapter.
#[derive(Debug, Error)]
pub enum InferenceError {
    /// Failed to spawn or manage the Infer process.
    #[error("infer process error: {0}")]
    Process(String),

    /// Infer did not become healthy within the startup timeout.
    #[error("infer health check timed out after {0}ms")]
    HealthTimeout(u64),

    /// HTTP transport or streaming error.
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    /// JSON parse/serialize error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Request was cancelled by caller or emergency stop.
    #[error("inference request cancelled")]
    Cancelled,

    /// Request exceeded its configured timeout.
    #[error("inference request timed out after {0}ms")]
    Timeout(u64),

    /// Bounded inference queue is full.
    #[error("inference queue full (capacity {0})")]
    QueueFull(usize),

    /// Prompt + `max_tokens` exceeds configured context limit.
    #[error("context limit exceeded: requested {requested}, limit {limit}")]
    ContextLimitExceeded { requested: usize, limit: usize },

    /// No model or engine is currently loaded.
    #[error("inference engine is not loaded")]
    NotLoaded,

    /// Engine returned an error status or OOM.
    #[error("infer engine error ({status}): {message}")]
    Engine { status: u16, message: String },
}
