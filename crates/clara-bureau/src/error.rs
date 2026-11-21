//! Error types for `clara-bureau`.

use thiserror::Error;

use crate::types::AgentLifecycle;

/// Result alias for `clara-bureau`.
pub type Result<T> = std::result::Result<T, BureauError>;

/// Errors produced by the Bureau runtime and policy engine.
#[derive(Debug, Error)]
pub enum BureauError {
    /// Core error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// Memory error.
    #[error(transparent)]
    Memory(#[from] clara_memory::MemoryError),

    /// Inference error.
    #[error(transparent)]
    Inference(#[from] clara_inference::InferenceError),

    /// `SQLite` persistence error.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Policy violation or privilege escalation attempt.
    #[error("bureau policy violation: {0}")]
    PolicyViolation(String),

    /// Invalid agent lifecycle transition.
    #[error("invalid agent lifecycle transition from {from} to {to}")]
    InvalidTransition {
        from: AgentLifecycle,
        to: AgentLifecycle,
    },

    /// Agent task cancelled or deadline exceeded.
    #[error("bureau task cancelled")]
    Cancelled,

    /// Task not found.
    #[error("bureau task not found: {0}")]
    NotFound(String),
}
