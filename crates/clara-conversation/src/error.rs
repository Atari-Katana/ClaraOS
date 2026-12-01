//! Error types for `clara-conversation`.

use thiserror::Error;

/// Result alias for `clara-conversation`.
pub type Result<T> = std::result::Result<T, ConversationError>;

/// Errors produced by conversation and interruption handling.
#[derive(Debug, Error)]
pub enum ConversationError {
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    #[error(transparent)]
    Codec(#[from] clara_core::CodecError),

    #[error(transparent)]
    Governor(#[from] clara_governor::GovernorError),

    #[error(transparent)]
    Supervisor(#[from] clara_supervisor::SupervisorError),

    #[error(transparent)]
    Memory(#[from] clara_memory::MemoryError),

    #[error(transparent)]
    Inference(#[from] clara_inference::InferenceError),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("record not found: {0}")]
    NotFound(String),

    #[error("conversation turn cancelled")]
    Cancelled,
}
