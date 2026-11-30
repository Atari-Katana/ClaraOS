//! Error types for `clara-voice`.

use thiserror::Error;

/// Result alias for `clara-voice`.
pub type Result<T> = std::result::Result<T, VoiceError>;

/// Errors produced by the optional local voice pipeline.
#[derive(Debug, Error)]
pub enum VoiceError {
    #[error(transparent)]
    Conversation(#[from] clara_conversation::ConversationError),

    #[error("voice pipeline cancelled (barge-in or emergency stop)")]
    Cancelled,

    #[error("empty speech transcript")]
    EmptyTranscript,

    #[error("voice engine error: {0}")]
    Engine(String),
}
