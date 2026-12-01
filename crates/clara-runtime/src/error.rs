//! Structured error types for `clara-runtime`.

use thiserror::Error;

/// Unified error type for runtime lifecycle, locking, scheduling, and IPC.
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// Another runtime instance already owns the namespace lock.
    #[error("runtime namespace is already owned: {0}")]
    AlreadyOwned(String),

    /// Malformed or incompatible IPC protocol message.
    #[error("IPC protocol error: {0}")]
    Protocol(String),

    /// Invalid or oversized request rejected before dispatch.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Filesystem or socket I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Inference backend or scheduler failure.
    #[error("inference error: {0}")]
    Inference(#[from] clara_inference::InferenceError),

    /// Conversation or session store failure.
    #[error("conversation error: {0}")]
    Conversation(#[from] clara_conversation::ConversationError),

    /// Project manager failure.
    #[error("project error: {0}")]
    Projects(#[from] clara_projects::ProjectError),

    /// Curiosity engine failure.
    #[error("curiosity error: {0}")]
    Curiosity(#[from] clara_curiosity::CuriosityError),

    /// Autonomy governor failure.
    #[error("governor error: {0}")]
    Governor(#[from] clara_governor::GovernorError),

    /// Supervisor lifecycle failure.
    #[error("supervisor error: {0}")]
    Supervisor(#[from] clara_supervisor::SupervisorError),

    /// Memory engine failure.
    #[error("memory error: {0}")]
    Memory(#[from] clara_memory::MemoryError),

    /// Unified temporal orchestrator failure.
    #[error("temporal store error: {0}")]
    Temporal(#[from] clara_uto::UtoError),

    /// Observatory store failure.
    #[error("observatory error: {0}")]
    Observatory(#[from] clara_observatory::ObservatoryError),

    /// Emotion store persistence failure.
    #[error("emotion store error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Required subsystem or backend is unavailable.
    #[error("subsystem unavailable: {0}")]
    Unavailable(String),

    /// Operation timed out.
    #[error("operation timed out: {0}")]
    Timeout(String),

    /// Requested session, turn, project, or request was not found.
    #[error("not found: {0}")]
    NotFound(String),
}

/// Convenience result alias for `clara-runtime`.
pub type Result<T> = std::result::Result<T, RuntimeError>;
