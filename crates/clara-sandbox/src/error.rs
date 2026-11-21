//! Error types for `clara-sandbox`.

use thiserror::Error;

/// Result alias for `clara-sandbox`.
pub type Result<T> = std::result::Result<T, SandboxError>;

/// Errors produced by the capability-based sandbox.
#[derive(Debug, Error)]
pub enum SandboxError {
    /// Core error.
    #[error(transparent)]
    Core(#[from] clara_core::ClaraError),

    /// Action denied by default-deny capability policy.
    #[error("sandbox policy denied: {0}")]
    PolicyDenied(String),

    /// Filesystem path attempted to escape the isolated workspace.
    #[error("filesystem escape blocked: {0}")]
    PathEscape(String),

    /// Process exceeded its wall-clock time quota.
    #[error("sandbox process timed out after {0}ms")]
    Timeout(u64),

    /// Process cancelled by emergency stop or caller.
    #[error("sandbox execution cancelled")]
    Cancelled,

    /// Subprocess or `bwrap` execution failure.
    #[error("sandbox execution error: {0}")]
    Execution(String),
}
