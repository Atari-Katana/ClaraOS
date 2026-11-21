//! Error types for Clara OS core operations.

use thiserror::Error;

/// Unified result alias for `clara-core`.
pub type Result<T> = std::result::Result<T, ClaraError>;

/// Core error variants across configuration, identity, and temporal primitives.
#[derive(Debug, Error)]
pub enum ClaraError {
    /// Failed to resolve XDG or portable system directories.
    #[error("unable to resolve XDG base directories for application '{app_name}'")]
    DirectoryResolution { app_name: String },

    /// I/O error while reading or writing configuration/state files.
    #[error("I/O error at '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// Configuration file parsing or serialization failure.
    #[error("configuration parse error: {0}")]
    ConfigParse(#[from] toml::de::Error),

    /// Configuration serialization failure.
    #[error("configuration serialize error: {0}")]
    ConfigSerialize(#[from] toml::ser::Error),

    /// Invalid configuration value.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Optimistic concurrency revision mismatch on a temporal record.
    #[error("revision conflict on record {record_id}: expected {expected}, found {actual}")]
    RevisionConflict {
        record_id: String,
        expected: u64,
        actual: u64,
    },

    /// Actor attempted an operation not permitted by record ownership policy.
    #[error("permission denied: actor '{actor}' cannot {action} record {record_id} ({ownership})")]
    PermissionDenied {
        actor: String,
        action: String,
        record_id: String,
        ownership: String,
    },

    /// Temporal validation failure (e.g. end before start, empty title).
    #[error("temporal validation error: {0}")]
    Validation(String),
}
