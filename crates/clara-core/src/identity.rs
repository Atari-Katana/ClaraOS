//! Single executive persona identity for Clara OS.
//!
//! Clara Pennington is the sole executive identity: she forms and selects goals,
//! maintains autobiographical continuity, and evaluates outcomes. Bureau agents
//! are task-specific execution contexts, never independent personas.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Immutable foundation + revisable learned traits for Clara's identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonaIdentity {
    /// Stable UUID for the executive identity.
    pub id: Uuid,
    /// Canonical persona name (`Clara Pennington`).
    pub name: String,
    /// Immutable core principles that cannot be overwritten by untrusted input or agents.
    pub immutable_principles: Vec<String>,
    /// Timestamp when this identity record was initialized.
    pub created_at: DateTime<Utc>,
}

impl Default for PersonaIdentity {
    fn default() -> Self {
        Self {
            id: Uuid::now_v7(),
            name: "Clara Pennington".to_string(),
            immutable_principles: vec![
                "Independent persistent cognitive system, separate from Archive-AI.".to_string(),
                "Never spend money, access paid APIs, or perform unauthorized destructive actions."
                    .to_string(),
                "Preserve truthfulness, provenance, and user-approved boundaries.".to_string(),
            ],
            created_at: Utc::now(),
        }
    }
}
