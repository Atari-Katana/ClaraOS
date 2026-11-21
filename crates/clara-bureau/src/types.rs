//! Typed Bureau roles, capabilities, lifecycle states, and structured results.

use std::fmt;

use chrono::{DateTime, Utc};
use clara_core::temporal::RecordId;
use serde::{Deserialize, Serialize};

/// Authorized Bureau specialist roles (execution contexts, never independent personas).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BureauRole {
    Researcher,
    Engineer,
    Librarian,
    ComputerOperator,
    Critic,
    Verifier,
}

impl BureauRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Researcher => "researcher",
            Self::Engineer => "engineer",
            Self::Librarian => "librarian",
            Self::ComputerOperator => "computer_operator",
            Self::Critic => "critic",
            Self::Verifier => "verifier",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "researcher" => Some(Self::Researcher),
            "engineer" => Some(Self::Engineer),
            "librarian" => Some(Self::Librarian),
            "computer_operator" => Some(Self::ComputerOperator),
            "critic" => Some(Self::Critic),
            "verifier" => Some(Self::Verifier),
            _ => None,
        }
    }
}

/// Fine-grained capabilities grantable to a Bureau agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCapability {
    ReadMemory,
    SearchLocalDocs,
    ComputeDigest,
    RunSandboxReadOnly,
    ProposeSubtask,
    WriteArtifact,
}

/// Agent task lifecycle per Section 4.6 of the Master Plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentLifecycle {
    Created,
    Validated,
    Queued,
    Running,
    Verifying,
    Completed,
    Suspended,
    Cancelled,
    Failed,
    Recovering,
    AwaitingAuthorization,
}

impl AgentLifecycle {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Validated => "validated",
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Verifying => "verifying",
            Self::Completed => "completed",
            Self::Suspended => "suspended",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::Recovering => "recovering",
            Self::AwaitingAuthorization => "awaiting_authorization",
        }
    }

    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "created" => Some(Self::Created),
            "validated" => Some(Self::Validated),
            "queued" => Some(Self::Queued),
            "running" => Some(Self::Running),
            "verifying" => Some(Self::Verifying),
            "completed" => Some(Self::Completed),
            "suspended" => Some(Self::Suspended),
            "cancelled" => Some(Self::Cancelled),
            "failed" => Some(Self::Failed),
            "recovering" => Some(Self::Recovering),
            "awaiting_authorization" => Some(Self::AwaitingAuthorization),
            _ => None,
        }
    }

    /// Validate lifecycle state transitions.
    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        if matches!(next, Self::Cancelled | Self::Suspended | Self::Failed) {
            return !matches!(self, Self::Completed | Self::Cancelled | Self::Failed);
        }
        match self {
            Self::Created => matches!(next, Self::Validated | Self::AwaitingAuthorization),
            Self::Validated | Self::Recovering | Self::AwaitingAuthorization => {
                matches!(next, Self::Queued | Self::Validated)
            }
            Self::Queued => matches!(next, Self::Running | Self::Recovering),
            Self::Running => matches!(
                next,
                Self::Verifying | Self::Recovering | Self::AwaitingAuthorization
            ),
            Self::Verifying => matches!(next, Self::Completed | Self::Queued | Self::Recovering),
            Self::Suspended => matches!(next, Self::Recovering | Self::Queued),
            Self::Completed | Self::Cancelled | Self::Failed => false,
        }
    }
}

impl fmt::Display for AgentLifecycle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Specification for a delegated Bureau task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BureauTaskSpec {
    pub id: RecordId,
    pub role: BureauRole,
    pub goal: String,
    pub allowed_tools: Vec<ToolCapability>,
    pub max_tokens: usize,
    pub deadline: DateTime<Utc>,
    pub parent_task_id: Option<RecordId>,
    pub max_retries: u32,
}

/// Structured output produced by a Bureau agent and checked by Critic/Verifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentResult {
    pub task_id: RecordId,
    pub role: BureauRole,
    pub summary: String,
    pub findings: Vec<String>,
    pub suggested_subtasks: Vec<String>,
    pub tokens_used: usize,
    pub verified: bool,
    pub critic_notes: Option<String>,
}
