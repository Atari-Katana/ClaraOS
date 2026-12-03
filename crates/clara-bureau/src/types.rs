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

/// Typed handoff contract between Bureau roles enforcing bounded execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffContract {
    pub from_role: BureauRole,
    pub to_role: BureauRole,
    pub turn_index: u32,
    pub max_turns: u32,
    pub goal_summary: String,
    pub required_capabilities: Vec<ToolCapability>,
}

/// Persisted Bureau checkpoint row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BureauCheckpoint {
    pub task_id: RecordId,
    pub step: u32,
    pub payload_json: String,
    pub updated_at: DateTime<Utc>,
}

/// Typed stage payload stored in `bureau_checkpoints.payload_json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum BureauCheckpointStage {
    Executing {
        #[serde(default)]
        tool_context: String,
    },
    Verifying {
        #[serde(default)]
        tool_context: String,
        draft: AgentResult,
    },
}

/// Summary returned by checkpoint-aware Bureau crash recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BureauRecoverySummary {
    pub requeued: usize,
    pub failed_max_retries: usize,
    pub failed_expired: usize,
    pub checkpoints_available: usize,
}

/// Bounded multi-agent state machine guard enforcing turn budgets and cycle detection.
#[derive(Debug, Clone)]
pub struct TransitionGuard {
    max_turns: u32,
    current_turn: u32,
    visited: Vec<(BureauRole, u64)>,
}

impl TransitionGuard {
    /// Create a new guard with an explicit `max_turns` budget.
    #[must_use]
    pub fn new(max_turns: u32) -> Self {
        Self {
            max_turns: max_turns.max(1),
            current_turn: 0,
            visited: Vec::new(),
        }
    }

    /// Number of transitions completed so far.
    #[must_use]
    pub const fn current_turn(&self) -> u32 {
        self.current_turn
    }

    /// Validate and record a role handoff, rejecting turn-budget overruns and cycles.
    pub fn try_transition(
        &mut self,
        contract: &HandoffContract,
    ) -> std::result::Result<(), String> {
        let effective_max = self.max_turns.min(contract.max_turns.max(1));
        if self.current_turn >= effective_max || contract.turn_index >= effective_max {
            return Err(format!(
                "turn budget exceeded: turn {} >= max_turns {}",
                self.current_turn.max(contract.turn_index),
                effective_max
            ));
        }
        if contract.turn_index != self.current_turn {
            return Err(format!(
                "out-of-order turn_index {} (expected {})",
                contract.turn_index, self.current_turn
            ));
        }

        let goal_hash = fnv1a_64(contract.goal_summary.trim().as_bytes());
        if contract.from_role == contract.to_role {
            return Err(format!(
                "self-loop detected for role {}",
                contract.to_role.as_str()
            ));
        }

        if self
            .visited
            .iter()
            .any(|&(role, hash)| role == contract.to_role && hash == goal_hash)
        {
            return Err(format!(
                "cycle detected transitioning from {} to {}",
                contract.from_role.as_str(),
                contract.to_role.as_str()
            ));
        }

        self.visited.push((contract.to_role, goal_hash));
        self.current_turn = self.current_turn.saturating_add(1);
        Ok(())
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_guard_enforces_turn_budget_and_cycle_detection() {
        let mut guard = TransitionGuard::new(3);
        let first = HandoffContract {
            from_role: BureauRole::Researcher,
            to_role: BureauRole::Engineer,
            turn_index: 0,
            max_turns: 3,
            goal_summary: "implement feature".to_string(),
            required_capabilities: vec![ToolCapability::ReadMemory],
        };
        assert!(guard.try_transition(&first).is_ok());

        let cycle = HandoffContract {
            from_role: BureauRole::Engineer,
            to_role: BureauRole::Engineer,
            turn_index: 1,
            max_turns: 3,
            goal_summary: "implement feature".to_string(),
            required_capabilities: vec![],
        };
        assert!(guard.try_transition(&cycle).is_err());

        let second = HandoffContract {
            from_role: BureauRole::Engineer,
            to_role: BureauRole::Verifier,
            turn_index: 1,
            max_turns: 3,
            goal_summary: "verify feature".to_string(),
            required_capabilities: vec![],
        };
        assert!(guard.try_transition(&second).is_ok());
        assert_eq!(guard.current_turn(), 2);
    }
}
