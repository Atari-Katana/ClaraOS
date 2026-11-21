//! Durable lifecycle state machine for the Persistent Cognitive Supervisor.

use std::fmt;

use serde::{Deserialize, Serialize};

/// All valid lifecycle states per Section 4.2 of the Clara OS Master Plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleState {
    Initializing,
    Idle,
    Evaluating,
    Reasoning,
    Executing,
    AwaitingResources,
    Suspended,
    Recovering,
    ShuttingDown,
}

impl LifecycleState {
    /// Parse from durable storage string.
    #[must_use]
    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "initializing" => Some(Self::Initializing),
            "idle" => Some(Self::Idle),
            "evaluating" => Some(Self::Evaluating),
            "reasoning" => Some(Self::Reasoning),
            "executing" => Some(Self::Executing),
            "awaiting_resources" => Some(Self::AwaitingResources),
            "suspended" => Some(Self::Suspended),
            "recovering" => Some(Self::Recovering),
            "shutting_down" => Some(Self::ShuttingDown),
            _ => None,
        }
    }

    /// Canonical database string representation.
    #[must_use]
    pub const fn as_db_str(self) -> &'static str {
        match self {
            Self::Initializing => "initializing",
            Self::Idle => "idle",
            Self::Evaluating => "evaluating",
            Self::Reasoning => "reasoning",
            Self::Executing => "executing",
            Self::AwaitingResources => "awaiting_resources",
            Self::Suspended => "suspended",
            Self::Recovering => "recovering",
            Self::ShuttingDown => "shutting_down",
        }
    }

    /// Check whether transitioning from `self` to `next` is valid.
    #[must_use]
    pub const fn can_transition_to(self, next: Self) -> bool {
        if matches!(next, Self::ShuttingDown | Self::Suspended) {
            // Emergency stop / suspension or shutdown can be entered from any active state.
            return !matches!(self, Self::ShuttingDown);
        }
        match self {
            Self::Initializing => matches!(next, Self::Idle | Self::Recovering),
            Self::Recovering => matches!(next, Self::Idle | Self::Evaluating),
            Self::Idle => matches!(next, Self::Evaluating | Self::AwaitingResources),
            Self::Evaluating => matches!(
                next,
                Self::Idle | Self::Reasoning | Self::Executing | Self::AwaitingResources
            ),
            Self::Reasoning => matches!(
                next,
                Self::Idle | Self::Evaluating | Self::Executing | Self::AwaitingResources
            ),
            Self::Executing => matches!(
                next,
                Self::Idle | Self::Evaluating | Self::Reasoning | Self::AwaitingResources
            ),
            Self::AwaitingResources => matches!(next, Self::Idle | Self::Evaluating),
            Self::Suspended => matches!(next, Self::Idle | Self::Recovering),
            Self::ShuttingDown => false,
        }
    }
}

impl fmt::Display for LifecycleState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_db_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_and_invalid_transitions() {
        assert!(LifecycleState::Initializing.can_transition_to(LifecycleState::Recovering));
        assert!(LifecycleState::Recovering.can_transition_to(LifecycleState::Idle));
        assert!(LifecycleState::Idle.can_transition_to(LifecycleState::Evaluating));
        assert!(LifecycleState::Evaluating.can_transition_to(LifecycleState::Executing));
        assert!(LifecycleState::Executing.can_transition_to(LifecycleState::Suspended));
        assert!(LifecycleState::Suspended.can_transition_to(LifecycleState::Idle));
        assert!(!LifecycleState::ShuttingDown.can_transition_to(LifecycleState::Idle));
        assert!(!LifecycleState::Idle.can_transition_to(LifecycleState::Initializing));
    }
}
