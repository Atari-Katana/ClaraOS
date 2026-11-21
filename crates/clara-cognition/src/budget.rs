//! Cognitive budget and runaway-loop protection.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

/// Configuration for bounded autonomous cognition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CognitiveBudget {
    /// Maximum reasoning cycles permitted per rolling 1-hour window.
    pub max_cycles_per_hour: usize,
    /// Maximum total tokens permitted per rolling 1-hour window.
    pub max_tokens_per_hour: usize,
    /// Minimum seconds between autonomous followup schedules.
    pub min_followup_delay_secs: i64,
    /// Maximum consecutive `StayIdle` / no-op decisions before enforcing backoff.
    pub max_consecutive_noops: usize,
}

impl Default for CognitiveBudget {
    fn default() -> Self {
        Self {
            max_cycles_per_hour: 30,
            max_tokens_per_hour: 32_768,
            min_followup_delay_secs: 60,
            max_consecutive_noops: 3,
        }
    }
}

/// Sliding-window tracker enforcing cognitive budgets and loop restraint.
#[derive(Debug, Clone)]
pub struct BudgetTracker {
    budget: CognitiveBudget,
    window_start: DateTime<Utc>,
    cycles_in_window: usize,
    tokens_in_window: usize,
    consecutive_noops: usize,
}

impl BudgetTracker {
    /// Create a new budget tracker starting at `now`.
    #[must_use]
    pub fn new(budget: CognitiveBudget, now: DateTime<Utc>) -> Self {
        Self {
            budget,
            window_start: now,
            cycles_in_window: 0,
            tokens_in_window: 0,
            consecutive_noops: 0,
        }
    }

    fn roll_window(&mut self, now: DateTime<Utc>) {
        if now - self.window_start >= Duration::hours(1) {
            self.window_start = now;
            self.cycles_in_window = 0;
            self.tokens_in_window = 0;
        }
    }

    /// Check whether a reasoning cycle is permitted at `now`.
    pub fn can_reason(&mut self, now: DateTime<Utc>) -> bool {
        self.roll_window(now);
        self.cycles_in_window < self.budget.max_cycles_per_hour
            && self.tokens_in_window < self.budget.max_tokens_per_hour
    }

    /// Record a completed cycle's token usage and whether it produced useful output.
    pub fn record_cycle(&mut self, now: DateTime<Utc>, tokens_used: usize, useful: bool) {
        self.roll_window(now);
        self.cycles_in_window += 1;
        self.tokens_in_window += tokens_used;
        if useful {
            self.consecutive_noops = 0;
        } else {
            self.consecutive_noops += 1;
        }
    }

    /// Whether consecutive no-op limit has been reached (triggers idle restraint).
    #[must_use]
    pub const fn in_noop_backoff(&self) -> bool {
        self.consecutive_noops >= self.budget.max_consecutive_noops
    }

    /// Reset no-op backoff when external work or a new signal arrives.
    pub fn reset_noop_backoff(&mut self) {
        self.consecutive_noops = 0;
    }

    /// Configured budget limits.
    #[must_use]
    pub const fn limits(&self) -> CognitiveBudget {
        self.budget
    }

    /// Cycles and tokens consumed in the current window.
    #[must_use]
    pub const fn window_usage(&self) -> (usize, usize) {
        (self.cycles_in_window, self.tokens_in_window)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_hourly_cycle_and_token_caps() {
        let start = Utc::now();
        let mut tracker = BudgetTracker::new(
            CognitiveBudget {
                max_cycles_per_hour: 2,
                max_tokens_per_hour: 100,
                min_followup_delay_secs: 60,
                max_consecutive_noops: 2,
            },
            start,
        );

        assert!(tracker.can_reason(start));
        tracker.record_cycle(start, 40, true);
        assert!(tracker.can_reason(start));
        tracker.record_cycle(start, 40, true);
        // Cycle cap reached (2/2)
        assert!(!tracker.can_reason(start));

        // After 1 hour, window resets
        let later = start + Duration::hours(1);
        assert!(tracker.can_reason(later));
    }
}
