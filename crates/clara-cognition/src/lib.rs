//! Continuous bounded cognition (`clara-cognition`, Stage 4).
//!
//! Connects `clara-supervisor`, `clara-memory`, and `clara-inference` (Dreadnought)
//! in bounded `Observe -> Evaluate -> Retrieve -> Reason -> Decide -> Persist -> Schedule` cycles.

pub mod budget;
pub mod cycle;
pub mod error;
pub mod reasoner;

pub use budget::{BudgetTracker, CognitiveBudget};
pub use cycle::{CognitiveLoop, CycleOutcome};
pub use error::{CognitionError, Result};
pub use reasoner::{
    parse_decision_or_insight, CognitiveDecision, CognitiveReasoner, DreadnoughtReasoner,
    ReasonOutput,
};
