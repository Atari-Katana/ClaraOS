//! Persistent Cognitive Supervisor crate (`clara-supervisor`).
//!
//! Operates continuously and recovers cleanly without a loaded LLM.

pub mod error;
pub mod quota;
pub mod state;
pub mod store;
pub mod supervisor;

pub use error::{Result, SupervisorError};
pub use quota::{
    InferencePermit, QuotaTracker, ResourceQuota, WorkPermit, DEFAULT_EVENT_WINDOW_SECS,
};
pub use state::LifecycleState;
pub use store::{
    Checkpoint, EnqueueOutcome, EventPriority, EventStatus, RecoverySummary, ScheduledTrigger,
    SupervisorEvent, SupervisorStore,
};
pub use supervisor::Supervisor;
