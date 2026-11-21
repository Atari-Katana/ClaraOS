//! Clara OS Inference Runtime (`clara-inference`).
//!
//! Integrates **Dreadnought** as the mandatory generative inference engine per
//! Amendment 003.

pub mod dreadnought;
pub mod error;
pub mod scheduler;
pub mod types;

pub use dreadnought::{DreadnoughtBackend, DreadnoughtConfig};
pub use error::{InferenceError, Result};
pub use scheduler::InferenceScheduler;
pub use types::{
    ChatMessage, EngineHealth, EngineTelemetry, GenerateRequest, GenerateResponse,
    InferencePriority, MemoryTelemetry, TokenDelta, TokenUsage,
};
