//! Clara OS Inference Runtime (`clara-inference`).
//!
//! Integrates **`llama.cpp` (`llama-server`)** as the generative inference engine.

pub mod error;
pub mod llamacpp;
pub mod scheduler;
pub mod types;
pub mod vram;

pub use error::{InferenceError, Result};
pub use llamacpp::{resolve_llama_server_bin, LlamaCppBackend, LlamaCppConfig};
pub use scheduler::{InferenceQueueGate, InferenceScheduler, QueueSlotPermit};
pub use types::{
    ChatMessage, ChatTokenCount, ContextWindowInfo, EngineHealth, EngineTelemetry, GenerateRequest,
    GenerateResponse, InferenceBackend, InferencePriority, MemoryTelemetry, TokenCountMethod,
    TokenDelta, TokenUsage,
};
pub use vram::{
    EvictionAction, ModelCategory, VramAllocationSnapshot, VramBudgetSnapshot, VramBudgetTracker,
    VramDecision, VramEvictionHandler,
};
