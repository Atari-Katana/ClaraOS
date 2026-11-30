//! Clara OS Inference Runtime (`clara-inference`).
//!
//! Integrates **`llama.cpp` (`llama-server`)** as the primary generative
//! inference engine, while retaining `mini-vLLM` and legacy Dreadnought adapters.

pub mod dreadnought;
pub mod error;
pub mod llamacpp;
pub mod minivllm;
pub mod scheduler;
pub mod types;
pub mod vram;

pub use dreadnought::{DreadnoughtBackend, DreadnoughtConfig};
pub use error::{InferenceError, Result};
pub use llamacpp::{resolve_llama_server_bin, LlamaCppBackend, LlamaCppConfig};
pub use minivllm::{MiniVllmBackend, MiniVllmConfig};
pub use scheduler::InferenceScheduler;
pub use types::{
    ChatMessage, ChatTokenCount, ContextWindowInfo, EngineHealth, EngineTelemetry, GenerateRequest,
    GenerateResponse, InferenceBackend, InferencePriority, MemoryTelemetry, TokenCountMethod,
    TokenDelta, TokenUsage,
};
pub use vram::{EvictionAction, ModelCategory, VramBudgetTracker, VramDecision, VramEvictionHandler};
