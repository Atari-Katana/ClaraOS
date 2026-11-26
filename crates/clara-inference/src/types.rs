//! Backend-neutral inference request, response, telemetry, and priority types.

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::error::Result;

/// Priority levels for shared inference scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InferencePriority {
    Background = 10,
    Normal = 50,
    High = 80,
    UserInterrupt = 100,
}

/// A single chat message in a generation request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Exact prompt count and configured context capacity reported by Dreadnought.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatTokenCount {
    pub prompt_tokens: usize,
    pub max_context_tokens: usize,
}

impl ChatMessage {
    /// Construct a user message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    /// Construct a system message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    /// Construct an assistant message.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// Backend-neutral generation request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub stop_token_ids: Vec<u32>,
    pub priority: InferencePriority,
    pub timeout: Duration,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            model: "default".to_string(),
            messages: Vec::new(),
            max_tokens: 128,
            temperature: 0.0,
            stop_token_ids: Vec::new(),
            priority: InferencePriority::Normal,
            timeout: Duration::from_secs(60),
        }
    }
}

/// Single streamed token delta.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenDelta {
    pub text: String,
    pub finish_reason: Option<String>,
}

/// Token accounting for a completed request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// Completed generation output with measured latency/throughput metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub content: String,
    pub finish_reason: Option<String>,
    pub usage: TokenUsage,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_tps: f64,
}

/// Health snapshot reported by Dreadnought `/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineHealth {
    pub status: String,
    pub engine: String,
    pub target_model: Option<String>,
    pub draft_model: Option<String>,
    pub speculation_status: Option<String>,
}

/// Telemetry snapshot reported by Dreadnought `/v1/dreadnought/telemetry`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineTelemetry {
    pub in_flight_requests: usize,
    pub kv_free_pages: usize,
    pub kv_utilization_ratio: f64,
    pub radix_cached_pages: usize,
    pub radix_hit_rate: f64,
    pub speculative_mean_tokens_per_step: f64,
}

/// Host RAM and GPU VRAM telemetry snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MemoryTelemetry {
    pub process_rss_kib: Option<u64>,
    pub gpu_vram_used_mib: Option<u64>,
    pub gpu_vram_total_mib: Option<u64>,
}

/// Backend-neutral asynchronous inference engine interface.
pub trait InferenceBackend: Send + Sync {
    /// Execute a non-streaming completion with cancellation and timeout.
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>>;
}
