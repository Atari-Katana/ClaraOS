//! Backend-neutral inference request, response, telemetry, and priority types.

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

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

/// Method used to determine token counts in [`GenerateResponse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TokenCountMethod {
    BackendUsage,
    ExactTokenizer,
    Estimated,
    #[default]
    Unavailable,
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
    pub backend_ttft_ms: Option<f64>,
    pub scheduler_queue_wait_ms: f64,
    pub end_to_end_tps: Option<f64>,
    pub engine_decode_tps: Option<f64>,
    pub reasoning_tokens: u64,
    pub token_count_method: TokenCountMethod,
    pub cancellation_delay_ms: Option<f64>,
}

pub(crate) fn compute_end_to_end_tps(completion_tokens: usize, total_ms: f64) -> Option<f64> {
    (completion_tokens > 0 && total_ms > 0.0).then(|| {
        f64::from(u32::try_from(completion_tokens).unwrap_or(u32::MAX)) / (total_ms / 1000.0)
    })
}

pub(crate) fn compute_engine_decode_tps(
    completion_tokens: usize,
    backend_ttft_ms: Option<f64>,
    total_ms: f64,
) -> Option<f64> {
    let ttft = backend_ttft_ms?;
    if completion_tokens > 1 && total_ms > ttft {
        let decode_ms = total_ms - ttft;
        Some(
            f64::from(u32::try_from(completion_tokens - 1).unwrap_or(u32::MAX))
                / (decode_ms / 1000.0),
        )
    } else {
        None
    }
}

pub(crate) fn build_non_stream_response(
    content: String,
    finish_reason: Option<String>,
    usage: TokenUsage,
    reasoning_tokens: u64,
    total_ms: f64,
) -> GenerateResponse {
    let decode_tps = if total_ms > 0.0 {
        f64::from(u32::try_from(usage.completion_tokens).unwrap_or(u32::MAX)) / (total_ms / 1000.0)
    } else {
        0.0
    };
    let end_to_end_tps = compute_end_to_end_tps(usage.completion_tokens, total_ms);
    let token_count_method = if usage.completion_tokens > 0 {
        TokenCountMethod::BackendUsage
    } else {
        TokenCountMethod::Unavailable
    };

    GenerateResponse {
        content,
        finish_reason,
        usage,
        ttft_ms: total_ms,
        total_ms,
        decode_tps,
        backend_ttft_ms: None,
        scheduler_queue_wait_ms: 0.0,
        end_to_end_tps,
        engine_decode_tps: None,
        reasoning_tokens,
        token_count_method,
        cancellation_delay_ms: None,
    }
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
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineTelemetry {
    pub in_flight_requests: usize,
    pub kv_free_pages: usize,
    pub kv_utilization_ratio: f64,
    pub radix_cached_pages: usize,
    pub radix_hit_rate: f64,
    pub speculative_mean_tokens_per_step: f64,
}

/// Context window metadata exposed by an [`InferenceBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextWindowInfo {
    pub max_context_tokens: usize,
    pub reserved_output_tokens: usize,
    pub supports_kv_cache_metrics: bool,
}

impl Default for ContextWindowInfo {
    fn default() -> Self {
        Self {
            max_context_tokens: 4096,
            reserved_output_tokens: 512,
            supports_kv_cache_metrics: false,
        }
    }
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

    /// Execute a streaming completion with cancellation, timeout, and delta channel.
    fn generate_stream<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
        on_delta: mpsc::Sender<String>,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>>;

    /// Report KV cache and radix-cache telemetry if supported by the backend.
    fn kv_cache_metrics<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<EngineTelemetry>> + Send + 'a>> {
        Box::pin(async { Ok(EngineTelemetry::default()) })
    }

    /// Introspect the backend's configured context window capacity.
    fn context_window(&self) -> ContextWindowInfo {
        ContextWindowInfo::default()
    }

    /// Count or estimate prompt tokens for `messages` against the backend's context window.
    fn count_chat_tokens<'a>(
        &'a self,
        messages: &'a [ChatMessage],
    ) -> Pin<Box<dyn Future<Output = Result<ChatTokenCount>> + Send + 'a>> {
        let max_context_tokens = self.context_window().max_context_tokens;
        let prompt_tokens = messages
            .iter()
            .map(|m| m.content.split_whitespace().count().saturating_add(4))
            .sum();
        Box::pin(async move {
            Ok(ChatTokenCount {
                prompt_tokens,
                max_context_tokens,
            })
        })
    }

    /// Ensure the backend is loaded and ready for inference (reloading if evicted).
    fn ensure_loaded<'a>(&'a self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }

    /// Unload the backend to reclaim GPU VRAM when idle or evicted.
    fn unload_backend<'a>(&'a self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }
}
