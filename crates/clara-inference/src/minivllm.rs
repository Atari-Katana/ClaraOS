//! Primary mini-vLLM inference engine adapter (`Wenyueh/MinivLLM`).
//!
//! Manages the local `clara_minivllm` Python HTTP/SSE service process,
//! health/telemetry queries, exact chat-template token counting, real SSE
//! token streaming, cancellation, timeouts, and GPU VRAM cleanup on unload.

use std::future::Future;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, watch, Mutex};
use tracing::{info, warn};

use crate::error::{InferenceError, Result};
use crate::types::{
    build_non_stream_response, compute_end_to_end_tps, compute_engine_decode_tps, ChatMessage,
    ChatTokenCount, EngineHealth, EngineTelemetry, GenerateRequest, GenerateResponse,
    InferenceBackend, MemoryTelemetry, TokenCountMethod, TokenDelta, TokenUsage,
};

/// Configuration for launching or connecting to the mini-vLLM service.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniVllmConfig {
    /// Path to the Python interpreter inside the mini-vLLM virtualenv.
    pub python_bin: PathBuf,
    /// Path to the `services/minivllm` directory.
    pub service_dir: PathBuf,
    /// HTTP bind address (e.g. `"127.0.0.1:18089"`).
    pub bind_addr: String,
    /// Isolated state directory for logs/runtime artifacts.
    pub data_dir: PathBuf,
    /// Hugging Face model ID or local model directory.
    pub model: Option<String>,
    /// Maximum context length enforced by mini-vLLM.
    pub max_ctx: usize,
    /// GPU memory utilization fraction (`0.1..=0.95`).
    pub gpu_memory_utilization: f32,
    /// Whether to enforce eager execution (disable CUDA graph capture).
    pub enforce_eager: bool,
    /// Maximum time to wait for `/health` on startup.
    pub startup_timeout: Duration,
}

impl MiniVllmConfig {
    /// Build an isolated configuration using `state_root` and an available localhost port.
    pub fn isolated(state_root: &Path, model: Option<String>, max_ctx: usize) -> Result<Self> {
        let port = pick_free_port()?;
        let service_dir = resolve_service_dir();
        let python_bin = resolve_python_bin(&service_dir);

        Ok(Self {
            python_bin,
            service_dir,
            bind_addr: format!("127.0.0.1:{port}"),
            data_dir: state_root.join("minivllm-state"),
            model,
            max_ctx,
            gpu_memory_utilization: 0.75,
            enforce_eager: true,
            startup_timeout: Duration::from_secs(180),
        })
    }
}

fn resolve_service_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MINIVLLM_SERVICE_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    let manifest_rel = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../services/minivllm");
    if manifest_rel.exists() {
        return manifest_rel;
    }
    PathBuf::from("services/minivllm")
}

fn resolve_python_bin(service_dir: &Path) -> PathBuf {
    if let Ok(py) = std::env::var("MINIVLLM_PYTHON") {
        if !py.trim().is_empty() {
            return PathBuf::from(py);
        }
    }
    let venv_py = service_dir.join(".venv/bin/python");
    if venv_py.exists() {
        return venv_py;
    }
    PathBuf::from("python3")
}

fn pick_free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| InferenceError::Process(format!("failed to bind ephemeral port: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| InferenceError::Process(format!("failed to read local_addr: {e}")))?
        .port();
    Ok(port)
}

#[derive(Serialize)]
struct OpenAiRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    max_tokens: usize,
    temperature: f32,
    #[serde(skip_serializing_if = "<[u32]>::is_empty")]
    stop_token_ids: &'a [u32],
    stream: bool,
}

#[derive(Deserialize)]
struct OpenAiResponse {
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsage>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessage,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize, Default)]
struct CompletionTokensDetails {
    #[serde(default)]
    reasoning_tokens: Option<u64>,
}

#[derive(Deserialize)]
#[allow(clippy::struct_field_names)]
struct OpenAiUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    #[serde(default)]
    reasoning_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens_details: Option<CompletionTokensDetails>,
}

impl OpenAiUsage {
    fn extracted_reasoning_tokens(&self) -> Option<u64> {
        self.reasoning_tokens.or_else(|| {
            self.completion_tokens_details
                .as_ref()
                .and_then(|d| d.reasoning_tokens)
        })
    }
}

#[derive(Deserialize)]
struct OpenAiStreamChunk {
    #[serde(default)]
    choices: Vec<OpenAiStreamChoice>,
    #[serde(default)]
    completion_tokens: usize,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Deserialize)]
struct OpenAiStreamChoice {
    delta: OpenAiDelta,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiDelta {
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
}

/// Primary mini-vLLM inference backend.
pub struct MiniVllmBackend {
    config: Mutex<MiniVllmConfig>,
    child: Mutex<Option<Child>>,
    http: reqwest::Client,
    base_url: Mutex<String>,
    external: bool,
}

const MAX_STREAM_BUF_BYTES: usize = 1024 * 1024;
const MAX_STREAM_TEXT_BYTES: usize = 4 * 1024 * 1024;

fn check_stream_limit(len: usize, limit: usize) -> Result<()> {
    if len > limit {
        return Err(InferenceError::Engine {
            status: 500,
            message: "stream buffer limit exceeded".into(),
        });
    }
    Ok(())
}

fn drain_sse_lines<F>(
    buf: &mut Vec<u8>,
    started: Instant,
    state: &mut StreamState,
    on_delta: &mut F,
) -> Result<bool>
where
    F: FnMut(&TokenDelta),
{
    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
        let line = String::from_utf8_lossy(&buf[..pos]).trim().to_string();
        buf.drain(..=pos);
        let done = process_sse_line(&line, started, state, on_delta);
        check_stream_limit(state.full_text.len(), MAX_STREAM_TEXT_BYTES)?;
        if done {
            return Ok(true);
        }
    }
    Ok(false)
}

fn build_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

impl MiniVllmBackend {
    /// Create a backend handle without starting the engine yet.
    #[must_use]
    pub fn new(config: MiniVllmConfig) -> Self {
        let base_url = format!("http://{}", config.bind_addr);
        Self {
            config: Mutex::new(config),
            child: Mutex::new(None),
            http: build_http_client(),
            base_url: Mutex::new(base_url),
            external: false,
        }
    }

    /// Connect to an already-running mini-vLLM HTTP server (e.g. `http://127.0.0.1:8080`).
    #[must_use]
    pub fn connect_existing(base_url: impl Into<String>, max_ctx: usize) -> Self {
        let url = base_url.into();
        let service_dir = resolve_service_dir();
        let cfg = MiniVllmConfig {
            python_bin: resolve_python_bin(&service_dir),
            service_dir,
            bind_addr: url
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .to_string(),
            data_dir: PathBuf::from(".minivllm-state"),
            model: None,
            max_ctx,
            gpu_memory_utilization: 0.75,
            enforce_eager: true,
            startup_timeout: Duration::from_secs(30),
        };
        Self {
            config: Mutex::new(cfg),
            child: Mutex::new(None),
            http: build_http_client(),
            base_url: Mutex::new(url),
            external: true,
        }
    }

    /// Start the mini-vLLM service and wait until `/health` reports `"ok"`.
    /// Returns cold-load duration in milliseconds.
    pub async fn start(&self) -> Result<f64> {
        let cfg = self.config.lock().await.clone();
        std::fs::create_dir_all(&cfg.data_dir)
            .map_err(|e| InferenceError::Process(format!("create data_dir failed: {e}")))?;

        let mut cmd = Command::new(&cfg.python_bin);
        cmd.arg("-m")
            .arg("clara_minivllm.server")
            .current_dir(&cfg.service_dir)
            .env("MINIVLLM_BIND", &cfg.bind_addr)
            .env("MINIVLLM_MAX_CTX", cfg.max_ctx.to_string())
            .env(
                "MINIVLLM_GPU_MEM_UTIL",
                cfg.gpu_memory_utilization.to_string(),
            )
            .env(
                "MINIVLLM_ENFORCE_EAGER",
                if cfg.enforce_eager { "1" } else { "0" },
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        if let Some(ref model) = cfg.model {
            cmd.env("MINIVLLM_MODEL", model);
        }

        let started = Instant::now();
        let child = cmd
            .spawn()
            .map_err(|e| InferenceError::Process(format!("failed to spawn mini-vllm: {e}")))?;

        *self.child.lock().await = Some(child);
        *self.base_url.lock().await = format!("http://{}", cfg.bind_addr);

        let health_url = format!("http://{}/health", cfg.bind_addr);
        let deadline = Instant::now() + cfg.startup_timeout;

        loop {
            if Instant::now() >= deadline {
                let _ = self.unload().await;
                return Err(InferenceError::HealthTimeout(
                    u64::try_from(cfg.startup_timeout.as_millis()).unwrap_or(u64::MAX),
                ));
            }
            if let Ok(Ok(resp)) =
                tokio::time::timeout(Duration::from_secs(2), self.http.get(&health_url).send())
                    .await
            {
                if resp.status().is_success() {
                    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
                    info!(load_ms = format_args!("{load_ms:.1}"), "mini-vllm ready");
                    return Ok(load_ms);
                }
            }
            {
                let mut guard = self.child.lock().await;
                if let Some(ref mut ch) = *guard {
                    if let Ok(Some(status)) = ch.try_wait() {
                        *guard = None;
                        return Err(InferenceError::Process(format!(
                            "mini-vllm exited prematurely with {status}"
                        )));
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Unload mini-vLLM cleanly so GPU VRAM and host RAM are reclaimed.
    pub async fn unload(&self) -> Result<()> {
        let mut guard = self.child.lock().await;
        if let Some(mut child) = guard.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            info!("mini-vllm unloaded and process reaped");
        }
        Ok(())
    }

    /// Ask the running engine to tokenize the exact chat template used for generation.
    pub async fn count_chat_tokens(
        &self,
        messages: &[ChatMessage],
        timeout: Duration,
    ) -> Result<ChatTokenCount> {
        let deadline = tokio::time::Instant::now() + timeout;
        let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        let base = self.base_url.lock().await.clone();
        let request = self
            .http
            .post(format!("{base}/v1/minivllm/count-chat-tokens"))
            .json(&serde_json::json!({ "messages": messages }))
            .send();
        let response = tokio::time::timeout_at(deadline, request)
            .await
            .map_err(|_| InferenceError::Timeout(timeout_ms))??;
        let status = response.status();
        if !status.is_success() {
            let message = tokio::time::timeout_at(deadline, response.text())
                .await
                .map_err(|_| InferenceError::Timeout(timeout_ms))?
                .unwrap_or_default();
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message,
            });
        }
        tokio::time::timeout_at(deadline, response.json::<ChatTokenCount>())
            .await
            .map_err(|_| InferenceError::Timeout(timeout_ms))?
            .map_err(InferenceError::from)
    }

    /// Query `/health` from the running mini-vLLM instance.
    pub async fn health(&self) -> Result<EngineHealth> {
        if !self.external && self.child.lock().await.is_none() {
            return Err(InferenceError::NotLoaded);
        }
        let base = self.base_url.lock().await.clone();
        let url = format!("{base}/health");
        tokio::time::timeout(Duration::from_secs(5), async {
            let resp = self.http.get(&url).send().await?;
            let status = resp.status();
            if !status.is_success() {
                return Err(InferenceError::Engine {
                    status: status.as_u16(),
                    message: resp.text().await.unwrap_or_default(),
                });
            }
            Ok(resp.json::<EngineHealth>().await?)
        })
        .await
        .map_err(|_| InferenceError::Timeout(5_000))?
    }

    /// Check whether the managed Python worker is still alive, respawning it
    /// automatically if it exited unexpectedly. Returns `true` if a respawn occurred.
    pub async fn ensure_worker_alive(&self) -> Result<bool> {
        if self.external {
            return Ok(false);
        }
        let exited = {
            let mut guard = self.child.lock().await;
            if let Some(ref mut child) = *guard {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        warn!(%status, "mini-vLLM worker exited unexpectedly; respawning");
                        *guard = None;
                        true
                    }
                    Ok(None) => false,
                    Err(e) => {
                        warn!(error = %e, "failed to poll mini-vLLM worker; respawning");
                        *guard = None;
                        true
                    }
                }
            } else {
                true
            }
        };
        if exited {
            let _ = self.start().await?;
        }
        Ok(exited)
    }

    /// Query `/v1/minivllm/telemetry`.
    pub async fn telemetry(&self) -> Result<EngineTelemetry> {
        if !self.external && self.child.lock().await.is_none() {
            return Err(InferenceError::NotLoaded);
        }
        let base = self.base_url.lock().await.clone();
        let url = format!("{base}/v1/minivllm/telemetry");
        tokio::time::timeout(Duration::from_secs(5), async {
            let resp = self.http.get(&url).send().await?;
            let status = resp.status();
            if !status.is_success() {
                return Err(InferenceError::Engine {
                    status: status.as_u16(),
                    message: resp.text().await.unwrap_or_default(),
                });
            }
            Ok(resp.json::<EngineTelemetry>().await?)
        })
        .await
        .map_err(|_| InferenceError::Timeout(5_000))?
    }

    /// Read child process RSS (from `/proc/<pid>/status`) and optional GPU VRAM
    /// (via `nvidia-smi` if available).
    pub async fn memory_telemetry(&self) -> MemoryTelemetry {
        let pid = {
            let guard = self.child.lock().await;
            guard.as_ref().and_then(Child::id)
        };
        let process_rss_kib = pid.and_then(read_proc_rss_kib);
        let (gpu_vram_used_mib, gpu_vram_total_mib) = query_nvidia_vram().await;
        MemoryTelemetry {
            process_rss_kib,
            gpu_vram_used_mib,
            gpu_vram_total_mib,
        }
    }

    /// Execute a non-streaming completion with cancellation and timeout.
    pub async fn generate(
        &self,
        req: &GenerateRequest,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<GenerateResponse> {
        let max_ctx = self.config.lock().await.max_ctx;
        if req.max_tokens > max_ctx {
            return Err(InferenceError::ContextLimitExceeded {
                requested: req.max_tokens,
                limit: max_ctx,
            });
        }
        if *cancel_rx.borrow() {
            return Err(InferenceError::Cancelled);
        }

        let base = self.base_url.lock().await.clone();
        let body = OpenAiRequest {
            model: &req.model,
            messages: &req.messages,
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            stop_token_ids: &req.stop_token_ids,
            stream: false,
        };

        let started = Instant::now();
        let mut cancel_closed = false;
        let timeout_sleep = tokio::time::sleep(req.timeout);
        tokio::pin!(timeout_sleep);
        let resp = crate::llamacpp::await_with_cancel_and_timeout(
            self.http
                .post(format!("{base}/v1/chat/completions"))
                .json(&body)
                .send(),
            &mut cancel_rx,
            &mut cancel_closed,
            timeout_sleep.as_mut(),
            req.timeout,
        )
        .await??;

        let status = resp.status();
        if !status.is_success() {
            let message = crate::llamacpp::await_with_cancel_and_timeout(
                resp.text(),
                &mut cancel_rx,
                &mut cancel_closed,
                timeout_sleep.as_mut(),
                req.timeout,
            )
            .await?
            .unwrap_or_default();
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message,
            });
        }

        let parsed: OpenAiResponse = crate::llamacpp::await_with_cancel_and_timeout(
            resp.json::<OpenAiResponse>(),
            &mut cancel_rx,
            &mut cancel_closed,
            timeout_sleep.as_mut(),
            req.timeout,
        )
        .await??;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let choice = parsed
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| InferenceError::Engine {
                status: 500,
                message: "empty choices array".to_string(),
            })?;
        let reasoning_tokens = parsed
            .usage
            .as_ref()
            .and_then(OpenAiUsage::extracted_reasoning_tokens)
            .unwrap_or(0);
        let usage = parsed.usage.map_or(TokenUsage::default(), |u| TokenUsage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        });
        Ok(build_non_stream_response(
            choice.message.content.unwrap_or_default(),
            choice.finish_reason,
            usage,
            reasoning_tokens,
            total_ms,
        ))
    }

    /// Execute a streaming SSE completion, invoking `on_delta` for each token chunk.
    pub async fn generate_stream<F>(
        &self,
        req: &GenerateRequest,
        mut cancel_rx: watch::Receiver<bool>,
        mut on_delta: F,
    ) -> Result<GenerateResponse>
    where
        F: FnMut(&TokenDelta),
    {
        let max_ctx = self.config.lock().await.max_ctx;
        if req.max_tokens > max_ctx {
            return Err(InferenceError::ContextLimitExceeded {
                requested: req.max_tokens,
                limit: max_ctx,
            });
        }
        if *cancel_rx.borrow() {
            return Err(InferenceError::Cancelled);
        }

        let base = self.base_url.lock().await.clone();
        let body = OpenAiRequest {
            model: &req.model,
            messages: &req.messages,
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            stop_token_ids: &req.stop_token_ids,
            stream: true,
        };

        let started = Instant::now();
        let mut cancel_closed = false;
        let timeout_sleep = tokio::time::sleep(req.timeout);
        tokio::pin!(timeout_sleep);
        let resp = crate::llamacpp::await_with_cancel_and_timeout(
            self.http
                .post(format!("{base}/v1/chat/completions"))
                .json(&body)
                .send(),
            &mut cancel_rx,
            &mut cancel_closed,
            timeout_sleep.as_mut(),
            req.timeout,
        )
        .await??;

        let status = resp.status();
        if !status.is_success() {
            let message = crate::llamacpp::await_with_cancel_and_timeout(
                resp.text(),
                &mut cancel_rx,
                &mut cancel_closed,
                timeout_sleep.as_mut(),
                req.timeout,
            )
            .await?
            .unwrap_or_default();
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message,
            });
        }

        let mut stream = resp.bytes_stream();
        let mut buf = Vec::new();
        let mut state = StreamState::default();
        'stream: loop {
            let next_bytes = crate::llamacpp::await_with_cancel_and_timeout(
                stream.next(),
                &mut cancel_rx,
                &mut cancel_closed,
                timeout_sleep.as_mut(),
                req.timeout,
            )
            .await
            .inspect_err(|e| {
                if matches!(e, InferenceError::Cancelled) {
                    warn!("streaming inference cancelled");
                }
            })?;

            let Some(chunk_res) = next_bytes else {
                if !buf.is_empty() {
                    let line = String::from_utf8_lossy(&buf).trim().to_string();
                    let _ = process_sse_line(&line, started, &mut state, &mut on_delta);
                    check_stream_limit(state.full_text.len(), MAX_STREAM_TEXT_BYTES)?;
                }
                break 'stream;
            };
            let bytes = chunk_res?;
            buf.extend_from_slice(&bytes);
            check_stream_limit(buf.len(), MAX_STREAM_BUF_BYTES)?;

            if drain_sse_lines(&mut buf, started, &mut state, &mut on_delta)? {
                break 'stream;
            }
        }

        Ok(build_stream_response(started, state))
    }
}

fn build_stream_response(started: Instant, state: StreamState) -> GenerateResponse {
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft = state.ttft_ms.unwrap_or(total_ms);
    let decode_ms = (total_ms - ttft).max(0.001);
    let decode_tps = if state.completion_tokens > 1 {
        f64::from(u32::try_from(state.completion_tokens - 1).unwrap_or(u32::MAX))
            / (decode_ms / 1000.0)
    } else if total_ms > 0.0 {
        f64::from(u32::try_from(state.completion_tokens).unwrap_or(u32::MAX)) / (total_ms / 1000.0)
    } else {
        0.0
    };
    let end_to_end_tps = compute_end_to_end_tps(state.completion_tokens, total_ms);
    let engine_decode_tps =
        compute_engine_decode_tps(state.completion_tokens, state.ttft_ms, total_ms);
    let token_count_method = if state.completion_tokens == 0 {
        TokenCountMethod::Unavailable
    } else if state.saw_backend_usage {
        TokenCountMethod::BackendUsage
    } else {
        TokenCountMethod::Estimated
    };

    GenerateResponse {
        content: state.full_text,
        finish_reason: state.finish_reason,
        usage: TokenUsage {
            prompt_tokens: state.prompt_tokens,
            completion_tokens: state.completion_tokens,
            total_tokens: state.prompt_tokens + state.completion_tokens,
        },
        ttft_ms: ttft,
        total_ms,
        decode_tps,
        backend_ttft_ms: state.ttft_ms,
        scheduler_queue_wait_ms: 0.0,
        end_to_end_tps,
        engine_decode_tps,
        reasoning_tokens: state.reasoning_tokens,
        token_count_method,
        cancellation_delay_ms: None,
    }
}

#[derive(Default)]
struct StreamState {
    ttft_ms: Option<f64>,
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: u64,
    saw_backend_usage: bool,
    saw_backend_reasoning_tokens: bool,
    content_chunks: usize,
    full_text: String,
    finish_reason: Option<String>,
}

fn process_sse_line<F>(
    line: &str,
    started: Instant,
    state: &mut StreamState,
    on_delta: &mut F,
) -> bool
where
    F: FnMut(&TokenDelta),
{
    let Some(data) = line.strip_prefix("data:") else {
        return false;
    };
    let data = data.trim();
    if data == "[DONE]" {
        return true;
    }
    if let Ok(parsed) = serde_json::from_str::<OpenAiStreamChunk>(data) {
        if let Some(usage) = parsed.usage {
            state.prompt_tokens = usage.prompt_tokens;
            if let Some(rt) = usage.extracted_reasoning_tokens() {
                state.reasoning_tokens = rt;
                state.saw_backend_reasoning_tokens = true;
            }
            if usage.completion_tokens > 0 {
                state.completion_tokens = usage.completion_tokens;
                state.saw_backend_usage = true;
            }
        } else if parsed.completion_tokens > 0 {
            state.completion_tokens = parsed.completion_tokens;
            state.saw_backend_usage = true;
        }
        if let Some(ch) = parsed.choices.into_iter().next() {
            if ch
                .delta
                .reasoning_content
                .as_deref()
                .is_some_and(|r| !r.is_empty())
                || ch.delta.reasoning.as_deref().is_some_and(|r| !r.is_empty())
            {
                if state.ttft_ms.is_none() {
                    state.ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                if !state.saw_backend_reasoning_tokens {
                    state.reasoning_tokens += 1;
                }
            }
            if let Some(txt) = ch.delta.content {
                if state.ttft_ms.is_none() && !txt.is_empty() {
                    state.ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                state.content_chunks += 1;
                if state.completion_tokens < state.content_chunks {
                    state.completion_tokens = state.content_chunks;
                }
                state.full_text.push_str(&txt);
                let delta = TokenDelta {
                    text: txt,
                    finish_reason: ch.finish_reason.clone(),
                };
                on_delta(&delta);
            }
            if ch.finish_reason.is_some() {
                state.finish_reason = ch.finish_reason;
            }
        }
    }
    false
}

fn read_proc_rss_kib(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let num = rest.split_whitespace().next()?;
            return num.parse::<u64>().ok();
        }
    }
    None
}

async fn query_nvidia_vram() -> (Option<u64>, Option<u64>) {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ])
    .kill_on_drop(true);
    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(3), cmd.output()).await else {
        return (None, None);
    };
    if !out.status.success() {
        return (None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(first_line) = text.lines().next() else {
        return (None, None);
    };
    let mut parts = first_line.split(',').map(|s| s.trim().parse::<u64>().ok());
    let used = parts.next().flatten();
    let total = parts.next().flatten();
    (used, total)
}

impl InferenceBackend for MiniVllmBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>> {
        Box::pin(self.generate(req, cancel_rx))
    }

    fn generate_stream<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
        on_delta: mpsc::Sender<String>,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>> {
        Box::pin(self.generate_stream(req, cancel_rx, move |delta| {
            let _ = on_delta.try_send(delta.text.clone());
        }))
    }

    fn kv_cache_metrics<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<EngineTelemetry>> + Send + 'a>> {
        Box::pin(self.telemetry())
    }

    fn context_window(&self) -> crate::types::ContextWindowInfo {
        let max_context_tokens = self
            .config
            .try_lock()
            .map(|cfg| cfg.max_ctx)
            .unwrap_or(4096);
        crate::types::ContextWindowInfo {
            max_context_tokens,
            reserved_output_tokens: 512.min(max_context_tokens / 4),
            supports_kv_cache_metrics: true,
        }
    }

    fn count_chat_tokens<'a>(
        &'a self,
        messages: &'a [ChatMessage],
    ) -> Pin<Box<dyn Future<Output = Result<ChatTokenCount>> + Send + 'a>> {
        Box::pin(self.count_chat_tokens(messages, Duration::from_secs(5)))
    }
}
