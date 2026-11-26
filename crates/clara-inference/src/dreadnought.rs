//! Mandatory Dreadnought inference engine adapter (Amendment 003).
//!
//! Manages an isolated Dreadnought process (no coupling to Archive-AI),
//! health/telemetry queries, real SSE token streaming, cancellation, timeouts,
//! token accounting, and GPU VRAM cleanup on unload/drop.

use std::future::Future;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};
use tokio::sync::{watch, Mutex};
use tracing::{info, warn};

use crate::error::{InferenceError, Result};
use crate::types::{
    ChatMessage, ChatTokenCount, EngineHealth, EngineTelemetry, GenerateRequest, GenerateResponse,
    InferenceBackend, MemoryTelemetry, TokenDelta, TokenUsage,
};

/// Configuration for launching or connecting to Dreadnought.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreadnoughtConfig {
    /// Path to the `dreadnought` binary (or `"dreadnought"` to resolve from `PATH`).
    pub binary_path: PathBuf,
    /// HTTP bind address (e.g. `"127.0.0.1:18089"`).
    pub bind_addr: String,
    /// Isolated Unix domain socket path for Dreadnought IPC.
    pub unix_socket: PathBuf,
    /// Isolated `DREADNOUGHT_DATA_DIR` for `redb` autotune/RSI lineage state.
    pub data_dir: PathBuf,
    /// Optional target GGUF/Safetensors model path.
    pub target_model: Option<PathBuf>,
    /// Optional draft model path for speculative decoding.
    pub draft_model: Option<PathBuf>,
    /// Enable speculative decoding when `draft_model` is set.
    pub spec_enabled: bool,
    /// Speculative draft depth (`1..=7`).
    pub spec_depth: usize,
    /// Maximum context length enforced by Dreadnought (`DREADNOUGHT_MAX_CTX`).
    pub max_ctx: usize,
    /// Maximum time to wait for `/health` on startup.
    pub startup_timeout: Duration,
}

impl DreadnoughtConfig {
    /// Build an isolated configuration using `state_root` and an available localhost port.
    pub fn isolated(
        state_root: &Path,
        target_model: Option<PathBuf>,
        max_ctx: usize,
    ) -> Result<Self> {
        let port = pick_free_port()?;
        let bin = std::env::var("DREADNOUGHT_BIN")
            .map_or_else(|_| PathBuf::from("dreadnought"), PathBuf::from);

        Ok(Self {
            binary_path: bin,
            bind_addr: format!("127.0.0.1:{port}"),
            unix_socket: state_root.join("dreadnought.sock"),
            data_dir: state_root.join("dreadnought-state"),
            target_model,
            draft_model: None,
            spec_enabled: false,
            spec_depth: 2,
            max_ctx,
            startup_timeout: Duration::from_secs(180),
        })
    }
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
    content: String,
}

#[derive(Deserialize)]
#[allow(clippy::struct_field_names)]
struct OpenAiUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Deserialize)]
struct OpenAiStreamChunk {
    choices: Vec<OpenAiStreamChoice>,
    #[serde(default)]
    completion_tokens: usize,
}

#[derive(Deserialize)]
struct OpenAiStreamChoice {
    delta: OpenAiDelta,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiDelta {
    content: Option<String>,
}

/// Native Rust Dreadnought inference backend.
pub struct DreadnoughtBackend {
    config: Mutex<DreadnoughtConfig>,
    child: Mutex<Option<Child>>,
    http: reqwest::Client,
    base_url: Mutex<String>,
    external: bool,
}

impl DreadnoughtBackend {
    /// Ask the running engine to tokenize the exact chat template used for generation.
    pub async fn count_chat_tokens(
        &self,
        messages: &[ChatMessage],
        timeout: Duration,
    ) -> Result<ChatTokenCount> {
        let base = self.base_url.lock().await.clone();
        let request = self
            .http
            .post(format!("{base}/v1/dreadnought/count-chat-tokens"))
            .json(&serde_json::json!({ "messages": messages }))
            .send();
        let response = tokio::time::timeout(timeout, request).await.map_err(|_| {
            InferenceError::Timeout(u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX))
        })??;
        let status = response.status();
        if !status.is_success() {
            let message = tokio::time::timeout(timeout, response.text())
                .await
                .map_err(|_| {
                    InferenceError::Timeout(u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX))
                })?
                .unwrap_or_default();
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message,
            });
        }
        tokio::time::timeout(timeout, response.json::<ChatTokenCount>())
            .await
            .map_err(|_| {
                InferenceError::Timeout(u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX))
            })?
            .map_err(InferenceError::from)
    }
    /// Create a backend handle without starting the engine yet.
    #[must_use]
    pub fn new(config: DreadnoughtConfig) -> Self {
        let base_url = format!("http://{}", config.bind_addr);
        Self {
            config: Mutex::new(config),
            child: Mutex::new(None),
            http: reqwest::Client::new(),
            base_url: Mutex::new(base_url),
            external: false,
        }
    }

    /// Connect to an already-running Dreadnought HTTP server (e.g. `http://127.0.0.1:8080`).
    #[must_use]
    pub fn connect_existing(base_url: impl Into<String>, max_ctx: usize) -> Self {
        let url = base_url.into();
        let cfg = DreadnoughtConfig {
            binary_path: PathBuf::from("dreadnought"),
            bind_addr: url
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .to_string(),
            unix_socket: PathBuf::from("dreadnought.sock"),
            data_dir: PathBuf::from(".dreadnought-state"),
            target_model: None,
            draft_model: None,
            spec_enabled: false,
            spec_depth: 2,
            max_ctx,
            startup_timeout: Duration::from_secs(30),
        };
        Self {
            config: Mutex::new(cfg),
            child: Mutex::new(None),
            http: reqwest::Client::new(),
            base_url: Mutex::new(url),
            external: true,
        }
    }

    /// Start Dreadnought and wait until `/health` reports `"ok"`.
    /// Returns cold-load duration in milliseconds.
    pub async fn start(&self) -> Result<f64> {
        let cfg = self.config.lock().await.clone();
        std::fs::create_dir_all(&cfg.data_dir)
            .map_err(|e| InferenceError::Process(format!("create data_dir failed: {e}")))?;

        let mut cmd = Command::new(&cfg.binary_path);
        cmd.env("DREADNOUGHT_BIND", &cfg.bind_addr)
            .env("DREADNOUGHT_UNIX_SOCKET", &cfg.unix_socket)
            .env("DREADNOUGHT_DATA_DIR", &cfg.data_dir)
            .env("DREADNOUGHT_MAX_CTX", cfg.max_ctx.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        if let Some(ref target) = cfg.target_model {
            cmd.env("DREADNOUGHT_TARGET_MODEL", target);
        }
        if let Some(ref draft) = cfg.draft_model {
            cmd.env("DREADNOUGHT_DRAFT_MODEL", draft);
            cmd.env(
                "DREADNOUGHT_SPEC_ENABLED",
                if cfg.spec_enabled { "1" } else { "0" },
            );
            cmd.env(
                "DREADNOUGHT_SPEC_DEPTH",
                cfg.spec_depth.clamp(1, 7).to_string(),
            );
        }

        let started = Instant::now();
        let child = cmd
            .spawn()
            .map_err(|e| InferenceError::Process(format!("failed to spawn dreadnought: {e}")))?;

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
            if let Ok(resp) = self.http.get(&health_url).send().await {
                if resp.status().is_success() {
                    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
                    info!(load_ms = format_args!("{load_ms:.1}"), "dreadnought ready");
                    return Ok(load_ms);
                }
            }
            // Check if child exited prematurely
            if let Some(ref mut ch) = *self.child.lock().await {
                if let Ok(Some(status)) = ch.try_wait() {
                    return Err(InferenceError::Process(format!(
                        "dreadnought exited prematurely with {status}"
                    )));
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Unload Dreadnought cleanly so GPU VRAM and host RAM are reclaimed.
    pub async fn unload(&self) -> Result<()> {
        let mut guard = self.child.lock().await;
        if let Some(mut child) = guard.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            info!("dreadnought unloaded and process reaped");
        }
        Ok(())
    }

    /// Query `/health` from the running Dreadnought instance.
    pub async fn health(&self) -> Result<EngineHealth> {
        if !self.external && self.child.lock().await.is_none() {
            return Err(InferenceError::NotLoaded);
        }
        let base = self.base_url.lock().await.clone();
        let resp = self.http.get(format!("{base}/health")).send().await?;
        let status = resp.status();
        if !status.is_success() {
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message: resp.text().await.unwrap_or_default(),
            });
        }
        Ok(resp.json::<EngineHealth>().await?)
    }

    /// Query `/v1/dreadnought/telemetry`.
    pub async fn telemetry(&self) -> Result<EngineTelemetry> {
        if !self.external && self.child.lock().await.is_none() {
            return Err(InferenceError::NotLoaded);
        }
        let base = self.base_url.lock().await.clone();
        let resp = self
            .http
            .get(format!("{base}/v1/dreadnought/telemetry"))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message: resp.text().await.unwrap_or_default(),
            });
        }
        Ok(resp.json::<EngineTelemetry>().await?)
    }

    /// Read Dreadnought child process RSS (from `/proc/<pid>/status`) and optional GPU VRAM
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
        let send_fut = self
            .http
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .send();

        let resp = tokio::select! {
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() {
                    return Err(InferenceError::Cancelled);
                }
                return Err(InferenceError::Cancelled);
            }
            () = tokio::time::sleep(req.timeout) => {
                return Err(InferenceError::Timeout(
                    u64::try_from(req.timeout.as_millis()).unwrap_or(u64::MAX),
                ));
            }
            res = send_fut => res?,
        };

        let status = resp.status();
        if !status.is_success() {
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message: resp.text().await.unwrap_or_default(),
            });
        }

        let parsed: OpenAiResponse = resp.json().await?;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let choice = parsed
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| InferenceError::Engine {
                status: 500,
                message: "empty choices array".to_string(),
            })?;
        let usage = parsed.usage.map_or(TokenUsage::default(), |u| TokenUsage {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
        });
        let decode_tps = if total_ms > 0.0 {
            f64::from(u32::try_from(usage.completion_tokens).unwrap_or(u32::MAX))
                / (total_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenerateResponse {
            content: choice.message.content,
            finish_reason: choice.finish_reason,
            usage,
            ttft_ms: total_ms,
            total_ms,
            decode_tps,
        })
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
        let timeout_sleep = tokio::time::sleep(req.timeout);
        tokio::pin!(timeout_sleep);
        let send_fut = self
            .http
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .send();
        let resp = tokio::select! {
            _ = cancel_rx.changed() => return Err(InferenceError::Cancelled),
            () = &mut timeout_sleep => return Err(InferenceError::Timeout(
                u64::try_from(req.timeout.as_millis()).unwrap_or(u64::MAX),
            )),
            result = send_fut => result?,
        };

        let status = resp.status();
        if !status.is_success() {
            let message = tokio::select! {
                _ = cancel_rx.changed() => return Err(InferenceError::Cancelled),
                () = &mut timeout_sleep => return Err(InferenceError::Timeout(
                    u64::try_from(req.timeout.as_millis()).unwrap_or(u64::MAX),
                )),
                result = resp.text() => result.unwrap_or_default(),
            };
            return Err(InferenceError::Engine {
                status: status.as_u16(),
                message,
            });
        }

        let mut stream = resp.bytes_stream();
        let mut buf = Vec::new();
        let mut state = StreamState::default();
        loop {
            let next_bytes = tokio::select! {
                _ = cancel_rx.changed() => {
                    if *cancel_rx.borrow() {
                        warn!("streaming inference cancelled");
                        return Err(InferenceError::Cancelled);
                    }
                    continue;
                }
                () = &mut timeout_sleep => {
                    return Err(InferenceError::Timeout(
                        u64::try_from(req.timeout.as_millis()).unwrap_or(u64::MAX),
                    ));
                }
                item = stream.next() => item,
            };

            let Some(chunk_res) = next_bytes else {
                break;
            };
            let bytes = chunk_res?;
            buf.extend_from_slice(&bytes);

            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line = String::from_utf8_lossy(&buf[..pos]).trim().to_string();
                buf.drain(..=pos);
                if process_sse_line(&line, started, &mut state, &mut on_delta) {
                    break;
                }
            }
        }

        Ok(build_stream_response(
            started,
            state.ttft_ms,
            state.completion_tokens,
            state.full_text,
            state.finish_reason,
        ))
    }
}

fn build_stream_response(
    started: Instant,
    ttft_ms: Option<f64>,
    completion_tokens: usize,
    content: String,
    finish_reason: Option<String>,
) -> GenerateResponse {
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft = ttft_ms.unwrap_or(total_ms);
    let decode_ms = (total_ms - ttft).max(0.001);
    let decode_tps = if completion_tokens > 1 {
        f64::from(u32::try_from(completion_tokens - 1).unwrap_or(u32::MAX)) / (decode_ms / 1000.0)
    } else if total_ms > 0.0 {
        f64::from(u32::try_from(completion_tokens).unwrap_or(u32::MAX)) / (total_ms / 1000.0)
    } else {
        0.0
    };

    GenerateResponse {
        content,
        finish_reason,
        usage: TokenUsage {
            prompt_tokens: 0,
            completion_tokens,
            total_tokens: completion_tokens,
        },
        ttft_ms: ttft,
        total_ms,
        decode_tps,
    }
}

#[derive(Default)]
struct StreamState {
    ttft_ms: Option<f64>,
    completion_tokens: usize,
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
        if parsed.completion_tokens > 0 {
            state.completion_tokens = parsed.completion_tokens;
        }
        if let Some(ch) = parsed.choices.into_iter().next() {
            if let Some(txt) = ch.delta.content {
                if state.ttft_ms.is_none() && !txt.is_empty() {
                    state.ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                state.content_chunks += 1;
                if parsed.completion_tokens == 0 {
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
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .await;
    let Ok(out) = out else {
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

impl InferenceBackend for DreadnoughtBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse>> + Send + 'a>> {
        Box::pin(self.generate(req, cancel_rx))
    }
}
