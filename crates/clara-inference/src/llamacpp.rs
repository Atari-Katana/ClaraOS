//! Primary `llama.cpp` (`llama-server`) inference engine adapter.
//!
//! Manages an isolated `llama-server` process, health/slot telemetry queries,
//! exact Jinja chat-template + tokenizer token counting, real SSE token
//! streaming, cancellation, timeouts, and GPU VRAM cleanup on unload/drop.

use std::ffi::{OsStr, OsString};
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
use crate::vram::{EvictionAction, ModelCategory, VramBudgetTracker, VramEvictionHandler};

/// Configuration for launching or connecting to `llama-server`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct LlamaCppConfig {
    /// Path to the `llama-server` binary.
    pub binary_path: PathBuf,
    /// HTTP bind address (e.g. `"127.0.0.1:18089"`).
    pub bind_addr: String,
    /// Isolated state directory for runtime artifacts.
    pub data_dir: PathBuf,
    /// Path to the target GGUF model.
    pub model: Option<PathBuf>,
    /// Optional draft GGUF model for speculative decoding.
    pub draft_model: Option<PathBuf>,
    /// Enable speculative decoding when `draft_model` is configured.
    pub spec_enabled: bool,
    /// Maximum speculative draft tokens (`--spec-draft-n-max`).
    pub spec_depth: usize,
    /// Maximum context length (`--ctx-size`).
    pub max_ctx: usize,
    /// Number of GPU layers to offload (`--n-gpu-layers`).
    pub n_gpu_layers: i32,
    /// Number of server slots (`--parallel`).
    pub parallel: usize,
    /// Enable Flash Attention (`-fa on/off`).
    #[serde(default = "default_true")]
    pub flash_attention: bool,
    /// Enable unified KV cache across parallel slots (`--kv-unified`).
    #[serde(default)]
    pub kv_unified: bool,
    /// KV cache key quantization (`-ctk`, e.g. `"f16"`, `"q8_0"`, `"q4_0"`).
    #[serde(default = "default_kv_type")]
    pub cache_type_k: String,
    /// KV cache value quantization (`-ctv`, e.g. `"f16"`, `"q8_0"`, `"q4_0"`).
    #[serde(default = "default_kv_type")]
    pub cache_type_v: String,
    /// Enable `GGML_CUDA_GRAPH_OPT=1` environment flag.
    #[serde(default = "default_true")]
    pub cuda_graph_opt: bool,
    /// Optional CPU thread count (`--threads`).
    #[serde(default)]
    pub threads: Option<usize>,
    /// Optional prompt-processing batch size (`--batch-size`).
    #[serde(default)]
    pub batch_size: Option<usize>,
    /// Optional physical micro-batch size (`--ubatch-size`).
    #[serde(default)]
    pub ubatch_size: Option<usize>,
    /// Maximum time to wait for `/health` on startup.
    pub startup_timeout: Duration,
}

const fn default_true() -> bool {
    true
}

fn default_kv_type() -> String {
    "q8_0".to_string()
}

impl LlamaCppConfig {
    /// Build an isolated configuration using `state_root` and an available localhost port.
    pub fn isolated(state_root: &Path, model: Option<PathBuf>, max_ctx: usize) -> Result<Self> {
        let port = pick_free_port()?;
        let binary_path = resolve_llama_server_bin();
        let resolved_model = model.map(|m| resolve_model_path(&m));

        Ok(Self {
            binary_path,
            bind_addr: format!("127.0.0.1:{port}"),
            data_dir: state_root.join("llamacpp-state"),
            model: resolved_model,
            draft_model: None,
            spec_enabled: false,
            spec_depth: 2,
            max_ctx,
            n_gpu_layers: 99,
            parallel: 1,
            flash_attention: true,
            kv_unified: false,
            cache_type_k: "q8_0".to_string(),
            cache_type_v: "q8_0".to_string(),
            cuda_graph_opt: true,
            threads: None,
            batch_size: None,
            ubatch_size: None,
            startup_timeout: Duration::from_secs(180),
        })
    }
}

/// Resolve the `llama-server` binary from `LLAMA_SERVER_BIN`, common install paths, or `PATH`.
#[must_use]
pub fn resolve_llama_server_bin() -> PathBuf {
    if let Ok(bin) = std::env::var("LLAMA_SERVER_BIN") {
        if !bin.trim().is_empty() {
            return PathBuf::from(bin);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let candidates = [
            PathBuf::from(&home).join(".local/share/clara-os/llama-cuda-sm120/bin/llama-server"),
            PathBuf::from(&home).join(".unsloth/llama.cpp/llama-server"),
            PathBuf::from(&home).join("Applications/llama.cpp/build/bin/llama-server"),
            PathBuf::from(&home).join("Applications/llama.cpp/llama-server"),
        ];
        for candidate in candidates {
            if candidate.exists() {
                return candidate;
            }
        }
    }
    PathBuf::from("llama-server")
}

fn parse_hf_repo(model: &Path) -> Option<String> {
    let raw = model.to_string_lossy();
    let trimmed = raw.trim().trim_end_matches('/');
    for prefix in ["https://huggingface.co/", "http://huggingface.co/"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    if !model.exists()
        && !trimmed.starts_with('/')
        && !trimmed.starts_with('.')
        && !Path::new(trimmed)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        && trimmed.split('/').count() == 2
    {
        return Some(trimmed.to_string());
    }
    None
}

fn resolve_model_path(model: &Path) -> PathBuf {
    if model.is_absolute() && model.exists() {
        return model.to_path_buf();
    }
    if model.exists() {
        return model.to_path_buf();
    }
    let manifest_rel = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(model);
    if manifest_rel.exists() {
        return manifest_rel;
    }
    let cwd_rel = PathBuf::from("models").join(model);
    if cwd_rel.exists() {
        return cwd_rel;
    }
    model.to_path_buf()
}

/// Draft-model arguments, including the explicit speculative type required by
/// recent `llama-server` builds to actually use the loaded draft model.
fn speculative_args(cfg: &LlamaCppConfig) -> Vec<OsString> {
    let Some(draft) = cfg.draft_model.as_ref().filter(|_| cfg.spec_enabled) else {
        return Vec::new();
    };
    let depth: OsString = cfg.spec_depth.clamp(1, 16).to_string().into();
    if let Some(hf_draft) = parse_hf_repo(draft) {
        vec![
            "--spec-type".into(),
            "draft-simple".into(),
            "--hf-repo-draft".into(),
            hf_draft.into(),
            "--spec-draft-n-max".into(),
            depth,
        ]
    } else {
        let resolved_draft = resolve_model_path(draft);
        if resolved_draft.exists() {
            vec![
                "--spec-type".into(),
                "draft-simple".into(),
                "--spec-draft-model".into(),
                resolved_draft.into_os_string(),
                "--spec-draft-n-max".into(),
                depth,
            ]
        } else {
            Vec::new()
        }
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
struct StreamOptions {
    include_usage: bool,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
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

#[derive(Deserialize)]
struct LlamaHealthRaw {
    status: String,
}

#[derive(Deserialize)]
struct LlamaSlotNextTokenRaw {
    #[serde(default)]
    n_past: Option<usize>,
}

#[derive(Deserialize)]
struct LlamaSlotRaw {
    #[serde(default)]
    is_processing: bool,
    #[serde(default)]
    n_ctx: Option<usize>,
    #[serde(default)]
    n_past: Option<usize>,
    #[serde(default)]
    next_token: Option<Vec<LlamaSlotNextTokenRaw>>,
    #[serde(default)]
    #[allow(dead_code)]
    id_task: Option<i64>,
}

#[derive(Serialize)]
struct ApplyTemplateRequest<'a> {
    messages: &'a [ChatMessage],
}

#[derive(Deserialize)]
struct ApplyTemplateResponse {
    prompt: String,
}

#[derive(Serialize)]
struct TokenizeRequest<'a> {
    content: &'a str,
    add_special: bool,
}

#[derive(Deserialize)]
struct TokenizeResponse {
    #[serde(deserialize_with = "deserialize_token_count")]
    tokens: usize,
}

fn deserialize_token_count<'de, D>(deserializer: D) -> std::result::Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct CountSeqVisitor;

    impl<'de> serde::de::Visitor<'de> for CountSeqVisitor {
        type Value = usize;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON array of token IDs")
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut count = 0usize;
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                count += 1;
            }
            Ok(count)
        }
    }

    deserializer.deserialize_seq(CountSeqVisitor)
}

/// Primary `llama.cpp` (`llama-server`) inference backend.
pub struct LlamaCppBackend {
    config: Mutex<LlamaCppConfig>,
    max_ctx: usize,
    child: Mutex<Option<Child>>,
    http: reqwest::Client,
    base_url: Mutex<String>,
    external: bool,
    vram_tracker: Option<std::sync::Arc<VramBudgetTracker>>,
    eviction_handler: Option<std::sync::Arc<dyn VramEvictionHandler>>,
    vram_allocation_id: String,
    estimated_vram_mib: u64,
}

struct NoEvictionHandler;

impl VramEvictionHandler for NoEvictionHandler {
    fn execute_eviction<'a>(
        &'a self,
        _action: &'a EvictionAction,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async {
            Err(InferenceError::Process(
                "VRAM eviction required but no eviction handler is configured".to_string(),
            ))
        })
    }
}

impl LlamaCppBackend {
    /// Create a backend handle without starting `llama-server` yet.
    #[must_use]
    pub fn new(config: LlamaCppConfig) -> Self {
        let base_url = format!("http://{}", config.bind_addr);
        let max_ctx = config.max_ctx;
        Self {
            config: Mutex::new(config),
            max_ctx,
            child: Mutex::new(None),
            http: build_http_client(),
            base_url: Mutex::new(base_url),
            external: false,
            vram_tracker: None,
            eviction_handler: None,
            vram_allocation_id: "llm-primary".to_string(),
            estimated_vram_mib: 0,
        }
    }

    /// Connect to an already-running `llama-server` HTTP endpoint (e.g. `http://127.0.0.1:8080`).
    #[must_use]
    pub fn connect_existing(base_url: impl Into<String>, max_ctx: usize) -> Self {
        let url = base_url.into();
        let cfg = LlamaCppConfig {
            binary_path: resolve_llama_server_bin(),
            bind_addr: url
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .to_string(),
            data_dir: PathBuf::from(".llamacpp-state"),
            model: None,
            draft_model: None,
            spec_enabled: false,
            spec_depth: 2,
            max_ctx,
            n_gpu_layers: 99,
            parallel: 1,
            flash_attention: true,
            kv_unified: false,
            cache_type_k: "q8_0".to_string(),
            cache_type_v: "q8_0".to_string(),
            cuda_graph_opt: true,
            threads: None,
            batch_size: None,
            ubatch_size: None,
            startup_timeout: Duration::from_secs(30),
        };
        Self {
            config: Mutex::new(cfg),
            max_ctx,
            child: Mutex::new(None),
            http: build_http_client(),
            base_url: Mutex::new(url),
            external: true,
            vram_tracker: None,
            eviction_handler: None,
            vram_allocation_id: "llm-primary".to_string(),
            estimated_vram_mib: 0,
        }
    }

    /// Attach a central [`VramBudgetTracker`] to reserve/release LLM VRAM across `start` and `unload`.
    #[must_use]
    pub fn with_vram_tracker(
        mut self,
        tracker: std::sync::Arc<VramBudgetTracker>,
        allocation_id: impl Into<String>,
        estimated_vram_mib: u64,
    ) -> Self {
        self.vram_tracker = Some(tracker);
        self.vram_allocation_id = allocation_id.into();
        self.estimated_vram_mib = estimated_vram_mib;
        self
    }

    /// Attach a [`VramEvictionHandler`] used when [`Self::start`] needs to evict idle models.
    #[must_use]
    pub fn with_eviction_handler(
        mut self,
        handler: std::sync::Arc<dyn VramEvictionHandler>,
    ) -> Self {
        self.eviction_handler = Some(handler);
        self
    }

    /// Return whether a managed `llama-server` process is currently running (or external).
    pub async fn is_loaded(&self) -> bool {
        if self.external {
            return true;
        }
        let mut guard = self.child.lock().await;
        if let Some(ref mut ch) = *guard {
            if let Ok(None) = ch.try_wait() {
                return true;
            }
            *guard = None;
        }
        false
    }

    /// Attach target/draft model and speculation metadata (useful for `connect_existing`).
    #[must_use]
    pub fn with_model_info(
        mut self,
        model: Option<PathBuf>,
        draft_model: Option<PathBuf>,
        spec_enabled: bool,
        spec_depth: usize,
    ) -> Self {
        let cfg = self.config.get_mut();
        cfg.model = model;
        cfg.draft_model = draft_model;
        cfg.spec_enabled = spec_enabled;
        cfg.spec_depth = spec_depth;
        self
    }

    /// Start `llama-server` and wait until `/health` reports HTTP 200.
    /// Returns cold-load duration in milliseconds.
    #[allow(clippy::too_many_lines)]
    pub async fn start(&self) -> Result<f64> {
        if self.external {
            return Ok(0.0);
        }
        if let Some(ref tracker) = self.vram_tracker {
            if self.estimated_vram_mib > 0 {
                let fallback = NoEvictionHandler;
                let handler: &dyn VramEvictionHandler = match self.eviction_handler {
                    Some(ref h) => h.as_ref(),
                    None => &fallback,
                };
                let _ = tracker
                    .ensure_capacity_and_reserve(
                        &self.vram_allocation_id,
                        ModelCategory::Llm,
                        self.estimated_vram_mib,
                        false,
                        handler,
                    )
                    .await?;
            }
        }
        let cfg = self.config.lock().await.clone();
        if let Err(e) = std::fs::create_dir_all(&cfg.data_dir) {
            self.release_vram_reservation();
            return Err(InferenceError::Process(format!(
                "create data_dir failed: {e}"
            )));
        }

        let (host, port) = split_host_port(&cfg.bind_addr);
        let mut cmd = Command::new(&cfg.binary_path);
        if let Some(ld_path) = build_ld_library_path(
            &cfg.binary_path,
            std::env::var_os("LD_LIBRARY_PATH").as_deref(),
        ) {
            cmd.env("LD_LIBRARY_PATH", ld_path);
        }
        if cfg.cuda_graph_opt {
            cmd.env("GGML_CUDA_GRAPH_OPT", "1");
        } else {
            cmd.env("GGML_CUDA_GRAPH_OPT", "0");
        }
        cmd.arg("--host")
            .arg(host)
            .arg("--port")
            .arg(port)
            .arg("--ctx-size")
            .arg(cfg.max_ctx.to_string())
            .arg("--n-gpu-layers")
            .arg(cfg.n_gpu_layers.to_string())
            .arg("--parallel")
            .arg(cfg.parallel.max(1).to_string())
            .arg("--reasoning")
            .arg("off")
            .arg("-fa")
            .arg(if cfg.flash_attention { "on" } else { "off" })
            .arg("--backend-sampling")
            .arg("-ctk")
            .arg(&cfg.cache_type_k)
            .arg("-ctv")
            .arg(&cfg.cache_type_v)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        if cfg.kv_unified || cfg.parallel > 1 {
            cmd.arg("--kv-unified");
        }
        if let Some(threads) = cfg.threads {
            cmd.arg("--threads").arg(threads.max(1).to_string());
        }
        if let Some(batch) = cfg.batch_size {
            cmd.arg("--batch-size").arg(batch.max(1).to_string());
        }
        if let Some(ubatch) = cfg.ubatch_size {
            cmd.arg("--ubatch-size").arg(ubatch.max(1).to_string());
        }

        if let Some(ref model) = cfg.model {
            if let Some(hf_repo) = parse_hf_repo(model) {
                cmd.arg("--hf-repo").arg(hf_repo);
            } else {
                let resolved = resolve_model_path(model);
                cmd.arg("--model").arg(resolved);
            }
        }
        cmd.args(speculative_args(&cfg));

        let started = Instant::now();
        let child = match cmd.spawn() {
            Ok(child) => child,
            Err(e) => {
                self.release_vram_reservation();
                return Err(InferenceError::Process(format!(
                    "failed to spawn llama-server: {e}"
                )));
            }
        };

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
                    info!(load_ms = format_args!("{load_ms:.1}"), "llama-server ready");
                    return Ok(load_ms);
                }
            }
            {
                let mut guard = self.child.lock().await;
                if let Some(ref mut ch) = *guard {
                    if let Ok(Some(status)) = ch.try_wait() {
                        *guard = None;
                        self.release_vram_reservation();
                        return Err(InferenceError::Process(format!(
                            "llama-server exited prematurely with {status}"
                        )));
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    fn release_vram_reservation(&self) {
        if let Some(ref tracker) = self.vram_tracker {
            let _ = tracker.release(&self.vram_allocation_id);
        }
    }

    /// Unload `llama-server` cleanly so GPU VRAM and host RAM are reclaimed.
    pub async fn unload(&self) -> Result<()> {
        let mut guard = self.child.lock().await;
        if let Some(mut child) = guard.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            info!("llama-server unloaded and process reaped");
        }
        self.release_vram_reservation();
        Ok(())
    }

    /// Count exact prompt tokens using `llama-server`'s `/apply-template` + `/tokenize`.
    pub async fn count_chat_tokens(
        &self,
        messages: &[ChatMessage],
        timeout: Duration,
    ) -> Result<ChatTokenCount> {
        let deadline = tokio::time::Instant::now() + timeout;
        let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        let base = self.base_url.lock().await.clone();
        let max_ctx = self.config.lock().await.max_ctx;

        let apply_req = self
            .http
            .post(format!("{base}/apply-template"))
            .json(&ApplyTemplateRequest { messages })
            .send();
        let apply_resp = tokio::time::timeout_at(deadline, apply_req)
            .await
            .map_err(|_| InferenceError::Timeout(timeout_ms))??;

        if apply_resp.status().is_success() {
            let templated =
                tokio::time::timeout_at(deadline, apply_resp.json::<ApplyTemplateResponse>())
                    .await
                    .map_err(|_| InferenceError::Timeout(timeout_ms))??;
            let tok_req = self
                .http
                .post(format!("{base}/tokenize"))
                .json(&TokenizeRequest {
                    content: &templated.prompt,
                    add_special: false,
                })
                .send();
            let tok_resp = tokio::time::timeout_at(deadline, tok_req)
                .await
                .map_err(|_| InferenceError::Timeout(timeout_ms))??;
            let status = tok_resp.status();
            if !status.is_success() {
                let message = tokio::time::timeout_at(deadline, tok_resp.text())
                    .await
                    .map_err(|_| InferenceError::Timeout(timeout_ms))?
                    .unwrap_or_default();
                return Err(InferenceError::Engine {
                    status: status.as_u16(),
                    message,
                });
            }
            let tokenized = tokio::time::timeout_at(deadline, tok_resp.json::<TokenizeResponse>())
                .await
                .map_err(|_| InferenceError::Timeout(timeout_ms))??;
            return Ok(ChatTokenCount {
                prompt_tokens: tokenized.tokens,
                max_context_tokens: max_ctx,
            });
        }

        let status = apply_resp.status();
        let message = tokio::time::timeout_at(deadline, apply_resp.text())
            .await
            .map_err(|_| InferenceError::Timeout(timeout_ms))?
            .unwrap_or_default();
        Err(InferenceError::Engine {
            status: status.as_u16(),
            message,
        })
    }

    /// Query `/health` from the running `llama-server` instance.
    pub async fn health(&self) -> Result<EngineHealth> {
        if !self.external && self.child.lock().await.is_none() {
            return Err(InferenceError::NotLoaded);
        }
        let base = self.base_url.lock().await.clone();
        let url = format!("{base}/health");
        let raw: LlamaHealthRaw = tokio::time::timeout(Duration::from_secs(5), async {
            let resp = self.http.get(&url).send().await?;
            let status = resp.status();
            if !status.is_success() {
                return Err(InferenceError::Engine {
                    status: status.as_u16(),
                    message: resp.text().await.unwrap_or_default(),
                });
            }
            Ok(resp.json::<LlamaHealthRaw>().await?)
        })
        .await
        .map_err(|_| InferenceError::Timeout(5_000))??;
        let cfg = self.config.lock().await;
        Ok(EngineHealth {
            status: raw.status,
            engine: "llama.cpp".to_string(),
            target_model: cfg.model.as_ref().map(|p| p.display().to_string()),
            draft_model: cfg
                .spec_enabled
                .then(|| cfg.draft_model.as_ref().map(|p| p.display().to_string()))
                .flatten(),
            speculation_status: if cfg.spec_enabled && cfg.draft_model.is_some() {
                Some("enabled".to_string())
            } else {
                None
            },
        })
    }

    /// Query `/slots` from `llama-server` to produce an [`EngineTelemetry`] snapshot.
    pub async fn telemetry(&self) -> Result<EngineTelemetry> {
        if !self.external && self.child.lock().await.is_none() {
            return Err(InferenceError::NotLoaded);
        }
        let base = self.base_url.lock().await.clone();
        let url = format!("{base}/slots");
        let slots: Vec<LlamaSlotRaw> = tokio::time::timeout(Duration::from_secs(5), async {
            let resp = self.http.get(&url).send().await?;
            if !resp.status().is_success() {
                return Ok::<_, InferenceError>(Vec::new());
            }
            Ok(resp.json::<Vec<LlamaSlotRaw>>().await.unwrap_or_default())
        })
        .await
        .map_err(|_| InferenceError::Timeout(5_000))??;
        Ok(telemetry_from_slots(&slots))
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
            stream_options: None,
        };

        let started = Instant::now();
        let mut cancel_closed = false;
        let timeout_sleep = tokio::time::sleep(req.timeout);
        tokio::pin!(timeout_sleep);
        let resp = await_with_cancel_and_timeout(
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
            let message = await_with_cancel_and_timeout(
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

        let parsed: OpenAiResponse = await_with_cancel_and_timeout(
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
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
        };

        let started = Instant::now();
        let mut cancel_closed = false;
        let timeout_sleep = tokio::time::sleep(req.timeout);
        tokio::pin!(timeout_sleep);
        let resp = await_with_cancel_and_timeout(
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
            let message = await_with_cancel_and_timeout(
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
        let mut buf = Vec::with_capacity(4096);
        let mut state = StreamState::default();
        'stream: loop {
            let next_bytes = await_with_cancel_and_timeout(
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
                    let line = String::from_utf8_lossy(&buf);
                    let _ = process_sse_line(line.trim(), started, &mut state, &mut on_delta);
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

pub(crate) async fn await_with_cancel_and_timeout<F, T>(
    fut: F,
    cancel_rx: &mut watch::Receiver<bool>,
    cancel_closed: &mut bool,
    mut timeout_sleep: std::pin::Pin<&mut tokio::time::Sleep>,
    timeout: Duration,
) -> Result<T>
where
    F: std::future::Future<Output = T>,
{
    tokio::pin!(fut);
    loop {
        tokio::select! {
            res = cancel_rx.changed(), if !*cancel_closed => {
                if res.is_err() {
                    *cancel_closed = true;
                }
                if *cancel_rx.borrow() {
                    return Err(InferenceError::Cancelled);
                }
            }
            () = &mut timeout_sleep => {
                return Err(InferenceError::Timeout(
                    u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                ));
            }
            res = &mut fut => return Ok(res),
        }
    }
}

fn split_host_port(bind_addr: &str) -> (&str, &str) {
    bind_addr
        .rsplit_once(':')
        .map_or(("127.0.0.1", "8080"), |(h, p)| {
            (if h.is_empty() { "127.0.0.1" } else { h }, p)
        })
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
    let mut start = 0usize;
    let mut done = false;
    while let Some(rel_pos) = buf[start..].iter().position(|&b| b == b'\n') {
        let end = start + rel_pos;
        let raw_line = &buf[start..end];
        start = end + 1;
        let line = String::from_utf8_lossy(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_done = process_sse_line(trimmed, started, state, on_delta);
        if let Err(err) = check_stream_limit(state.full_text.len(), MAX_STREAM_TEXT_BYTES) {
            buf.drain(..start);
            return Err(err);
        }
        if line_done {
            done = true;
            break;
        }
    }
    if start > 0 {
        buf.drain(..start);
    }
    Ok(done)
}

fn build_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .tcp_nodelay(true)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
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

impl InferenceBackend for LlamaCppBackend {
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
        let max_context_tokens = self.max_ctx;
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

    fn ensure_loaded<'a>(&'a self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            if !self.is_loaded().await {
                let _ = self.start().await?;
            }
            if let Some(ref tracker) = self.vram_tracker {
                let _ = tracker.touch(&self.vram_allocation_id);
            }
            Ok(())
        })
    }

    fn unload_backend<'a>(&'a self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(self.unload())
    }
}

fn build_ld_library_path(binary_path: &Path, existing: Option<&OsStr>) -> Option<OsString> {
    let bin_dir = binary_path.parent().filter(|p| !p.as_os_str().is_empty())?;
    let mut paths = vec![bin_dir.to_path_buf()];
    if let Some(existing) = existing {
        paths.extend(std::env::split_paths(existing).filter(|p| !p.as_os_str().is_empty()));
    }
    std::env::join_paths(paths).ok()
}

fn slot_n_past(slot: &LlamaSlotRaw) -> Option<usize> {
    slot.n_past.or_else(|| {
        slot.next_token
            .as_ref()
            .and_then(|tokens| tokens.first())
            .and_then(|t| t.n_past)
    })
}

fn telemetry_from_slots(slots: &[LlamaSlotRaw]) -> EngineTelemetry {
    let busy = slots.iter().filter(|s| s.is_processing).count();
    let total_ctx: usize = slots.iter().filter_map(|s| s.n_ctx).sum();

    let (kv_free_pages, kv_utilization_ratio, radix_cached_pages) = if total_ctx > 0 {
        let mut total_used = 0usize;
        let mut cached = 0usize;
        for slot in slots {
            let ctx = slot.n_ctx.unwrap_or(0);
            let used = slot_n_past(slot).unwrap_or(0).min(ctx);
            total_used = total_used.saturating_add(used);
            if !slot.is_processing {
                cached = cached.saturating_add(used);
            }
        }
        let free = total_ctx.saturating_sub(total_used);
        #[allow(clippy::cast_precision_loss)]
        let util = total_used as f64 / total_ctx as f64;
        (free, util, cached)
    } else {
        let total = slots.len().max(1);
        #[allow(clippy::cast_precision_loss)]
        let util = busy as f64 / total as f64;
        (total.saturating_sub(busy), util, 0)
    };

    EngineTelemetry {
        in_flight_requests: busy,
        kv_free_pages,
        kv_utilization_ratio,
        radix_cached_pages,
        radix_hit_rate: 0.0,
        speculative_mean_tokens_per_step: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ld_library_path_prepends_binary_parent_and_preserves_existing() {
        let bin = Path::new("/opt/llama/bin/llama-server");
        assert_eq!(
            build_ld_library_path(bin, None),
            Some(OsString::from("/opt/llama/bin"))
        );
        assert_eq!(
            build_ld_library_path(bin, Some(OsStr::new(""))),
            Some(OsString::from("/opt/llama/bin"))
        );
        assert_eq!(
            build_ld_library_path(bin, Some(OsStr::new("/usr/local/cuda/lib64:/usr/lib"))),
            Some(OsString::from(
                "/opt/llama/bin:/usr/local/cuda/lib64:/usr/lib"
            ))
        );
        assert_eq!(
            build_ld_library_path(Path::new("llama-server"), Some(OsStr::new("/usr/lib"))),
            None
        );
    }

    #[test]
    fn speculative_args_enable_draft_simple_for_existing_draft() {
        let tmp = tempfile::TempDir::new().unwrap();
        let draft = tmp.path().join("draft.gguf");
        std::fs::write(&draft, b"").unwrap();

        let mut cfg = LlamaCppConfig::isolated(tmp.path(), None, 512).unwrap();
        cfg.draft_model = Some(draft.clone());
        cfg.spec_enabled = true;
        cfg.spec_depth = 2;

        let args: Vec<String> = speculative_args(&cfg)
            .into_iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();

        assert!(args
            .windows(2)
            .any(|w| w[0] == "--spec-type" && w[1] == "draft-simple"));
        let draft_arg = draft.to_string_lossy().into_owned();
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--spec-draft-model" && w[1] == draft_arg));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--spec-draft-n-max" && w[1] == "2"));
    }

    #[test]
    fn telemetry_parses_real_slot_ctx_and_cached_pages() {
        let json = r#"[
            { "id": 0, "id_task": 7, "n_ctx": 4096, "is_processing": true, "next_token": [{"n_past": 1024}] },
            { "id": 1, "id_task": -1, "n_ctx": 4096, "is_processing": false, "n_past": 512 }
        ]"#;
        let slots: Vec<LlamaSlotRaw> = serde_json::from_str(json).unwrap();
        let telem = telemetry_from_slots(&slots);
        assert_eq!(telem.in_flight_requests, 1);
        assert_eq!(telem.radix_cached_pages, 512);
        assert_eq!(telem.kv_free_pages, 8192 - 1536);
        assert!((telem.kv_utilization_ratio - (1536.0 / 8192.0)).abs() < 1e-9);
    }

    #[test]
    fn telemetry_falls_back_to_slot_count_when_n_ctx_absent() {
        let json = r#"[
            { "is_processing": true },
            { "is_processing": false }
        ]"#;
        let slots: Vec<LlamaSlotRaw> = serde_json::from_str(json).unwrap();
        let telem = telemetry_from_slots(&slots);
        assert_eq!(telem.in_flight_requests, 1);
        assert_eq!(telem.kv_free_pages, 1);
        assert_eq!(telem.radix_cached_pages, 0);
        assert!((telem.kv_utilization_ratio - 0.5).abs() < 1e-9);
    }

    #[tokio::test]
    async fn start_releases_vram_reservation_on_spawn_failure() {
        let temp_dir =
            std::env::temp_dir().join(format!("clara-llamacpp-spawn-fail-{}", std::process::id()));
        let mut cfg = LlamaCppConfig::isolated(&temp_dir, None, 8192).unwrap();
        cfg.binary_path = temp_dir.join("nonexistent-llama-server");

        let tracker = std::sync::Arc::new(VramBudgetTracker::new(8192, 512));
        let backend =
            LlamaCppBackend::new(cfg).with_vram_tracker(tracker.clone(), "llm-test", 2048);

        let err = backend.start().await.unwrap_err();
        assert!(
            matches!(err, InferenceError::Process(_)),
            "expected spawn failure, got: {err:?}"
        );
        assert!(!tracker.is_registered("llm-test").unwrap());
        assert_eq!(tracker.used_mib().unwrap(), 0);

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[tokio::test]
    async fn context_window_does_not_fallback_when_config_is_locked() {
        let backend = LlamaCppBackend::connect_existing("http://127.0.0.1:18089", 16384);
        let _guard = backend.config.lock().await;
        let info = backend.context_window();
        assert_eq!(info.max_context_tokens, 16384);
    }
}
