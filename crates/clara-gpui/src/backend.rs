//! Off-UI-thread Dreadnought & Supervisor adapter with bounded channels and batched streaming.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::{Duration, Instant};

use chrono::Utc;
use clara_bureau::{
    AgentResult, BureauExecutor, BureauRole, BureauRuntime, BureauStore, StoredBureauTask,
};
use clara_core::temporal::{Actor, Ownership, Project, RecordId, RecordMeta, RecordStatus};
use clara_core::{ClaraConfig, ClaraPaths};
use clara_curiosity::{CuriosityEngine, CuriosityPolicy};
use clara_governor::{
    ActionInitiator, ActionOperation, ApprovalCategory, AutonomyControlState, AutonomyGovernor,
    EffectfulAction, ExecutionEvidence, GovernorDecision, GovernorStore, ProvenanceKind,
    WorkStatus,
};
use clara_inference::{
    ChatMessage, GenerateRequest, InferenceError, InferencePriority, LlamaCppBackend,
    LlamaCppConfig,
};
use clara_memory::{
    default_library_dir, AccessClass, LexicalHashEmbedder, LibraryAutoChecker, MemoryClass,
    MemoryEngine, NewMemory, VerificationStatus,
};
use clara_observatory::{BehaviorOrigin, NewObservation, ObservationCategory, ObservatoryStore};
use clara_projects::{ProjectManager, ProjectTaskNode};
use clara_supervisor::{LifecycleState, SupervisorStore};
use clara_uto::TemporalStore;
use tokio::sync::{mpsc, watch, Mutex, Notify};

use crate::state::{AutonomyProjectSummary, BackendEvent, HostResources, PendingApprovalSummary};

const BENCH_PROMPT: &str =
    "Write exactly 50 words explaining why Rust is useful for systems programming.";
const BENCH_OUTPUT_TOKENS: usize = 64;
const BENCH_RUNS: usize = 10;

/// Commands sent from the GPUI UI thread to the background worker.
#[derive(Debug)]
pub enum BackendCommand {
    RefreshHealth,
    RefreshResources,
    Configure {
        core_config: Box<ClaraConfig>,
    },
    SendChat {
        request_id: u64,
        model: String,
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        temperature: f32,
    },
    CancelChat {
        request_id: u64,
    },
    ToggleEmergencyStop,
    SetAutonomyState(AutonomyControlState),
    DecideApproval {
        approval_id: String,
        approve: bool,
    },
    StopProject(String),
    RefreshAutonomy,
    Shutdown,
}

/// Handle owned by the GPUI root view to communicate with the background runtime.
pub struct BackendBridge {
    cmd_tx: mpsc::Sender<BackendCommand>,
    evt_rx: Arc<Mutex<mpsc::Receiver<BackendEvent>>>,
    shutdown_tx: watch::Sender<bool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl BackendBridge {
    /// Spawn the dedicated Tokio runtime thread and initialize the adapter.
    pub fn spawn(paths: ClaraPaths, core_config: ClaraConfig) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<BackendCommand>(128);
        let (evt_tx, evt_rx) = mpsc::channel::<BackendEvent>(128);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| format!("Failed to build Tokio runtime: {e}"))?;

        let worker = std::thread::Builder::new()
            .name("clara-gpui-backend".to_string())
            .spawn(move || {
                rt.block_on(run_backend_loop(
                    paths,
                    core_config,
                    cmd_rx,
                    evt_tx,
                    shutdown_rx,
                ));
            })
            .map_err(|e| format!("Failed to spawn backend thread: {e}"))?;

        Ok(Self {
            cmd_tx,
            evt_rx: Arc::new(Mutex::new(evt_rx)),
            shutdown_tx,
            worker: Some(worker),
        })
    }

    /// Non-blocking enqueue to the bounded command channel.
    pub fn send(&self, cmd: BackendCommand) -> bool {
        self.cmd_tx.try_send(cmd).is_ok()
    }

    /// Drain all currently queued events without blocking the UI thread.
    #[must_use]
    pub fn drain_events(&self) -> Vec<BackendEvent> {
        let mut out = Vec::new();
        if let Ok(mut rx) = self.evt_rx.try_lock() {
            while let Ok(ev) = rx.try_recv() {
                out.push(ev);
            }
        }
        out
    }
}

impl Drop for BackendBridge {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.cmd_tx.try_send(BackendCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !handle.is_finished() && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if handle.is_finished() {
                let _ = handle.join();
            } else {
                tracing::warn!("backend worker thread did not exit within 2s on drop; detaching");
            }
        }
    }
}

/// Exercise the actual GPUI command, batching, event, and Dreadnought path without opening a window.
pub fn run_headless_throughput_benchmark(
    paths: ClaraPaths,
    config: ClaraConfig,
) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    runtime.block_on(async move {
        let max_ctx = config.inference.max_context_tokens.max(512);
        let external_reachable = match std::env::var("LLAMA_SERVER_URL") {
            Ok(url) if !url.trim().is_empty() => {
                let probe = LlamaCppBackend::connect_existing(url, max_ctx);
                tokio::time::timeout(Duration::from_secs(2), probe.health())
                    .await
                    .is_ok_and(|res| res.is_ok())
            }
            _ => false,
        };

        let spawned_backend = if external_reachable {
            None
        } else {
            let model_path = config
                .inference
                .default_model
                .as_deref()
                .filter(|m| !m.trim().is_empty())
                .map(PathBuf::from);
            let mut lc_cfg = LlamaCppConfig::isolated(&paths.state_dir, model_path, max_ctx)
                .map_err(|error| error.to_string())?;
            lc_cfg.draft_model = config
                .inference
                .draft_model
                .as_deref()
                .filter(|m| !m.trim().is_empty())
                .map(PathBuf::from);
            lc_cfg.spec_enabled = config.inference.spec_enabled;
            lc_cfg.spec_depth = config.inference.spec_depth;
            let backend = Arc::new(LlamaCppBackend::new(lc_cfg));
            backend
                .start()
                .await
                .map_err(|error| format!("Failed to start isolated llama-server: {error}"))?;
            Some(backend)
        };

        let bench_result =
            run_headless_benchmark_loop(paths, config, spawned_backend.clone()).await;

        if let Some(backend) = spawned_backend {
            let _ = backend.unload().await;
        }

        bench_result
    })
}

async fn run_headless_benchmark_loop(
    paths: ClaraPaths,
    config: ClaraConfig,
    prestarted_backend: Option<Arc<LlamaCppBackend>>,
) -> Result<(), String> {
    let (cmd_tx, cmd_rx) = mpsc::channel(16);
    let (evt_tx, mut evt_rx) = mpsc::channel(128);
    let (_shutdown_tx, shutdown_rx) = watch::channel(false);
    let worker = tokio::spawn(run_backend_loop_with_backend(
        paths,
        config,
        cmd_rx,
        evt_tx,
        shutdown_rx,
        prestarted_backend,
    ));
    let mut lines = Vec::with_capacity(BENCH_RUNS);
    for run in 0..BENCH_RUNS {
        let request_id = u64::try_from(run + 1).unwrap_or(u64::MAX);
        let started = Instant::now();
        cmd_tx
            .send(BackendCommand::SendChat {
                request_id,
                model: "default".to_string(),
                messages: vec![ChatMessage::user(BENCH_PROMPT)],
                max_tokens: BENCH_OUTPUT_TOKENS,
                temperature: 0.0,
            })
            .await
            .map_err(|error| error.to_string())?;
        let mut first_visible_ms = None;
        let (completion_tokens, error) = loop {
            match evt_rx.recv().await {
                Some(BackendEvent::StreamDelta {
                    request_id: event_id,
                    text_delta,
                    ..
                }) if event_id == request_id => {
                    if first_visible_ms.is_none() && !text_delta.is_empty() {
                        first_visible_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                Some(BackendEvent::StreamCompleted {
                    request_id: event_id,
                    tokens_generated,
                    ..
                }) if event_id == request_id => break (tokens_generated, None),
                Some(BackendEvent::StreamFailed {
                    request_id: event_id,
                    error,
                    ..
                }) if event_id == request_id => break (0, Some(error)),
                Some(_) => {}
                None => break (0, Some("backend event channel closed".to_string())),
            }
        };
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = first_visible_ms.unwrap_or(total_ms);
        let decode_ms = (total_ms - ttft_ms).max(0.001);
        let decode_tps = if completion_tokens > 1 {
            f64::from(u32::try_from(completion_tokens - 1).unwrap_or(u32::MAX))
                / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let line = serde_json::json!({
            "path": "claraos_gpui_plus_dreadnought",
            "run": run,
            "warmup": run == 0,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "completion_tokens": completion_tokens,
            "decode_tps": decode_tps,
            "error": error,
            "prompt": BENCH_PROMPT,
            "output_ceiling": BENCH_OUTPUT_TOKENS,
            "temperature": 0.0,
        })
        .to_string();
        println!("{line}");
        lines.push(line);
    }
    let _ = cmd_tx.send(BackendCommand::Shutdown).await;
    let _ = worker.await;
    if let Ok(path) = std::env::var("CLARA_BENCH_OUTPUT") {
        std::fs::write(path, format!("{}\n", lines.join("\n")))
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn build_backend_from_config(paths: &ClaraPaths, cfg: &ClaraConfig) -> LlamaCppBackend {
    let max_ctx = cfg.inference.max_context_tokens.max(512);
    let model_path = cfg.inference.default_model.as_ref().map(PathBuf::from);
    let draft_path = cfg.inference.draft_model.as_ref().map(PathBuf::from);
    if let Ok(url) = std::env::var("LLAMA_SERVER_URL")
        .or_else(|_| std::env::var("MINIVLLM_URL"))
        .or_else(|_| std::env::var("DREADNOUGHT_URL"))
    {
        if !url.trim().is_empty() {
            return LlamaCppBackend::connect_existing(url, max_ctx).with_model_info(
                model_path,
                draft_path,
                cfg.inference.spec_enabled,
                cfg.inference.spec_depth,
            );
        }
    }
    if let Some(ref endpoint) = cfg.inference.endpoint {
        if !endpoint.trim().is_empty() {
            return LlamaCppBackend::connect_existing(endpoint.clone(), max_ctx).with_model_info(
                model_path,
                draft_path,
                cfg.inference.spec_enabled,
                cfg.inference.spec_depth,
            );
        }
    }
    if let Ok(mut lc_cfg) = LlamaCppConfig::isolated(&paths.state_dir, model_path.clone(), max_ctx)
    {
        lc_cfg.draft_model.clone_from(&draft_path);
        lc_cfg.spec_enabled = cfg.inference.spec_enabled;
        lc_cfg.spec_depth = cfg.inference.spec_depth;
        if lc_cfg.binary_path.exists() {
            return LlamaCppBackend::new(lc_cfg);
        }
    }
    LlamaCppBackend::connect_existing("http://127.0.0.1:8080", max_ctx).with_model_info(
        model_path,
        draft_path,
        cfg.inference.spec_enabled,
        cfg.inference.spec_depth,
    )
}

struct ActiveStreamHandle {
    request_id: u64,
    cancel_tx: watch::Sender<bool>,
}

#[derive(Default)]
struct DeltaAccumulator {
    text: String,
    chunks: usize,
    pending_chunks: usize,
    first_ttft_ms: Option<f64>,
    had_output: bool,
    done: bool,
}

fn drop_oldest_turn(messages: &mut Vec<ChatMessage>) -> bool {
    let first = usize::from(messages.first().is_some_and(|m| m.role == "system"));
    if first >= messages.len().saturating_sub(1) {
        return false;
    }
    let mut end = first + 1;
    while end < messages.len() - 1 && messages[end].role != "user" {
        end += 1;
    }
    messages.drain(first..end);
    true
}

async fn fit_chat_context(
    backend: &LlamaCppBackend,
    mut messages: Vec<ChatMessage>,
    requested_output: usize,
    request_id: u64,
) -> Result<(Vec<ChatMessage>, usize), String> {
    let mut dropped_turns = 0usize;
    loop {
        let count = backend
            .count_chat_tokens(&messages, Duration::from_secs(5))
            .await
            .map_err(|err| format!("Cannot verify chat context with Dreadnought: {err}"))?;
        let available = count.max_context_tokens.saturating_sub(count.prompt_tokens);
        if available >= requested_output {
            tracing::info!(
                request_id,
                prompt_tokens = count.prompt_tokens,
                context_tokens = count.max_context_tokens,
                reserved_output_tokens = requested_output,
                dropped_turns,
                "chat context budgeted"
            );
            return Ok((messages, requested_output));
        }
        if drop_oldest_turn(&mut messages) {
            dropped_turns += 1;
            continue;
        }
        if available >= 64 {
            tracing::info!(
                request_id,
                prompt_tokens = count.prompt_tokens,
                context_tokens = count.max_context_tokens,
                reserved_output_tokens = available,
                dropped_turns,
                "chat context budgeted with reduced reply ceiling"
            );
            return Ok((messages, available));
        }
        return Err(format!(
            "Chat prompt uses {} of {} context tokens; shorten the persona or increase the verified engine context to reserve a useful reply.",
            count.prompt_tokens, count.max_context_tokens
        ));
    }
}

const LIBRARY_SCAN_TIMEOUT: Duration = Duration::from_secs(30);

struct InFlightGuard(Arc<AtomicBool>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn spawn_library_scan(
    checker: Arc<LibraryAutoChecker>,
    mem: Arc<MemoryEngine>,
    evt_tx: mpsc::Sender<BackendEvent>,
    in_flight: &Arc<AtomicBool>,
) -> Option<tokio::task::JoinHandle<()>> {
    if in_flight
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return None;
    }
    let guard = InFlightGuard(Arc::clone(in_flight));
    Some(tokio::spawn(async move {
        let _guard = guard;
        run_library_scan_and_ingest(checker, mem, evt_tx).await;
    }))
}

async fn run_library_scan_and_ingest(
    checker: Arc<LibraryAutoChecker>,
    mem: Arc<MemoryEngine>,
    evt_tx: mpsc::Sender<BackendEvent>,
) {
    match tokio::time::timeout(
        LIBRARY_SCAN_TIMEOUT,
        tokio::task::spawn_blocking(move || checker.scan_and_ingest(&mem, Utc::now())),
    )
    .await
    {
        Ok(Ok(Ok(report))) => {
            if let Some(summary) = report.summary_message() {
                tracing::info!(summary = %summary, "library autochecker committed documents");
                let _ = evt_tx.send(BackendEvent::LibraryIngested { summary }).await;
            }
        }
        Ok(Ok(Err(err))) => {
            tracing::warn!(%err, "library autochecker scan failed");
        }
        Ok(Err(err)) => {
            tracing::warn!(%err, "library autochecker task panicked or was cancelled");
        }
        Err(_) => {
            tracing::warn!(
                timeout_secs = LIBRARY_SCAN_TIMEOUT.as_secs(),
                "library autochecker scan timed out"
            );
        }
    }
}

fn persist_chat_turn(memory: &MemoryEngine, user_text: Option<&str>, assistant_text: &str) {
    let now = Utc::now();
    let entries = [
        user_text
            .filter(|text| !text.trim().is_empty())
            .map(|text| (Actor::User, format!("User: {text}"))),
        (!assistant_text.trim().is_empty())
            .then(|| (Actor::Clara, format!("Clara: {assistant_text}"))),
    ];
    for (actor, content) in entries.into_iter().flatten() {
        if let Err(err) = memory.write_record(NewMemory {
            memory_class: MemoryClass::Episodic,
            content,
            subject_key: None,
            actor,
            source_provenance: "gpui_chat".into(),
            untrusted_source: false,
            observed_at: now,
            valid_from: None,
            valid_until: None,
            confidence: 1.0,
            verification_status: VerificationStatus::Verified,
            access_class: AccessClass::Internal,
            project_id: None,
            event_id: None,
            idempotency_key: None,
        }) {
            tracing::warn!(%err, "failed to persist chat turn to memory");
        }
    }
}

const RUNTIME_MODE_LABEL: &str = "Runs while ClaraOS is open";

struct LlamaCppBureauExecutor {
    backend: Arc<LlamaCppBackend>,
    model_name: String,
    timeout: Duration,
}

impl LlamaCppBureauExecutor {
    fn new(
        backend: Arc<LlamaCppBackend>,
        model_name: impl Into<String>,
        timeout: Duration,
    ) -> Self {
        Self {
            backend,
            model_name: model_name.into(),
            timeout,
        }
    }
}

impl BureauExecutor for LlamaCppBureauExecutor {
    fn execute_task<'a>(
        &'a self,
        task: &'a StoredBureauTask,
        tool_context: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = clara_bureau::Result<AgentResult>> + Send + 'a>,
    > {
        Box::pin(async move {
            let req = GenerateRequest {
                model: self.model_name.clone(),
                messages: vec![
                    ChatMessage::system(format!(
                        "You are a Bureau {:?} execution context for Clara OS. Produce concise factual findings.",
                        task.spec.role
                    )),
                    ChatMessage::user(format!(
                        "Goal: {}\nContext:\n{}",
                        task.spec.goal, tool_context
                    )),
                ],
                max_tokens: task.spec.max_tokens.min(512),
                temperature: 0.2,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::Background,
                timeout: self.timeout,
            };
            let resp = self
                .backend
                .generate(&req, cancel_rx)
                .await
                .map_err(|e| clara_bureau::BureauError::PolicyViolation(e.to_string()))?;
            Ok(AgentResult {
                task_id: task.spec.id,
                role: task.spec.role,
                summary: resp.content.clone(),
                findings: vec![resp.content],
                suggested_subtasks: Vec::new(),
                tokens_used: resp.usage.total_tokens,
                verified: false,
                critic_notes: None,
            })
        })
    }

    fn verify_result<'a>(
        &'a self,
        _task: &'a StoredBureauTask,
        draft: &'a AgentResult,
        _cancel_rx: watch::Receiver<bool>,
    ) -> clara_bureau::bureau::VerifyFuture<'a> {
        Box::pin(async move {
            if draft.summary.trim().is_empty() {
                return Ok((false, Some("empty summary".to_string())));
            }
            Ok((true, Some("Verified non-empty output".to_string())))
        })
    }
}

fn build_bureau_and_projects(
    paths: &ClaraPaths,
    core_config: &ClaraConfig,
    backend: &Arc<LlamaCppBackend>,
    bureau_store: Option<&Arc<BureauStore>>,
    memory: Option<&Arc<MemoryEngine>>,
    governor: Option<&Arc<AutonomyGovernor>>,
    uto: Option<&Arc<TemporalStore>>,
) -> Option<Arc<ProjectManager>> {
    let bureau = match (bureau_store, memory) {
        (Some(bs), Some(mem)) => {
            let model_name = core_config
                .inference
                .default_model
                .clone()
                .unwrap_or_else(|| "default".to_string());
            let exec = Arc::new(LlamaCppBureauExecutor::new(
                Arc::clone(backend),
                model_name,
                Duration::from_secs(core_config.autonomy.per_item_timeout_secs.max(30)),
            ));
            let mut rt = BureauRuntime::new(Arc::clone(bs), Arc::clone(mem), exec);
            if let Some(gov) = governor {
                rt = rt.with_governor(Arc::clone(gov));
            }
            Some(Arc::new(rt))
        }
        _ => None,
    };
    match (uto, bureau.as_ref()) {
        (Some(u), Some(b)) => ProjectManager::open(
            &paths.data_dir.join("projects.sqlite3"),
            paths.data_dir.join("artifacts"),
            Arc::clone(u),
            Arc::clone(b),
        )
        .ok()
        .map(Arc::new),
        _ => None,
    }
}

#[derive(Clone)]
struct AutonomyRuntimeContext {
    paths: ClaraPaths,
    governor: Option<Arc<AutonomyGovernor>>,
    uto: Option<Arc<TemporalStore>>,
    curiosity: Option<Arc<CuriosityEngine>>,
    projects: Option<Arc<ProjectManager>>,
    observatory: Option<Arc<ObservatoryStore>>,
    last_activity_summary: Arc<StdMutex<String>>,
}

impl AutonomyRuntimeContext {
    fn set_summary(&self, summary: impl Into<String>) {
        if let Ok(mut guard) = self.last_activity_summary.lock() {
            *guard = summary.into();
        }
    }

    fn summary(&self) -> String {
        self.last_activity_summary
            .lock()
            .map_or_else(|_| "Autonomy idle".to_string(), |g| g.clone())
    }
}

fn collect_project_artifacts(
    paths: &ClaraPaths,
    projects: Option<&ProjectManager>,
    project_id: RecordId,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(mgr) = projects {
        if let Ok(list) = mgr.list_artifacts(project_id) {
            for p in list {
                let s = p.display().to_string();
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
    }
    let dir = paths
        .data_dir
        .join("artifacts")
        .join(project_id.to_string());
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                let s = p.display().to_string();
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
    }
    out.sort();
    out
}

fn build_autonomy_snapshot(ctx: &AutonomyRuntimeContext) -> BackendEvent {
    let control_state = ctx
        .governor
        .as_deref()
        .and_then(|g| g.control_state().ok())
        .unwrap_or(AutonomyControlState::Paused);

    let pending_approvals = ctx
        .governor
        .as_deref()
        .and_then(|g| g.pending_approvals().ok())
        .unwrap_or_default()
        .into_iter()
        .map(|rec| PendingApprovalSummary {
            id: rec.id,
            categories: rec
                .categories
                .into_iter()
                .map(|c| match c {
                    ApprovalCategory::Cost => "COST".to_string(),
                    ApprovalCategory::Delete => "DELETE".to_string(),
                })
                .collect(),
            action_kind: rec.action_kind,
            purpose: rec.purpose,
            proposed_effects: rec.proposed_effects,
            created_at: rec.created_at,
        })
        .collect();

    let projects = ctx
        .uto
        .as_deref()
        .and_then(|u| u.list_projects().ok())
        .unwrap_or_default()
        .into_iter()
        .map(|proj| {
            let pid = proj.meta.id;
            let artifacts = collect_project_artifacts(&ctx.paths, ctx.projects.as_deref(), pid);
            let ownership_label = match proj.meta.ownership {
                Ownership::ClaraOwned => "Self-selected".to_string(),
                Ownership::ProtectedUser | Ownership::Shared => "Requested".to_string(),
            };
            let status = if proj.meta.status == RecordStatus::Cancelled {
                "Stopped".to_string()
            } else if proj.meta.status == RecordStatus::Completed {
                "Completed".to_string()
            } else {
                "Active".to_string()
            };
            let next_action = if status == "Completed" {
                "Completed".to_string()
            } else {
                "Advance next milestone".to_string()
            };
            let last_verified_result = artifacts.last().map(|a| format!("Artifact saved: {a}"));
            let evidence_summary = Some(format!("Versioned artifacts: {}", artifacts.len()));
            AutonomyProjectSummary {
                id: pid.to_string(),
                title: proj.title,
                goal: proj.goal,
                ownership_label,
                status,
                next_action,
                last_verified_result,
                artifact_paths: artifacts,
                evidence_summary,
            }
        })
        .collect();

    BackendEvent::AutonomySnapshot {
        control_state,
        projects,
        pending_approvals,
        last_activity_summary: ctx.summary(),
        runtime_mode: RUNTIME_MODE_LABEL.to_string(),
    }
}

async fn emit_autonomy_snapshot(ctx: &AutonomyRuntimeContext, evt_tx: &mpsc::Sender<BackendEvent>) {
    let _ = evt_tx.send(build_autonomy_snapshot(ctx)).await;
}

fn write_governed_project_artifact(
    ctx: &AutonomyRuntimeContext,
    project_id: RecordId,
    filename: &str,
    content: &str,
) -> Result<Option<PathBuf>, String> {
    let Some(ref gov) = ctx.governor else {
        return Err("AutonomyGovernor unavailable".to_string());
    };
    let dir = ctx
        .paths
        .data_dir
        .join("artifacts")
        .join(project_id.to_string());
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let target = dir.join(filename);
    let now = Utc::now();
    let action = EffectfulAction {
        tool_name: "write_governed_artifact".to_string(),
        operation: ActionOperation::VersionedEdit {
            target_id: target.display().to_string(),
            prior_hash: None,
        },
        initiator: ActionInitiator::BackgroundAutonomy,
        capability_available: true,
        explicit_grant: None,
    };
    match gov.evaluate(&action, now).map_err(|e| e.to_string())? {
        GovernorDecision::Allow { .. } => {
            gov.versioned_write(&target, content.as_bytes(), now)
                .map_err(|e| e.to_string())?;
            Ok(Some(target))
        }
        GovernorDecision::ApprovalRequired { reason, .. } => {
            ctx.set_summary(format!(
                "Approval required before writing artifact: {reason}"
            ));
            Ok(None)
        }
        GovernorDecision::EvidenceRequired { reason, .. }
        | GovernorDecision::Unavailable { reason, .. } => Err(reason),
    }
}

fn stop_project_by_id(ctx: &AutonomyRuntimeContext, project_id: &str) {
    let Some(ref uto) = ctx.uto else {
        return;
    };
    let projects = match uto.list_projects() {
        Ok(projects) => projects,
        Err(err) => {
            ctx.set_summary(format!("Warning: failed to list projects: {err}"));
            return;
        }
    };
    let Some(proj) = projects
        .into_iter()
        .find(|p| p.meta.id.to_string() == project_id)
    else {
        return;
    };
    let pid = proj.meta.id;
    let actor = match proj.meta.ownership {
        Ownership::ClaraOwned => Actor::Clara,
        Ownership::ProtectedUser | Ownership::Shared => Actor::User,
    };
    let delete_result = match uto.delete_project(pid, &actor) {
        Ok(()) => Ok(()),
        Err(_) if actor != Actor::User => uto.delete_project(pid, &Actor::User),
        Err(err) => Err(err),
    };
    match delete_result {
        Ok(()) => {
            if let Some(ref mgr) = ctx.projects {
                if let Err(err) = mgr.stop_project(pid, Utc::now()) {
                    if !matches!(err, clara_projects::ProjectError::NotFound(_)) {
                        ctx.set_summary(format!(
                            "Stopped project '{}' in UTO, but ProjectManager stop failed: {err}",
                            proj.title
                        ));
                        return;
                    }
                }
            }
            ctx.set_summary(format!("Stopped project: {}", proj.title));
        }
        Err(err) => ctx.set_summary(format!(
            "Warning: failed to stop project '{}': {err}",
            proj.title
        )),
    }
}

fn parse_proposed_project(raw: &str) -> Option<(String, String)> {
    let mut title = None;
    let mut goal = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed
            .strip_prefix("Title:")
            .or_else(|| trimmed.strip_prefix("TITLE:"))
        {
            let t = rest.trim().trim_matches('"').to_string();
            if !t.is_empty() {
                title = Some(t);
            }
        } else if let Some(rest) = trimmed
            .strip_prefix("Goal:")
            .or_else(|| trimmed.strip_prefix("GOAL:"))
        {
            let g = rest.trim().trim_matches('"').to_string();
            if !g.is_empty() {
                goal = Some(g);
            }
        }
    }
    match (title, goal) {
        (Some(t), Some(g)) => Some((t, g)),
        _ => None,
    }
}

#[allow(clippy::too_many_lines)]
async fn run_autonomy_cycle(
    ctx: AutonomyRuntimeContext,
    backend: Arc<LlamaCppBackend>,
    core_config: ClaraConfig,
    cancel_rx: watch::Receiver<bool>,
    evt_tx: mpsc::Sender<BackendEvent>,
) {
    let now = Utc::now();
    let Some(ref gov) = ctx.governor else {
        return;
    };
    let Some(ref uto) = ctx.uto else {
        return;
    };

    let model = core_config
        .inference
        .default_model
        .clone()
        .unwrap_or_else(|| "default".to_string());
    let policy_section =
        clara_core::config::authoritative_autonomy_policy_section(&core_config.autonomy);
    let max_tokens = core_config.autonomy.per_item_max_tokens.clamp(128, 512);
    let timeout = Duration::from_secs(core_config.autonomy.per_item_timeout_secs.max(30));

    let existing_projects = uto.list_projects().unwrap_or_default();
    let active_projects: Vec<Project> = existing_projects
        .into_iter()
        .filter(|p| {
            !matches!(
                p.meta.status,
                RecordStatus::Completed | RecordStatus::Cancelled | RecordStatus::Deleted
            )
        })
        .collect();

    // Prefer advancing an existing active project (ClaraOwned first).
    let target_project = active_projects
        .iter()
        .find(|p| p.meta.ownership == Ownership::ClaraOwned)
        .or_else(|| active_projects.first())
        .cloned();

    if let Some(proj) = target_project {
        let step_desc = format!("Advance milestone for {}", proj.title);
        let req = GenerateRequest {
            model,
            messages: vec![
                ChatMessage::system(format!(
                    "{policy_section}\n\nProduce a concise, factual progress note and concrete findings for the active project."
                )),
                ChatMessage::user(format!(
                    "Project: {}\nGoal: {}\nCurrent step: {}\nWrite a short, verifiable progress summary in Markdown.",
                    proj.title, proj.goal, step_desc
                )),
            ],
            max_tokens,
            temperature: 0.2,
            stop_token_ids: Vec::new(),
            priority: InferencePriority::Background,
            timeout,
        };
        match backend.generate(&req, cancel_rx).await {
            Ok(resp) if !resp.content.trim().is_empty() => {
                let body = format!(
                    "# {}\n\nStep: {}\nRecorded: {}\n\n{}\n",
                    proj.title,
                    step_desc,
                    now.to_rfc3339(),
                    resp.content.trim()
                );
                match write_governed_project_artifact(&ctx, proj.meta.id, "progress.md", &body) {
                    Ok(Some(path)) => {
                        if let Ok(work) = gov.create_work_record(
                            &proj.meta.id.to_string(),
                            &step_desc,
                            WorkStatus::Attempted,
                            ProvenanceKind::Factual,
                            now,
                        ) {
                            let _ = gov.verify_completion(
                                &work.id,
                                &ExecutionEvidence {
                                    execution_id: format!("auto-{}", now.timestamp()),
                                    tool_name: "write_governed_artifact".to_string(),
                                    observed_outcome: format!("Wrote {}", path.display()),
                                    artifact_ref: Some(path.display().to_string()),
                                    source_ref: Some(proj.title.clone()),
                                    verified: true,
                                    timestamp: Utc::now(),
                                },
                            );
                        }
                        if let Some(ref obs) = ctx.observatory {
                            let _ = obs.record(NewObservation {
                                recorded_at: Utc::now(),
                                origin: BehaviorOrigin::AutonomousChoice,
                                category: ObservationCategory::ProjectOutcome,
                                actor: Actor::Clara,
                                summary: format!("Advanced '{}': {}", proj.title, step_desc),
                                tokens_cost: resp.usage.total_tokens as u64,
                            });
                        }
                        let _ = gov.store().record_background_cycle(Utc::now(), true);
                        ctx.set_summary(format!("Advanced '{}' ({})", proj.title, step_desc));
                    }
                    Ok(None) => {
                        let _ = gov.store().record_background_cycle(Utc::now(), false);
                    }
                    Err(err) => {
                        let _ = gov.store().record_background_cycle(Utc::now(), false);
                        ctx.set_summary(format!("Autonomy artifact skipped: {err}"));
                    }
                }
            }
            Ok(_) => {
                let _ = gov.store().record_background_cycle(Utc::now(), false);
                ctx.set_summary("Background cycle produced empty output; no work recorded.");
            }
            Err(InferenceError::Cancelled) => {
                let _ = gov.store().record_background_cycle(Utc::now(), false);
                ctx.set_summary("Background autonomy preempted by user chat.");
            }
            Err(err) => {
                let _ = gov.store().record_background_cycle(Utc::now(), false);
                ctx.set_summary(format!("Background cycle skipped: {err}"));
            }
        }
        emit_autonomy_snapshot(&ctx, &evt_tx).await;
        return;
    }

    // No active project yet: respect max_active_projects cap before proposing a new self-selected one.
    if active_projects.len() >= core_config.autonomy.max_active_projects.max(1) {
        let _ = gov.store().record_background_cycle(Utc::now(), false);
        ctx.set_summary("Active project limit reached; waiting for completion.");
        emit_autonomy_snapshot(&ctx, &evt_tx).await;
        return;
    }

    if let Some(ref cur) = ctx.curiosity {
        let _ = cur.form_interests_from_memory_gaps(now);
    }

    let req = GenerateRequest {
        model,
        messages: vec![
            ChatMessage::system(format!(
                "{policy_section}\n\nPropose one concrete, local, zero-cost research or engineering project you can pursue independently."
            )),
            ChatMessage::user(
                "Reply with exactly two lines:\nTitle: <concise project title>\nGoal: <one-sentence verifiable goal>",
            ),
        ],
        max_tokens: max_tokens.min(256),
        temperature: 0.3,
        stop_token_ids: Vec::new(),
        priority: InferencePriority::Background,
        timeout,
    };

    match backend.generate(&req, cancel_rx).await {
        Ok(resp) => {
            if let Some((title, goal)) = parse_proposed_project(&resp.content) {
                let proj_id = if let (Some(ref cur), Some(ref mgr)) =
                    (&ctx.curiosity, &ctx.projects)
                {
                    match cur.propose_candidate(
                        &title,
                        &goal,
                        vec!["autonomous".into(), "self-selected".into()],
                        0.8,
                        now,
                    ) {
                        Ok(interest) => match mgr.propose_from_interest(
                            cur,
                            &interest,
                            &[ProjectTaskNode {
                                title: format!("Initial investigation: {title}"),
                                role: BureauRole::Researcher,
                                estimated_minutes: 20,
                                depends_on_indices: Vec::new(),
                            }],
                            1000,
                            now,
                        ) {
                            Ok(p) => Some(p.id),
                            Err(err) => {
                                ctx.set_summary(format!(
                                    "Autonomy proposal '{title}' skipped: {err}"
                                ));
                                None
                            }
                        },
                        Err(err) => {
                            ctx.set_summary(format!(
                                "Autonomy proposal '{title}' rejected by curiosity: {err}"
                            ));
                            None
                        }
                    }
                } else {
                    let mut meta = RecordMeta::new(Ownership::ClaraOwned, Actor::Clara, now);
                    let id = meta.id;
                    meta.project_id = Some(id);
                    let _ = uto.create_project(&Project {
                        meta,
                        title: title.clone(),
                        goal: goal.clone(),
                        termination_condition: Some("Initial milestone artifact written".into()),
                    });
                    Some(id)
                };

                if let Some(proj_id) = proj_id {
                    let brief = format!(
                        "# {title}\n\nGoal: {goal}\n\nProposed: {}\n",
                        now.to_rfc3339()
                    );
                    let _ = write_governed_project_artifact(&ctx, proj_id, "brief.md", &brief);
                    if let Some(ref obs) = ctx.observatory {
                        let _ = obs.record(NewObservation {
                            recorded_at: Utc::now(),
                            origin: BehaviorOrigin::AutonomousChoice,
                            category: ObservationCategory::InterestFormation,
                            actor: Actor::Clara,
                            summary: format!("Started self-selected project: {title}"),
                            tokens_cost: resp.usage.total_tokens as u64,
                        });
                    }
                    let _ = gov.store().record_background_cycle(Utc::now(), true);
                    ctx.set_summary(format!("Started self-selected project: {title}"));
                } else {
                    let _ = gov.store().record_background_cycle(Utc::now(), false);
                }
            } else {
                let _ = gov.store().record_background_cycle(Utc::now(), false);
                ctx.set_summary("Background cycle idle: no new project proposed.");
            }
        }
        Err(InferenceError::Cancelled) => {
            let _ = gov.store().record_background_cycle(Utc::now(), false);
            ctx.set_summary("Background autonomy preempted by user chat.");
        }
        Err(err) => {
            let _ = gov.store().record_background_cycle(Utc::now(), false);
            ctx.set_summary(format!("Background cycle skipped: {err}"));
        }
    }

    emit_autonomy_snapshot(&ctx, &evt_tx).await;
}

async fn run_backend_loop(
    paths: ClaraPaths,
    core_config: ClaraConfig,
    cmd_rx: mpsc::Receiver<BackendCommand>,
    evt_tx: mpsc::Sender<BackendEvent>,
    shutdown_rx: watch::Receiver<bool>,
) {
    run_backend_loop_with_backend(paths, core_config, cmd_rx, evt_tx, shutdown_rx, None).await;
}

#[allow(clippy::too_many_lines)]
async fn run_backend_loop_with_backend(
    paths: ClaraPaths,
    mut core_config: ClaraConfig,
    mut cmd_rx: mpsc::Receiver<BackendCommand>,
    evt_tx: mpsc::Sender<BackendEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
    prestarted_backend: Option<Arc<LlamaCppBackend>>,
) {
    let supervisor = SupervisorStore::open(&paths.data_dir.join("supervisor.sqlite3"))
        .ok()
        .map(Arc::new);
    let memory = match MemoryEngine::open(
        &paths.data_dir.join("memory.sqlite3"),
        Arc::new(LexicalHashEmbedder::default()),
    ) {
        Ok(engine) => {
            if let Err(err) = engine.supersede_obsolete_permission_denials(Utc::now()) {
                tracing::warn!(%err, "failed to supersede obsolete permission denials");
            }
            Some(Arc::new(engine))
        }
        Err(err) => {
            tracing::warn!(%err, "failed to open memory store");
            None
        }
    };
    let mut backend = prestarted_backend
        .unwrap_or_else(|| Arc::new(build_backend_from_config(&paths, &core_config)));
    let active_stream: Arc<Mutex<Option<ActiveStreamHandle>>> = Arc::new(Mutex::new(None));

    let governor_store = GovernorStore::open(&paths.data_dir.join("governor.sqlite3"))
        .ok()
        .map(Arc::new);
    let governor = governor_store
        .as_ref()
        .map(|s| Arc::new(AutonomyGovernor::new(Arc::clone(s))));
    let uto = TemporalStore::open(&paths.data_dir.join("uto.sqlite3"))
        .ok()
        .map(Arc::new);
    let bureau_store = BureauStore::open(&paths.data_dir.join("bureau.sqlite3"))
        .ok()
        .map(Arc::new);
    let observatory = ObservatoryStore::open(&paths.data_dir.join("observatory.sqlite3"))
        .ok()
        .map(Arc::new);
    let library_checker = LibraryAutoChecker::open(
        &paths.data_dir.join("library_checker.sqlite3"),
        default_library_dir(),
    )
    .ok()
    .map(Arc::new);
    let library_scan_in_flight = Arc::new(AtomicBool::new(false));
    let mut library_scan_task =
        if let (Some(ref checker), Some(ref mem)) = (&library_checker, &memory) {
            spawn_library_scan(
                Arc::clone(checker),
                Arc::clone(mem),
                evt_tx.clone(),
                &library_scan_in_flight,
            )
        } else {
            None
        };
    let curiosity = memory.as_ref().and_then(|mem| {
        CuriosityEngine::open(
            &paths.data_dir.join("curiosity.sqlite3"),
            Arc::clone(mem),
            CuriosityPolicy::default(),
        )
        .ok()
        .map(Arc::new)
    });
    let projects = build_bureau_and_projects(
        &paths,
        &core_config,
        &backend,
        bureau_store.as_ref(),
        memory.as_ref(),
        governor.as_ref(),
        uto.as_ref(),
    );

    let mut autonomy_ctx = AutonomyRuntimeContext {
        paths: paths.clone(),
        governor: governor.clone(),
        uto: uto.clone(),
        curiosity: curiosity.clone(),
        projects: projects.clone(),
        observatory: observatory.clone(),
        last_activity_summary: Arc::new(StdMutex::new(
            "Autonomy standing by while ClaraOS is open.".to_string(),
        )),
    };
    let active_autonomy_cancel: Arc<Mutex<Option<watch::Sender<bool>>>> =
        Arc::new(Mutex::new(None));
    let mut autonomy_task: Option<tokio::task::JoinHandle<()>> = None;

    // Initial probes on startup.
    let mut health_probe = Some(spawn_health_probe(
        Arc::clone(&backend),
        supervisor.clone(),
        core_config.clone(),
        evt_tx.clone(),
    ));
    let mut resource_probe = Some(spawn_resource_probe(evt_tx.clone()));
    emit_autonomy_snapshot(&autonomy_ctx, &evt_tx).await;

    let mut autonomy_tick = tokio::time::interval(Duration::from_secs(10));
    autonomy_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the immediate first tick so startup tests don't trigger a cycle at t=0.
    autonomy_tick.tick().await;

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let cmd = tokio::select! {
            biased;
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
                continue;
            }
            maybe_cmd = cmd_rx.recv() => {
                let Some(cmd) = maybe_cmd else {
                    break;
                };
                cmd
            }
            _ = autonomy_tick.tick() => {
                if let (Some(ref checker), Some(ref mem)) = (&library_checker, &memory) {
                    if library_scan_task
                        .as_ref()
                        .is_none_or(tokio::task::JoinHandle::is_finished)
                    {
                        if let Some(handle) = spawn_library_scan(
                            Arc::clone(checker),
                            Arc::clone(mem),
                            evt_tx.clone(),
                            &library_scan_in_flight,
                        ) {
                            library_scan_task = Some(handle);
                        }
                    }
                }
                let emergency_stopped = supervisor
                    .as_deref()
                    .and_then(|s| s.is_emergency_stopped().ok())
                    .unwrap_or(false);
                let chat_active = active_stream.lock().await.is_some();
                let cycle_running = autonomy_task
                    .as_ref()
                    .is_some_and(|t| !t.is_finished());

                if !emergency_stopped
                    && !chat_active
                    && !cycle_running
                    && core_config.autonomy.enabled
                {
                    if let Some(ref gov) = governor {
                        let enabled = gov
                            .control_state()
                            .is_ok_and(|s| s == AutonomyControlState::Enabled);
                        if enabled {
                            if let Ok((last_user, last_cycle, _)) = gov.store().timing_state() {
                                let now = Utc::now();
                                let min_inactivity = i64::try_from(
                                    core_config.autonomy.inactivity_eligibility_secs,
                                )
                                .unwrap_or(60);
                                let min_interval = i64::try_from(
                                    core_config.autonomy.background_cycle_interval_secs,
                                )
                                .unwrap_or(300);
                                let inactivity_ok = last_user
                                    .is_none_or(|t| (now - t).num_seconds() >= min_inactivity);
                                let cooldown_ok = last_cycle
                                    .is_none_or(|t| (now - t).num_seconds() >= min_interval);
                                if inactivity_ok && cooldown_ok {
                                    let (cancel_tx, cancel_rx) = watch::channel(false);
                                    *active_autonomy_cancel.lock().await = Some(cancel_tx);
                                    let ctx_clone = autonomy_ctx.clone();
                                    let backend_clone = Arc::clone(&backend);
                                    let cfg_clone = core_config.clone();
                                    let evt_clone = evt_tx.clone();
                                    let cancel_holder = Arc::clone(&active_autonomy_cancel);
                                    autonomy_task = Some(tokio::spawn(async move {
                                        run_autonomy_cycle(
                                            ctx_clone,
                                            backend_clone,
                                            cfg_clone,
                                            cancel_rx,
                                            evt_clone,
                                        )
                                        .await;
                                        *cancel_holder.lock().await = None;
                                    }));
                                }
                            }
                        }
                    }
                }
                continue;
            }
        };

        match cmd {
            BackendCommand::Shutdown => {
                break;
            }
            BackendCommand::RefreshHealth => {
                if health_probe
                    .as_ref()
                    .is_none_or(tokio::task::JoinHandle::is_finished)
                {
                    health_probe = Some(spawn_health_probe(
                        Arc::clone(&backend),
                        supervisor.clone(),
                        core_config.clone(),
                        evt_tx.clone(),
                    ));
                }
            }
            BackendCommand::RefreshResources => {
                if resource_probe
                    .as_ref()
                    .is_none_or(tokio::task::JoinHandle::is_finished)
                {
                    resource_probe = Some(spawn_resource_probe(evt_tx.clone()));
                }
            }
            BackendCommand::Configure {
                core_config: new_cfg,
            } => {
                core_config = *new_cfg;
                backend = Arc::new(build_backend_from_config(&paths, &core_config));
                autonomy_ctx.projects = build_bureau_and_projects(
                    &paths,
                    &core_config,
                    &backend,
                    bureau_store.as_ref(),
                    memory.as_ref(),
                    governor.as_ref(),
                    uto.as_ref(),
                );
                if let Some(probe) = health_probe.take() {
                    probe.abort();
                }
                health_probe = Some(spawn_health_probe(
                    Arc::clone(&backend),
                    supervisor.clone(),
                    core_config.clone(),
                    evt_tx.clone(),
                ));
                emit_autonomy_snapshot(&autonomy_ctx, &evt_tx).await;
            }
            BackendCommand::SetAutonomyState(state) => {
                if let Some(ref gov) = governor {
                    if let Err(err) = gov.set_control_state(state, Utc::now()) {
                        autonomy_ctx.set_summary(format!("Failed to update autonomy state: {err}"));
                    } else {
                        autonomy_ctx.set_summary(match state {
                            AutonomyControlState::Enabled => {
                                "Autonomy enabled (runs while ClaraOS is open)."
                            }
                            AutonomyControlState::Paused => "Autonomy paused by user.",
                            AutonomyControlState::Stopped => "Autonomy stopped by user.",
                        });
                    }
                }
                if state != AutonomyControlState::Enabled {
                    if let Some(tx) = active_autonomy_cancel.lock().await.take() {
                        let _ = tx.send(true);
                    }
                }
                emit_autonomy_snapshot(&autonomy_ctx, &evt_tx).await;
            }
            BackendCommand::DecideApproval {
                approval_id,
                approve,
            } => {
                if let Some(ref gov) = governor {
                    match gov.decide_approval(&approval_id, approve, "David", Utc::now()) {
                        Ok(rec) => {
                            let verb = if approve { "Approved" } else { "Declined" };
                            autonomy_ctx.set_summary(format!("{verb} request: {}", rec.purpose));
                        }
                        Err(err) => {
                            autonomy_ctx.set_summary(format!("Approval decision failed: {err}"));
                        }
                    }
                }
                emit_autonomy_snapshot(&autonomy_ctx, &evt_tx).await;
            }
            BackendCommand::StopProject(project_id) => {
                stop_project_by_id(&autonomy_ctx, &project_id);
                emit_autonomy_snapshot(&autonomy_ctx, &evt_tx).await;
            }
            BackendCommand::RefreshAutonomy => {
                emit_autonomy_snapshot(&autonomy_ctx, &evt_tx).await;
            }
            BackendCommand::ToggleEmergencyStop => {
                if let Some(ref sup) = supervisor {
                    let current = sup.is_emergency_stopped().unwrap_or(false);
                    let current_lifecycle = sup
                        .get_lifecycle_state()
                        .ok()
                        .flatten()
                        .unwrap_or(LifecycleState::Idle);
                    let next = !current;
                    let now = Utc::now();
                    let mut err = sup
                        .set_emergency_stop(next, now)
                        .err()
                        .map(|e| e.to_string());
                    if next {
                        if let Some(active) = active_stream.lock().await.take() {
                            let _ = active.cancel_tx.send(true);
                        }
                        if let Some(tx) = active_autonomy_cancel.lock().await.take() {
                            let _ = tx.send(true);
                        }
                        let _ = sup.cancel_all_active_events();
                        if let Err(e) = sup.set_lifecycle_state(
                            Some(current_lifecycle),
                            LifecycleState::Suspended,
                            Some("gpui emergency stop"),
                            now,
                        ) {
                            if err.is_none() {
                                err = Some(e.to_string());
                            }
                        }
                    } else if let Err(e) = sup.set_lifecycle_state(
                        Some(current_lifecycle),
                        LifecycleState::Idle,
                        Some("gpui emergency stop cleared"),
                        now,
                    ) {
                        if err.is_none() {
                            err = Some(e.to_string());
                        }
                    }
                    let lifecycle = sup
                        .get_lifecycle_state()
                        .ok()
                        .flatten()
                        .unwrap_or(LifecycleState::Idle);
                    let _ = evt_tx
                        .send(BackendEvent::EmergencyStopUpdated {
                            active: sup.is_emergency_stopped().unwrap_or(next),
                            lifecycle_state: lifecycle,
                            error: err,
                        })
                        .await;
                } else {
                    let _ = evt_tx
                        .send(BackendEvent::EmergencyStopUpdated {
                            active: false,
                            lifecycle_state: LifecycleState::Idle,
                            error: Some("Supervisor store unavailable".to_string()),
                        })
                        .await;
                }
            }
            BackendCommand::CancelChat { request_id } => {
                let guard = active_stream.lock().await;
                if let Some(ref active) = *guard {
                    if active.request_id == request_id {
                        let _ = active.cancel_tx.send(true);
                    }
                }
            }
            BackendCommand::SendChat {
                request_id,
                model,
                messages,
                max_tokens,
                temperature,
            } => {
                // Record user chat activity and immediately preempt any background autonomy inference.
                if let Some(ref gov) = governor {
                    let _ = gov.store().record_user_activity(Utc::now());
                }
                if let Some(tx) = active_autonomy_cancel.lock().await.take() {
                    let _ = tx.send(true);
                }

                if let Some(ref sup) = supervisor {
                    if sup.is_emergency_stopped().unwrap_or(false) {
                        let _ = evt_tx
                            .send(BackendEvent::StreamFailed {
                                request_id,
                                error: "Supervisor Emergency Stop is active".to_string(),
                                had_partial_output: false,
                            })
                            .await;
                        continue;
                    }
                }

                let (cancel_tx, cancel_rx) = watch::channel(false);
                *active_stream.lock().await = Some(ActiveStreamHandle {
                    request_id,
                    cancel_tx,
                });

                let backend_clone = Arc::clone(&backend);
                let evt_clone = evt_tx.clone();
                let active_clone = Arc::clone(&active_stream);
                let memory_clone = memory.clone();
                let user_turn = messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .map(|m| m.content.clone());

                tokio::spawn(async move {
                    let (messages, max_tokens) =
                        if std::env::var("CLARA_STRICT_CONTEXT").is_ok_and(|value| value == "1") {
                            match fit_chat_context(&backend_clone, messages, max_tokens, request_id)
                                .await
                            {
                                Ok(fitted) => fitted,
                                Err(error) => {
                                    let mut guard = active_clone.lock().await;
                                    if guard.as_ref().is_some_and(|a| a.request_id == request_id) {
                                        *guard = None;
                                    }
                                    let _ = evt_clone
                                        .send(BackendEvent::StreamFailed {
                                            request_id,
                                            error,
                                            had_partial_output: false,
                                        })
                                        .await;
                                    return;
                                }
                            }
                        } else {
                            (messages, max_tokens)
                        };
                    let req = GenerateRequest {
                        model,
                        messages,
                        max_tokens,
                        temperature,
                        stop_token_ids: Vec::new(),
                        priority: InferencePriority::UserInterrupt,
                        timeout: Duration::from_secs(180),
                    };

                    // Keep text in one owned accumulator; notifications coalesce when the UI is slow.
                    let deltas = Arc::new(StdMutex::new(DeltaAccumulator::default()));
                    let delta_notify = Arc::new(Notify::new());
                    let batch_deltas = Arc::clone(&deltas);
                    let batch_notify = Arc::clone(&delta_notify);
                    let evt_batch = evt_clone.clone();
                    let batcher = tokio::spawn(async move {
                        let mut interval = tokio::time::interval(Duration::from_millis(20));
                        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                        loop {
                            tokio::select! {
                                () = batch_notify.notified() => {}
                                _ = interval.tick() => {}
                            }
                            let (text, chunks, first_ttft, had_output, done) = {
                                let mut pending = batch_deltas
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                pending.pending_chunks = 0;
                                (
                                    std::mem::take(&mut pending.text),
                                    pending.chunks,
                                    pending.first_ttft_ms,
                                    pending.had_output,
                                    pending.done,
                                )
                            };
                            if !text.is_empty() {
                                let _ = evt_batch
                                    .send(BackendEvent::StreamDelta {
                                        request_id,
                                        text_delta: text,
                                        tokens_so_far: chunks,
                                        ttft_ms: first_ttft,
                                    })
                                    .await;
                            }
                            if done {
                                break (had_output, chunks, first_ttft);
                            }
                        }
                    });

                    let started = Instant::now();
                    let stream_res = backend_clone
                        .generate_stream(&req, cancel_rx, |delta| {
                            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                            let should_notify = {
                                let mut pending = deltas
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                pending.chunks += 1;
                                pending.pending_chunks += 1;
                                if !delta.text.is_empty() {
                                    pending.had_output = true;
                                    if pending.first_ttft_ms.is_none() {
                                        pending.first_ttft_ms = Some(elapsed);
                                    }
                                    pending.text.push_str(&delta.text);
                                }
                                pending.pending_chunks >= 16
                            };
                            if should_notify {
                                delta_notify.notify_one();
                            }
                        })
                        .await;
                    deltas
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .done = true;
                    delta_notify.notify_one();
                    let (had_output, last_tokens, first_ttft) =
                        batcher.await.unwrap_or((false, 0, None));

                    {
                        let mut guard = active_clone.lock().await;
                        if guard.as_ref().is_some_and(|a| a.request_id == request_id) {
                            *guard = None;
                        }
                    }

                    match stream_res {
                        Ok(resp) => {
                            if let Some(ref mem) = memory_clone {
                                let mem = Arc::clone(mem);
                                let user_turn = user_turn.clone();
                                let assistant_text = resp.content.clone();
                                let _ = tokio::task::spawn_blocking(move || {
                                    persist_chat_turn(&mem, user_turn.as_deref(), &assistant_text);
                                })
                                .await;
                            }
                            let ttft = if resp.ttft_ms > 0.0 {
                                Some(resp.ttft_ms)
                            } else {
                                first_ttft
                            };
                            let _ = evt_clone
                                .send(BackendEvent::StreamCompleted {
                                    request_id,
                                    tokens_generated: resp.usage.completion_tokens,
                                    ttft_ms: ttft,
                                    total_ms: resp.total_ms,
                                })
                                .await;
                        }
                        Err(InferenceError::Cancelled) => {
                            let _ = evt_clone
                                .send(BackendEvent::StreamCancelled {
                                    request_id,
                                    partial_tokens: last_tokens,
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = evt_clone
                                .send(BackendEvent::StreamFailed {
                                    request_id,
                                    error: err.to_string(),
                                    had_partial_output: had_output,
                                })
                                .await;
                        }
                    }
                });
            }
        }
    }

    if let Some(probe) = health_probe.take() {
        probe.abort();
    }
    if let Some(probe) = resource_probe.take() {
        probe.abort();
    }
    if let Some(active) = active_stream.lock().await.take() {
        let _ = active.cancel_tx.send(true);
    }
    if let Some(tx) = active_autonomy_cancel.lock().await.take() {
        let _ = tx.send(true);
    }
    if let Some(task) = library_scan_task.take() {
        task.abort();
    }
    if let Some(task) = autonomy_task.take() {
        task.abort();
    }
}

fn spawn_health_probe(
    backend: Arc<LlamaCppBackend>,
    supervisor: Option<Arc<SupervisorStore>>,
    core_config: ClaraConfig,
    evt_tx: mpsc::Sender<BackendEvent>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if tokio::time::timeout(
            Duration::from_secs(2),
            emit_health_snapshot(&backend, supervisor.as_deref(), &core_config, &evt_tx),
        )
        .await
        .is_err()
        {
            let _ = evt_tx.try_send(BackendEvent::HealthUpdated {
                connected: false,
                model_id: core_config.inference.default_model,
                speculative_enabled: false,
                spec_depth: core_config.inference.spec_depth,
                radix_hit_rate: None,
                kv_free_pages: None,
                kv_utilization_ratio: None,
                emergency_stopped: supervisor
                    .as_deref()
                    .and_then(|s| s.is_emergency_stopped().ok())
                    .unwrap_or(false),
                lifecycle_state: LifecycleState::Idle,
                error: Some("llama.cpp health probe timed out after 2 seconds".to_string()),
            });
        }
    })
}

fn spawn_resource_probe(evt_tx: mpsc::Sender<BackendEvent>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        if let Ok(resources) =
            tokio::time::timeout(Duration::from_secs(2), sample_host_resources()).await
        {
            let _ = evt_tx.send(BackendEvent::ResourcesUpdated(resources)).await;
        }
    })
}

async fn emit_health_snapshot(
    backend: &LlamaCppBackend,
    supervisor: Option<&SupervisorStore>,
    core_config: &ClaraConfig,
    evt_tx: &mpsc::Sender<BackendEvent>,
) {
    let emergency_stopped = supervisor
        .and_then(|s| s.is_emergency_stopped().ok())
        .unwrap_or(false);
    let lifecycle_state = supervisor
        .and_then(|s| s.get_lifecycle_state().ok().flatten())
        .unwrap_or(LifecycleState::Idle);

    match backend.health().await {
        Ok(health) => {
            let telem = backend.telemetry().await.ok();
            let spec_active = health.draft_model.is_some()
                && !health
                    .speculation_status
                    .as_deref()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("disabled");
            let _ = evt_tx
                .send(BackendEvent::HealthUpdated {
                    connected: true,
                    model_id: health
                        .target_model
                        .or_else(|| core_config.inference.default_model.clone()),
                    speculative_enabled: spec_active,
                    spec_depth: core_config.inference.spec_depth,
                    radix_hit_rate: telem.as_ref().map(|t| t.radix_hit_rate),
                    kv_free_pages: telem.as_ref().map(|t| t.kv_free_pages),
                    kv_utilization_ratio: telem.as_ref().map(|t| t.kv_utilization_ratio),
                    emergency_stopped,
                    lifecycle_state,
                    error: None,
                })
                .await;
        }
        Err(err) => {
            let _ = evt_tx
                .send(BackendEvent::HealthUpdated {
                    connected: false,
                    model_id: core_config.inference.default_model.clone(),
                    speculative_enabled: core_config.inference.spec_enabled,
                    spec_depth: core_config.inference.spec_depth,
                    radix_hit_rate: None,
                    kv_free_pages: None,
                    kv_utilization_ratio: None,
                    emergency_stopped,
                    lifecycle_state,
                    error: Some(err.to_string()),
                })
                .await;
        }
    }
}

async fn sample_host_resources() -> HostResources {
    let (ram_used_mib, ram_available_mib, ram_total_mib) = read_proc_meminfo_mib();
    let (vram_used_mib, vram_free_mib, vram_total_mib) =
        query_nvidia_vram_mib_with(Path::new("nvidia-smi"), Duration::from_secs(2)).await;
    HostResources {
        ram_used_mib,
        ram_available_mib,
        ram_total_mib,
        vram_used_mib,
        vram_free_mib,
        vram_total_mib,
    }
}

fn read_proc_meminfo_mib() -> (Option<u64>, Option<u64>, Option<u64>) {
    let Ok(contents) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None, None);
    };
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        }
    }
    match (total_kib, avail_kib) {
        (Some(total), Some(avail)) => {
            let used = total.saturating_sub(avail);
            (Some(used / 1024), Some(avail / 1024), Some(total / 1024))
        }
        _ => (None, None, None),
    }
}

async fn query_nvidia_vram_mib_with(
    executable: &Path,
    deadline: Duration,
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let command = tokio::process::Command::new(executable)
        .args([
            "--query-gpu=memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .kill_on_drop(true)
        .output();
    let Ok(Ok(output)) = tokio::time::timeout(deadline, command).await else {
        return (None, None, None);
    };
    if !output.status.success() {
        return (None, None, None);
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut used_sum = 0u64;
    let mut free_sum = 0u64;
    let mut total_sum = 0u64;
    let mut count = 0usize;
    for line in stdout.lines() {
        let mut parts = line.split(',').map(|s| s.trim().parse::<u64>().ok());
        if let (Some(Some(u)), Some(Some(f)), Some(Some(t))) =
            (parts.next(), parts.next(), parts.next())
        {
            used_sum = used_sum.saturating_add(u);
            free_sum = free_sum.saturating_add(f);
            total_sum = total_sum.saturating_add(t);
            count += 1;
        }
    }
    if count == 0 {
        (None, None, None)
    } else {
        (Some(used_sum), Some(free_sum), Some(total_sum))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn context_pruning_preserves_system_and_latest_user_turn() {
        let mut messages = vec![
            ChatMessage::system("persona"),
            ChatMessage::user("older question"),
            ChatMessage::assistant("older answer"),
            ChatMessage::user("latest question"),
        ];
        assert!(drop_oldest_turn(&mut messages));
        assert_eq!(
            messages,
            vec![
                ChatMessage::system("persona"),
                ChatMessage::user("latest question"),
            ]
        );
        assert!(!drop_oldest_turn(&mut messages));
    }

    #[tokio::test]
    async fn context_budget_prunes_old_turns_before_reducing_reply_capacity() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            for prompt_tokens in [90usize, 50usize] {
                // /apply-template
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0u8; 4096];
                let _ = socket.read(&mut request).await;
                let body = r#"{"prompt":"chat"}"#;
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                socket.write_all(headers.as_bytes()).await.unwrap();
                socket.write_all(body.as_bytes()).await.unwrap();

                // /tokenize
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0u8; 4096];
                let _ = socket.read(&mut request).await;
                let tokens = vec![1u32; prompt_tokens];
                let body = format!("{{\"tokens\":{}}}", serde_json::to_string(&tokens).unwrap());
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                socket.write_all(headers.as_bytes()).await.unwrap();
                socket.write_all(body.as_bytes()).await.unwrap();
            }
        });
        let backend = LlamaCppBackend::connect_existing(endpoint, 100);
        let messages = vec![
            ChatMessage::system("persona"),
            ChatMessage::user("old"),
            ChatMessage::assistant("answer"),
            ChatMessage::user("latest"),
        ];
        let (fitted, output) = fit_chat_context(&backend, messages, 30, 1).await.unwrap();
        assert_eq!(output, 30);
        assert_eq!(
            fitted,
            vec![ChatMessage::system("persona"), ChatMessage::user("latest"),]
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn context_budget_rejects_essential_prompt_with_no_reply_room() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            // /apply-template
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            let _ = socket.read(&mut request).await;
            let body = r#"{"prompt":"chat"}"#;
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            socket.write_all(headers.as_bytes()).await.unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();

            // /tokenize
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 4096];
            let _ = socket.read(&mut request).await;
            let tokens = vec![1u32; 95];
            let body = format!("{{\"tokens\":{}}}", serde_json::to_string(&tokens).unwrap());
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            socket.write_all(headers.as_bytes()).await.unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();
        });
        let backend = LlamaCppBackend::connect_existing(endpoint, 100);
        let result = fit_chat_context(
            &backend,
            vec![ChatMessage::system("persona"), ChatMessage::user("latest")],
            30,
            1,
        )
        .await;
        assert!(result.unwrap_err().contains("shorten the persona"));
        server.await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stalled_resource_command_has_a_deadline() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let executable = tmp.path().join("slow-nvidia-smi");
        std::fs::write(&executable, "#!/bin/sh\nsleep 1\n").unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();
        let started = Instant::now();
        let result = query_nvidia_vram_mib_with(&executable, Duration::from_millis(50)).await;
        assert_eq!(result, (None, None, None));
        assert!(started.elapsed() < Duration::from_millis(400));
    }

    #[tokio::test]
    async fn stalled_health_does_not_delay_chat_dispatch() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut request = [0u8; 4096];
                    let n = socket.read(&mut request).await.unwrap_or(0);
                    let path = String::from_utf8_lossy(&request[..n]);
                    if path.contains("GET /health") {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        return;
                    }
                    if path.contains("POST /v1/chat/completions") {
                        let body = b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n";
                        let headers = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n", body.len());
                        let _ = socket.write_all(headers.as_bytes()).await;
                        let _ = socket.write_all(body).await;
                    }
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let paths = ClaraPaths {
            config_dir: tmp.path().join("config"),
            data_dir: tmp.path().join("data"),
            state_dir: tmp.path().join("state"),
            cache_dir: tmp.path().join("cache"),
            config_file: tmp.path().join("config/clara.toml"),
        };
        paths.ensure_dirs().unwrap();
        let mut config = ClaraConfig::default();
        config.inference.endpoint = Some(endpoint);
        let (cmd_tx, cmd_rx) = mpsc::channel(8);
        let (evt_tx, mut evt_rx) = mpsc::channel(8);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker = tokio::spawn(run_backend_loop(paths, config, cmd_rx, evt_tx, shutdown_rx));

        cmd_tx
            .send(BackendCommand::SendChat {
                request_id: 1,
                model: "test".to_string(),
                messages: vec![ChatMessage::user("hello")],
                max_tokens: 8,
                temperature: 0.0,
            })
            .await
            .unwrap();
        let completed = tokio::time::timeout(Duration::from_millis(350), async {
            loop {
                if matches!(
                    evt_rx.recv().await,
                    Some(BackendEvent::StreamCompleted { request_id: 1, .. })
                ) {
                    break;
                }
            }
        })
        .await;
        assert!(
            completed.is_ok(),
            "chat was blocked by a stalled health probe"
        );
        let _ = cmd_tx.send(BackendCommand::Shutdown).await;
        worker.abort();
        server.abort();
    }

    #[tokio::test]
    async fn slow_ui_consumer_receives_every_stream_delta() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut request = [0u8; 4096];
                    let n = socket.read(&mut request).await.unwrap_or(0);
                    let path = String::from_utf8_lossy(&request[..n]);
                    if path.contains("GET /health") {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    } else if path.contains("POST /v1/chat/completions") {
                        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n";
                        let mut body = frame.repeat(500);
                        body.push_str("data: [DONE]\n\n");
                        let headers = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
                            body.len()
                        );
                        let _ = socket.write_all(headers.as_bytes()).await;
                        let _ = socket.write_all(body.as_bytes()).await;
                    }
                });
            }
        });
        let tmp = tempfile::tempdir().unwrap();
        let paths = ClaraPaths {
            config_dir: tmp.path().join("config"),
            data_dir: tmp.path().join("data"),
            state_dir: tmp.path().join("state"),
            cache_dir: tmp.path().join("cache"),
            config_file: tmp.path().join("config/clara.toml"),
        };
        paths.ensure_dirs().unwrap();
        let mut config = ClaraConfig::default();
        config.inference.endpoint = Some(endpoint);
        let (cmd_tx, cmd_rx) = mpsc::channel(8);
        let (evt_tx, mut evt_rx) = mpsc::channel(1);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker = tokio::spawn(run_backend_loop(paths, config, cmd_rx, evt_tx, shutdown_rx));
        cmd_tx
            .send(BackendCommand::SendChat {
                request_id: 7,
                model: "test".to_string(),
                messages: vec![ChatMessage::user("hello")],
                max_tokens: 600,
                temperature: 0.0,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let text = tokio::time::timeout(Duration::from_secs(2), async {
            let mut text = String::new();
            loop {
                match evt_rx.recv().await {
                    Some(BackendEvent::StreamDelta {
                        request_id: 7,
                        text_delta,
                        ..
                    }) => {
                        text.push_str(&text_delta);
                    }
                    Some(BackendEvent::StreamCompleted { request_id: 7, .. }) => break text,
                    Some(_) => {}
                    None => panic!("backend event channel closed"),
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(text, "x".repeat(500));
        let _ = cmd_tx.send(BackendCommand::Shutdown).await;
        worker.abort();
        server.abort();
    }

    #[tokio::test]
    async fn completed_chat_persists_user_and_assistant_turns_to_memory() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut request = [0u8; 4096];
                    let n = socket.read(&mut request).await.unwrap_or(0);
                    let path = String::from_utf8_lossy(&request[..n]);
                    if path.contains("GET /health") {
                        let body = "{\"status\":\"ok\"}";
                        let headers = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                            body.len()
                        );
                        let _ = socket.write_all(headers.as_bytes()).await;
                        let _ = socket.write_all(body.as_bytes()).await;
                    } else if path.contains("POST /v1/chat/completions") {
                        let body = concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"Remembered reply.\"},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let headers = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
                            body.len()
                        );
                        let _ = socket.write_all(headers.as_bytes()).await;
                        let _ = socket.write_all(body.as_bytes()).await;
                    }
                });
            }
        });

        let tmp = tempfile::tempdir().unwrap();
        let paths = ClaraPaths {
            config_dir: tmp.path().join("config"),
            data_dir: tmp.path().join("data"),
            state_dir: tmp.path().join("state"),
            cache_dir: tmp.path().join("cache"),
            config_file: tmp.path().join("config/clara.toml"),
        };
        paths.ensure_dirs().unwrap();
        let mut config = ClaraConfig::default();
        config.inference.endpoint = Some(endpoint);
        let (cmd_tx, cmd_rx) = mpsc::channel(8);
        let (evt_tx, mut evt_rx) = mpsc::channel(8);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker = tokio::spawn(run_backend_loop(
            paths.clone(),
            config,
            cmd_rx,
            evt_tx,
            shutdown_rx,
        ));

        cmd_tx
            .send(BackendCommand::SendChat {
                request_id: 9,
                model: "test".to_string(),
                messages: vec![ChatMessage::user("Remember my favorite color is cobalt.")],
                max_tokens: 32,
                temperature: 0.0,
            })
            .await
            .unwrap();

        let completed = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if matches!(
                    evt_rx.recv().await,
                    Some(BackendEvent::StreamCompleted { request_id: 9, .. })
                ) {
                    break;
                }
            }
        })
        .await;
        assert!(completed.is_ok(), "chat did not complete in time");

        let _ = cmd_tx.send(BackendCommand::Shutdown).await;
        let _ = worker.await;
        server.abort();

        let mem = MemoryEngine::open(
            &paths.data_dir.join("memory.sqlite3"),
            Arc::new(LexicalHashEmbedder::default()),
        )
        .unwrap();
        let hits = mem
            .search_semantic(
                "Remember",
                10,
                clara_memory::AccessClass::PrivateUser,
                false,
                None,
            )
            .unwrap();
        assert_eq!(hits.len(), 2);
        let contents: Vec<&str> = hits.iter().map(|h| h.record.content.as_str()).collect();
        assert!(contents.contains(&"User: Remember my favorite color is cobalt."));
        assert!(contents.contains(&"Clara: Remembered reply."));
    }
}
