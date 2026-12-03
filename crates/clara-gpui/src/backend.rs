//! Off-UI-thread `clara-runtime` adapter with bounded channels and event translation.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::{Duration, Instant};

use chrono::Utc;
use clara_core::temporal::RecordId;
use clara_core::{ClaraConfig, ClaraPaths};
use clara_diagnostics::{
    coverage_manifest, select_checks, CheckOutcome, DiagnosticProgressEvent, DiagnosticsRunner,
    DiagnosticsStore, ExportFormat, RepairActionKind, RepairEngine, RunProfile, RunnerConfig,
};
use clara_governor::{
    ApprovalCategory, AutonomyControlState, AutonomyGovernor, DeletionPlan, ExplicitUserGrant,
    GovernorStore, RetentionPolicy,
};
use clara_inference::{ChatMessage, InferenceBackend, LlamaCppBackend, LlamaCppConfig};
use clara_memory::{default_library_dir, LexicalHashEmbedder, LibraryAutoChecker, MemoryEngine};
use clara_projects::{ManagedProject, ProjectStatus};
use clara_runtime::{
    ClaraRuntime, EventSubscription, RuntimeClient, RuntimeEvent, RuntimeEventEnvelope, RuntimeOp,
    RuntimePayload, RuntimeStatus,
};
use clara_supervisor::LifecycleState;
use tokio::sync::{broadcast, mpsc, watch, Mutex, Notify};
use uuid::Uuid;

use crate::state::{AutonomyProjectSummary, BackendEvent, HostResources, PendingApprovalSummary};

const BENCH_PROMPT: &str =
    "Write exactly 50 words explaining why Rust is useful for systems programming.";
const BENCH_OUTPUT_TOKENS: usize = 64;
const BENCH_RUNS: usize = 10;
const RUNTIME_MODE_LABEL: &str = "Runs while ClaraOS is open";
const LIBRARY_SCAN_TIMEOUT: Duration = Duration::from_secs(30);

/// Commands sent from the GPUI UI thread to the background runtime worker.
#[derive(Debug)]
pub enum BackendCommand {
    RefreshHealth,
    RefreshResources,
    Configure {
        core_config: Box<ClaraConfig>,
    },
    SendChat {
        session_id: Option<RecordId>,
        request_id: u64,
        durable_request_id: Option<String>,
        content: String,
        max_tokens: usize,
        temperature: f32,
        fresh_context: bool,
    },
    CancelChat {
        request_id: u64,
    },
    RestoreSession,
    NewSession {
        title: Option<String>,
        fresh_context: bool,
    },
    ToggleEmergencyStop,
    SetAutonomyState(AutonomyControlState),
    DecideApproval {
        approval_id: String,
        approve: bool,
    },
    StopProject(String),
    ResumeProject(String),
    RefreshAutonomy,
    LoadDiagnosticsHistory {
        source_root: Option<PathBuf>,
    },
    StartDiagnostics {
        run_id: String,
        profile: RunProfile,
        source_root: Option<PathBuf>,
        selected_checks: Vec<String>,
    },
    CancelDiagnostics {
        run_id: String,
    },
    RerunFailedDiagnostics {
        run_id: String,
        prior_run_id: String,
        source_root: Option<PathBuf>,
    },
    PreviewRepair {
        action: RepairActionKind,
        finding_id: Option<String>,
        source_root: Option<PathBuf>,
        target_arg: Option<String>,
    },
    ApplyRepair {
        plan_id: String,
        source_root: Option<PathBuf>,
    },
    ExportDiagnosticReport {
        run_id: String,
        format: ExportFormat,
    },
    RefreshContextStatus,
    InspectMemorySources {
        query: Option<String>,
        limit: usize,
    },
    PinMemory {
        memory_id: RecordId,
        pinned: bool,
    },
    #[allow(dead_code)]
    CorrectMemory {
        target_id: RecordId,
        corrected_content: String,
        reason: String,
    },
    #[allow(dead_code)]
    SetRetentionPolicy {
        policy: RetentionPolicy,
        grant: Option<ExplicitUserGrant>,
    },
    RevokeRetentionPolicy,
    PreviewRetentionSweep {
        reason: String,
        explicit_forget: bool,
        target_ids: Vec<RecordId>,
    },
    ExecuteRetentionSweep {
        plan: DeletionPlan,
        explicit_grant: Option<ExplicitUserGrant>,
    },
    RestoreTombstoned {
        memory_id: RecordId,
    },
    CreateContextCheckpoint,
    RefreshLibrary,
    IngestLibraryFiles {
        paths: Vec<PathBuf>,
    },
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

/// Exercise the actual GPUI command, event, and `ClaraRuntime` path without opening a window.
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

        let dyn_backend: Option<Arc<dyn InferenceBackend>> = spawned_backend
            .as_ref()
            .map(|b| Arc::clone(b) as Arc<dyn InferenceBackend>);
        let bench_result = run_headless_benchmark_loop(paths, config, dyn_backend).await;

        if let Some(backend) = spawned_backend {
            let _ = backend.unload().await;
        }

        bench_result
    })
}

async fn run_headless_benchmark_loop(
    paths: ClaraPaths,
    config: ClaraConfig,
    prestarted_backend: Option<Arc<dyn InferenceBackend>>,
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
                session_id: None,
                request_id,
                durable_request_id: None,
                content: BENCH_PROMPT.to_string(),
                max_tokens: BENCH_OUTPUT_TOKENS,
                temperature: 0.0,
                fresh_context: true,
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
            "path": "claraos_gpui_plus_runtime",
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
        let payload = format!("{}\n", lines.join("\n"));
        clara_core::atomic_write_bytes(Path::new(&path), payload.as_bytes())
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
        .or_else(|_| std::env::var("INFER_URL"))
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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
            .map_err(|err| format!("Cannot verify chat context with Infer: {err}"))?;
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

#[derive(Clone)]
enum RuntimeHandle {
    Remote(Arc<RuntimeClient>),
    InProcess(Arc<ClaraRuntime>),
}

fn find_daemon_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let candidate = dir.join("clara-os");
    candidate.is_file().then_some(candidate)
}

impl RuntimeHandle {
    async fn connect_or_start(
        paths: &ClaraPaths,
        core_config: &ClaraConfig,
        prestarted_backend: Option<Arc<dyn InferenceBackend>>,
    ) -> Result<Self, String> {
        if let Some(backend) = prestarted_backend {
            let rt =
                ClaraRuntime::start_with_backend(paths.clone(), core_config.clone(), Some(backend))
                    .map_err(|e| e.to_string())?;
            return Ok(Self::InProcess(rt));
        }

        if let Some(daemon_bin) = find_daemon_binary() {
            match RuntimeClient::connect_or_spawn_daemon(paths, &daemon_bin).await {
                Ok(client) => return Ok(Self::Remote(Arc::new(client))),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        daemon = %daemon_bin.display(),
                        "failed to connect/spawn clara-os daemon; falling back to in-process runtime"
                    );
                }
            }
        }

        let backend: Arc<dyn InferenceBackend> =
            Arc::new(build_backend_from_config(paths, core_config));
        let rt =
            ClaraRuntime::start_with_backend(paths.clone(), core_config.clone(), Some(backend))
                .map_err(|e| e.to_string())?;
        Ok(Self::InProcess(rt))
    }

    #[allow(clippy::too_many_lines)]
    async fn call(&self, op: RuntimeOp) -> Result<RuntimePayload, String> {
        match self {
            Self::Remote(client) => client.call(op).await.map_err(|e| e.to_string()),
            Self::InProcess(rt) => match op {
                RuntimeOp::Ping => Ok(RuntimePayload::Pong),
                RuntimeOp::GetStatus => rt
                    .status()
                    .map(RuntimePayload::Status)
                    .map_err(|e| e.to_string()),
                RuntimeOp::Configure { core_config } => {
                    rt.configure(*core_config);
                    rt.status()
                        .map(RuntimePayload::Status)
                        .map_err(|e| e.to_string())
                }
                RuntimeOp::SendChat {
                    session_id,
                    request_id,
                    content,
                    max_tokens,
                    temperature,
                    fresh_context,
                } => rt
                    .send_chat(
                        session_id,
                        request_id,
                        &content,
                        max_tokens,
                        temperature,
                        fresh_context,
                    )
                    .map(|d| RuntimePayload::ChatAccepted {
                        session_id: d.session_id,
                        user_turn_id: d.user_turn_id,
                        request_id: d.request_id,
                    })
                    .map_err(|e| e.to_string()),
                RuntimeOp::CancelChat { request_id } => {
                    let _ = rt.cancel_chat(&request_id);
                    Ok(RuntimePayload::Pong)
                }
                RuntimeOp::RestoreSession => {
                    match rt.restore_session().map_err(|e| e.to_string())? {
                        Some((session, turns)) => Ok(RuntimePayload::SessionRestored {
                            session: Some(session),
                            turns,
                        }),
                        None => Ok(RuntimePayload::SessionRestored {
                            session: None,
                            turns: Vec::new(),
                        }),
                    }
                }
                RuntimeOp::NewSession {
                    title,
                    fresh_context,
                } => rt
                    .new_session(title.as_deref(), fresh_context)
                    .map(RuntimePayload::SessionCreated)
                    .map_err(|e| e.to_string()),
                RuntimeOp::ListTurns {
                    session_id,
                    limit,
                    offset,
                } => rt
                    .list_turns(session_id, limit, offset)
                    .map(RuntimePayload::Turns)
                    .map_err(|e| e.to_string()),
                RuntimeOp::ListProjects => rt
                    .list_projects()
                    .map(RuntimePayload::Projects)
                    .map_err(|e| e.to_string()),
                RuntimeOp::StopProject { project_id, reason } => rt
                    .stop_project(project_id, reason.as_deref())
                    .map(|run_generation| RuntimePayload::ProjectStopped {
                        project_id,
                        run_generation,
                    })
                    .map_err(|e| e.to_string()),
                RuntimeOp::ResumeProject { project_id } => rt
                    .resume_project(project_id)
                    .map(|run_generation| RuntimePayload::ProjectResumed {
                        project_id,
                        run_generation,
                    })
                    .map_err(|e| e.to_string()),
                RuntimeOp::StepProjects => rt
                    .evaluate_projects()
                    .map(
                        |(advanced_project_id, summary)| RuntimePayload::ProjectStepped {
                            advanced_project_id,
                            summary,
                        },
                    )
                    .map_err(|e| e.to_string()),
                RuntimeOp::ToggleEmergencyStop => rt
                    .toggle_emergency_stop()
                    .await
                    .map(|stopped| RuntimePayload::EmergencyStopState { stopped })
                    .map_err(|e| e.to_string()),
                RuntimeOp::GetVramStatus => rt
                    .vram_snapshot()
                    .map(RuntimePayload::VramStatus)
                    .map_err(|e| e.to_string()),
                RuntimeOp::VoiceSpeakText { text } => rt
                    .speak_text(&text)
                    .await
                    .map(|()| RuntimePayload::Pong)
                    .map_err(|e| e.to_string()),
                RuntimeOp::VoiceCancel => {
                    rt.cancel_voice();
                    Ok(RuntimePayload::Pong)
                }
                RuntimeOp::SubscribeEvents { .. } => {
                    Err("SubscribeEvents is only valid over IPC".to_string())
                }
                RuntimeOp::GetContextStatus => rt
                    .context_status()
                    .map(RuntimePayload::ContextStatus)
                    .map_err(|e| e.to_string()),
                RuntimeOp::InspectMemorySources { query, limit } => rt
                    .inspect_memory_sources(query.as_deref(), limit)
                    .map(RuntimePayload::MemoryRecords)
                    .map_err(|e| e.to_string()),
                RuntimeOp::PinMemory { memory_id, pinned } => rt
                    .pin_memory(memory_id, pinned)
                    .map(|()| RuntimePayload::Pong)
                    .map_err(|e| e.to_string()),
                RuntimeOp::CorrectMemory {
                    target_id,
                    corrected_content,
                    reason,
                } => rt
                    .correct_memory(target_id, &corrected_content, &reason)
                    .map(RuntimePayload::MemoryRecord)
                    .map_err(|e| e.to_string()),
                RuntimeOp::GetRetentionPolicy => rt
                    .retention_policy()
                    .map(RuntimePayload::RetentionPolicy)
                    .map_err(|e| e.to_string()),
                RuntimeOp::SetRetentionPolicy { policy, grant } => rt
                    .set_retention_policy(policy, grant.as_ref())
                    .map(RuntimePayload::RetentionPolicy)
                    .map_err(|e| e.to_string()),
                RuntimeOp::RevokeRetentionPolicy => rt
                    .revoke_retention_policy()
                    .map(RuntimePayload::RetentionPolicy)
                    .map_err(|e| e.to_string()),
                RuntimeOp::PreviewRetentionSweep {
                    reason,
                    explicit_forget,
                    target_ids,
                } => rt
                    .preview_retention_sweep(&reason, explicit_forget, &target_ids)
                    .map(RuntimePayload::DeletionPlan)
                    .map_err(|e| e.to_string()),
                RuntimeOp::ExecuteRetentionSweep {
                    plan,
                    explicit_grant,
                } => rt
                    .execute_retention_sweep(&plan, explicit_grant.as_ref())
                    .map(|deleted_count| RuntimePayload::RetentionSweepExecuted { deleted_count })
                    .map_err(|e| e.to_string()),
                RuntimeOp::RestoreTombstoned { memory_id } => rt
                    .restore_tombstoned_memory(memory_id)
                    .map(|()| RuntimePayload::Pong)
                    .map_err(|e| e.to_string()),
                RuntimeOp::CreateContextCheckpoint => rt
                    .create_context_checkpoint()
                    .map(
                        |(checkpoint_dir, files)| RuntimePayload::CheckpointCreated {
                            checkpoint_dir,
                            files,
                        },
                    )
                    .map_err(|e| e.to_string()),
                RuntimeOp::GetEmotionState => rt
                    .emotion_state(20)
                    .map(|(state, label, recent)| RuntimePayload::EmotionState {
                        state,
                        label,
                        recent,
                    })
                    .map_err(|e| e.to_string()),
                RuntimeOp::GetSandboxCapabilities => Ok(RuntimePayload::SandboxCapabilities(
                    rt.sandbox_capabilities(),
                )),
                RuntimeOp::RunSandboxedCommand { program, args } => rt
                    .run_sandboxed_command(&program, &args)
                    .await
                    .map(RuntimePayload::SandboxResult)
                    .map_err(|e| e.to_string()),
                RuntimeOp::GetTruthGuardMetrics => {
                    Ok(RuntimePayload::TruthGuardMetrics(rt.truth_guard_metrics()))
                }
                RuntimeOp::ListLibraryFiles => rt
                    .list_library_files()
                    .map(RuntimePayload::LibraryStatus)
                    .map_err(|e| e.to_string()),
                RuntimeOp::IngestLibraryFiles { source_paths } => rt
                    .ingest_library_files(&source_paths)
                    .map(RuntimePayload::LibraryStatus)
                    .map_err(|e| e.to_string()),
                RuntimeOp::Shutdown => Ok(RuntimePayload::ShuttingDown),
            },
        }
    }

    async fn shutdown_if_in_process(&self) {
        if let Self::InProcess(rt) = self {
            if let Err(err) = rt.shutdown().await {
                tracing::warn!(error = %err, "in-process runtime shutdown error");
            }
        }
    }
}

const MAX_RUNTIME_EVENT_QUEUE_LEN: usize = 1024;

fn push_runtime_event(queue: &mut VecDeque<RuntimeEventEnvelope>, env: RuntimeEventEnvelope) {
    while queue.len() >= MAX_RUNTIME_EVENT_QUEUE_LEN {
        queue.pop_front();
    }
    queue.push_back(env);
}

fn spawn_runtime_event_reader(
    runtime: RuntimeHandle,
    queue: Arc<StdMutex<VecDeque<RuntimeEventEnvelope>>>,
    notify: Arc<Notify>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        match runtime {
            RuntimeHandle::InProcess(rt) => {
                let mut rx = rt.subscribe();
                let mut last_seq = 0u64;
                for env in rt.events_since(last_seq) {
                    if env.seq > last_seq {
                        last_seq = env.seq;
                        let mut guard = queue
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        push_runtime_event(&mut guard, env);
                        drop(guard);
                        notify.notify_one();
                    }
                }
                loop {
                    tokio::select! {
                        biased;
                        res = shutdown_rx.changed() => {
                            if res.is_err() || *shutdown_rx.borrow() {
                                break;
                            }
                        }
                        recv = rx.recv() => match recv {
                            Ok(env) => {
                                if env.seq > last_seq {
                                    last_seq = env.seq;
                                    let mut guard = queue
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    push_runtime_event(&mut guard, env);
                                    drop(guard);
                                    notify.notify_one();
                                }
                            }
                            Err(broadcast::error::RecvError::Lagged(_)) => {
                                let missed = rt.events_since(last_seq);
                                let mut guard = queue
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                for env in missed {
                                    if env.seq > last_seq {
                                        last_seq = env.seq;
                                        push_runtime_event(&mut guard, env);
                                    }
                                }
                                drop(guard);
                                notify.notify_one();
                            }
                            Err(broadcast::error::RecvError::Closed) => break,
                        }
                    }
                }
            }
            RuntimeHandle::Remote(client) => {
                run_remote_event_reader(client, queue, notify, shutdown_rx).await;
            }
        }
    })
}

async fn sleep_or_shutdown(shutdown_rx: &mut watch::Receiver<bool>, dur: Duration) -> bool {
    tokio::select! {
        biased;
        res = shutdown_rx.changed() => res.is_err() || *shutdown_rx.borrow(),
        () = tokio::time::sleep(dur) => false,
    }
}

async fn run_remote_event_reader(
    client: Arc<clara_runtime::RuntimeClient>,
    queue: Arc<StdMutex<VecDeque<RuntimeEventEnvelope>>>,
    notify: Arc<Notify>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut last_seq = 0u64;
    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let mut sub: EventSubscription = match client.subscribe_events(last_seq).await {
            Ok(sub) => sub,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    last_seq,
                    "failed to subscribe to remote runtime events; reconnecting"
                );
                if sleep_or_shutdown(&mut shutdown_rx, Duration::from_millis(250)).await {
                    break;
                }
                continue;
            }
        };
        let mut reconnect = false;
        loop {
            tokio::select! {
                biased;
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
                next = sub.next() => match next {
                    Ok(Some(env)) => {
                        if env.seq > last_seq {
                            last_seq = env.seq;
                            let mut guard = queue
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            push_runtime_event(&mut guard, env);
                            drop(guard);
                            notify.notify_one();
                        }
                    }
                    Ok(None) => {
                        tracing::warn!(last_seq, "remote runtime event stream ended; reconnecting");
                        reconnect = true;
                        break;
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, last_seq, "remote runtime event stream error; reconnecting");
                        reconnect = true;
                        break;
                    }
                }
            }
        }
        if !reconnect
            || *shutdown_rx.borrow()
            || sleep_or_shutdown(&mut shutdown_rx, Duration::from_millis(250)).await
        {
            break;
        }
    }
}

fn spawn_event_forwarder(
    runtime: RuntimeHandle,
    paths: ClaraPaths,
    core_config: ClaraConfig,
    evt_tx: mpsc::Sender<BackendEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
    durable_to_request_id: Arc<StdMutex<HashMap<String, u64>>>,
    request_id_to_durable: Arc<StdMutex<HashMap<u64, String>>>,
) -> tokio::task::JoinHandle<()> {
    let queue: Arc<StdMutex<VecDeque<RuntimeEventEnvelope>>> =
        Arc::new(StdMutex::new(VecDeque::new()));
    let notify = Arc::new(Notify::new());
    let reader_handle = spawn_runtime_event_reader(
        runtime,
        Arc::clone(&queue),
        Arc::clone(&notify),
        shutdown_rx.clone(),
    );

    tokio::spawn(async move {
        let mut token_counts: HashMap<u64, usize> = HashMap::new();
        let mut streamed_lens: HashMap<u64, usize> = HashMap::new();
        loop {
            let next_env = {
                queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .pop_front()
            };
            if let Some(env) = next_env {
                for ev in translate_runtime_event(
                    env.event,
                    &mut token_counts,
                    &mut streamed_lens,
                    &durable_to_request_id,
                    &request_id_to_durable,
                    &paths,
                    &core_config,
                ) {
                    if evt_tx.send(ev).await.is_err() {
                        return;
                    }
                }
                continue;
            }
            if *shutdown_rx.borrow() || reader_handle.is_finished() {
                break;
            }
            tokio::select! {
                () = notify.notified() => {}
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
        reader_handle.abort();
    })
}

fn resolve_request_id(
    durable_to_request_id: &StdMutex<HashMap<String, u64>>,
    request_id_to_durable: &StdMutex<HashMap<u64, String>>,
    durable_id: &str,
    remove: bool,
) -> Option<u64> {
    let req_id = {
        let mut guard = durable_to_request_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if remove {
            guard.remove(durable_id)
        } else {
            guard.get(durable_id).copied()
        }
    };
    if remove {
        if let Some(id) = req_id {
            request_id_to_durable
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&id);
        }
    }
    req_id
}

#[allow(clippy::too_many_lines)]
fn translate_runtime_event(
    event: RuntimeEvent,
    token_counts: &mut HashMap<u64, usize>,
    streamed_lens: &mut HashMap<u64, usize>,
    durable_to_request_id: &StdMutex<HashMap<String, u64>>,
    request_id_to_durable: &StdMutex<HashMap<u64, String>>,
    _paths: &ClaraPaths,
    core_config: &ClaraConfig,
) -> Vec<BackendEvent> {
    match event {
        RuntimeEvent::StatusUpdated(status) => {
            vec![status_to_health_event(&status, core_config, None)]
        }
        RuntimeEvent::ChatDelta { request_id, delta } => {
            let Some(req_id) = resolve_request_id(
                durable_to_request_id,
                request_id_to_durable,
                &request_id,
                false,
            ) else {
                return Vec::new();
            };
            let count = token_counts.entry(req_id).or_insert(0);
            *count = count.saturating_add(1);
            let len = streamed_lens.entry(req_id).or_insert(0);
            *len = len.saturating_add(delta.len());
            vec![BackendEvent::StreamDelta {
                request_id: req_id,
                text_delta: delta,
                tokens_so_far: *count,
                ttft_ms: None,
            }]
        }
        RuntimeEvent::ChatCompleted {
            request_id,
            content,
            ttft_ms,
            total_ms,
            completion_tokens,
            ..
        } => {
            let Some(req_id) = resolve_request_id(
                durable_to_request_id,
                request_id_to_durable,
                &request_id,
                true,
            ) else {
                return Vec::new();
            };
            let count = token_counts.remove(&req_id).unwrap_or(0);
            let streamed = streamed_lens.remove(&req_id).unwrap_or(0);
            let mut out = Vec::with_capacity(2);
            if streamed < content.len() && content.is_char_boundary(streamed) {
                let remaining = &content[streamed..];
                if !remaining.is_empty() {
                    out.push(BackendEvent::StreamDelta {
                        request_id: req_id,
                        text_delta: remaining.to_string(),
                        tokens_so_far: count,
                        ttft_ms,
                    });
                }
            }
            out.push(BackendEvent::StreamCompleted {
                request_id: req_id,
                tokens_generated: usize::try_from(completion_tokens).unwrap_or(usize::MAX),
                ttft_ms,
                total_ms,
            });
            out
        }
        RuntimeEvent::ChatCancelled {
            request_id,
            partial_content,
        } => {
            let Some(req_id) = resolve_request_id(
                durable_to_request_id,
                request_id_to_durable,
                &request_id,
                true,
            ) else {
                return Vec::new();
            };
            streamed_lens.remove(&req_id);
            let partial_tokens = token_counts
                .remove(&req_id)
                .unwrap_or(partial_content.len());
            vec![BackendEvent::StreamCancelled {
                request_id: req_id,
                partial_tokens,
            }]
        }
        RuntimeEvent::ChatFailed {
            request_id,
            error,
            partial_content,
        } => {
            let Some(req_id) = resolve_request_id(
                durable_to_request_id,
                request_id_to_durable,
                &request_id,
                true,
            ) else {
                return Vec::new();
            };
            streamed_lens.remove(&req_id);
            token_counts.remove(&req_id);
            vec![BackendEvent::StreamFailed {
                request_id: req_id,
                error,
                had_partial_output: !partial_content.is_empty(),
            }]
        }
        RuntimeEvent::AutonomyActivity { summary } => {
            vec![BackendEvent::LibraryIngested { summary }]
        }
        RuntimeEvent::AffectiveStateChanged { state, label } => {
            vec![BackendEvent::AffectiveStateUpdated { state, label }]
        }
        RuntimeEvent::OperationalStatus {
            scope,
            status_text,
            verified,
        } => {
            vec![BackendEvent::OperationalStatus {
                scope,
                status_text,
                verified,
            }]
        }
        RuntimeEvent::ProjectUpdated { .. }
        | RuntimeEvent::VoiceStateChanged { .. }
        | RuntimeEvent::VoiceBargeIn { .. } => Vec::new(),
    }
}

fn status_to_health_event(
    status: &RuntimeStatus,
    core_config: &ClaraConfig,
    error: Option<String>,
) -> BackendEvent {
    let lifecycle_state = if status.emergency_stopped {
        LifecycleState::Suspended
    } else if status.active_projects > 0 {
        LifecycleState::Executing
    } else {
        LifecycleState::Idle
    };
    let err = error.or_else(|| {
        if !status.inference_ready {
            Some("Inference scheduler unavailable".to_string())
        } else if !status.degraded_subsystems.is_empty() {
            Some(format!(
                "Degraded subsystems: {}",
                status.degraded_subsystems.join(", ")
            ))
        } else {
            None
        }
    });
    BackendEvent::HealthUpdated {
        connected: status.inference_ready,
        model_id: core_config.inference.default_model.clone(),
        speculative_enabled: core_config.inference.spec_enabled,
        spec_depth: core_config.inference.spec_depth,
        radix_hit_rate: None,
        kv_free_pages: None,
        kv_utilization_ratio: None,
        emergency_stopped: status.emergency_stopped,
        lifecycle_state,
        error: err,
    }
}

fn managed_projects_to_summaries(
    paths: &ClaraPaths,
    projects: Vec<ManagedProject>,
) -> Vec<AutonomyProjectSummary> {
    projects
        .into_iter()
        .map(|proj| {
            let dir = paths.data_dir.join("artifacts").join(proj.id.to_string());
            let mut artifact_paths = Vec::new();
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() {
                        artifact_paths.push(p.display().to_string());
                    }
                }
            }
            artifact_paths.sort();
            let status = match proj.status {
                ProjectStatus::Active => "Active",
                ProjectStatus::Suspended => "Suspended",
                ProjectStatus::Stopped => "Stopped",
                ProjectStatus::Completed => "Completed",
                ProjectStatus::Abandoned => "Abandoned",
            }
            .to_string();
            let next_action = match proj.status {
                ProjectStatus::Completed => "Completed".to_string(),
                ProjectStatus::Abandoned => "Abandoned".to_string(),
                ProjectStatus::Stopped => "Stopped (click Resume to continue)".to_string(),
                ProjectStatus::Suspended => "Suspended / waiting".to_string(),
                ProjectStatus::Active => "Advance next milestone".to_string(),
            };
            let last_verified_result = artifact_paths
                .last()
                .map(|a| format!("Artifact saved: {a}"));
            let evidence_summary = Some(format!("Versioned artifacts: {}", artifact_paths.len()));
            AutonomyProjectSummary {
                id: proj.id.to_string(),
                title: proj.title,
                goal: proj.goal,
                ownership_label: "Managed".to_string(),
                status,
                next_action,
                last_verified_result,
                artifact_paths,
                evidence_summary,
            }
        })
        .collect()
}

async fn build_autonomy_snapshot(
    runtime: &RuntimeHandle,
    paths: &ClaraPaths,
    governor: Option<&AutonomyGovernor>,
    last_activity_summary: &str,
) -> BackendEvent {
    let status = match runtime.call(RuntimeOp::GetStatus).await {
        Ok(RuntimePayload::Status(s)) => Some(s),
        _ => None,
    };
    let control_state = governor
        .and_then(|g| g.control_state().ok())
        .unwrap_or_else(|| {
            if status.as_ref().is_some_and(|s| s.autonomy_enabled) {
                AutonomyControlState::Enabled
            } else {
                AutonomyControlState::Paused
            }
        });
    let pending_approvals = governor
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

    let projects = match runtime.call(RuntimeOp::ListProjects).await {
        Ok(RuntimePayload::Projects(list)) => managed_projects_to_summaries(paths, list),
        _ => Vec::new(),
    };

    BackendEvent::AutonomySnapshot {
        control_state,
        projects,
        pending_approvals,
        last_activity_summary: last_activity_summary.to_string(),
        runtime_mode: RUNTIME_MODE_LABEL.to_string(),
    }
}

async fn emit_session_restored(runtime: &RuntimeHandle, evt_tx: &mpsc::Sender<BackendEvent>) {
    match runtime.call(RuntimeOp::RestoreSession).await {
        Ok(RuntimePayload::SessionRestored { session, turns }) => {
            let _ = evt_tx
                .send(BackendEvent::SessionRestored { session, turns })
                .await;
        }
        Ok(_) => {}
        Err(err) => {
            tracing::warn!(error = %err, "failed to restore session from runtime");
        }
    }
}

async fn emit_context_status(runtime: &RuntimeHandle, evt_tx: &mpsc::Sender<BackendEvent>) {
    match runtime.call(RuntimeOp::GetContextStatus).await {
        Ok(RuntimePayload::ContextStatus(snapshot)) => {
            let _ = evt_tx
                .send(BackendEvent::ContextStatusUpdated(snapshot))
                .await;
        }
        Ok(_) => {}
        Err(err) => {
            let _ = evt_tx
                .send(BackendEvent::ContextGovernanceError(format!(
                    "Failed to load context status: {err}"
                )))
                .await;
        }
    }
}

async fn emit_health(
    runtime: &RuntimeHandle,
    core_config: &ClaraConfig,
    evt_tx: &mpsc::Sender<BackendEvent>,
) {
    match runtime.call(RuntimeOp::GetStatus).await {
        Ok(RuntimePayload::Status(status)) => {
            let _ = evt_tx
                .send(status_to_health_event(&status, core_config, None))
                .await;
        }
        Ok(_) => {}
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
                    emergency_stopped: false,
                    lifecycle_state: LifecycleState::Idle,
                    error: Some(err),
                })
                .await;
        }
    }
}

async fn run_backend_loop(
    paths: ClaraPaths,
    core_config: ClaraConfig,
    cmd_rx: mpsc::Receiver<BackendCommand>,
    evt_tx: mpsc::Sender<BackendEvent>,
    shutdown_rx: watch::Receiver<bool>,
) {
    Box::pin(run_backend_loop_with_backend(
        paths,
        core_config,
        cmd_rx,
        evt_tx,
        shutdown_rx,
        None,
    ))
    .await;
}

#[allow(clippy::too_many_lines)]
async fn run_backend_loop_with_backend(
    paths: ClaraPaths,
    mut core_config: ClaraConfig,
    mut cmd_rx: mpsc::Receiver<BackendCommand>,
    evt_tx: mpsc::Sender<BackendEvent>,
    mut shutdown_rx: watch::Receiver<bool>,
    prestarted_backend: Option<Arc<dyn InferenceBackend>>,
) {
    let runtime =
        match RuntimeHandle::connect_or_start(&paths, &core_config, prestarted_backend).await {
            Ok(rt) => rt,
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
                        emergency_stopped: false,
                        lifecycle_state: LifecycleState::Idle,
                        error: Some(format!("Runtime initialization failed: {err}")),
                    })
                    .await;
                return;
            }
        };

    let governor = GovernorStore::open(&paths.data_dir.join("governor.sqlite3"))
        .ok()
        .map(|s| Arc::new(AutonomyGovernor::new(Arc::new(s))));
    let memory = MemoryEngine::open(
        &paths.data_dir.join("memory.sqlite3"),
        Arc::new(LexicalHashEmbedder::default()),
    )
    .ok()
    .map(Arc::new);
    let library_checker = LibraryAutoChecker::open(
        &paths.data_dir.join("library_checker.sqlite3"),
        default_library_dir(),
    )
    .ok()
    .map(Arc::new);
    let diagnostics_store = match DiagnosticsStore::open(&paths.state_dir.join("diagnostics")) {
        Ok(store) => Some(Arc::new(store)),
        Err(err) => {
            tracing::warn!(error = %err, "failed to open diagnostics store");
            None
        }
    };
    let active_diagnostics: Arc<StdMutex<HashMap<String, watch::Sender<bool>>>> =
        Arc::new(StdMutex::new(HashMap::new()));
    let run_id_map: Arc<StdMutex<HashMap<String, String>>> =
        Arc::new(StdMutex::new(HashMap::new()));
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

    let request_nonce = Uuid::now_v7().to_string();
    let durable_to_request_id: Arc<StdMutex<HashMap<String, u64>>> =
        Arc::new(StdMutex::new(HashMap::new()));
    let request_id_to_durable: Arc<StdMutex<HashMap<u64, String>>> =
        Arc::new(StdMutex::new(HashMap::new()));

    let (fwd_shutdown_tx, fwd_shutdown_rx) = watch::channel(false);
    let event_forwarder = spawn_event_forwarder(
        runtime.clone(),
        paths.clone(),
        core_config.clone(),
        evt_tx.clone(),
        fwd_shutdown_rx,
        Arc::clone(&durable_to_request_id),
        Arc::clone(&request_id_to_durable),
    );

    let last_activity_summary = Arc::new(StdMutex::new(
        "Autonomy standing by while ClaraOS is open.".to_string(),
    ));
    let mut step_projects_task: Option<tokio::task::JoinHandle<()>> = None;

    // Initial startup sync: restore latest session, emit health, context status, resources, and autonomy snapshot.
    emit_session_restored(&runtime, &evt_tx).await;
    emit_health(&runtime, &core_config, &evt_tx).await;
    emit_context_status(&runtime, &evt_tx).await;
    let mut resource_probe = Some(spawn_resource_probe(evt_tx.clone()));
    let initial_summary = last_activity_summary
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let snapshot =
        build_autonomy_snapshot(&runtime, &paths, governor.as_deref(), &initial_summary).await;
    let _ = evt_tx.send(snapshot).await;

    let mut autonomy_tick = tokio::time::interval(Duration::from_secs(10));
    autonomy_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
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
                if core_config.autonomy.enabled
                    && step_projects_task
                        .as_ref()
                        .is_none_or(tokio::task::JoinHandle::is_finished)
                {
                    let runtime = runtime.clone();
                    let paths = paths.clone();
                    let governor = governor.clone();
                    let evt_tx = evt_tx.clone();
                    let last_activity_summary = Arc::clone(&last_activity_summary);
                    step_projects_task = Some(tokio::spawn(async move {
                        if let Ok(RuntimePayload::ProjectStepped {
                            advanced_project_id: Some(_),
                            summary,
                        }) = runtime.call(RuntimeOp::StepProjects).await
                        {
                            last_activity_summary
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .clone_from(&summary);
                            let snap = build_autonomy_snapshot(
                                &runtime,
                                &paths,
                                governor.as_deref(),
                                &summary,
                            )
                            .await;
                            let _ = evt_tx.send(snap).await;
                        }
                    }));
                }
                continue;
            }
        };

        match cmd {
            BackendCommand::Shutdown => {
                break;
            }
            BackendCommand::RefreshHealth => {
                emit_health(&runtime, &core_config, &evt_tx).await;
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
                if let Err(err) = runtime
                    .call(RuntimeOp::Configure {
                        core_config: Box::new(core_config.clone()),
                    })
                    .await
                {
                    tracing::warn!(error = %err, "failed to forward configuration to runtime");
                }
                emit_health(&runtime, &core_config, &evt_tx).await;
                let summary = last_activity_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let snap =
                    build_autonomy_snapshot(&runtime, &paths, governor.as_deref(), &summary).await;
                let _ = evt_tx.send(snap).await;
            }
            BackendCommand::RestoreSession => {
                emit_session_restored(&runtime, &evt_tx).await;
            }
            BackendCommand::NewSession {
                title,
                fresh_context,
            } => {
                match runtime
                    .call(RuntimeOp::NewSession {
                        title,
                        fresh_context,
                    })
                    .await
                {
                    Ok(RuntimePayload::SessionCreated(session)) => {
                        let _ = evt_tx
                            .send(BackendEvent::SessionRestored {
                                session: Some(session),
                                turns: Vec::new(),
                            })
                            .await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::warn!(error = %err, "failed to create new session");
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Failed to create new session: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::SetAutonomyState(state) => {
                if let Some(ref gov) = governor {
                    let msg = if let Err(err) = gov.set_control_state(state, Utc::now()) {
                        format!("Failed to update autonomy state: {err}")
                    } else {
                        match state {
                            AutonomyControlState::Enabled => {
                                "Autonomy enabled (runs while ClaraOS is open).".to_string()
                            }
                            AutonomyControlState::Paused => "Autonomy paused by user.".to_string(),
                            AutonomyControlState::Stopped => {
                                "Autonomy stopped by user.".to_string()
                            }
                        }
                    };
                    *last_activity_summary
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = msg;
                }
                let summary = last_activity_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let snap =
                    build_autonomy_snapshot(&runtime, &paths, governor.as_deref(), &summary).await;
                let _ = evt_tx.send(snap).await;
            }
            BackendCommand::DecideApproval {
                approval_id,
                approve,
            } => {
                if let Some(ref gov) = governor {
                    let msg = match gov.decide_approval(&approval_id, approve, "David", Utc::now())
                    {
                        Ok(rec) => {
                            let verb = if approve { "Approved" } else { "Declined" };
                            format!("{verb} request: {}", rec.purpose)
                        }
                        Err(err) => format!("Approval decision failed: {err}"),
                    };
                    *last_activity_summary
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = msg;
                }
                let summary = last_activity_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let snap =
                    build_autonomy_snapshot(&runtime, &paths, governor.as_deref(), &summary).await;
                let _ = evt_tx.send(snap).await;
            }
            BackendCommand::StopProject(project_id) => {
                let msg = match Uuid::parse_str(&project_id) {
                    Ok(uuid) => {
                        let pid = RecordId(uuid);
                        match runtime
                            .call(RuntimeOp::StopProject {
                                project_id: pid,
                                reason: Some("Stopped from GPUI".to_string()),
                            })
                            .await
                        {
                            Ok(_) => format!("Stopped project {project_id}"),
                            Err(err) => {
                                format!("Warning: failed to stop project {project_id}: {err}")
                            }
                        }
                    }
                    Err(err) => format!("Invalid project ID '{project_id}': {err}"),
                };
                last_activity_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone_from(&msg);
                let snap =
                    build_autonomy_snapshot(&runtime, &paths, governor.as_deref(), &msg).await;
                let _ = evt_tx.send(snap).await;
            }
            BackendCommand::ResumeProject(project_id) => {
                let msg = match Uuid::parse_str(&project_id) {
                    Ok(uuid) => {
                        let pid = RecordId(uuid);
                        match runtime
                            .call(RuntimeOp::ResumeProject { project_id: pid })
                            .await
                        {
                            Ok(_) => format!("Resumed project {project_id}"),
                            Err(err) => {
                                format!("Warning: failed to resume project {project_id}: {err}")
                            }
                        }
                    }
                    Err(err) => format!("Invalid project ID '{project_id}': {err}"),
                };
                last_activity_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone_from(&msg);
                let snap =
                    build_autonomy_snapshot(&runtime, &paths, governor.as_deref(), &msg).await;
                let _ = evt_tx.send(snap).await;
            }
            BackendCommand::RefreshAutonomy => {
                let summary = last_activity_summary
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let snap =
                    build_autonomy_snapshot(&runtime, &paths, governor.as_deref(), &summary).await;
                let _ = evt_tx.send(snap).await;
            }
            BackendCommand::ToggleEmergencyStop => {
                match runtime.call(RuntimeOp::ToggleEmergencyStop).await {
                    Ok(RuntimePayload::EmergencyStopState { stopped }) => {
                        let lifecycle_state = if stopped {
                            LifecycleState::Suspended
                        } else {
                            LifecycleState::Idle
                        };
                        let _ = evt_tx
                            .send(BackendEvent::EmergencyStopUpdated {
                                active: stopped,
                                lifecycle_state,
                                error: None,
                            })
                            .await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::EmergencyStopUpdated {
                                active: false,
                                lifecycle_state: LifecycleState::Idle,
                                error: Some(err),
                            })
                            .await;
                    }
                }
            }
            BackendCommand::CancelChat { request_id } => {
                let durable_id = request_id_to_durable
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&request_id)
                    .cloned()
                    .unwrap_or_else(|| format!("{request_nonce}:{request_id}"));
                let _ = runtime
                    .call(RuntimeOp::CancelChat {
                        request_id: durable_id,
                    })
                    .await;
            }
            BackendCommand::SendChat {
                session_id,
                request_id,
                durable_request_id,
                content,
                max_tokens,
                temperature,
                fresh_context,
            } => {
                let durable_id =
                    durable_request_id.unwrap_or_else(|| format!("{request_nonce}:{request_id}"));
                request_id_to_durable
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(request_id, durable_id.clone());
                durable_to_request_id
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(durable_id.clone(), request_id);
                if let Err(err) = runtime
                    .call(RuntimeOp::SendChat {
                        session_id,
                        request_id: durable_id.clone(),
                        content,
                        max_tokens,
                        temperature,
                        fresh_context,
                    })
                    .await
                {
                    request_id_to_durable
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&request_id);
                    durable_to_request_id
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&durable_id);
                    let _ = evt_tx
                        .send(BackendEvent::StreamFailed {
                            request_id,
                            error: err,
                            had_partial_output: false,
                        })
                        .await;
                }
            }
            BackendCommand::LoadDiagnosticsHistory { source_root } => {
                let store = diagnostics_store.clone();
                let evt_tx = evt_tx.clone();
                tokio::spawn(async move {
                    let res = tokio::task::spawn_blocking(move || {
                        let actions = RepairEngine::list_actions(source_root.as_deref());
                        let manifest = coverage_manifest();
                        let mut runs = Vec::new();
                        if let Some(store) = store {
                            if let Ok(ids) = store.list_run_ids(50) {
                                for id in ids {
                                    if let Ok(Some(run)) = store.get_run(&id) {
                                        runs.push(run);
                                    }
                                }
                            }
                        }
                        (runs, Vec::new(), actions, manifest)
                    })
                    .await;
                    if let Ok((runs, repairs, actions, manifest)) = res {
                        let _ = evt_tx
                            .send(BackendEvent::DiagnosticsHistoryLoaded {
                                runs,
                                repairs,
                                actions,
                                manifest,
                            })
                            .await;
                    }
                });
            }
            BackendCommand::StartDiagnostics {
                run_id,
                profile,
                source_root,
                selected_checks,
            } => {
                let Some(store) = diagnostics_store.clone() else {
                    let _ = evt_tx
                        .send(BackendEvent::DiagnosticsFailed {
                            run_id: Some(run_id),
                            error: "Diagnostics store is unavailable".to_string(),
                        })
                        .await;
                    continue;
                };
                spawn_diagnostic_run(
                    run_id,
                    profile,
                    source_root,
                    selected_checks,
                    None,
                    paths.clone(),
                    store,
                    evt_tx.clone(),
                    Arc::clone(&active_diagnostics),
                    Arc::clone(&run_id_map),
                );
            }
            BackendCommand::CancelDiagnostics { run_id } => {
                if let Ok(guard) = active_diagnostics.lock() {
                    if let Some(tx) = guard.get(&run_id) {
                        let _ = tx.send(true);
                    }
                }
            }
            BackendCommand::RerunFailedDiagnostics {
                run_id,
                prior_run_id,
                source_root,
            } => {
                let Some(store) = diagnostics_store.clone() else {
                    let _ = evt_tx
                        .send(BackendEvent::DiagnosticsFailed {
                            run_id: Some(run_id),
                            error: "Diagnostics store is unavailable".to_string(),
                        })
                        .await;
                    continue;
                };
                let store_prior_id = run_id_map
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&prior_run_id).cloned())
                    .unwrap_or(prior_run_id);
                let paths = paths.clone();
                let evt_tx = evt_tx.clone();
                let active_diagnostics = Arc::clone(&active_diagnostics);
                let run_id_map = Arc::clone(&run_id_map);
                tokio::spawn(async move {
                    let store_for_lookup = Arc::clone(&store);
                    let prior_lookup_id = store_prior_id.clone();
                    let prior_res = tokio::task::spawn_blocking(move || {
                        store_for_lookup.get_run(&prior_lookup_id)
                    })
                    .await;
                    let failed_ids = match prior_res {
                        Ok(Ok(Some(prior))) => prior
                            .results
                            .into_iter()
                            .filter(|r| {
                                !matches!(
                                    r.outcome,
                                    CheckOutcome::Pass | CheckOutcome::NotApplicable
                                )
                            })
                            .map(|r| r.check_id)
                            .collect::<Vec<_>>(),
                        Ok(Ok(None)) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: Some(run_id),
                                    error: format!("Prior run '{store_prior_id}' not found"),
                                })
                                .await;
                            return;
                        }
                        Ok(Err(err)) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: Some(run_id),
                                    error: format!("Failed to load prior run: {err}"),
                                })
                                .await;
                            return;
                        }
                        Err(err) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: Some(run_id),
                                    error: format!("Task join error: {err}"),
                                })
                                .await;
                            return;
                        }
                    };
                    if failed_ids.is_empty() {
                        let _ = evt_tx
                            .send(BackendEvent::DiagnosticsFailed {
                                run_id: Some(run_id),
                                error: "No failed or incomplete checks to rerun.".to_string(),
                            })
                            .await;
                        return;
                    }
                    spawn_diagnostic_run(
                        run_id,
                        RunProfile::RerunFailures,
                        source_root,
                        failed_ids,
                        Some(store_prior_id),
                        paths,
                        store,
                        evt_tx,
                        active_diagnostics,
                        run_id_map,
                    );
                });
            }
            BackendCommand::PreviewRepair {
                action,
                finding_id,
                source_root,
                target_arg,
            } => {
                let Some(store) = diagnostics_store.clone() else {
                    let _ = evt_tx
                        .send(BackendEvent::DiagnosticsFailed {
                            run_id: None,
                            error: "Diagnostics store is unavailable".to_string(),
                        })
                        .await;
                    continue;
                };
                let paths = paths.clone();
                let evt_tx = evt_tx.clone();
                tokio::spawn(async move {
                    let res = tokio::task::spawn_blocking(move || {
                        RepairEngine::preview(
                            action,
                            finding_id,
                            &paths,
                            source_root.as_deref(),
                            target_arg.as_deref().map(Path::new),
                            &store,
                        )
                    })
                    .await;
                    match res {
                        Ok(Ok(plan)) => {
                            let _ = evt_tx.send(BackendEvent::RepairPreviewed { plan }).await;
                        }
                        Ok(Err(err)) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: None,
                                    error: format!("Repair preview failed: {err}"),
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: None,
                                    error: format!("Repair preview task failed: {err}"),
                                })
                                .await;
                        }
                    }
                });
            }
            BackendCommand::ApplyRepair {
                plan_id,
                source_root,
            } => {
                let Some(store) = diagnostics_store.clone() else {
                    let _ = evt_tx
                        .send(BackendEvent::DiagnosticsFailed {
                            run_id: None,
                            error: "Diagnostics store is unavailable".to_string(),
                        })
                        .await;
                    continue;
                };
                let paths = paths.clone();
                let evt_tx = evt_tx.clone();
                tokio::spawn(async move {
                    let res = tokio::task::spawn_blocking(move || {
                        RepairEngine::apply(&plan_id, &paths, source_root.as_deref(), &store)
                    })
                    .await;
                    match res {
                        Ok(Ok(outcome)) => {
                            let _ = evt_tx.send(BackendEvent::RepairApplied { outcome }).await;
                        }
                        Ok(Err(err)) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: None,
                                    error: format!("Repair apply failed: {err}"),
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: None,
                                    error: format!("Repair apply task failed: {err}"),
                                })
                                .await;
                        }
                    }
                });
            }
            BackendCommand::ExportDiagnosticReport { run_id, format } => {
                let Some(store) = diagnostics_store.clone() else {
                    let _ = evt_tx
                        .send(BackendEvent::DiagnosticsFailed {
                            run_id: Some(run_id),
                            error: "Diagnostics store is unavailable".to_string(),
                        })
                        .await;
                    continue;
                };
                let store_run_id = run_id_map
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&run_id).cloned())
                    .unwrap_or_else(|| run_id.clone());
                let ext = match format {
                    ExportFormat::Markdown => "md",
                    ExportFormat::Json => "json",
                    ExportFormat::JunitXml => "xml",
                };
                let out_path = paths
                    .state_dir
                    .join("diagnostics")
                    .join("exports")
                    .join(format!("report-{store_run_id}.{ext}"));
                let evt_tx = evt_tx.clone();
                tokio::spawn(async move {
                    let export_path = out_path.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        store.export_report(&store_run_id, format, Some(&export_path))
                    })
                    .await;
                    match res {
                        Ok(Ok(_)) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticReportExported {
                                    run_id,
                                    path: out_path,
                                    format,
                                })
                                .await;
                        }
                        Ok(Err(err)) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: Some(run_id),
                                    error: format!("Export failed: {err}"),
                                })
                                .await;
                        }
                        Err(err) => {
                            let _ = evt_tx
                                .send(BackendEvent::DiagnosticsFailed {
                                    run_id: Some(run_id),
                                    error: format!("Export task failed: {err}"),
                                })
                                .await;
                        }
                    }
                });
            }
            BackendCommand::RefreshContextStatus => {
                emit_context_status(&runtime, &evt_tx).await;
            }
            BackendCommand::InspectMemorySources { query, limit } => {
                match runtime
                    .call(RuntimeOp::InspectMemorySources { query, limit })
                    .await
                {
                    Ok(RuntimePayload::MemoryRecords(records)) => {
                        let _ = evt_tx
                            .send(BackendEvent::MemorySourcesLoaded(records))
                            .await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Failed to inspect memory sources: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::PinMemory { memory_id, pinned } => {
                match runtime
                    .call(RuntimeOp::PinMemory { memory_id, pinned })
                    .await
                {
                    Ok(_) => {
                        let action = if pinned { "Pinned" } else { "Unpinned" };
                        let _ = evt_tx
                            .send(BackendEvent::MemoryActionCompleted {
                                message: format!("{action} memory {}", memory_id.0),
                            })
                            .await;
                        emit_context_status(&runtime, &evt_tx).await;
                    }
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Pin memory failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::CorrectMemory {
                target_id,
                corrected_content,
                reason,
            } => {
                match runtime
                    .call(RuntimeOp::CorrectMemory {
                        target_id,
                        corrected_content,
                        reason,
                    })
                    .await
                {
                    Ok(RuntimePayload::MemoryRecord(record)) => {
                        let _ = evt_tx
                            .send(BackendEvent::MemoryActionCompleted {
                                message: format!(
                                    "Corrected memory {} -> new record {}",
                                    target_id.0, record.id.0
                                ),
                            })
                            .await;
                        emit_context_status(&runtime, &evt_tx).await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Correct memory failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::SetRetentionPolicy { policy, grant } => {
                match runtime
                    .call(RuntimeOp::SetRetentionPolicy { policy, grant })
                    .await
                {
                    Ok(RuntimePayload::RetentionPolicy(updated)) => {
                        let _ = evt_tx
                            .send(BackendEvent::RetentionPolicyUpdated(updated))
                            .await;
                        emit_context_status(&runtime, &evt_tx).await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Set retention policy failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::RevokeRetentionPolicy => {
                match runtime.call(RuntimeOp::RevokeRetentionPolicy).await {
                    Ok(RuntimePayload::RetentionPolicy(updated)) => {
                        let _ = evt_tx
                            .send(BackendEvent::RetentionPolicyUpdated(updated))
                            .await;
                        emit_context_status(&runtime, &evt_tx).await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Revoke retention policy failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::PreviewRetentionSweep {
                reason,
                explicit_forget,
                target_ids,
            } => {
                match runtime
                    .call(RuntimeOp::PreviewRetentionSweep {
                        reason,
                        explicit_forget,
                        target_ids,
                    })
                    .await
                {
                    Ok(RuntimePayload::DeletionPlan(plan)) => {
                        let _ = evt_tx
                            .send(BackendEvent::RetentionSweepPreviewed(plan))
                            .await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Preview retention sweep failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::ExecuteRetentionSweep {
                plan,
                explicit_grant,
            } => {
                match runtime
                    .call(RuntimeOp::ExecuteRetentionSweep {
                        plan,
                        explicit_grant,
                    })
                    .await
                {
                    Ok(RuntimePayload::RetentionSweepExecuted { deleted_count }) => {
                        let _ = evt_tx
                            .send(BackendEvent::RetentionSweepExecuted { deleted_count })
                            .await;
                        emit_context_status(&runtime, &evt_tx).await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Execute retention sweep failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::RestoreTombstoned { memory_id } => {
                match runtime
                    .call(RuntimeOp::RestoreTombstoned { memory_id })
                    .await
                {
                    Ok(_) => {
                        let _ = evt_tx
                            .send(BackendEvent::MemoryActionCompleted {
                                message: format!("Restored tombstoned memory {}", memory_id.0),
                            })
                            .await;
                        emit_context_status(&runtime, &evt_tx).await;
                    }
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Restore tombstoned memory failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::CreateContextCheckpoint => {
                match runtime.call(RuntimeOp::CreateContextCheckpoint).await {
                    Ok(RuntimePayload::CheckpointCreated {
                        checkpoint_dir,
                        files,
                    }) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextCheckpointCreated {
                                checkpoint_dir,
                                files,
                            })
                            .await;
                        emit_context_status(&runtime, &evt_tx).await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::ContextGovernanceError(format!(
                                "Create context checkpoint failed: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::RefreshLibrary => {
                match runtime.call(RuntimeOp::ListLibraryFiles).await {
                    Ok(RuntimePayload::LibraryStatus(snapshot)) => {
                        let _ = evt_tx
                            .send(BackendEvent::LibraryStatusUpdated(snapshot))
                            .await;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::LibraryError(format!(
                                "Failed to list library files: {err}"
                            )))
                            .await;
                    }
                }
            }
            BackendCommand::IngestLibraryFiles { paths } => {
                match runtime
                    .call(RuntimeOp::IngestLibraryFiles {
                        source_paths: paths,
                    })
                    .await
                {
                    Ok(RuntimePayload::LibraryStatus(snapshot)) => {
                        let ingested = snapshot.ingested_files;
                        let _ = evt_tx
                            .send(BackendEvent::LibraryStatusUpdated(snapshot))
                            .await;
                        if ingested > 0 {
                            emit_context_status(&runtime, &evt_tx).await;
                        }
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = evt_tx
                            .send(BackendEvent::LibraryError(format!(
                                "Failed to ingest library files: {err}"
                            )))
                            .await;
                    }
                }
            }
        }
    }

    if let Ok(mut guard) = active_diagnostics.lock() {
        for (_, tx) in guard.drain() {
            let _ = tx.send(true);
        }
    }
    let _ = fwd_shutdown_tx.send(true);
    event_forwarder.abort();
    if let Some(probe) = resource_probe.take() {
        probe.abort();
    }
    if let Some(task) = library_scan_task.take() {
        task.abort();
    }
    if let Some(task) = step_projects_task.take() {
        task.abort();
    }
    runtime.shutdown_if_in_process().await;
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn spawn_diagnostic_run(
    ui_run_id: String,
    profile: RunProfile,
    source_root: Option<PathBuf>,
    selected_checks: Vec<String>,
    parent_run_id: Option<String>,
    paths: ClaraPaths,
    store: Arc<DiagnosticsStore>,
    evt_tx: mpsc::Sender<BackendEvent>,
    active_diagnostics: Arc<StdMutex<HashMap<String, watch::Sender<bool>>>>,
    run_id_map: Arc<StdMutex<HashMap<String, String>>>,
) {
    let (cancel_tx, cancel_rx) = watch::channel(false);
    if let Ok(mut guard) = active_diagnostics.lock() {
        guard.insert(ui_run_id.clone(), cancel_tx);
    }

    let planned_checks: Vec<String> =
        select_checks(profile, source_root.as_deref(), &selected_checks)
            .into_iter()
            .map(|d| d.id)
            .collect();

    tokio::spawn(async move {
        let mut cfg = RunnerConfig::new(paths);
        cfg.source_root = source_root;
        cfg.parent_run_id = parent_run_id;
        cfg.allow_display =
            std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some();
        cfg.allow_live = std::env::var_os("CLARA_TEST_MODEL").is_some();
        let runner = DiagnosticsRunner::new(cfg);

        let (prog_tx, mut prog_rx) = mpsc::channel::<DiagnosticProgressEvent>(128);
        let fwd_ui_id = ui_run_id.clone();
        let fwd_evt_tx = evt_tx.clone();
        let fwd_id_map = Arc::clone(&run_id_map);
        let fwd_planned = planned_checks.clone();
        let forwarder = tokio::spawn(async move {
            let mut last_completed: usize = 0;
            let mut last_total: usize = fwd_planned.len();
            let mut last_check: Option<String> = None;

            while let Some(ev) = prog_rx.recv().await {
                match ev {
                    DiagnosticProgressEvent::RunStarted {
                        run_id: store_run_id,
                        profile,
                        planned_count,
                    } => {
                        if let Ok(mut map) = fwd_id_map.lock() {
                            map.insert(fwd_ui_id.clone(), store_run_id);
                        }
                        last_total = planned_count;
                        let _ = fwd_evt_tx
                            .send(BackendEvent::DiagnosticsStarted {
                                run_id: fwd_ui_id.clone(),
                                profile,
                                planned_total: planned_count,
                                planned_checks: fwd_planned.clone(),
                            })
                            .await;
                    }
                    DiagnosticProgressEvent::CheckStarted {
                        check_id,
                        index,
                        total,
                        ..
                    } => {
                        last_completed = index;
                        last_total = total;
                        last_check = Some(check_id.clone());
                        let _ = fwd_evt_tx.try_send(BackendEvent::DiagnosticsProgress {
                            run_id: fwd_ui_id.clone(),
                            completed: index,
                            total,
                            current_check: Some(check_id),
                            result: None,
                            log_line: None,
                        });
                    }
                    DiagnosticProgressEvent::CheckCompleted {
                        result,
                        index,
                        total,
                        ..
                    } => {
                        last_completed = index.saturating_add(1);
                        last_total = total;
                        last_check = Some(result.check_id.clone());
                        let _ = fwd_evt_tx
                            .send(BackendEvent::DiagnosticsProgress {
                                run_id: fwd_ui_id.clone(),
                                completed: last_completed,
                                total,
                                current_check: last_check.clone(),
                                result: Some(result),
                                log_line: None,
                            })
                            .await;
                    }
                    DiagnosticProgressEvent::LogLine { check_id, line, .. } => {
                        let formatted = match check_id {
                            Some(id) => format!("[{id}] {line}"),
                            None => line,
                        };
                        let _ = fwd_evt_tx.try_send(BackendEvent::DiagnosticsProgress {
                            run_id: fwd_ui_id.clone(),
                            completed: last_completed,
                            total: last_total,
                            current_check: last_check.clone(),
                            result: None,
                            log_line: Some(formatted),
                        });
                    }
                    DiagnosticProgressEvent::RunFinished { .. } => {}
                }
            }
        });

        let outcome = runner
            .run(
                profile,
                &selected_checks,
                &store,
                Some(cancel_rx),
                Some(prog_tx),
            )
            .await;

        let _ = forwarder.await;
        if let Ok(mut guard) = active_diagnostics.lock() {
            guard.remove(&ui_run_id);
        }

        match outcome {
            Ok(mut record) => {
                if let Ok(mut map) = run_id_map.lock() {
                    map.insert(ui_run_id.clone(), record.run_id.clone());
                    // Keep recent run mappings bounded to match UI/store history (50).
                    while map.len() > 50 {
                        let Some(oldest_key) =
                            map.keys().filter(|k| *k != &ui_run_id).min().cloned()
                        else {
                            break;
                        };
                        map.remove(&oldest_key);
                    }
                }
                record.run_id = ui_run_id;
                let _ = evt_tx
                    .send(BackendEvent::DiagnosticsFinished { run: record })
                    .await;
            }
            Err(err) => {
                if let Ok(mut map) = run_id_map.lock() {
                    map.remove(&ui_run_id);
                }
                let _ = evt_tx
                    .send(BackendEvent::DiagnosticsFailed {
                        run_id: Some(ui_run_id),
                        error: err.to_string(),
                    })
                    .await;
            }
        }
    });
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
    use clara_conversation::{SessionStore, TurnStatus};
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
                session_id: None,
                request_id: 1,
                durable_request_id: None,
                content: "hello".to_string(),
                max_tokens: 8,
                temperature: 0.0,
                fresh_context: false,
            })
            .await
            .unwrap();
        let completed = tokio::time::timeout(Duration::from_millis(500), async {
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
        let _ = worker.await;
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
                session_id: None,
                request_id: 7,
                durable_request_id: None,
                content: "hello".to_string(),
                max_tokens: 600,
                temperature: 0.0,
                fresh_context: false,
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
        let _ = worker.await;
        server.abort();
    }

    #[tokio::test]
    async fn completed_chat_persists_user_and_assistant_turns_to_session_store() {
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
                session_id: None,
                request_id: 9,
                durable_request_id: None,
                content: "Remember my favorite color is cobalt.".to_string(),
                max_tokens: 32,
                temperature: 0.0,
                fresh_context: false,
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

        let sessions = SessionStore::open(&paths.data_dir.join("sessions.sqlite3")).unwrap();
        let (_session, turns) = sessions.restore_latest_session().unwrap().unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].role, "user");
        assert_eq!(turns[0].content, "Remember my favorite color is cobalt.");
        assert_eq!(turns[0].status, TurnStatus::Completed);
        assert_eq!(turns[1].role, "assistant");
        assert_eq!(turns[1].content, "Remembered reply.");
        assert_eq!(turns[1].status, TurnStatus::Completed);
    }

    #[tokio::test]
    async fn send_chat_request_id_1_across_launches_does_not_collide_in_session_store() {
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
                            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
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

        // First launch sends request_id = 1.
        for turn_idx in 0..2 {
            let (cmd_tx, cmd_rx) = mpsc::channel(8);
            let (evt_tx, mut evt_rx) = mpsc::channel(8);
            let (_shutdown_tx, shutdown_rx) = watch::channel(false);
            let worker = tokio::spawn(run_backend_loop(
                paths.clone(),
                config.clone(),
                cmd_rx,
                evt_tx,
                shutdown_rx,
            ));

            cmd_tx
                .send(BackendCommand::SendChat {
                    session_id: None,
                    request_id: 1,
                    durable_request_id: None,
                    content: format!("turn {turn_idx}"),
                    max_tokens: 16,
                    temperature: 0.0,
                    fresh_context: false,
                })
                .await
                .unwrap();

            let completed = tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    match evt_rx.recv().await {
                        Some(BackendEvent::StreamCompleted { request_id: 1, .. }) => break Ok(()),
                        Some(BackendEvent::StreamFailed {
                            request_id: 1,
                            error,
                            ..
                        }) => break Err(error),
                        Some(_) => {}
                        None => break Err("channel closed".to_string()),
                    }
                }
            })
            .await
            .expect("timed out waiting for chat completion");
            assert!(
                completed.is_ok(),
                "launch {turn_idx} failed with {completed:?}"
            );

            let _ = cmd_tx.send(BackendCommand::Shutdown).await;
            let _ = worker.await;
        }
        server.abort();

        let sessions = SessionStore::open(&paths.data_dir.join("sessions.sqlite3")).unwrap();
        let (_session, turns) = sessions.restore_latest_session().unwrap().unwrap();
        assert_eq!(turns.len(), 4);
    }

    #[tokio::test]
    async fn configure_command_forwards_updated_config_to_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = ClaraPaths {
            config_dir: tmp.path().join("config"),
            data_dir: tmp.path().join("data"),
            state_dir: tmp.path().join("state"),
            cache_dir: tmp.path().join("cache"),
            config_file: tmp.path().join("config/clara.toml"),
        };
        paths.ensure_dirs().unwrap();
        let config = ClaraConfig::default();
        let rt = ClaraRuntime::start_with_backend(paths.clone(), config.clone(), None).unwrap();
        let handle = RuntimeHandle::InProcess(Arc::clone(&rt));

        let mut updated = config;
        updated.inference.max_context_tokens = 8192;
        updated.persona_name = "Updated Clara".to_string();

        handle
            .call(RuntimeOp::Configure {
                core_config: Box::new(updated),
            })
            .await
            .unwrap();

        let applied = rt.config();
        assert_eq!(applied.inference.max_context_tokens, 8192);
        assert_eq!(applied.persona_name, "Updated Clara");
        rt.shutdown().await.unwrap();
    }
}
