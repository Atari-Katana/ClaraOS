//! Unified `ClaraRuntime` owning lock, stores, scheduler, projects, and session orchestration.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use clara_bureau::{AgentResult, BureauExecutor, BureauRuntime, BureauStore, StoredBureauTask};
use clara_conversation::{
    SessionRecord, SessionStore, StreamingCheckpointer, TurnRecord, TurnStatus,
};
use clara_core::temporal::{Actor, RecordId};
use clara_core::{
    classify_user_message_trigger, AffectiveState, AffectiveTrigger, ApprovedStatusSet,
    ClaraConfig, ClaraPaths, EmotionLabel, EmotionTransition, StatusGuardDecision,
    StatusGuardMetrics, StatusGuardMetricsSnapshot, StatusScope,
};
use clara_curiosity::{CuriosityEngine, CuriosityPolicy};
use clara_governor::{
    sha256_hex, ActionInitiator, AutonomyControlState, AutonomyGovernor, DeletionManifestEntry,
    DeletionPlan, DeletionPlanItem, ExplicitUserGrant, GovernorStore, RetentionPolicy,
};
use clara_inference::{
    ChatMessage, EvictionAction, GenerateRequest, InferenceBackend, InferenceError,
    InferencePriority, InferenceQueueGate, InferenceScheduler, LlamaCppBackend, ModelCategory,
    QueueSlotPermit, VramBudgetSnapshot, VramBudgetTracker, VramDecision, VramEvictionHandler,
};
use clara_memory::library::MAX_LIBRARY_FILE_BYTES;
use clara_memory::{
    default_library_dir, AccessClass, LexicalHashEmbedder, LibraryAutoChecker, MemoryClass,
    MemoryEngine, MemoryRecord, NewMemory, VerificationStatus,
};
use clara_observatory::{BehaviorOrigin, NewObservation, ObservationCategory, ObservatoryStore};
use clara_projects::{GoalGenerator, GoalPolicy, ManagedProject, ProjectManager, ProjectStatus};
use clara_sandbox::{
    SandboxCapabilities, SandboxError, SandboxOutput, SandboxPolicy, SandboxRunner,
};
use clara_supervisor::{QuotaTracker, ResourceQuota, Supervisor, SupervisorStore};
use clara_uto::TemporalStore;
use clara_voice::{build_tts_engine, SubprocessAudioBackend, TtsStreamSink};
use tokio::sync::{broadcast, mpsc, watch, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::context::{estimate_text_tokens, ContextBuilder, ContextSelectionTrace};
use crate::emotion_store::EmotionStore;
use crate::error::{Result, RuntimeError};
use crate::learning::process_learning_outbox_batch;
use crate::lock::NamespaceLock;
use crate::protocol::{
    ContextStatusSnapshot, LibraryStatusSnapshot, RuntimeEvent, RuntimeEventEnvelope, RuntimeStatus,
};

const DEFAULT_LLAMA_SERVER_URL: &str = "http://127.0.0.1:8080";
const LLAMA_PROBE_TIMEOUT_MS: u64 = 500;
const EVENT_RING_CAPACITY: usize = 1024;
const EVENT_BROADCAST_CAPACITY: usize = 256;
const LEARNING_WORKER_INTERVAL: Duration = Duration::from_secs(2);
const MAX_LIBRARY_IMPORT_PATHS: usize = 256;
const MAX_LIBRARY_IMPORT_BYTES: u64 = MAX_LIBRARY_FILE_BYTES;

/// Registry of active cancellation senders for chats and projects.
#[derive(Debug, Default)]
pub struct CancellationRegistry {
    chat_cancels: StdMutex<HashMap<String, watch::Sender<bool>>>,
    project_cancels: StdMutex<HashMap<RecordId, watch::Sender<bool>>>,
}

impl CancellationRegistry {
    /// Create an empty cancellation registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a cancellation channel for a chat `request_id`.
    pub fn register_chat(&self, request_id: &str) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        let mut guard = self
            .chat_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(request_id.to_string(), tx);
        rx
    }

    /// Signal cancellation for a chat `request_id`. Returns `true` if an active request existed.
    pub fn cancel_chat(&self, request_id: &str) -> bool {
        let guard = self
            .chat_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tx) = guard.get(request_id) {
            let _ = tx.send(true);
            true
        } else {
            false
        }
    }

    /// Remove a finished chat `request_id`.
    pub fn remove_chat(&self, request_id: &str) {
        let mut guard = self
            .chat_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(request_id);
    }

    /// Register a cancellation channel for a project `project_id`.
    pub fn register_project(&self, project_id: RecordId) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        let mut guard = self
            .project_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(project_id, tx);
        rx
    }

    /// Signal cancellation for a project `project_id`. Returns `true` if active.
    pub fn cancel_project(&self, project_id: RecordId) -> bool {
        let guard = self
            .project_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tx) = guard.get(&project_id) {
            let _ = tx.send(true);
            true
        } else {
            false
        }
    }

    /// Remove a finished project cancellation token.
    pub fn remove_project(&self, project_id: RecordId) {
        let mut guard = self
            .project_cancels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(&project_id);
    }

    /// Signal cancellation for all active chats and projects.
    pub fn cancel_all(&self) {
        {
            let guard = self
                .chat_cancels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for tx in guard.values() {
                let _ = tx.send(true);
            }
        }
        {
            let guard = self
                .project_cancels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for tx in guard.values() {
                let _ = tx.send(true);
            }
        }
    }
}

struct SchedulerBureauExecutor {
    scheduler: Option<Arc<InferenceScheduler>>,
    model_name: String,
    timeout: Duration,
}

impl SchedulerBureauExecutor {
    fn new(
        scheduler: Option<Arc<InferenceScheduler>>,
        model_name: impl Into<String>,
        timeout: Duration,
    ) -> Self {
        Self {
            scheduler,
            model_name: model_name.into(),
            timeout,
        }
    }
}

impl BureauExecutor for SchedulerBureauExecutor {
    fn execute_task<'a>(
        &'a self,
        task: &'a StoredBureauTask,
        tool_context: String,
        cancel_rx: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = clara_bureau::Result<AgentResult>> + Send + 'a>> {
        Box::pin(async move {
            let Some(ref scheduler) = self.scheduler else {
                return Err(clara_bureau::BureauError::PolicyViolation(
                    "inference backend unavailable".to_string(),
                ));
            };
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
            let resp = scheduler
                .submit(req, cancel_rx)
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

struct EventLog {
    next_seq: u64,
    ring: VecDeque<RuntimeEventEnvelope>,
}

impl EventLog {
    fn new() -> Self {
        Self {
            next_seq: 0,
            ring: VecDeque::with_capacity(EVENT_RING_CAPACITY),
        }
    }

    fn push(&mut self, event: RuntimeEvent) -> RuntimeEventEnvelope {
        self.next_seq = self.next_seq.saturating_add(1);
        let env = RuntimeEventEnvelope {
            seq: self.next_seq,
            timestamp: Utc::now(),
            event,
        };
        if self.ring.len() >= EVENT_RING_CAPACITY {
            self.ring.pop_front();
        }
        self.ring.push_back(env.clone());
        env
    }

    fn since(&self, since_seq: u64) -> Vec<RuntimeEventEnvelope> {
        self.ring
            .iter()
            .filter(|e| e.seq > since_seq)
            .cloned()
            .collect()
    }

    fn latest_seq(&self) -> u64 {
        self.next_seq
    }
}

/// Acknowledgement returned immediately when a chat request is accepted and queued.
#[derive(Debug, Clone)]
pub struct ChatDispatch {
    pub session_id: RecordId,
    pub user_turn_id: RecordId,
    pub request_id: String,
}

/// Adapter coupling [`QuotaTracker::try_acquire_queued_inference`] to [`InferenceScheduler`].
struct SupervisorQueueGate {
    quotas: QuotaTracker,
}

impl SupervisorQueueGate {
    const fn new(quotas: QuotaTracker) -> Self {
        Self { quotas }
    }
}

impl InferenceQueueGate for SupervisorQueueGate {
    fn try_acquire(&self) -> Option<QueueSlotPermit> {
        self.quotas
            .try_acquire_queued_inference()
            .map(QueueSlotPermit::new)
    }

    fn limit(&self) -> usize {
        self.quotas.limits().max_queued_inference
    }
}

/// Central VRAM eviction handler delegating to `MemoryEngine` and `InferenceBackend`.
struct RuntimeVramEvictionHandler {
    memory: Arc<MemoryEngine>,
    backend: Option<Arc<dyn InferenceBackend>>,
}

impl VramEvictionHandler for RuntimeVramEvictionHandler {
    fn execute_eviction<'a>(
        &'a self,
        action: &'a EvictionAction,
    ) -> Pin<Box<dyn Future<Output = clara_inference::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            match action {
                EvictionAction::OffloadToCpu { .. } => {
                    let mem = Arc::clone(&self.memory);
                    tokio::task::spawn_blocking(move || mem.offload_embedder_to_cpu())
                        .await
                        .map_err(|e| InferenceError::Process(format!("offload join error: {e}")))?
                        .map_err(|e| InferenceError::Process(e.to_string()))?;
                    Ok(())
                }
                EvictionAction::UnloadModel {
                    category: ModelCategory::Llm,
                    ..
                } => {
                    if let Some(ref b) = self.backend {
                        b.unload_backend().await?;
                    }
                    Ok(())
                }
                EvictionAction::UnloadModel { .. } => Ok(()),
            }
        })
    }
}

/// Single common Clara OS runtime owning all durable stores, the namespace lock,
/// the shared inference scheduler, project evaluation, and event broadcast.
pub struct ClaraRuntime {
    lock: StdMutex<Option<NamespaceLock>>,
    paths: ClaraPaths,
    config: RwLock<ClaraConfig>,
    supervisor: Arc<Supervisor>,
    memory: Arc<MemoryEngine>,
    temporal: Arc<TemporalStore>,
    governor: Arc<AutonomyGovernor>,
    observatory: Arc<ObservatoryStore>,
    library_checker: Arc<LibraryAutoChecker>,
    curiosity: Arc<CuriosityEngine>,
    bureau: Arc<BureauRuntime>,
    projects: Arc<ProjectManager>,
    goals: Arc<GoalGenerator>,
    sessions: Arc<SessionStore>,
    emotion: Arc<EmotionStore>,
    sandbox: Arc<SandboxRunner>,
    scheduler: Option<Arc<InferenceScheduler>>,
    vram_tracker: Arc<VramBudgetTracker>,
    eviction_handler: Arc<RuntimeVramEvictionHandler>,
    tts_sink: Option<Arc<TtsStreamSink>>,
    voice_cancel_tx: StdMutex<Option<watch::Sender<bool>>>,
    cancellations: Arc<CancellationRegistry>,
    shutdown_tx: watch::Sender<bool>,
    worker_handle: AsyncMutex<Option<JoinHandle<()>>>,
    learning_worker_handle: AsyncMutex<Option<JoinHandle<()>>>,
    chat_handles: StdMutex<Vec<JoinHandle<()>>>,
    events: StdMutex<EventLog>,
    event_tx: broadcast::Sender<RuntimeEventEnvelope>,
    degraded_subsystems: Vec<String>,
    last_context_trace: StdMutex<Option<ContextSelectionTrace>>,
    last_committed_save: StdMutex<Option<DateTime<Utc>>>,
    restore_status: StdMutex<String>,
    truth_metrics: Arc<StatusGuardMetrics>,
    status_attempt: AtomicU64,
}

impl ClaraRuntime {
    /// Start the runtime, probing a configured or local `llama-server` endpoint if reachable.
    pub async fn start(paths: ClaraPaths, config: ClaraConfig) -> Result<Arc<Self>> {
        let (base_url, health_url) = resolve_llama_urls(&config);
        let backend = if probe_llama_server(&health_url).await {
            let b: Arc<dyn InferenceBackend> = Arc::new(LlamaCppBackend::connect_existing(
                base_url,
                config.inference.max_context_tokens,
            ));
            Some(b)
        } else {
            None
        };
        Self::start_with_backend(paths, config, backend)
    }

    /// Start the runtime with an explicit optional [`InferenceBackend`].
    pub fn start_with_backend(
        paths: ClaraPaths,
        config: ClaraConfig,
        backend: Option<Arc<dyn InferenceBackend>>,
    ) -> Result<Arc<Self>> {
        Self::start_with_backend_and_library_dir(paths, config, backend, None)
    }

    /// Start the runtime with an explicit optional [`InferenceBackend`] and library directory.
    ///
    /// When `library_dir` is `None`, the configured `CLARA_LIBRARY_DIR` / default
    /// library directory is used.
    #[allow(clippy::too_many_lines)]
    pub fn start_with_backend_and_library_dir(
        paths: ClaraPaths,
        config: ClaraConfig,
        backend: Option<Arc<dyn InferenceBackend>>,
        library_dir: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        paths
            .ensure_dirs()
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))?;
        let lock = NamespaceLock::acquire(&paths.state_dir)?;

        let supervisor_store = Arc::new(SupervisorStore::open(
            &paths.data_dir.join("supervisor.sqlite3"),
        )?);
        let quota = ResourceQuota {
            max_queued_inference: config.inference.max_queued_requests,
            ..ResourceQuota::default()
        };
        let (supervisor, _recovery) = Supervisor::start(supervisor_store, quota)?;
        let supervisor = Arc::new(supervisor);

        let memory = Arc::new(MemoryEngine::open(
            &paths.data_dir.join("memory.sqlite3"),
            Arc::new(LexicalHashEmbedder::default()),
        )?);
        let _ = memory.supersede_obsolete_permission_denials(Utc::now())?;

        let temporal = Arc::new(TemporalStore::open(&paths.data_dir.join("uto.sqlite3"))?);
        let governor_store = Arc::new(GovernorStore::open(
            &paths.data_dir.join("governor.sqlite3"),
        )?);
        let governor = Arc::new(AutonomyGovernor::new(governor_store));
        let observatory = Arc::new(ObservatoryStore::open(
            &paths.data_dir.join("observatory.sqlite3"),
        )?);
        let library_checker = Arc::new(LibraryAutoChecker::open(
            &paths.data_dir.join("library_checker.sqlite3"),
            library_dir.unwrap_or_else(default_library_dir),
        )?);
        let curiosity = Arc::new(
            CuriosityEngine::open(
                &paths.data_dir.join("curiosity.sqlite3"),
                Arc::clone(&memory),
                CuriosityPolicy::default(),
            )
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))?,
        );

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let mut degraded_subsystems = Vec::new();
        let hw_profile = clara_core::probe_hardware();
        let total_vram_mib = hw_profile.gpu_vram_total_mib.unwrap_or(8192);
        let vram_tracker = Arc::new(VramBudgetTracker::new(total_vram_mib, 512));
        if memory.embedder().vram_footprint_mib() > 0 {
            let _ = vram_tracker.register_allocation(
                "embed-primary",
                ModelCategory::Embedding,
                memory.embedder().vram_footprint_mib(),
                true,
            );
        }
        let eviction_handler = Arc::new(RuntimeVramEvictionHandler {
            memory: Arc::clone(&memory),
            backend: backend.clone(),
        });
        let queue_gate = Arc::new(SupervisorQueueGate::new(supervisor.quotas().clone()));
        let (scheduler, worker_handle) = if let Some(b) = backend {
            let sched = Arc::new(
                InferenceScheduler::from_backend(b, config.inference.max_queued_requests)
                    .with_queue_gate(queue_gate),
            );
            let worker_sched = Arc::clone(&sched);
            let worker_shutdown = shutdown_rx;
            let handle = tokio::spawn(async move {
                worker_sched.run_worker(worker_shutdown).await;
            });
            (Some(sched), Some(handle))
        } else {
            degraded_subsystems.push("inference".to_string());
            (None, None)
        };

        let tts_sink = if config.voice.enabled {
            if let Some(tts) = build_tts_engine(&config.voice) {
                let playback: Arc<dyn clara_voice::AudioPlayback> =
                    Arc::new(SubprocessAudioBackend::probe());
                Some(Arc::new(TtsStreamSink::new(tts, Some(playback))))
            } else {
                degraded_subsystems.push("voice".to_string());
                None
            }
        } else {
            None
        };

        let model_name = config
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let bureau_store = Arc::new(
            BureauStore::open(&paths.data_dir.join("bureau.sqlite3"))
                .map_err(|e| RuntimeError::Unavailable(e.to_string()))?,
        );
        let executor = Arc::new(SchedulerBureauExecutor::new(
            scheduler.clone(),
            model_name,
            Duration::from_secs(config.autonomy.per_item_timeout_secs.max(30)),
        ));
        let bureau = Arc::new(
            BureauRuntime::new(bureau_store, Arc::clone(&memory), executor)
                .with_governor(Arc::clone(&governor)),
        );
        if let Err(err) = bureau.recover_interrupted(Utc::now()) {
            warn!(error = %err, "bureau crash recovery reported error during startup");
        }
        let projects = Arc::new(ProjectManager::open(
            &paths.data_dir.join("projects.sqlite3"),
            paths.data_dir.join("artifacts"),
            Arc::clone(&temporal),
            Arc::clone(&bureau),
        )?);
        let goals = Arc::new(GoalGenerator::open(
            &paths.data_dir.join("goals.sqlite3"),
            GoalPolicy::default(),
        )?);
        let sessions = Arc::new(SessionStore::open(
            &paths.data_dir.join("sessions.sqlite3"),
        )?);
        let emotion = Arc::new(EmotionStore::open(&paths.data_dir.join("emotion.sqlite3"))?);
        let _ = emotion.load_and_decay(Utc::now())?;
        let sandbox = Arc::new(SandboxRunner::new(SandboxPolicy::strict(
            paths.data_dir.join("workspace"),
        )));

        let (event_tx, _) = broadcast::channel(EVENT_BROADCAST_CAPACITY);
        let sessions_schema = sessions.schema_version()?;
        let memory_ok = memory.integrity_check()?;
        let initial_restore_status = if memory_ok {
            format!("ok (sessions_schema=v{sessions_schema}, memory_integrity=ok)")
        } else {
            degraded_subsystems.push("memory_integrity".to_string());
            format!("degraded (sessions_schema=v{sessions_schema}, memory_integrity=failed)")
        };

        let learning_shutdown_rx = shutdown_tx.subscribe();
        let runtime = Arc::new(Self {
            lock: StdMutex::new(Some(lock)),
            paths,
            config: RwLock::new(config),
            supervisor,
            memory,
            temporal,
            governor,
            observatory,
            library_checker,
            curiosity,
            bureau,
            projects,
            goals,
            sessions,
            emotion,
            sandbox,
            scheduler,
            vram_tracker,
            eviction_handler,
            tts_sink,
            voice_cancel_tx: StdMutex::new(None),
            cancellations: Arc::new(CancellationRegistry::new()),
            shutdown_tx,
            worker_handle: AsyncMutex::new(worker_handle),
            learning_worker_handle: AsyncMutex::new(None),
            chat_handles: StdMutex::new(Vec::new()),
            events: StdMutex::new(EventLog::new()),
            event_tx,
            degraded_subsystems,
            last_context_trace: StdMutex::new(None),
            last_committed_save: StdMutex::new(None),
            restore_status: StdMutex::new(initial_restore_status),
            truth_metrics: Arc::new(StatusGuardMetrics::default()),
            status_attempt: AtomicU64::new(0),
        });

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let rt_learning = Arc::clone(&runtime);
            let mut rx = learning_shutdown_rx;
            let jh = handle.spawn(async move {
                let start = tokio::time::Instant::now() + LEARNING_WORKER_INTERVAL;
                let mut ticker = tokio::time::interval_at(start, LEARNING_WORKER_INTERVAL);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    tokio::select! {
                        _ = ticker.tick() => {
                            if *rx.borrow() {
                                break;
                            }
                            if let Err(err) = rt_learning.process_learning_outbox_once(8).await {
                                debug!(error = %err, "background learning outbox tick failed");
                            }
                        }
                        res = rx.changed() => {
                            if res.is_err() || *rx.borrow() {
                                break;
                            }
                        }
                    }
                }
            });
            if let Ok(mut guard) = runtime.learning_worker_handle.try_lock() {
                *guard = Some(jh);
            }
        }

        let _ = runtime.observatory.record(NewObservation {
            origin: BehaviorOrigin::Scripted,
            category: ObservationCategory::IdlePeriod,
            actor: Actor::System,
            summary: "clara-runtime initialized".to_string(),
            tokens_cost: 0,
            recorded_at: Utc::now(),
        });

        Ok(runtime)
    }

    /// Paths owned by this runtime instance.
    #[must_use]
    pub const fn paths(&self) -> &ClaraPaths {
        &self.paths
    }

    /// Configuration owned by this runtime instance.
    #[must_use]
    pub fn config(&self) -> ClaraConfig {
        self.config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Update the runtime configuration live.
    pub fn configure(&self, new_config: ClaraConfig) {
        let mut guard = self
            .config
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = new_config;
    }

    /// Access the supervisor.
    #[must_use]
    pub const fn supervisor(&self) -> &Arc<Supervisor> {
        &self.supervisor
    }

    /// Access the central VRAM budget tracker.
    #[must_use]
    pub const fn vram_tracker(&self) -> &Arc<VramBudgetTracker> {
        &self.vram_tracker
    }

    /// Capture a point-in-time snapshot of tracked VRAM allocations.
    pub fn vram_snapshot(&self) -> Result<VramBudgetSnapshot> {
        self.vram_tracker
            .snapshot()
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))
    }

    /// Reserve VRAM for a subsystem, evicting idle lower-priority models if needed.
    pub async fn reserve_vram(
        &self,
        id: &str,
        category: ModelCategory,
        requested_mib: u64,
        evictable: bool,
    ) -> Result<VramDecision> {
        self.vram_tracker
            .ensure_capacity_and_reserve(
                id,
                category,
                requested_mib,
                evictable,
                self.eviction_handler.as_ref(),
            )
            .await
            .map_err(|e| RuntimeError::Unavailable(e.to_string()))
    }

    /// Speak `text` through the wired local TTS stream sink (if voice is enabled).
    pub async fn speak_text(&self, text: &str) -> Result<()> {
        let Some(ref sink) = self.tts_sink else {
            return Err(RuntimeError::Unavailable(
                "voice TTS subsystem is not enabled or unavailable".to_string(),
            ));
        };
        let (cancel_tx, cancel_rx) = watch::channel(false);
        if let Ok(mut guard) = self.voice_cancel_tx.lock() {
            if let Some(prev) = guard.replace(cancel_tx) {
                let _ = prev.send(true);
            }
        }
        let (delta_tx, delta_rx) = mpsc::channel(16);
        let _ = delta_tx.send(text.to_string()).await;
        drop(delta_tx);
        let _ = self.emit_event(RuntimeEvent::VoiceStateChanged {
            state: "speaking".to_string(),
        });
        let res = sink.consume_deltas(delta_rx, cancel_rx).await;
        let _ = self.emit_event(RuntimeEvent::VoiceStateChanged {
            state: "idle".to_string(),
        });
        match res {
            Ok(_) => Ok(()),
            Err(clara_voice::VoiceError::Cancelled) => {
                let _ = self.emit_event(RuntimeEvent::VoiceBargeIn {
                    request_id: "voice-direct".to_string(),
                });
                Ok(())
            }
            Err(err) => Err(RuntimeError::Unavailable(err.to_string())),
        }
    }

    /// Cancel any active voice playback or synthesis (barge-in).
    pub fn cancel_voice(&self) {
        if let Ok(mut guard) = self.voice_cancel_tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(true);
            }
        }
    }

    /// Access the memory engine.
    #[must_use]
    pub const fn memory(&self) -> &Arc<MemoryEngine> {
        &self.memory
    }

    /// Access the temporal store.
    #[must_use]
    pub const fn temporal(&self) -> &Arc<TemporalStore> {
        &self.temporal
    }

    /// Access the autonomy governor.
    #[must_use]
    pub const fn governor(&self) -> &Arc<AutonomyGovernor> {
        &self.governor
    }

    /// Access the observatory store.
    #[must_use]
    pub const fn observatory(&self) -> &Arc<ObservatoryStore> {
        &self.observatory
    }

    /// Access the library auto-checker.
    #[must_use]
    pub const fn library_checker(&self) -> &Arc<LibraryAutoChecker> {
        &self.library_checker
    }

    /// List files currently present in the Clara library directory.
    pub fn list_library_files(&self) -> Result<LibraryStatusSnapshot> {
        let lib_dir = self.library_checker.library_dir().to_path_buf();
        std::fs::create_dir_all(&lib_dir)?;
        let files = collect_library_files(&lib_dir)?;
        Ok(LibraryStatusSnapshot {
            library_dir: lib_dir.display().to_string(),
            files,
            ingested_files: 0,
            skipped_files: 0,
            chunks_created: 0,
            warnings: Vec::new(),
        })
    }

    /// Copy valid source files into the Clara library directory and ingest them into memory.
    pub fn ingest_library_files(
        &self,
        source_paths: &[std::path::PathBuf],
    ) -> Result<LibraryStatusSnapshot> {
        let lib_dir = self.library_checker.library_dir().to_path_buf();
        std::fs::create_dir_all(&lib_dir)?;
        let canonical_lib_dir = std::fs::canonicalize(&lib_dir).map_err(|err| {
            RuntimeError::Unavailable(format!(
                "failed to canonicalize library directory `{}`: {err}",
                lib_dir.display()
            ))
        })?;
        let mut warnings = Vec::new();

        if source_paths.len() > MAX_LIBRARY_IMPORT_PATHS {
            warnings.push(format!(
                "source path limit exceeded: received {} paths, processing only the first {MAX_LIBRARY_IMPORT_PATHS}",
                source_paths.len()
            ));
        }

        for src in source_paths.iter().take(MAX_LIBRARY_IMPORT_PATHS) {
            if let Some(warning) = import_library_source(src, &canonical_lib_dir) {
                warnings.push(warning);
            }
        }

        let report = self
            .library_checker
            .scan_and_ingest(&self.memory, Utc::now())?;
        let ingested_files = report.ingested_files.len() + report.updated_files.len();
        let skipped_files = report.skipped_unchanged + report.skipped_duplicate_in_memory;
        let chunks_created = report
            .ingested_files
            .iter()
            .chain(report.updated_files.iter())
            .map(|doc| doc.chunks_committed)
            .sum();
        warnings.extend(report.errors);

        let files = collect_library_files(&lib_dir)?;
        Ok(LibraryStatusSnapshot {
            library_dir: lib_dir.display().to_string(),
            files,
            ingested_files,
            skipped_files,
            chunks_created,
            warnings,
        })
    }

    /// Access the curiosity engine.
    #[must_use]
    pub const fn curiosity(&self) -> &Arc<CuriosityEngine> {
        &self.curiosity
    }

    /// Access the bureau runtime.
    #[must_use]
    pub const fn bureau(&self) -> &Arc<BureauRuntime> {
        &self.bureau
    }

    /// Access the project manager.
    #[must_use]
    pub const fn projects(&self) -> &Arc<ProjectManager> {
        &self.projects
    }

    /// Access the autonomous goal generator.
    #[must_use]
    pub const fn goals(&self) -> &Arc<GoalGenerator> {
        &self.goals
    }

    /// Emit internal drive signals from [`CuriosityEngine`] and ingest them into
    /// [`GoalGenerator`] so autonomous cognition pulls ranked goals.
    pub fn sync_drives_to_goals(&self, now: DateTime<Utc>) -> Result<usize> {
        let affect = self.emotion.current_state()?;
        let signals = self
            .curiosity
            .emit_drive_signals_with_affect(Some(&affect), now)?;
        if signals.is_empty() {
            return Ok(0);
        }
        let ingested = self
            .goals
            .ingest_drive_signals_with_affect(&signals, Some(&affect), now)?;
        Ok(ingested.len())
    }

    /// Run memory consolidation & procedural pattern promotion, then route
    /// [`clara_core::ConsolidationFeedback`] upward to [`CuriosityEngine`] and [`GoalGenerator`].
    pub fn run_consolidation_cycle(
        &self,
        now: DateTime<Utc>,
    ) -> Result<clara_core::ConsolidationFeedback> {
        let (_summary, feedback) = self.memory.consolidate_and_promote(16, 2, now)?;
        self.curiosity.apply_consolidation_feedback(&feedback)?;
        self.goals.apply_consolidation_feedback(&feedback)?;
        let transition = self.emotion.apply_trigger(
            &AffectiveTrigger::MemoryConsolidation {
                consolidated_count: feedback.consolidated_count,
                promoted_patterns: feedback.promoted_patterns.len(),
                contradictions: 0,
            },
            now,
        )?;
        self.emit_event(RuntimeEvent::AffectiveStateChanged {
            state: transition.state,
            label: transition.new_label,
        });
        Ok(feedback)
    }

    /// Access the durable conversation session store.
    #[must_use]
    pub const fn sessions(&self) -> &Arc<SessionStore> {
        &self.sessions
    }

    /// Access the durable affective state store.
    #[must_use]
    pub const fn emotion(&self) -> &Arc<EmotionStore> {
        &self.emotion
    }

    /// Access the capability-based command sandbox runner.
    #[must_use]
    pub const fn sandbox(&self) -> &Arc<SandboxRunner> {
        &self.sandbox
    }

    /// Inspect host availability of `bwrap` and `prlimit`.
    #[must_use]
    pub fn sandbox_capabilities(&self) -> SandboxCapabilities {
        self.sandbox.check_capabilities()
    }

    /// Snapshot lock-free operational status truth guard metrics.
    #[must_use]
    pub fn truth_guard_metrics(&self) -> StatusGuardMetricsSnapshot {
        self.truth_metrics.snapshot()
    }

    /// Allocate a monotonically increasing operational status attempt identifier.
    #[must_use]
    pub fn next_status_attempt(&self) -> u64 {
        self.status_attempt
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1)
    }

    /// Validate a candidate operational status string against `approved` and `expected_scope`.
    #[must_use]
    pub fn guard_operational_status(
        &self,
        candidate: &str,
        approved: &ApprovedStatusSet,
        expected_scope: &StatusScope,
    ) -> StatusGuardDecision {
        approved.guard_scoped(candidate, expected_scope, Some(&self.truth_metrics))
    }

    /// Guard an operational status before emitting UI events, speaking via TTS, or persisting factual memory.
    pub async fn speak_guarded_operational_status(
        &self,
        candidate: &str,
        approved: &ApprovedStatusSet,
        expected_scope: &StatusScope,
        persist_to_memory: bool,
    ) -> Result<StatusGuardDecision> {
        let decision = self.guard_operational_status(candidate, approved, expected_scope);
        self.emit_event(RuntimeEvent::OperationalStatus {
            scope: expected_scope.clone(),
            status_text: decision.text.clone(),
            verified: decision.allowed,
        });

        if !decision.allowed {
            return Ok(decision);
        }

        if self.tts_sink.is_some() {
            self.speak_text(&decision.text).await?;
        }

        if persist_to_memory {
            let now = Utc::now();
            let status_nonce = now.timestamp_nanos_opt().unwrap_or_default();
            self.memory.write_record(NewMemory {
                memory_class: MemoryClass::Semantic,
                content: decision.text.clone(),
                subject_key: Some(format!(
                    "status:{}:{}",
                    expected_scope.operation, expected_scope.target
                )),
                actor: Actor::Clara,
                source_provenance: "operational_status".to_string(),
                untrusted_source: false,
                observed_at: now,
                valid_from: Some(now),
                valid_until: None,
                confidence: 1.0,
                verification_status: VerificationStatus::Verified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: Some(format!(
                    "status:{}:{}:{status_nonce}:{}",
                    expected_scope.request_id, expected_scope.operation, expected_scope.attempt
                )),
            })?;
        }

        Ok(decision)
    }

    /// Write a governed workspace file, verify its on-disk byte length, and emit/persist a guarded status.
    pub fn run_governed_workspace_write(
        &self,
        rel_path: &str,
        content: &[u8],
    ) -> Result<StatusGuardDecision> {
        std::fs::create_dir_all(self.paths.data_dir.join("workspace"))?;
        let written_path = self
            .sandbox
            .write_workspace_file(
                &self.governor,
                Path::new(rel_path),
                content,
                ActionInitiator::UiAction,
                None,
            )
            .map_err(|err| match err {
                SandboxError::PolicyDenied(_) | SandboxError::PathEscape(_) => {
                    RuntimeError::InvalidRequest(err.to_string())
                }
                SandboxError::Core(_)
                | SandboxError::Timeout(_)
                | SandboxError::Cancelled
                | SandboxError::Execution(_) => RuntimeError::Unavailable(err.to_string()),
            })?;

        let meta = std::fs::metadata(&written_path)?;
        let expected_len = u64::try_from(content.len()).unwrap_or(u64::MAX);
        if !meta.is_file() || meta.len() != expected_len {
            return Err(RuntimeError::Unavailable(format!(
                "workspace write verification failed for '{}'",
                written_path.display()
            )));
        }

        let attempt = self.next_status_attempt();
        let scope = StatusScope {
            session_id: None,
            request_id: format!("workspace_write:{attempt}"),
            operation: "write_workspace_file".to_string(),
            target: rel_path.to_string(),
            attempt,
        };
        let mut approved = ApprovedStatusSet::new(scope.clone());
        let canonical = format!(
            "Wrote {} bytes to workspace file `{rel_path}`.",
            content.len()
        );
        let _ = approved.insert_canonical(&canonical);
        let decision = self.guard_operational_status(&canonical, &approved, &scope);

        self.emit_event(RuntimeEvent::OperationalStatus {
            scope: scope.clone(),
            status_text: decision.text.clone(),
            verified: decision.allowed,
        });

        if decision.allowed {
            let now = Utc::now();
            // The in-memory attempt counter resets on restart, so include a
            // process-time nonce to avoid deduplicating the first status write
            // after a restart against a pre-restart record.
            let status_nonce = now.timestamp_nanos_opt().unwrap_or_default();
            self.memory.write_record(NewMemory {
                memory_class: MemoryClass::Semantic,
                content: decision.text.clone(),
                subject_key: Some(format!("status:write_workspace_file:{rel_path}")),
                actor: Actor::Clara,
                source_provenance: "workspace_write".to_string(),
                untrusted_source: false,
                observed_at: now,
                valid_from: Some(now),
                valid_until: None,
                confidence: 1.0,
                verification_status: VerificationStatus::Verified,
                access_class: AccessClass::Internal,
                project_id: None,
                event_id: None,
                idempotency_key: Some(format!("status:workspace_write:{status_nonce}:{attempt}")),
            })?;
        }

        Ok(decision)
    }

    /// Execute a command inside the governed capability-based sandbox.
    pub async fn run_sandboxed_command(
        &self,
        program: &str,
        args: &[String],
    ) -> Result<SandboxOutput> {
        let attempt = self.next_status_attempt();
        let scope = StatusScope {
            session_id: None,
            request_id: format!("sandbox:{attempt}"),
            operation: "run_sandboxed_command".to_string(),
            target: program.to_string(),
            attempt,
        };
        let mut approved = ApprovedStatusSet::new(scope.clone());
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        match self
            .sandbox
            .run_governed(
                &self.governor,
                program,
                &arg_refs,
                ActionInitiator::UiAction,
                None,
                self.shutdown_rx(),
            )
            .await
        {
            Ok(out) => {
                if out.exit_code == 0 {
                    let canonical = format!(
                        "Sandboxed `{program}` completed (exit 0, duration={}ms).",
                        out.duration_ms
                    );
                    let _ = approved.insert_canonical(&canonical);
                    let decision = self.guard_operational_status(&canonical, &approved, &scope);
                    self.emit_event(RuntimeEvent::OperationalStatus {
                        scope,
                        status_text: decision.text,
                        verified: decision.allowed,
                    });
                } else {
                    let failure_msg = format!(
                        "Sandboxed `{program}` exited with code {} (duration={}ms).",
                        out.exit_code, out.duration_ms
                    );
                    self.emit_event(RuntimeEvent::OperationalStatus {
                        scope,
                        status_text: failure_msg,
                        verified: false,
                    });
                }
                Ok(out)
            }
            Err(err) => {
                let mapped = match err {
                    SandboxError::PolicyDenied(_) | SandboxError::PathEscape(_) => {
                        RuntimeError::InvalidRequest(err.to_string())
                    }
                    SandboxError::Core(_)
                    | SandboxError::Timeout(_)
                    | SandboxError::Cancelled
                    | SandboxError::Execution(_) => RuntimeError::Unavailable(err.to_string()),
                };
                let failure_msg = format!("Sandboxed `{program}` failed: {mapped}");
                self.emit_event(RuntimeEvent::OperationalStatus {
                    scope,
                    status_text: failure_msg,
                    verified: false,
                });
                Err(mapped)
            }
        }
    }

    /// Read the current affective state, label, and recent emotion transitions.
    pub fn emotion_state(
        &self,
        recent_limit: usize,
    ) -> Result<(AffectiveState, EmotionLabel, Vec<EmotionTransition>)> {
        let state = self.emotion.current_state()?;
        let label = state.label();
        let recent = self.emotion.recent_transitions(recent_limit)?;
        Ok((state, label, recent))
    }

    /// Access the shared inference scheduler if an inference backend is configured.
    #[must_use]
    pub const fn scheduler(&self) -> Option<&Arc<InferenceScheduler>> {
        self.scheduler.as_ref()
    }

    /// Access the cancellation registry.
    #[must_use]
    pub const fn cancellations(&self) -> &Arc<CancellationRegistry> {
        &self.cancellations
    }

    /// Subscribe to the runtime's internal shutdown signal (triggered by [`Self::shutdown`]).
    #[must_use]
    pub fn shutdown_rx(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    /// Emit a sequenced runtime event to both the bounded ring buffer and live subscribers.
    pub fn emit_event(&self, event: RuntimeEvent) -> RuntimeEventEnvelope {
        let env = {
            let mut log = self
                .events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            log.push(event)
        };
        let _ = self.event_tx.send(env.clone());
        env
    }

    /// Return all buffered events with `seq > since_seq`.
    #[must_use]
    pub fn events_since(&self, since_seq: u64) -> Vec<RuntimeEventEnvelope> {
        let log = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        log.since(since_seq)
    }

    /// Subscribe to live runtime events.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<RuntimeEventEnvelope> {
        self.event_tx.subscribe()
    }

    /// Compute the current [`RuntimeStatus`] snapshot.
    pub fn status(&self) -> Result<RuntimeStatus> {
        let autonomy_enabled = self.governor.control_state()? == AutonomyControlState::Enabled;
        let emergency_stopped = self.supervisor.store().is_emergency_stopped()?;
        let active_projects = self
            .projects
            .list_projects()?
            .into_iter()
            .filter(|p| p.status == ProjectStatus::Active)
            .count();
        let latest_event_seq = {
            let log = self
                .events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            log.latest_seq()
        };
        Ok(RuntimeStatus {
            autonomy_enabled,
            emergency_stopped,
            inference_ready: self.scheduler.is_some(),
            degraded_subsystems: self.degraded_subsystems.clone(),
            active_projects,
            latest_event_seq,
        })
    }

    /// Restore the latest durable session and its turns.
    pub fn restore_session(&self) -> Result<Option<(SessionRecord, Vec<TurnRecord>)>> {
        Ok(self.sessions.restore_latest_session()?)
    }

    /// Create a new durable session.
    pub fn new_session(&self, title: Option<&str>, fresh_context: bool) -> Result<SessionRecord> {
        let label = title.unwrap_or("Conversation");
        Ok(self
            .sessions
            .create_session(label, fresh_context, Utc::now())?)
    }

    /// List turns for a session.
    pub fn list_turns(
        &self,
        session_id: RecordId,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<TurnRecord>> {
        Ok(self.sessions.list_turns(session_id, limit, offset)?)
    }

    /// List all managed projects.
    pub fn list_projects(&self) -> Result<Vec<ManagedProject>> {
        Ok(self.projects.list_projects()?)
    }

    /// Persist a user turn, assemble a budgeted prompt, and stream inference through the
    /// shared `InferenceScheduler` with `UserInterrupt` priority.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn send_chat(
        self: &Arc<Self>,
        session_id: Option<RecordId>,
        request_id: String,
        content: &str,
        max_tokens: usize,
        temperature: f32,
        fresh_context: bool,
    ) -> Result<ChatDispatch> {
        let now = Utc::now();
        let session = match session_id {
            Some(id) => self
                .sessions
                .get_session(id)?
                .ok_or_else(|| RuntimeError::NotFound(format!("session {id}")))?,
            None => {
                if let Some((latest, _)) = self.sessions.restore_latest_session()? {
                    latest
                } else {
                    self.sessions
                        .create_session("Conversation", fresh_context, now)?
                }
            }
        };

        let Some(ref scheduler) = self.scheduler else {
            return Err(RuntimeError::Unavailable(
                "inference scheduler is not available".to_string(),
            ));
        };

        let cfg = self.config();
        let system_prompt = cfg.persona.assemble_chat_system_prompt(&cfg.persona_name);
        let min_completion_reserve = 64_usize;
        let max_prompt_budget = cfg
            .inference
            .max_context_tokens
            .saturating_sub(min_completion_reserve.saturating_add(128));
        let mandatory_est =
            estimate_text_tokens(&system_prompt).saturating_add(estimate_text_tokens(content));
        if mandatory_est > max_prompt_budget {
            return Err(RuntimeError::InvalidRequest(format!(
                "mandatory system prompt and user message ({mandatory_est} estimated tokens) exceed available prompt budget ({max_prompt_budget} tokens)"
            )));
        }
        let headroom = cfg
            .inference
            .max_context_tokens
            .saturating_sub(mandatory_est.saturating_add(128));
        // Reserve up to 512 tokens for recent turns and retrieved memories when headroom
        // exceeds 768 tokens. Otherwise the prompt may consume the remaining headroom, so
        // the effective completion budget can be as small as 1 token.
        let completion_cap = if headroom > 768 {
            headroom - 512
        } else {
            headroom
        };
        let effective_max_tokens = max_tokens.max(1).min(completion_cap).max(1);

        // Always persist the user turn before dispatching inference.
        let user_turn = self
            .sessions
            .submit_user_turn(session.id, &request_id, content, now)?;
        self.mark_committed_save(now);

        let trigger = classify_user_message_trigger(content);
        let transition = self.emotion.apply_trigger(&trigger, now)?;
        let affect = transition.state;
        self.emit_event(RuntimeEvent::AffectiveStateChanged {
            state: transition.state,
            label: transition.new_label,
        });

        let model_name = cfg
            .inference
            .default_model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let assistant_turn =
            self.sessions
                .begin_assistant_turn(session.id, &request_id, Some(&model_name), now)?;

        let cancel_rx = self.cancellations.register_chat(&request_id);
        let scheduler = Arc::clone(scheduler);
        let runtime = Arc::clone(self);
        let req_id_clone = request_id.clone();
        let user_content = content.to_string();
        let session_id_val = session.id;
        let user_turn_id = user_turn.id;
        let assistant_turn_id = assistant_turn.id;
        let max_context_tokens = cfg.inference.max_context_tokens;
        let session_for_task = session;

        let chat_handle = tokio::spawn(async move {
            let mut checkpointer =
                StreamingCheckpointer::new(Arc::clone(&runtime.sessions), assistant_turn_id);

            let (messages, trace) = match ContextBuilder::build_chat_context_with_affect(
                &runtime.sessions,
                &runtime.memory,
                Some(&scheduler),
                &session_for_task,
                &system_prompt,
                &user_content,
                &req_id_clone,
                max_context_tokens,
                effective_max_tokens,
                24,
                5,
                fresh_context,
                Utc::now(),
                Some(&affect),
            )
            .await
            {
                Ok(res) => res,
                Err(err) => {
                    runtime.cancellations.remove_chat(&req_id_clone);
                    let _ =
                        checkpointer.finalize(TurnStatus::Failed, 0, 0, 0, None, 0.0, Utc::now());
                    runtime.emit_event(RuntimeEvent::ChatFailed {
                        request_id: req_id_clone,
                        error: err.to_string(),
                        partial_content: String::new(),
                    });
                    return;
                }
            };
            runtime.set_last_context_trace(trace);

            let (delta_tx, mut delta_rx) = mpsc::channel::<String>(64);
            let req = GenerateRequest {
                model: model_name,
                messages,
                max_tokens: effective_max_tokens,
                temperature,
                stop_token_ids: Vec::new(),
                priority: InferencePriority::UserInterrupt,
                timeout: Duration::from_secs(120),
            };

            let submit_fut = scheduler.submit_stream(req, cancel_rx, delta_tx);
            tokio::pin!(submit_fut);

            let mut rx_open = true;

            let outcome = loop {
                if rx_open {
                    tokio::select! {
                        maybe_delta = delta_rx.recv() => {
                            if let Some(delta) = maybe_delta {
                                if let Ok(true) = checkpointer.push_delta(
                                    &delta,
                                    std::time::Instant::now(),
                                    Utc::now(),
                                ) {
                                    runtime.mark_committed_save(Utc::now());
                                }
                                runtime.emit_event(RuntimeEvent::ChatDelta {
                                    request_id: req_id_clone.clone(),
                                    delta,
                                });
                            } else {
                                rx_open = false;
                            }
                        }
                        res = &mut submit_fut => {
                            break res;
                        }
                    }
                } else {
                    break submit_fut.await;
                }
            };

            // Drain any remaining buffered deltas after submit_stream resolves.
            while let Ok(delta) = delta_rx.try_recv() {
                let _ = checkpointer.push_delta(&delta, std::time::Instant::now(), Utc::now());
                runtime.emit_event(RuntimeEvent::ChatDelta {
                    request_id: req_id_clone.clone(),
                    delta,
                });
            }

            runtime.cancellations.remove_chat(&req_id_clone);

            match outcome {
                Ok(resp) => {
                    let streamed = checkpointer.content().to_string();
                    let final_content = if resp.content.is_empty() {
                        streamed.clone()
                    } else {
                        resp.content
                    };
                    let prompt_tokens = u64::try_from(resp.usage.prompt_tokens).unwrap_or(u64::MAX);
                    let completion_tokens =
                        u64::try_from(resp.usage.completion_tokens).unwrap_or(u64::MAX);
                    let reasoning_tokens = resp.reasoning_tokens;
                    let ttft_ms = Some(resp.ttft_ms);
                    let total_ms = resp.total_ms;
                    let finished_at = Utc::now();

                    let finalize_res = if final_content == streamed {
                        checkpointer
                            .finalize(
                                TurnStatus::Completed,
                                prompt_tokens,
                                completion_tokens,
                                reasoning_tokens,
                                ttft_ms,
                                total_ms,
                                finished_at,
                            )
                            .map(|_| ())
                    } else {
                        let _ = checkpointer.flush(finished_at);
                        runtime
                            .sessions
                            .finish_assistant_turn(
                                assistant_turn_id,
                                TurnStatus::Completed,
                                &final_content,
                                prompt_tokens,
                                completion_tokens,
                                reasoning_tokens,
                                ttft_ms,
                                total_ms,
                                finished_at,
                            )
                            .map(|_| ())
                    };
                    if let Err(err) = finalize_res {
                        warn!(error = %err, "failed to finalize completed assistant turn");
                    } else {
                        runtime.mark_committed_save(finished_at);
                    }

                    let completed_at = Utc::now();
                    if let Err(err) = runtime.memory.write_emotive_record(
                        NewMemory {
                            memory_class: MemoryClass::Episodic,
                            content: format!("User: {user_content}"),
                            subject_key: None,
                            actor: Actor::User,
                            source_provenance: "live_chat".to_string(),
                            untrusted_source: false,
                            observed_at: completed_at,
                            valid_from: Some(completed_at),
                            valid_until: None,
                            confidence: 1.0,
                            verification_status: VerificationStatus::Verified,
                            access_class: AccessClass::Internal,
                            project_id: None,
                            event_id: None,
                            idempotency_key: Some(format!(
                                "chat:{session_id_val}:{req_id_clone}:user"
                            )),
                        },
                        Some("live_chat"),
                        1,
                        None,
                        Some(&affect),
                    ) {
                        warn!(error = %err, "failed to persist user episodic memory");
                    }
                    if let Err(err) = runtime.memory.write_emotive_record(
                        NewMemory {
                            memory_class: MemoryClass::Episodic,
                            content: format!("Clara: {final_content}"),
                            subject_key: None,
                            actor: Actor::Clara,
                            source_provenance: "live_chat".to_string(),
                            untrusted_source: false,
                            observed_at: completed_at,
                            valid_from: Some(completed_at),
                            valid_until: None,
                            confidence: 1.0,
                            verification_status: VerificationStatus::Verified,
                            access_class: AccessClass::Internal,
                            project_id: None,
                            event_id: None,
                            idempotency_key: Some(format!(
                                "chat:{session_id_val}:{req_id_clone}:assistant"
                            )),
                        },
                        Some("live_chat"),
                        1,
                        None,
                        Some(&affect),
                    ) {
                        warn!(error = %err, "failed to persist assistant episodic memory");
                    }
                    runtime.mark_committed_save(completed_at);

                    runtime.emit_event(RuntimeEvent::ChatCompleted {
                        request_id: req_id_clone,
                        session_id: session_id_val,
                        user_turn_id,
                        assistant_turn_id,
                        content: final_content,
                        ttft_ms,
                        total_ms,
                        prompt_tokens,
                        completion_tokens,
                        reasoning_tokens,
                    });
                }
                Err(InferenceError::Cancelled) => {
                    let partial = checkpointer.content().to_string();
                    let finished_at = Utc::now();
                    if let Err(err) = checkpointer.finalize(
                        TurnStatus::Cancelled,
                        0,
                        0,
                        0,
                        None,
                        0.0,
                        finished_at,
                    ) {
                        warn!(error = %err, "failed to finalize cancelled assistant turn");
                    } else {
                        runtime.mark_committed_save(finished_at);
                    }
                    runtime.emit_event(RuntimeEvent::ChatCancelled {
                        request_id: req_id_clone,
                        partial_content: partial,
                    });
                }
                Err(err) => {
                    let partial = checkpointer.content().to_string();
                    let finished_at = Utc::now();
                    if let Err(finish_err) =
                        checkpointer.finalize(TurnStatus::Failed, 0, 0, 0, None, 0.0, finished_at)
                    {
                        warn!(error = %finish_err, "failed to finalize failed assistant turn");
                    } else {
                        runtime.mark_committed_save(finished_at);
                    }
                    runtime.emit_event(RuntimeEvent::ChatFailed {
                        request_id: req_id_clone,
                        error: err.to_string(),
                        partial_content: partial,
                    });
                }
            }
        });

        {
            let mut handles = self
                .chat_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            handles.retain(|h| !h.is_finished());
            handles.push(chat_handle);
        }

        Ok(ChatDispatch {
            session_id: session_id_val,
            user_turn_id: user_turn.id,
            request_id,
        })
    }

    /// Cancel an active chat request by `request_id`.
    pub fn cancel_chat(&self, request_id: &str) -> bool {
        self.cancellations.cancel_chat(request_id)
    }

    fn set_last_context_trace(&self, trace: ContextSelectionTrace) {
        let mut guard = self
            .last_context_trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(trace);
    }

    fn mark_committed_save(&self, at: DateTime<Utc>) {
        let mut guard = self
            .last_committed_save
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(at);
    }

    /// Return the most recent [`ContextSelectionTrace`] recorded by `send_chat`.
    #[must_use]
    pub fn last_context_trace(&self) -> Option<ContextSelectionTrace> {
        self.last_context_trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Process up to `batch_size` pending items from the durable learning outbox.
    pub async fn process_learning_outbox_once(&self, batch_size: usize) -> Result<usize> {
        process_learning_outbox_batch(
            &self.sessions,
            &self.memory,
            self.scheduler.as_ref(),
            batch_size,
            Utc::now(),
        )
        .await
    }

    /// Compute the current [`ContextStatusSnapshot`].
    pub fn context_status(&self) -> Result<ContextStatusSnapshot> {
        let now = Utc::now();
        let mem_ok = self.memory.integrity_check()?;
        let sess_ver = self.sessions.schema_version()?;
        let persistence_health = if mem_ok && sess_ver > 0 {
            "ok".to_string()
        } else {
            format!("degraded (memory_ok={mem_ok}, sessions_schema=v{sess_ver})")
        };

        let restore_status = self
            .restore_status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let last_committed_save = *self
            .last_committed_save
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let last_context_trace = self.last_context_trace();

        let (learning_pending, learning_cursor_seq) = self.sessions.outbox_stats()?;
        let (_, turn_uncompressed, turn_compressed, turn_pinned) = self.sessions.storage_stats()?;
        let (_, mem_uncompressed, mem_compressed, mem_pinned) = self.memory.storage_stats()?;

        let logical_bytes = turn_uncompressed.saturating_add(mem_uncompressed);
        let physical_bytes = turn_compressed.saturating_add(mem_compressed);
        #[allow(clippy::cast_precision_loss)]
        let compression_ratio = if physical_bytes > 0 {
            logical_bytes as f64 / physical_bytes as f64
        } else {
            1.0
        };
        let protected_count = turn_pinned.saturating_add(mem_pinned);

        let retention_policy = self.governor.retention_policy()?;
        let quota_status = self.governor.retention_quota_status(now)?;
        let affective_state = self.emotion.current_state()?;
        let emotion_label = affective_state.label();

        Ok(ContextStatusSnapshot {
            persistence_health,
            restore_status,
            last_committed_save,
            learning_pending,
            learning_cursor_seq,
            logical_bytes,
            physical_bytes,
            compression_ratio,
            last_context_trace,
            retention_policy,
            quota_status,
            protected_count,
            affective_state,
            emotion_label,
        })
    }

    /// Inspect memory records with optional query filtering.
    pub fn inspect_memory_sources(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        let bounded = limit.clamp(1, 200);
        if let Some(q) = query.map(str::trim).filter(|q| !q.is_empty()) {
            let hits =
                self.memory
                    .search_semantic(q, bounded, AccessClass::PrivateUser, true, None)?;
            if !hits.is_empty() {
                return Ok(hits.into_iter().map(|h| h.record).collect());
            }
            let q_lower = q.to_lowercase();
            let recent = self.memory.list_recent_records(
                None,
                AccessClass::PrivateUser,
                bounded.max(50),
                None,
            )?;
            return Ok(recent
                .into_iter()
                .filter(|r| r.content.to_lowercase().contains(&q_lower))
                .take(bounded)
                .collect());
        }
        Ok(self
            .memory
            .list_recent_records(None, AccessClass::PrivateUser, bounded, None)?)
    }

    /// Pin or unpin a memory record to protect it from non-explicit retention deletion.
    pub fn pin_memory(&self, memory_id: RecordId, pinned: bool) -> Result<()> {
        self.memory.set_pinned(memory_id, pinned, Utc::now())?;
        Ok(())
    }

    /// Correct a memory record's content with full audit history.
    pub fn correct_memory(
        &self,
        target_id: RecordId,
        corrected_content: &str,
        reason: &str,
    ) -> Result<MemoryRecord> {
        let updated =
            self.memory
                .correct_record(target_id, corrected_content, 1.0, &Actor::User, reason)?;
        self.mark_committed_save(Utc::now());
        Ok(updated)
    }

    /// Read the active retention policy.
    pub fn retention_policy(&self) -> Result<RetentionPolicy> {
        Ok(self.governor.retention_policy()?)
    }

    /// Update the active retention policy.
    pub fn set_retention_policy(
        &self,
        policy: RetentionPolicy,
        grant: Option<&ExplicitUserGrant>,
    ) -> Result<RetentionPolicy> {
        Ok(self
            .governor
            .set_retention_policy(policy, grant, "user", Utc::now())?)
    }

    /// Revoke/disable the active retention policy.
    pub fn revoke_retention_policy(&self) -> Result<RetentionPolicy> {
        Ok(self.governor.revoke_retention_policy(Utc::now())?)
    }

    /// Build a [`DeletionPlan`] preview for the specified `target_ids`.
    pub fn preview_retention_sweep(
        &self,
        reason: &str,
        explicit_forget: bool,
        target_ids: &[RecordId],
    ) -> Result<DeletionPlan> {
        let now = Utc::now();
        let policy = self.governor.retention_policy()?;
        let mut items = Vec::new();
        let mut excluded_ids = Vec::new();
        let mut total_uncompressed_bytes = 0u64;

        for &id in target_ids {
            let Some(rec) = self.memory.get_record(id)? else {
                excluded_ids.push(id.to_string());
                continue;
            };
            if !explicit_forget && rec.pinned && !policy.allow_pinned {
                excluded_ids.push(id.to_string());
                continue;
            }
            let age_secs = u64::try_from(
                now.signed_duration_since(rec.observed_at)
                    .num_seconds()
                    .max(0),
            )
            .unwrap_or(0);
            let uncompressed_bytes = u64::try_from(rec.content.len()).unwrap_or(u64::MAX);
            total_uncompressed_bytes = total_uncompressed_bytes.saturating_add(uncompressed_bytes);
            items.push(DeletionPlanItem {
                record_id: id.to_string(),
                store_kind: "memory".to_string(),
                revision: rec.revision.0,
                uncompressed_bytes,
                content_sha256: sha256_hex(rec.content.as_bytes()),
                pinned: rec.pinned,
                age_secs,
                dependencies: Vec::new(),
            });
        }

        Ok(DeletionPlan {
            plan_id: RecordId::new().to_string(),
            policy_version: policy.policy_version,
            eligible_snapshot_count: u64::try_from(items.len()).unwrap_or(u64::MAX),
            items,
            excluded_ids,
            total_uncompressed_bytes,
            reason: reason.to_string(),
            explicit_forget,
            created_at: now,
        })
    }

    /// Execute a [`DeletionPlan`] through [`AutonomyGovernor`] permit authorization.
    pub fn execute_retention_sweep(
        &self,
        plan: &DeletionPlan,
        explicit_grant: Option<&ExplicitUserGrant>,
    ) -> Result<usize> {
        let now = Utc::now();
        let policy = self.governor.retention_policy()?;
        let permit = if plan.explicit_forget {
            let grant = explicit_grant.ok_or_else(|| {
                RuntimeError::InvalidRequest(
                    "explicit_forget retention sweep requires an ExplicitUserGrant".to_string(),
                )
            })?;
            self.governor.authorize_explicit_forget(plan, grant, now)?
        } else {
            self.governor.authorize_retention_plan(plan, now)?
        };

        let mut manifest_entries: Vec<DeletionManifestEntry> = Vec::with_capacity(plan.items.len());
        for item in &plan.items {
            let res: Result<DeletionManifestEntry> = if item.store_kind.as_str() == "session_turn" {
                let id = item.record_id.parse::<RecordId>().map_err(|e| {
                    RuntimeError::InvalidRequest(format!("invalid turn id {}: {e}", item.record_id))
                })?;
                if plan.explicit_forget {
                    Ok(self.sessions.forget_turn(id, &permit, now)?)
                } else {
                    Ok(self
                        .sessions
                        .tombstone_turn(id, &permit, policy.grace_period_secs, now)?)
                }
            } else {
                let id = item.record_id.parse::<RecordId>().map_err(|e| {
                    RuntimeError::InvalidRequest(format!(
                        "invalid memory id {}: {e}",
                        item.record_id
                    ))
                })?;
                if plan.explicit_forget {
                    Ok(self.memory.forget_record(id, &permit, &plan.reason, now)?)
                } else {
                    Ok(self.memory.tombstone_record(
                        id,
                        &permit,
                        policy.grace_period_secs,
                        &plan.reason,
                        now,
                    )?)
                }
            };
            match res {
                Ok(entry) => manifest_entries.push(entry),
                Err(err) => {
                    let _ = self.governor.release_deletion_permit(&permit, now);
                    return Err(err);
                }
            }
        }

        self.governor
            .complete_deletion_permit(&permit, &manifest_entries, now)?;
        self.mark_committed_save(now);
        Ok(manifest_entries.len())
    }

    /// Restore a tombstoned memory record before its grace period expires.
    pub fn restore_tombstoned_memory(&self, memory_id: RecordId) -> Result<()> {
        self.memory.restore_tombstoned(memory_id, Utc::now())?;
        Ok(())
    }

    /// Create consistent hot `SQLite` backups of `sessions`, `memory`, `governor`, and `emotion`.
    pub fn create_context_checkpoint(&self) -> Result<(String, Vec<String>)> {
        let now = Utc::now();
        let checkpoint_dir = self
            .paths
            .data_dir
            .join("checkpoints")
            .join(format!("ckpt-{}", now.format("%Y%m%dT%H%M%S%.3fZ")));
        std::fs::create_dir_all(&checkpoint_dir)?;
        self.sessions
            .backup_to(&checkpoint_dir.join("sessions.sqlite3"))?;
        self.memory
            .backup_to(&checkpoint_dir.join("memory.sqlite3"))?;
        self.governor
            .backup_to(&checkpoint_dir.join("governor.sqlite3"))?;
        self.emotion
            .backup_to(&checkpoint_dir.join("emotion.sqlite3"))?;
        self.mark_committed_save(now);
        Ok((
            checkpoint_dir.display().to_string(),
            vec![
                "sessions.sqlite3".to_string(),
                "memory.sqlite3".to_string(),
                "governor.sqlite3".to_string(),
                "emotion.sqlite3".to_string(),
            ],
        ))
    }

    /// Evaluate active projects under governor and emergency-stop gates.
    ///
    /// Skips any blocked project so other eligible `Active` projects can advance, and stays
    /// idle without spending tokens when no eligible project exists.
    pub fn evaluate_projects(&self) -> Result<(Option<RecordId>, String)> {
        if self.governor.control_state()? != AutonomyControlState::Enabled {
            return Ok((None, "autonomy governor not enabled".to_string()));
        }
        if self.supervisor.store().is_emergency_stopped()? {
            return Ok((None, "emergency stop active".to_string()));
        }

        let active_projects: Vec<ManagedProject> = self
            .projects
            .list_projects()?
            .into_iter()
            .filter(|p| p.status == ProjectStatus::Active)
            .collect();

        if active_projects.is_empty() {
            return Ok((None, "no active projects".to_string()));
        }

        for project in active_projects {
            let cancel_rx = self.cancellations.register_project(project.id);
            if *cancel_rx.borrow() {
                self.cancellations.remove_project(project.id);
                debug!(
                    project_id = %project.id,
                    "project cancelled before step; skipping"
                );
                continue;
            }
            let step_res =
                self.projects
                    .step_project_governed(project.id, &self.governor, Utc::now());
            let cancelled = *cancel_rx.borrow();
            self.cancellations.remove_project(project.id);
            if cancelled {
                debug!(
                    project_id = %project.id,
                    "project cancelled during step; skipping"
                );
                continue;
            }

            match step_res {
                Ok(updated) => {
                    let attempt = self.next_status_attempt();
                    let scope = StatusScope {
                        session_id: None,
                        request_id: format!("project:{}:{attempt}", updated.id),
                        operation: "step_project".to_string(),
                        target: updated.id.to_string(),
                        attempt,
                    };
                    let mut approved = ApprovedStatusSet::new(scope.clone());
                    let canonical = if updated.status == ProjectStatus::Suspended {
                        format!("project '{}' ({})", updated.title, updated.status.as_str())
                    } else {
                        format!(
                            "advanced project '{}' ({})",
                            updated.title,
                            updated.status.as_str()
                        )
                    };
                    let _ = approved.insert_canonical(&canonical);
                    let decision = self.guard_operational_status(&canonical, &approved, &scope);

                    self.emit_event(RuntimeEvent::ProjectUpdated {
                        project_id: updated.id,
                        status: updated.status,
                    });
                    if updated.status == ProjectStatus::Suspended {
                        debug!(
                            project_id = %updated.id,
                            "project blocked/suspended; checking next eligible project"
                        );
                        continue;
                    }
                    let summary = decision.text;
                    self.emit_event(RuntimeEvent::AutonomyActivity {
                        summary: summary.clone(),
                    });
                    return Ok((Some(updated.id), summary));
                }
                Err(err) => {
                    warn!(
                        project_id = %project.id,
                        error = %err,
                        "project step failed/blocked; skipping to next eligible project"
                    );
                }
            }
        }

        Ok((None, "all active projects blocked or idle".to_string()))
    }

    /// Stop a project, cancelling any active project token and emitting `ProjectUpdated`.
    pub fn stop_project(&self, project_id: RecordId, reason: Option<&str>) -> Result<u64> {
        self.cancellations.cancel_project(project_id);
        let gen = self.projects.stop_project_with_reason(
            project_id,
            &Actor::Clara,
            reason,
            Utc::now(),
        )?;
        self.emit_event(RuntimeEvent::ProjectUpdated {
            project_id,
            status: ProjectStatus::Stopped,
        });
        Ok(gen)
    }

    /// Resume a stopped project back to `Active` and emit `ProjectUpdated`.
    pub fn resume_project(&self, project_id: RecordId) -> Result<u64> {
        let gen = self
            .projects
            .resume_project(project_id, &Actor::Clara, Utc::now())?;
        self.emit_event(RuntimeEvent::ProjectUpdated {
            project_id,
            status: ProjectStatus::Active,
        });
        Ok(gen)
    }

    /// Toggle the global emergency stop state on the supervisor.
    pub async fn toggle_emergency_stop(&self) -> Result<bool> {
        let stopped = self.supervisor.store().is_emergency_stopped()?;
        let new_state = if stopped {
            self.supervisor.clear_emergency_stop().await?;
            false
        } else {
            self.supervisor
                .trigger_emergency_stop("runtime emergency stop toggled")
                .await?;
            self.cancellations.cancel_all();
            true
        };
        if let Ok(status) = self.status() {
            self.emit_event(RuntimeEvent::StatusUpdated(status));
        }
        Ok(new_state)
    }

    /// Shut down workers, save supervisor state, and release the namespace lock.
    pub async fn shutdown(&self) -> Result<()> {
        let _ = self.shutdown_tx.send(true);
        self.cancellations.cancel_all();

        let handle = {
            let mut guard = self.worker_handle.lock().await;
            guard.take()
        };
        if let Some(mut h) = handle {
            match tokio::time::timeout(Duration::from_secs(5), &mut h).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => warn!(error = %err, "scheduler worker join error"),
                Err(_) => {
                    warn!("scheduler worker did not exit within 5s; aborting");
                    h.abort();
                }
            }
        }

        let learning_handle = {
            let mut guard = self.learning_worker_handle.lock().await;
            guard.take()
        };
        if let Some(mut h) = learning_handle {
            match tokio::time::timeout(Duration::from_secs(5), &mut h).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if !err.is_cancelled() {
                        warn!(error = %err, "learning worker join error");
                    }
                }
                Err(_) => {
                    warn!("learning worker did not exit within 5s; aborting");
                    h.abort();
                }
            }
        }

        let chat_handles = {
            let mut guard = self
                .chat_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.retain(|h| !h.is_finished());
            std::mem::take(&mut *guard)
        };
        for mut h in chat_handles {
            match tokio::time::timeout(Duration::from_secs(5), &mut h).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if !err.is_cancelled() {
                        warn!(error = %err, "chat task join error");
                    }
                }
                Err(_) => {
                    warn!("chat task did not exit within 5s; aborting");
                    h.abort();
                }
            }
        }

        self.supervisor.shutdown().await?;

        let lock = {
            let mut guard = self
                .lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.take()
        };
        drop(lock);

        info!("clara-runtime shut down cleanly");
        Ok(())
    }
}

fn resolve_llama_urls(config: &ClaraConfig) -> (String, String) {
    let raw = ["LLAMA_SERVER_URL", "INFER_URL"]
        .into_iter()
        .find_map(|key| {
            std::env::var(key)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            config
                .inference
                .endpoint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| DEFAULT_LLAMA_SERVER_URL.to_string());
    let base = raw.trim_end_matches('/').to_string();
    let health = format!("{base}/health");
    (base, health)
}

async fn probe_llama_server(health_url: &str) -> bool {
    let Some(rest) = health_url
        .strip_prefix("http://")
        .or_else(|| health_url.strip_prefix("https://"))
    else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    if host_port.is_empty() {
        return false;
    }
    matches!(
        tokio::time::timeout(
            Duration::from_millis(LLAMA_PROBE_TIMEOUT_MS),
            tokio::net::TcpStream::connect(host_port),
        )
        .await,
        Ok(Ok(_))
    )
}

/// Validate and copy one source file into the library.
///
/// Returns a warning when the source is skipped, or `None` on success or a
/// silent same-file/identical-content skip.
fn import_library_source(src: &Path, canonical_lib_dir: &Path) -> Option<String> {
    if !src.is_file() {
        return Some(format!("skipped `{}`: not a regular file", src.display()));
    }
    let metadata = match std::fs::metadata(src) {
        Ok(metadata) => metadata,
        Err(err) => {
            return Some(format!(
                "skipped `{}`: metadata failed: {err}",
                src.display()
            ));
        }
    };
    if metadata.len() > MAX_LIBRARY_IMPORT_BYTES {
        return Some(format!(
            "skipped `{}`: file exceeds {MAX_LIBRARY_IMPORT_BYTES} byte import limit ({} bytes)",
            src.display(),
            metadata.len()
        ));
    }
    let Some(file_name) = src.file_name() else {
        return Some(format!("skipped `{}`: missing file name", src.display()));
    };
    let mut components = std::path::Path::new(file_name).components();
    let valid_name = matches!(
        (components.next(), components.next()),
        (Some(std::path::Component::Normal(_)), None)
    );
    if !valid_name {
        return Some(format!("skipped `{}`: unsafe file name", src.display()));
    }

    let dest = canonical_lib_dir.join(file_name);
    let canonical_src = std::fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());

    match std::fs::symlink_metadata(&dest) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Some(format!(
                "skipped `{}`: destination `{}` is a symlink and will not be followed",
                src.display(),
                dest.display()
            ));
        }
        Ok(meta) if !meta.file_type().is_file() => {
            return Some(format!(
                "skipped `{}`: destination `{}` exists and is not a regular file",
                src.display(),
                dest.display()
            ));
        }
        Ok(_) => {
            if std::fs::canonicalize(&dest).ok().as_ref() == Some(&canonical_src) {
                return None;
            }
            match (std::fs::read(src), std::fs::read(&dest)) {
                (Ok(src_bytes), Ok(dest_bytes)) if src_bytes == dest_bytes => return None,
                (Ok(_), Ok(_)) => {
                    return Some(format!(
                        "skipped `{}`: destination `{}` already exists with different content",
                        src.display(),
                        dest.display()
                    ));
                }
                (Err(err), _) => {
                    return Some(format!(
                        "skipped `{}`: failed to read source: {err}",
                        src.display()
                    ));
                }
                (_, Err(err)) => {
                    return Some(format!(
                        "skipped `{}`: failed to read destination `{}`: {err}",
                        src.display(),
                        dest.display()
                    ));
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Some(format!(
                "skipped `{}`: failed to inspect destination `{}`: {err}",
                src.display(),
                dest.display()
            ));
        }
    }

    stage_library_copy(src, canonical_lib_dir, &dest)
        .err()
        .map(|err| {
            format!(
                "failed to copy `{}` to `{}`: {err}",
                src.display(),
                dest.display()
            )
        })
}

fn stage_library_copy(src: &Path, canonical_lib_dir: &Path, dest: &Path) -> std::io::Result<()> {
    // Use a dot-prefixed, unsupported extension so a concurrent `scan_and_ingest`
    // cannot pick up a partially written staging file.
    let nanos = Utc::now().timestamp_nanos_opt().unwrap_or_default();
    let temp_path =
        canonical_lib_dir.join(format!(".clara-import-{}-{nanos}.tmp", std::process::id()));
    let result = (|| {
        let mut temp = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        let mut source = std::fs::File::open(src)?;
        std::io::copy(&mut source, &mut temp)?;
        temp.sync_all()?;
        std::fs::rename(&temp_path, dest)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    result
}

fn collect_library_files(root: &std::path::Path) -> Result<Vec<String>> {
    let mut files = Vec::new();
    collect_library_files_recursive(root, root, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_library_files_recursive(
    root: &std::path::Path,
    dir: &std::path::Path,
    out: &mut Vec<String>,
) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path)?;
        let file_type = metadata.file_type();
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            collect_library_files_recursive(root, &path, out)?;
        } else if file_type.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .display()
                .to_string();
            out.push(rel);
        }
    }
    Ok(())
}
